/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.lsfg;

import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import com.nknmr.lsfgmine.vulkan.VkImageArena;
import com.nknmr.lsfgmine.vulkan.VkSampler;
import com.nknmr.lsfgmine.vulkan.VkUniformBuffer;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

import static org.lwjgl.vulkan.VK10.VK_FORMAT_R16G16B16A16_SFLOAT;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_R8G8B8A8_UNORM;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_R8_UNORM;

/**
 * The interpolation itself: every intermediate image and every dispatch, wired together.
 * <p>
 * The shape is a pyramid. Both source frames are reduced to a seven-level mip chain, and
 * each level is analysed from the coarsest downwards, so that motion found at a coarse
 * level guides the search at the next finer one. The work splits in two: everything that
 * depends only on the pair of frames is done once, and everything that depends on where a
 * generated frame sits between them is repeated for each of them.
 * <p>
 * Which images a pass binds, in which order, and how many workgroups it is dispatched over
 * are all properties of the shaders. None of it can be derived from the modules, so this is
 * a transcription — of lsfg-vk's backend, which is where this arrangement was worked out.
 * The magic numbers below are the shape of somebody else's algorithm and are meant to be
 * read against it.
 */
public final class LsfgGraph implements AutoCloseable {
    /** Levels in the mip pyramid the whole algorithm is built around. */
    private static final int LEVELS = 7;

    /** The level at which the second, heavier branch of the search joins in. */
    private static final int DELTA_FIRST_LEVEL = 4;

    private final VkContext context;
    private final LsfgDescriptorPool pool;
    private final VkImageArena imageArena;
    private final List<VkImage2D> images = new ArrayList<>();
    private final List<VkUniformBuffer> buffers = new ArrayList<>();
    private final List<VkSampler> samplers = new ArrayList<>();

    private final Mipmaps mipmaps;
    private final Alpha0[] alpha0 = new Alpha0[LEVELS];
    private final Alpha1[] alpha1 = new Alpha1[LEVELS];
    private final Beta0 beta0;
    private final Beta1 beta1;
    private final GeneratedFrame[] generated;

    private final int generatedCount;
    /**
     * The parameter block of each generated frame, kept so its timestep can be rewritten.
     * <p>
     * Where a generated frame sits between the two real ones is the only thing telling one
     * apart from another, and under an adaptive rate that place moves from pair to pair
     * rather than being fixed when the graph is built. The buffers are host mapped, so a
     * write is a memcpy; it is safe only while nothing is reading them, which is why it
     * belongs where the worker has just waited for the previous interpolation to finish.
     */
    private VkUniformBuffer[] perFrameConstants;

    /**
     * Assembles the whole graph.
     *
     * @param sourceA         one of the two frames interpolated between
     * @param sourceB         the other; which is newer alternates with the frame index
     * @param outputs         one image per generated frame, written by the final pass
     * @param flowScale       fraction of the frame resolution motion is searched at
     * @param performance     the lighter passes rather than the full-quality ones
     * @param hdr             whether the output is 16-bit float
     */
    public LsfgGraph(
            VkContext context,
            LsfgPipelines pipelines,
            VkImage2D sourceA,
            VkImage2D sourceB,
            List<VkImage2D> outputs,
            double flowScale,
            boolean performance,
            boolean hdr
    ) {
        this.context = context;
        this.generatedCount = outputs.size();
        this.pool = LsfgDescriptorPool.create(context, generatedCount, performance);
        this.imageArena = new VkImageArena(context);

        try {
            VkSampler borderBlack = own(VkSampler.borderBlack(context));
            VkSampler borderWhite = own(VkSampler.borderWhite(context));
            VkSampler edge = own(VkSampler.edge(context));

            // The passes want the reciprocal of the scale, which is also what they divide
            // the frame extent by to reach the resolution motion is searched at.
            float invScale = (float) (1.0 / flowScale);
            VkUniformBuffer shared = constants(0, 1, invScale);
            VkUniformBuffer[] perFrame = new VkUniformBuffer[generatedCount];
            for (int i = 0; i < generatedCount; i++) {
                perFrame[i] = constants(i, generatedCount, invScale);
            }

            // Coarsest previous flow. FirstIter is 0, so the shaders sample this rather
            // than substituting zeros; the presenter clears it with the rest of the graph.
            VkImage2D black = image(4, 4, VK_FORMAT_R8G8B8A8_UNORM);

            Extent source = new Extent(sourceA.width(), sourceA.height());
            Extent flow = new Extent(
                    (int) (sourceA.width() / invScale),
                    (int) (sourceA.height() / invScale)
            );

            this.perFrameConstants = perFrame;
            Build build = new Build(pipelines, borderBlack, borderWhite, edge, shared, perFrame,
                    performance, hdr, source, flow, black);

            mipmaps = new Mipmaps(build, sourceA, sourceB);
            for (int level = 0; level < LEVELS; level++) {
                alpha0[level] = new Alpha0(build, mipmaps.levels.get(level));
                // Level zero is the finest, and it alone keeps three frames of history
                // rather than two: it is the level beta reads, and the one that has to
                // resolve the search rather than merely seed it.
                alpha1[level] = new Alpha1(build, level == 0 ? 3 : 2, alpha0[level].images);
            }
            beta0 = new Beta0(build, alpha1[0].images);
            beta1 = new Beta1(build, beta0.images);

            generated = new GeneratedFrame[generatedCount];
            for (int i = 0; i < generatedCount; i++) {
                generated[i] = new GeneratedFrame(build, i, alpha1, beta1, sourceA, sourceB, outputs.get(i));
            }
        } catch (RuntimeException exception) {
            closeResources();
            throw exception;
        }
    }

    /**
     * Records the work shared by every frame generated from this pair of sources.
     * <p>
     * All seven pyramid levels of {@code Alpha0}/{@code Alpha1} read disjoint mip levels and
     * write disjoint outputs, so they are dispatched in four lockstep waves (one barrier and
     * one pipeline bind per stage across all 7 levels) instead of 28 sequential barriers.
     *
     * @param frameIndex the running count of real frames, which selects the history slot
     */
    public void recordShared(VkCommandBuffer commandBuffer, int frameIndex) {
        LsfgPass.computeBarrier(commandBuffer);
        long bound = mipmaps.dispatchBatched(commandBuffer, frameIndex, 0L);

        // Wave 1..3: Alpha0 across all 7 independent mip levels in lockstep
        LsfgPass.computeBarrier(commandBuffer);
        for (int level = LEVELS - 1; level >= 0; level--) {
            bound = alpha0[level].first.dispatchBatched(
                    commandBuffer, alpha0[level].halfGroups.width(), alpha0[level].halfGroups.height(), bound);
        }
        LsfgPass.computeBarrier(commandBuffer);
        for (int level = LEVELS - 1; level >= 0; level--) {
            bound = alpha0[level].second.dispatchBatched(
                    commandBuffer, alpha0[level].halfGroups.width(), alpha0[level].halfGroups.height(), bound);
        }
        LsfgPass.computeBarrier(commandBuffer);
        for (int level = LEVELS - 1; level >= 0; level--) {
            bound = alpha0[level].third.dispatchBatched(
                    commandBuffer, alpha0[level].quarterGroups.width(), alpha0[level].quarterGroups.height(), bound);
        }
        // Wave 4: Alpha1 across all 7 independent levels
        LsfgPass.computeBarrier(commandBuffer);
        for (int level = LEVELS - 1; level >= 0; level--) {
            bound = alpha1[level].dispatchBatched(commandBuffer, frameIndex, bound);
        }

        // Beta0 -> Beta1 confidence pyramid (sequential chain on level 0)
        LsfgPass.computeBarrier(commandBuffer);
        bound = beta0.dispatchBatched(commandBuffer, frameIndex, bound);
        beta1.recordBatched(commandBuffer, bound);
    }

    /** Records the work for one generated frame, writing into its output image. */
    public void recordGenerated(VkCommandBuffer commandBuffer, int frameIndex, int generatedIndex) {
        recordGeneratedRange(commandBuffer, frameIndex, generatedIndex, 1);
    }

    /**
     * Records all {@code count} generated frames in lockstep across pyramid levels and
     * independent Gamma/Delta branches.
     * <p>
     * Each generated frame owns completely disjoint intermediate images, and at every level
     * {@code >= DELTA_FIRST_LEVEL} {@code Gamma0}, {@code Delta0.slots0}, and {@code Delta0.slots1}
     * read only {@code level - 1}, while {@code Gamma1[0..3]} and {@code Delta1[0..3]} are
     * mutually disjoint. Merging waves cuts barriers from {@code 66 * count} down to 48 total
     * regardless of multiplier and keeps GPU SMs saturated on coarse pyramid levels.
     */
    public void recordAllGenerated(VkCommandBuffer commandBuffer, int frameIndex, int count) {
        int clamped = Math.min(count, generated.length);
        if (clamped <= 0) {
            return;
        }
        recordGeneratedRange(commandBuffer, frameIndex, 0, clamped);
    }

    private void recordGeneratedRange(
            VkCommandBuffer commandBuffer, int frameIndex, int from, int count) {
        int end = from + count;
        long bound = 0L;
        for (int level = 0; level < LEVELS; level++) {
            if (level < DELTA_FIRST_LEVEL) {
                LsfgPass.computeBarrier(commandBuffer);
                for (int f = from; f < end; f++) {
                    bound = generated[f].gamma0[level].dispatchBatched(commandBuffer, frameIndex, bound);
                }
                for (int p = 0; p < 4; p++) {
                    LsfgPass.computeBarrier(commandBuffer);
                    for (int f = from; f < end; f++) {
                        Gamma1 g1 = generated[f].gamma1[level];
                        bound = g1.passes[p].dispatchBatched(
                                commandBuffer, g1.groups.width(), g1.groups.height(), bound);
                    }
                }
            } else {
                int d = level - DELTA_FIRST_LEVEL;
                // Gamma0, Delta0.slots0, and Delta0.slots1 all read only level - 1 -> 1 wave
                LsfgPass.computeBarrier(commandBuffer);
                for (int f = from; f < end; f++) {
                    bound = generated[f].gamma0[level].dispatchBatched(commandBuffer, frameIndex, bound);
                }
                for (int f = from; f < end; f++) {
                    bound = generated[f].delta0[d].dispatchSlot0Batched(commandBuffer, frameIndex, bound);
                }
                for (int f = from; f < end; f++) {
                    bound = generated[f].delta0[d].dispatchSlot1Batched(commandBuffer, frameIndex, bound);
                }
                // Gamma1[0..3] and Delta1[0..3] operate on disjoint scratch images -> 4 waves
                for (int p = 0; p < 4; p++) {
                    LsfgPass.computeBarrier(commandBuffer);
                    for (int f = from; f < end; f++) {
                        Gamma1 g1 = generated[f].gamma1[level];
                        bound = g1.passes[p].dispatchBatched(
                                commandBuffer, g1.groups.width(), g1.groups.height(), bound);
                    }
                    for (int f = from; f < end; f++) {
                        Delta1 d1 = generated[f].delta1[d];
                        bound = d1.passes[p].dispatchBatched(
                                commandBuffer, d1.groups.width(), d1.groups.height(), bound);
                    }
                }
                // Delta1[4..7] reuses Delta1's scratch images -> 4 waves across all frames
                for (int p = 4; p < 8; p++) {
                    LsfgPass.computeBarrier(commandBuffer);
                    for (int f = from; f < end; f++) {
                        Delta1 d1 = generated[f].delta1[d];
                        bound = d1.passes[p].dispatchBatched(
                                commandBuffer, d1.groups.width(), d1.groups.height(), bound);
                    }
                }
            }
        }
        // Final warp across all generated frames in one wave with a single pipeline bind
        LsfgPass.computeBarrier(commandBuffer);
        for (int f = from; f < end; f++) {
            bound = generated[f].generate.dispatchBatched(commandBuffer, frameIndex, bound);
        }
    }

    /** The pool the graph's descriptor sets come from, sized for the composite too. */
    public LsfgDescriptorPool pool() {
        return pool;
    }

    /**
     * Moves generated frame {@code index} to {@code timestep} of the way between the pair.
     * <p>
     * The warp pass scales flow by {@code 2 * t} and {@code 2 * (1 - t)}, so {@code t}
     * belongs in {@code [0, 1]}. Must not be called while an interpolation using these
     * buffers is still running.
     */
    public void setTimestep(int index, float timestep) {
        if (perFrameConstants == null || index < 0 || index >= perFrameConstants.length) {
            return;
        }
        float clamped = timestep < 0.0f ? 0.0f : Math.min(timestep, 1.0f);
        perFrameConstants[index].writeFloat(LsfgConstants.TIMESTEP_OFFSET, clamped);
    }

    public int generatedCount() {
        return generatedCount;
    }

    /**
     * An image from partway along the chain, for finding where a black frame starts.
     * <p>
     * The passes report nothing when they produce nothing, so the only way to locate a
     * break is to look at what each stage left behind. The order here follows the flow of
     * the algorithm, so the first probe that comes back black is the first stage that
     * failed.
     */
    public VkImage2D probe(int index) {
        return switch (index) {
            case 0 -> mipmaps.levels.get(0);
            case 1 -> mipmaps.levels.get(3);
            case 2 -> alpha0[0].images.get(0);
            case 3 -> alpha1[0].images.get(0).get(0);
            case 4 -> beta0.images.get(0);
            case 5 -> beta1.images.get(0);
            case 6 -> generated[0].gamma0[0].images.get(0);
            case 7 -> generated[0].gamma1[LEVELS - 1].image;
            case 8 -> generated[0].delta1[generated[0].delta1.length - 1].image0;
            default -> null;
        };
    }

    /** Device memory held by the graph's own images, pyramid and flow history included. */
    public long memoryBytes() {
        long total = 0L;
        for (VkImage2D image : images) {
            total += image.memoryBytes();
        }
        return total;
    }

    /**
     * Every image the graph owns.
     * <p>
     * They are created in the undefined layout and the passes expect them in
     * {@code VK_IMAGE_LAYOUT_GENERAL}. The caller transitions the set there and clears it
     * once before the first dispatch: two of these images are sampled before anything
     * writes them (the coarsest-flow stand-in, and the unused history slots).
     */
    public long[] imageHandles() {
        long[] handles = new long[images.size()];
        for (int i = 0; i < images.size(); i++) {
            handles[i] = images.get(i).image();
        }
        return handles;
    }

    @Override
    public void close() {
        closeResources();
    }

    private void closeResources() {
        for (VkImage2D image : images) {
            image.close();
        }
        images.clear();
        // Free backing memory chunks only after every bound VkImage has been destroyed.
        imageArena.close();
        for (VkUniformBuffer buffer : buffers) {
            buffer.close();
        }
        buffers.clear();
        for (VkSampler sampler : samplers) {
            sampler.close();
        }
        samplers.clear();
        pool.close();
    }

    private VkImage2D image(int width, int height, int format) {
        VkImage2D created = VkImage2D.create(context, imageArena, width, height, format);
        images.add(created);
        return created;
    }

    private VkSampler own(VkSampler sampler) {
        samplers.add(sampler);
        return sampler;
    }

    private VkUniformBuffer constants(int index, int total, float invScale) {
        VkUniformBuffer buffer = VkUniformBuffer.create(context, LsfgConstants.SIZE);
        buffers.add(buffer);
        ByteBuffer contents = LsfgConstants.create(index, total, invScale);
        try {
            buffer.write(contents);
        } finally {
            MemoryUtil.memFree(contents);
        }
        return buffer;
    }

    /** Everything a chain needs to build itself, gathered so the chains stay readable. */
    private final class Build {
        private final LsfgPipelines pipelines;
        private final VkSampler borderBlack;
        private final VkSampler borderWhite;
        private final VkSampler edge;
        private final VkUniformBuffer shared;
        private final VkUniformBuffer[] perFrame;
        private final boolean performance;
        private final boolean hdr;
        private final Extent source;
        private final Extent flow;
        private final VkImage2D black;
        /** Two of most things at full quality, one in performance mode. */
        private final int width;

        private Build(
                LsfgPipelines pipelines,
                VkSampler borderBlack,
                VkSampler borderWhite,
                VkSampler edge,
                VkUniformBuffer shared,
                VkUniformBuffer[] perFrame,
                boolean performance,
                boolean hdr,
                Extent source,
                Extent flow,
                VkImage2D black
        ) {
            this.pipelines = pipelines;
            this.borderBlack = borderBlack;
            this.borderWhite = borderWhite;
            this.edge = edge;
            this.shared = shared;
            this.perFrame = perFrame;
            this.performance = performance;
            this.hdr = hdr;
            this.source = source;
            this.flow = flow;
            this.black = black;
            this.width = performance ? 1 : 2;
        }

        private VkImage2D image(Extent extent, int format) {
            return LsfgGraph.this.image(extent.width(), extent.height(), format);
        }

        private List<VkImage2D> images(int count, Extent extent, int format) {
            List<VkImage2D> created = new ArrayList<>(count);
            for (int i = 0; i < count; i++) {
                created.add(image(extent, format));
            }
            return created;
        }

        private LsfgPass pass(LsfgPass.Builder builder, LsfgPipeline pipeline) {
            return builder.build(context, pool, pipeline);
        }

        private LsfgPipeline[] alpha() {
            return pipelines.alpha();
        }

        private LsfgPipeline[] beta() {
            return pipelines.beta();
        }

        private LsfgPipeline[] gamma() {
            return pipelines.gamma();
        }

        private LsfgPipeline[] delta() {
            return pipelines.delta();
        }
    }

    /**
     * Reduces one source frame to a seven-level luminance pyramid.
     * <p>
     * Written in a single dispatch that produces every level at once, which is why the pass
     * binds seven storage images and is dispatched over the coarsest of them.
     */
    private static final class Mipmaps {
        private final List<VkImage2D> levels;
        private final LsfgPass[] perSource = new LsfgPass[2];
        private final Extent groups;

        private Mipmaps(Build build, VkImage2D sourceA, VkImage2D sourceB) {
            levels = new ArrayList<>(LEVELS);
            for (int level = 0; level < LEVELS; level++) {
                levels.add(build.image(build.flow.shift(level), VK_FORMAT_R8_UNORM));
            }

            perSource[0] = build.pass(new LsfgPass.Builder()
                    .sampled(sourceA)
                    .storage(levels)
                    .sampler(build.borderBlack)
                    .buffer(build.shared), build.pipelines.mipmaps());
            perSource[1] = build.pass(new LsfgPass.Builder()
                    .sampled(sourceB)
                    .storage(levels)
                    .sampler(build.borderBlack)
                    .buffer(build.shared), build.pipelines.mipmaps());

            groups = build.flow.addShift(63, 6);
        }

        private long dispatchBatched(VkCommandBuffer commandBuffer, int frameIndex, long bound) {
            return perSource[frameIndex % 2].dispatchBatched(
                    commandBuffer, groups.width(), groups.height(), bound);
        }
    }

    /** Three narrowing passes over one pyramid level, ending at quarter resolution. */
    private static final class Alpha0 {
        private final LsfgPass first;
        private final LsfgPass second;
        private final LsfgPass third;
        private final List<VkImage2D> images;
        private final Extent halfGroups;
        private final Extent quarterGroups;

        private Alpha0(Build build, VkImage2D level) {
            Extent half = new Extent(level.width(), level.height()).addShift(1, 1);
            Extent quarter = half.addShift(1, 1);

            List<VkImage2D> temporary0 = build.images(build.width, half, VK_FORMAT_R8G8B8A8_UNORM);
            List<VkImage2D> temporary1 = build.images(build.width, half, VK_FORMAT_R8G8B8A8_UNORM);
            images = build.images(2 * build.width, quarter, VK_FORMAT_R8G8B8A8_UNORM);

            first = build.pass(new LsfgPass.Builder()
                    .sampled(level)
                    .storage(temporary0)
                    .sampler(build.borderBlack), build.alpha()[0]);
            second = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0)
                    .storage(temporary1)
                    .sampler(build.borderBlack), build.alpha()[1]);
            third = build.pass(new LsfgPass.Builder()
                    .sampled(temporary1)
                    .storage(images)
                    .sampler(build.borderBlack), build.alpha()[2]);

            halfGroups = half.addShift(7, 3);
            quarterGroups = quarter.addShift(7, 3);
        }
    }

    /**
     * Keeps the previous few frames' worth of one level, so the search can look backwards.
     * <p>
     * The slot written rotates with the frame index, which is what makes the history a ring
     * rather than a copy.
     */
    private static final class Alpha1 {
        private final List<List<VkImage2D>> images;
        private final LsfgPass[] slots;
        private final Extent groups;

        private Alpha1(Build build, int history, List<VkImage2D> source) {
            Extent quarter = new Extent(source.get(0).width(), source.get(0).height());
            images = new ArrayList<>(history);
            slots = new LsfgPass[history];

            for (int i = 0; i < history; i++) {
                List<VkImage2D> slot = build.images(2 * build.width, quarter, VK_FORMAT_R8G8B8A8_UNORM);
                images.add(slot);
                slots[i] = build.pass(new LsfgPass.Builder()
                        .sampled(source)
                        .storage(slot)
                        .sampler(build.borderBlack), build.alpha()[3]);
            }
            groups = quarter.addShift(7, 3);
        }

        private long dispatchBatched(VkCommandBuffer commandBuffer, int frameIndex, long bound) {
            return slots[Math.floorMod(frameIndex, slots.length)]
                    .dispatchBatched(commandBuffer, groups.width(), groups.height(), bound);
        }
    }

    /** Compares the three most recent history slots of the coarsest level. */
    private static final class Beta0 {
        private final List<VkImage2D> images;
        private final LsfgPass[] slots;
        private final Extent groups;

        private Beta0(Build build, List<List<VkImage2D>> history) {
            Extent extent = new Extent(history.get(0).get(0).width(), history.get(0).get(0).height());
            images = build.images(2, extent, VK_FORMAT_R8G8B8A8_UNORM);

            int count = history.size();
            slots = new LsfgPass[count];
            for (int i = 0; i < count; i++) {
                slots[i] = build.pass(new LsfgPass.Builder()
                        .sampled(history.get(Math.floorMod(i + count - 2, count)))
                        .sampled(history.get(Math.floorMod(i + count - 1, count)))
                        .sampled(history.get(Math.floorMod(i, count)))
                        .storage(images)
                        .sampler(build.borderWhite), build.beta()[0]);
            }
            groups = extent.addShift(7, 3);
        }

        private long dispatchBatched(VkCommandBuffer commandBuffer, int frameIndex, long bound) {
            return slots[Math.floorMod(frameIndex, slots.length)]
                    .dispatchBatched(commandBuffer, groups.width(), groups.height(), bound);
        }
    }

    /** Refines that comparison and reduces it to a six-level confidence pyramid. */
    private static final class Beta1 {
        private final LsfgPass[] passes = new LsfgPass[4];
        private final List<VkImage2D> images;
        private final Extent groups;
        private final Extent reduceGroups;

        private Beta1(Build build, List<VkImage2D> source) {
            Extent extent = new Extent(source.get(0).width(), source.get(0).height());
            List<VkImage2D> temporary0 = build.images(2, extent, VK_FORMAT_R8G8B8A8_UNORM);
            List<VkImage2D> temporary1 = build.images(2, extent, VK_FORMAT_R8G8B8A8_UNORM);

            images = new ArrayList<>(6);
            for (int level = 0; level < 6; level++) {
                images.add(build.image(extent.shift(level), VK_FORMAT_R8_UNORM));
            }

            passes[0] = build.pass(new LsfgPass.Builder()
                    .sampled(source)
                    .storage(temporary0)
                    .sampler(build.borderBlack), build.beta()[1]);
            passes[1] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0)
                    .storage(temporary1)
                    .sampler(build.borderBlack), build.beta()[2]);
            passes[2] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary1)
                    .storage(temporary0)
                    .sampler(build.borderBlack), build.beta()[3]);
            passes[3] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0)
                    .storage(images)
                    .sampler(build.borderBlack)
                    .buffer(build.shared), build.beta()[4]);

            groups = extent.addShift(7, 3);
            reduceGroups = extent.addShift(31, 5);
        }

        private void recordBatched(VkCommandBuffer commandBuffer, long bound) {
            LsfgPass.computeBarrier(commandBuffer);
            bound = passes[0].dispatchBatched(commandBuffer, groups.width(), groups.height(), bound);
            LsfgPass.computeBarrier(commandBuffer);
            bound = passes[1].dispatchBatched(commandBuffer, groups.width(), groups.height(), bound);
            LsfgPass.computeBarrier(commandBuffer);
            bound = passes[2].dispatchBatched(commandBuffer, groups.width(), groups.height(), bound);
            LsfgPass.computeBarrier(commandBuffer);
            passes[3].dispatchBatched(commandBuffer, reduceGroups.width(), reduceGroups.height(), bound);
        }
    }

    /** The per-level flow estimate for one generated frame. */
    private static final class Gamma0 {
        private final List<VkImage2D> images;
        private final LsfgPass[] slots;
        private final Extent groups;

        private Gamma0(Build build, int frame, List<List<VkImage2D>> history, VkImage2D previous) {
            Extent extent = new Extent(history.get(0).get(0).width(), history.get(0).get(0).height());
            images = build.images(3, extent, VK_FORMAT_R8G8B8A8_UNORM);

            int count = history.size();
            slots = new LsfgPass[count];
            for (int i = 0; i < count; i++) {
                slots[i] = build.pass(new LsfgPass.Builder()
                        .sampled(history.get(Math.floorMod(i + count - 1, count)))
                        .sampled(history.get(Math.floorMod(i, count)))
                        .sampled(previous)
                        .storage(images)
                        .sampler(build.borderWhite)
                        .sampler(build.edge)
                        .buffer(build.perFrame[frame]), build.gamma()[0]);
            }
            groups = extent.addShift(7, 3);
        }

        private long dispatchBatched(VkCommandBuffer commandBuffer, int frameIndex, long bound) {
            return slots[Math.floorMod(frameIndex, slots.length)]
                    .dispatchBatched(commandBuffer, groups.width(), groups.height(), bound);
        }
    }

    /** Smooths that estimate and carries it down to the next finer level. */
    private static final class Gamma1 {
        private final LsfgPass[] passes = new LsfgPass[4];
        private final VkImage2D image;
        private final Extent groups;

        private Gamma1(Build build, int frame, List<VkImage2D> source,
                       VkImage2D previous, VkImage2D confidence) {
            Extent extent = new Extent(source.get(0).width(), source.get(0).height());
            List<VkImage2D> temporary0 = build.images(2 * build.width, extent, VK_FORMAT_R8G8B8A8_UNORM);
            List<VkImage2D> temporary1 = build.images(2 * build.width, extent, VK_FORMAT_R8G8B8A8_UNORM);
            // Half float: this is the flow field the next level is seeded from, and eight
            // bits per channel is not enough to carry a displacement.
            image = build.image(extent, VK_FORMAT_R16G16B16A16_SFLOAT);

            passes[0] = build.pass(new LsfgPass.Builder()
                    .sampled(source)
                    .storage(temporary0)
                    .sampler(build.borderBlack), build.gamma()[1]);
            passes[1] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0)
                    .storage(temporary1)
                    .sampler(build.borderBlack), build.gamma()[2]);
            passes[2] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary1)
                    .storage(temporary0)
                    .sampler(build.borderBlack), build.gamma()[3]);
            passes[3] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0)
                    .sampled(previous)
                    .sampled(confidence)
                    .storage(image)
                    .sampler(build.borderBlack)
                    .sampler(build.edge)
                    .buffer(build.perFrame[frame]), build.gamma()[4]);

            groups = extent.addShift(7, 3);
        }
    }

    /** The second search branch, which only joins from the fourth level down. */
    private static final class Delta0 {
        private final List<VkImage2D> images0;
        private final List<VkImage2D> images1;
        private final LsfgPass[] slots0;
        private final LsfgPass[] slots1;
        private final Extent groups;

        private Delta0(Build build, int frame, List<List<VkImage2D>> history,
                       VkImage2D previous, VkImage2D flow) {
            Extent extent = new Extent(history.get(0).get(0).width(), history.get(0).get(0).height());
            images0 = build.images(3, extent, VK_FORMAT_R8G8B8A8_UNORM);
            images1 = build.images(build.width, extent, VK_FORMAT_R8G8B8A8_UNORM);

            int count = history.size();
            slots0 = new LsfgPass[count];
            slots1 = new LsfgPass[count];
            for (int i = 0; i < count; i++) {
                slots0[i] = build.pass(new LsfgPass.Builder()
                        .sampled(history.get(Math.floorMod(i + count - 1, count)))
                        .sampled(history.get(Math.floorMod(i, count)))
                        .sampled(previous)
                        .storage(images0)
                        .sampler(build.borderWhite)
                        .sampler(build.edge)
                        .buffer(build.perFrame[frame]), build.delta()[0]);
                slots1[i] = build.pass(new LsfgPass.Builder()
                        .sampled(history.get(Math.floorMod(i + count - 1, count)))
                        .sampled(history.get(Math.floorMod(i, count)))
                        .sampled(flow)
                        .sampled(previous)
                        .storage(images1)
                        .sampler(build.borderWhite)
                        .sampler(build.edge)
                        .buffer(build.perFrame[frame]), build.delta()[5]);
            }
            groups = extent.addShift(7, 3);
        }

        private long dispatchSlot0Batched(VkCommandBuffer commandBuffer, int frameIndex, long bound) {
            int slot = Math.floorMod(frameIndex, slots0.length);
            return slots0[slot].dispatchBatched(commandBuffer, groups.width(), groups.height(), bound);
        }

        private long dispatchSlot1Batched(VkCommandBuffer commandBuffer, int frameIndex, long bound) {
            int slot = Math.floorMod(frameIndex, slots1.length);
            return slots1[slot].dispatchBatched(commandBuffer, groups.width(), groups.height(), bound);
        }
    }

    /** Smooths both halves of that branch, producing two flow fields. */
    private static final class Delta1 {
        private final LsfgPass[] passes = new LsfgPass[8];
        private final VkImage2D image0;
        private final VkImage2D image1;
        private final Extent groups;

        private Delta1(Build build, int frame, List<VkImage2D> source0, List<VkImage2D> source1,
                       VkImage2D previous0, VkImage2D confidence, VkImage2D previous1) {
            Extent extent = new Extent(source0.get(0).width(), source0.get(0).height());
            List<VkImage2D> temporary0 = build.images(2 * build.width, extent, VK_FORMAT_R8G8B8A8_UNORM);
            List<VkImage2D> temporary1 = build.images(2 * build.width, extent, VK_FORMAT_R8G8B8A8_UNORM);
            image0 = build.image(extent, VK_FORMAT_R16G16B16A16_SFLOAT);
            image1 = build.image(extent, VK_FORMAT_R16G16B16A16_SFLOAT);

            passes[0] = build.pass(new LsfgPass.Builder()
                    .sampled(source0)
                    .storage(temporary0)
                    .sampler(build.borderBlack), build.delta()[1]);
            passes[1] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0)
                    .storage(temporary1)
                    .sampler(build.borderBlack), build.delta()[2]);
            passes[2] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary1)
                    .storage(temporary0)
                    .sampler(build.borderBlack), build.delta()[3]);
            passes[3] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0)
                    .sampled(previous0)
                    .sampled(confidence)
                    .storage(image0)
                    .sampler(build.borderBlack)
                    .sampler(build.edge)
                    .buffer(build.perFrame[frame]), build.delta()[4]);

            // The second half reuses the same scratch images at half the width.
            passes[4] = build.pass(new LsfgPass.Builder()
                    .sampled(source1)
                    .storage(temporary0, 0, build.width)
                    .sampler(build.borderBlack), build.delta()[6]);
            passes[5] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0, 0, build.width)
                    .storage(temporary1, 0, build.width)
                    .sampler(build.borderBlack), build.delta()[7]);
            passes[6] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary1, 0, build.width)
                    .storage(temporary0, 0, build.width)
                    .sampler(build.borderBlack), build.delta()[8]);
            passes[7] = build.pass(new LsfgPass.Builder()
                    .sampled(temporary0, 0, build.width)
                    .sampled(previous1)
                    .storage(image1)
                    .sampler(build.borderBlack)
                    .sampler(build.edge)
                    .buffer(build.perFrame[frame]), build.delta()[9]);

            groups = extent.addShift(7, 3);
        }
    }

    /** Warps the two source frames along the finished flow and writes the result. */
    private static final class Generate {
        private final LsfgPass[] perParity = new LsfgPass[2];
        private final Extent groups;

        private Generate(Build build, int frame, VkImage2D sourceA, VkImage2D sourceB,
                         VkImage2D flow0, VkImage2D flow1, VkImage2D flow2, VkImage2D output) {
            // Which source is the older one alternates every real frame, and the pass takes
            // them in that order, so both orderings are built and picked between.
            perParity[0] = build.pass(new LsfgPass.Builder()
                    .sampled(sourceB)
                    .sampled(sourceA)
                    .sampled(flow0)
                    .sampled(flow1)
                    .sampled(flow2)
                    .storage(output)
                    .sampler(build.borderBlack)
                    .sampler(build.edge)
                    .buffer(build.perFrame[frame]), build.pipelines.generate());
            perParity[1] = build.pass(new LsfgPass.Builder()
                    .sampled(sourceA)
                    .sampled(sourceB)
                    .sampled(flow0)
                    .sampled(flow1)
                    .sampled(flow2)
                    .storage(output)
                    .sampler(build.borderBlack)
                    .sampler(build.edge)
                    .buffer(build.perFrame[frame]), build.pipelines.generate());

            groups = build.source.addShift(15, 4);
        }

        private long dispatchBatched(VkCommandBuffer commandBuffer, int frameIndex, long bound) {
            return perParity[frameIndex % 2].dispatchBatched(
                    commandBuffer, groups.width(), groups.height(), bound);
        }
    }

    /**
     * One generated frame: the pyramid walked from coarse to fine, then the warp.
     * <p>
     * Every level feeds the next, and from the fourth level the second branch runs
     * alongside, so this is a chain of dependencies rather than a set of independent steps.
     */
    private final class GeneratedFrame {
        private final Gamma0[] gamma0 = new Gamma0[LEVELS];
        private final Gamma1[] gamma1 = new Gamma1[LEVELS];
        private final Delta0[] delta0 = new Delta0[LEVELS - DELTA_FIRST_LEVEL];
        private final Delta1[] delta1 = new Delta1[LEVELS - DELTA_FIRST_LEVEL];
        private final Generate generate;

        private GeneratedFrame(Build build, int frame, Alpha1[] history, Beta1 confidence,
                               VkImage2D sourceA, VkImage2D sourceB, VkImage2D output) {
            for (int level = 0; level < LEVELS; level++) {
                // Levels are walked coarse to fine, and the history is indexed the other
                // way round, hence the mirroring.
                List<List<VkImage2D>> levelHistory = history[LEVELS - 1 - level].images;

                VkImage2D previousFlow = level == 0 ? build.black : gamma1[level - 1].image;
                gamma0[level] = new Gamma0(build, frame, levelHistory, previousFlow);
                gamma1[level] = new Gamma1(
                        build,
                        frame,
                        gamma0[level].images,
                        previousFlow,
                        confidence.images.get(level == 0 ? 5 : LEVELS - 1 - level)
                );

                if (level < DELTA_FIRST_LEVEL) {
                    continue;
                }
                int deltaIndex = level - DELTA_FIRST_LEVEL;
                VkImage2D previousDelta0 = deltaIndex == 0 ? build.black : delta1[deltaIndex - 1].image0;
                VkImage2D previousDelta1 = deltaIndex == 0 ? build.black : delta1[deltaIndex - 1].image1;

                delta0[deltaIndex] = new Delta0(
                        build, frame, levelHistory, previousDelta0, gamma1[level - 1].image);
                delta1[deltaIndex] = new Delta1(
                        build,
                        frame,
                        delta0[deltaIndex].images0,
                        delta0[deltaIndex].images1,
                        previousDelta0,
                        confidence.images.get(LEVELS - 1 - level),
                        previousDelta1
                );
            }

            generate = new Generate(
                    build,
                    frame,
                    sourceA,
                    sourceB,
                    gamma1[LEVELS - 1].image,
                    delta1[delta1.length - 1].image0,
                    delta1[delta1.length - 1].image1,
                    output
            );
        }
    }

    /** A width and height, with the rounding the passes are dispatched by. */
    private record Extent(int width, int height) {
        /** Halves {@code times} over, as the pyramid does. */
        Extent shift(int times) {
            return new Extent(width >> times, height >> times);
        }

        /** Rounds up before shifting, which is how a workgroup count is reached. */
        Extent addShift(int add, int shift) {
            return new Extent((width + add) >> shift, (height + add) >> shift);
        }
    }
}
