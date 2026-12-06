/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.backend.mcflow;

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.backend.BackendSession;
import com.nknmr.lsfgmine.backend.FrameInputs;
import com.nknmr.lsfgmine.backend.OutputSelection;
import com.nknmr.lsfgmine.backend.StageTimers;
import com.nknmr.lsfgmine.lsfg.CompositePass;
import com.nknmr.lsfgmine.lsfg.LsfgDescriptorPool;
import com.nknmr.lsfgmine.lsfg.LsfgPipeline;
import com.nknmr.lsfgmine.present.FrameMetrics;
import com.nknmr.lsfgmine.vulkan.FrameImage;
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageMemoryBarrier;

import java.util.ArrayList;
import java.util.List;

import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_TRANSFER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_ASPECT_COLOR_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_GENERAL;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TRANSFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_QUEUE_FAMILY_IGNORED;
import static org.lwjgl.vulkan.VK10.VK_REMAINING_ARRAY_LAYERS;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;

/**
 * Active {@code MCFlowNet} compute session, generated outputs, and shared HUD {@link CompositePass}
 * for one resolution, multiplier, flow scale, and performance setting.
 */
final class McFlowBackendSession implements BackendSession {
    private static final int OUTPUT_SLOTS = 2;

    private final int width;
    private final int height;
    private final int multiplier;
    private final double configuredFlowScale;
    private final boolean performance;
    private final LsfgDescriptorPool compositePool;
    private final McFlowGraph graph;
    private final List<VkImage2D> generatedOutputs = new ArrayList<>();
    private final List<VkImage2D[]> composedSlots = new ArrayList<>();
    private final List<CompositePass> composites = new ArrayList<>();
    private final List<CompositePass> maskComposites = new ArrayList<>();

    McFlowBackendSession(
            VkContext context,
            McFlowPipelines pipelines,
            LsfgPipeline compositePipeline,
            LsfgPipeline maskCompositePipeline,
            VkImage2D[] history,
            VkImage2D[] realFrames,
            int width,
            int height,
            int multiplier,
            double configuredFlowScale,
            boolean performance
    ) {
        if (realFrames == null || realFrames.length != OUTPUT_SLOTS) {
            throw new IllegalArgumentException("Expected " + OUTPUT_SLOTS + " realFrame output slots");
        }
        this.width = width;
        this.height = height;
        this.multiplier = multiplier;
        this.configuredFlowScale = configuredFlowScale;
        this.performance = performance;

        int generatedFrames = Math.max(1, multiplier - 1);
        // LSFG's finest flow pyramid runs at flow/4 (688x288 at 3440x1440 @ 80%), while MCFlow's L1
        // runs at flow/2 (trained around 1280px -> L1=640px). Calibrate 100% flow_scale to ~1728px
        // max flow dimension so 80% matches both LSFG's L1 (688x288) and MCFlow's trained receptive
        // field while FullResSynthesizer always warps full native resolution.
        double baseScale = Math.min(1.0, 1728.0 / Math.max(1, Math.max(width, height)));
        double effectiveFlowScale = baseScale * configuredFlowScale * (performance ? 0.75 : 1.0);

        LsfgDescriptorPool createdCompositePool = null;
        McFlowGraph builtGraph = null;
        try {
            for (int i = 0; i < generatedFrames; i++) {
                generatedOutputs.add(VkImage2D.create(context, width, height, FrameImage.FORMAT));
            }
            for (int slot = 0; slot < OUTPUT_SLOTS; slot++) {
                VkImage2D[] slotImages = new VkImage2D[generatedFrames];
                for (int i = 0; i < generatedFrames; i++) {
                    slotImages[i] = VkImage2D.create(context, width, height, FrameImage.FORMAT);
                }
                composedSlots.add(slotImages);
            }

            builtGraph = new McFlowGraph(
                    context, pipelines, history[0], history[1], generatedOutputs, effectiveFlowScale);
            createdCompositePool = LsfgDescriptorPool.createForComposite(context, generatedFrames);

            for (int slot = 0; slot < OUTPUT_SLOTS; slot++) {
                VkImage2D[] slotImages = composedSlots.get(slot);
                for (int parity = 0; parity < history.length; parity++) {
                    composites.add(CompositePass.bindMulti(
                            context, createdCompositePool, compositePipeline,
                            generatedOutputs, realFrames[slot],
                            history[parity], slotImages));
                }
            }
            if (maskCompositePipeline != null) {
                for (int slot = 0; slot < OUTPUT_SLOTS; slot++) {
                    VkImage2D maskOut = composedSlots.get(slot)[0];
                    for (int parity = 0; parity < history.length; parity++) {
                        maskComposites.add(CompositePass.bindMask(
                                context, createdCompositePool, maskCompositePipeline,
                                generatedOutputs.get(0), realFrames[slot],
                                history[parity], maskOut));
                    }
                }
            }
            this.graph = builtGraph;
            this.compositePool = createdCompositePool;

            LSFGMine.LOGGER.info(
                    "MCFlow session ready at {}x{} (flow {}x{}, scale={}%, perf={}): {} generated frame(s) per rendered frame, resident VRAM {} MB",
                    width, height,
                    builtGraph.flowWidth(), builtGraph.flowHeight(),
                    Math.round(effectiveFlowScale * 100.0),
                    performance,
                    generatedFrames,
                    VkImage2D.residentBytes() / (1024 * 1024)
            );
        } catch (Throwable throwable) {
            if (builtGraph != null) {
                builtGraph.close();
            }
            closeLists();
            if (createdCompositePool != null) {
                createdCompositePool.close();
            }
            throw throwable;
        }
    }

    double configuredFlowScale() {
        return configuredFlowScale;
    }

    boolean performance() {
        return performance;
    }

    @Override
    public int width() {
        return width;
    }

    @Override
    public int height() {
        return height;
    }

    @Override
    public int multiplier() {
        return multiplier;
    }

    @Override
    public int generatedCount() {
        return generatedOutputs.size();
    }

    @Override
    public int warmUpPairCount() {
        // MCFlow automatically encodes both frames on the first pair; 1 warm-up pair primes
        // the temporal residual flow history before presenting generated frames.
        return 1;
    }

    @Override
    public long[] imageHandles() {
        long[] graphHandles = graph.imageHandles();
        int composedCount = 0;
        for (VkImage2D[] slotImages : composedSlots) {
            composedCount += slotImages.length;
        }
        long[] all = new long[generatedOutputs.size() + composedCount + graphHandles.length];
        int offset = 0;
        for (VkImage2D image : generatedOutputs) {
            all[offset++] = image.image();
        }
        for (VkImage2D[] slotImages : composedSlots) {
            for (VkImage2D image : slotImages) {
                all[offset++] = image.image();
            }
        }
        System.arraycopy(graphHandles, 0, all, offset, graphHandles.length);
        return all;
    }

    @Override
    public void recordFrame(MemoryStack stack, VkCommandBuffer commandBuffer, FrameInputs inputs) {
        recordFrame(stack, commandBuffer, inputs, StageTimers.NONE);
    }

    @Override
    public void recordFrame(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            FrameInputs inputs,
            StageTimers timers
    ) {
        int slot = inputs.outputSlot() & 1;
        VkImage2D[] slotComposed = composedSlots.get(slot);
        if (slotComposed.length > 0) {
            VkImageMemoryBarrier.Buffer composedBarriers =
                    VkImageMemoryBarrier.calloc(slotComposed.length, stack);
            for (int i = 0; i < slotComposed.length; i++) {
                fillGeneralBarrier(
                        composedBarriers.get(i), slotComposed[i].image(),
                        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            }
            vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, null, null, composedBarriers);
        }
        if (inputs.rawDiagnostic() >= 0 && !generatedOutputs.isEmpty()) {
            VkImageMemoryBarrier.Buffer rawBarriers =
                    VkImageMemoryBarrier.calloc(generatedOutputs.size(), stack);
            for (int i = 0; i < generatedOutputs.size(); i++) {
                fillGeneralBarrier(
                        rawBarriers.get(i), generatedOutputs.get(i).image(),
                        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            }
            vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, null, null, rawBarriers);
        }
        if (inputs.probeDiagnostic() >= 0) {
            long[] graphHandles = graph.imageHandles();
            if (graphHandles.length > 0) {
                VkImageMemoryBarrier.Buffer graphBarriers =
                        VkImageMemoryBarrier.calloc(graphHandles.length);
                try {
                    for (int i = 0; i < graphHandles.length; i++) {
                        fillGeneralBarrier(
                                graphBarriers.get(i), graphHandles[i],
                                VK_ACCESS_TRANSFER_READ_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                    }
                    vkCmdPipelineBarrier(
                            commandBuffer,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, null, null, graphBarriers);
                } finally {
                    graphBarriers.free();
                }
            }
        }

        StageTimers stageTimers = timers == null ? StageTimers.NONE : timers;
        FrameMetrics.count("shared_stages");
        graph.recordShared(stack, commandBuffer, inputs);
        stageTimers.afterShared(commandBuffer);

        int parity = inputs.historyIndex() & 1;
        float[] timesteps = inputs.timesteps();
        if (inputs.maskOnly() && !maskComposites.isEmpty()) {
            FrameMetrics.count("generated_stages");
            graph.recordAllGenerated(stack, commandBuffer, parity, timesteps, 1);
            stageTimers.afterGenerated(commandBuffer);
            maskComposites.get(slot * 2 + parity).record(
                    commandBuffer, inputs.compositeStrength(), 1, inputs.hasGuiAlpha());
            generalBarrier(
                    stack, commandBuffer, slotComposed[0].image(),
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            return;
        }

        int wanted = Math.min(inputs.generatedCount(), generatedOutputs.size());
        if (wanted > 0) {
            FrameMetrics.add("generated_stages", wanted);
            graph.recordAllGenerated(stack, commandBuffer, parity, timesteps, wanted);
        }
        stageTimers.afterGenerated(commandBuffer);

        if (wanted > 0) {
            composites.get(slot * 2 + parity)
                    .record(commandBuffer, inputs.compositeStrength(), wanted, inputs.hasGuiAlpha());
            VkImageMemoryBarrier.Buffer outputBarriers =
                    VkImageMemoryBarrier.calloc(wanted, stack);
            for (int i = 0; i < wanted; i++) {
                fillGeneralBarrier(
                        outputBarriers.get(i), slotComposed[i].image(),
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            }
            vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, null, null, outputBarriers);
        }
    }

    @Override
    public VkImage2D selectOutput(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            VkImage2D realFrame,
            OutputSelection selection
    ) {
        if (selection.realOnly()) {
            return realFrame;
        }
        VkImage2D[] slotComposed = composedSlots.get(selection.outputSlot() & 1);
        if (selection.maskOnly()) {
            return selection.interpolate() && slotComposed.length > 0
                    ? slotComposed[0] : realFrame;
        }
        if (selection.interpolate()) {
            if (selection.rawDiagnostic() >= 0 && selection.rawDiagnostic() < generatedOutputs.size()) {
                VkImage2D raw = generatedOutputs.get(selection.rawDiagnostic());
                generalBarrier(
                        stack, commandBuffer, raw.image(),
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                return raw;
            }
            if (selection.rawDiagnostic() != -2) {
                return realFrame;
            }
            if (selection.generatedDiagnostic() >= 0
                    && selection.generatedDiagnostic() < slotComposed.length) {
                return slotComposed[selection.generatedDiagnostic()];
            }
            if (selection.generatedDiagnostic() != -2) {
                return realFrame;
            }
            if (selection.probeDiagnostic() >= 0) {
                VkImage2D probe = graph.probe(selection.probeDiagnostic());
                if (probe != null) {
                    generalBarrier(
                            stack, commandBuffer, probe.image(),
                            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    return probe;
                }
            }
            if (selection.probeDiagnostic() != -2) {
                return realFrame;
            }
        }
        if (selection.interpolate() && selection.step() < selection.totalSteps() - 1
                && selection.step() < slotComposed.length) {
            return slotComposed[selection.step()];
        }
        return realFrame;
    }

    @Override
    public void reportProbe() {
        // MCFlow diagnostic probes are viewed live via debug_present_test=probe0..5 or raw0.
    }

    @Override
    public String memoryReportFragment() {
        long composedBytes = 0L;
        for (VkImage2D[] slotImages : composedSlots.toArray(new VkImage2D[0][])) {
            if (slotImages != null) {
                for (VkImage2D image : slotImages) {
                    composedBytes += image == null ? 0L : image.memoryBytes();
                }
            }
        }
        return String.format(
                ", graph %d, generated %d, composed %d",
                graph.memoryBytes() >> 20,
                sumMemory(generatedOutputs) >> 20,
                composedBytes >> 20);
    }

    private static long sumMemory(List<VkImage2D> images) {
        long total = 0L;
        for (VkImage2D image : images.toArray(new VkImage2D[0])) {
            total += image == null ? 0L : image.memoryBytes();
        }
        return total;
    }

    private static void fillGeneralBarrier(
            VkImageMemoryBarrier barrier, long image, int srcAccess, int dstAccess) {
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER)
                .srcAccessMask(srcAccess)
                .dstAccessMask(dstAccess)
                .oldLayout(VK_IMAGE_LAYOUT_GENERAL)
                .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(image);
        barrier.subresourceRange()
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(VK_REMAINING_ARRAY_LAYERS);
    }

    private static void generalBarrier(
            MemoryStack stack, VkCommandBuffer commandBuffer, long image,
            int srcAccess, int dstAccess, int srcStage, int dstStage) {
        VkImageMemoryBarrier.Buffer barrier = VkImageMemoryBarrier.calloc(1, stack);
        fillGeneralBarrier(barrier.get(0), image, srcAccess, dstAccess);
        vkCmdPipelineBarrier(commandBuffer, srcStage, dstStage, 0, null, null, barrier);
    }

    private void closeLists() {
        for (CompositePass composite : maskComposites) {
            composite.close();
        }
        maskComposites.clear();
        for (CompositePass composite : composites) {
            composite.close();
        }
        composites.clear();
        for (VkImage2D image : generatedOutputs) {
            image.close();
        }
        generatedOutputs.clear();
        for (VkImage2D[] slotImages : composedSlots) {
            if (slotImages != null) {
                for (VkImage2D image : slotImages) {
                    if (image != null) {
                        image.close();
                    }
                }
            }
        }
        composedSlots.clear();
    }

    @Override
    public void close() {
        graph.close();
        closeLists();
        compositePool.close();
    }
}
