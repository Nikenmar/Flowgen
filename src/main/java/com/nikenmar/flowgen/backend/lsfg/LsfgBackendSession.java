/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.backend.lsfg;

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.backend.BackendSession;
import com.nikenmar.flowgen.backend.FrameInputs;
import com.nikenmar.flowgen.backend.OutputSelection;
import com.nikenmar.flowgen.backend.StageTimers;
import com.nikenmar.flowgen.core.SessionController;
import com.nikenmar.flowgen.lsfg.CompositePass;
import com.nikenmar.flowgen.lsfg.LsfgGraph;
import com.nikenmar.flowgen.lsfg.LsfgPipeline;
import com.nikenmar.flowgen.lsfg.LsfgPipelines;
import com.nikenmar.flowgen.present.FrameMetrics;
import com.nikenmar.flowgen.vulkan.FrameImage;
import com.nikenmar.flowgen.vulkan.VkContext;
import com.nikenmar.flowgen.vulkan.VkImage2D;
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
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;

/**
 * Active LSFG 3.1 compute graph, output targets, and UI reconstruction composites for one
 * resolution, multiplier, and flow scale.
 */
final class LsfgBackendSession implements BackendSession {
    private static final int OUTPUT_SLOTS = 2;

    private final VkContext context;
    private final int width;
    private final int height;
    private final int multiplier;
    private final double flowScale;
    private final LsfgGraph graph;
    private final List<VkImage2D> generatedOutputs = new ArrayList<>();
    /** Double-buffered composed outputs so slot B can compute while slot A is being presented. */
    private final List<VkImage2D[]> composedSlots = new ArrayList<>();
    private final List<CompositePass> composites = new ArrayList<>();
    private final List<CompositePass> maskComposites = new ArrayList<>();

    LsfgBackendSession(
            VkContext context,
            LsfgPipelines pipelines,
            LsfgPipeline compositePipeline,
            LsfgPipeline maskCompositePipeline,
            VkImage2D[] history,
            VkImage2D[] realFrames,
            int width,
            int height,
            int multiplier,
            double flowScale
    ) {
        if (realFrames == null || realFrames.length != OUTPUT_SLOTS) {
            throw new IllegalArgumentException("Expected " + OUTPUT_SLOTS + " realFrame output slots");
        }
        this.context = context;
        this.width = width;
        this.height = height;
        this.multiplier = multiplier;
        this.flowScale = flowScale;
        int generatedFrames = Math.max(1, multiplier - 1);
        LsfgGraph builtGraph = null;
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
            // Variant always comes from the compiled passes, never the live config.
            builtGraph = new LsfgGraph(
                    context, pipelines, history[0], history[1], generatedOutputs,
                    flowScale, pipelines.performance(), pipelines.hdr());
            for (int slot = 0; slot < OUTPUT_SLOTS; slot++) {
                VkImage2D[] slotImages = composedSlots.get(slot);
                for (int parity = 0; parity < history.length; parity++) {
                    composites.add(CompositePass.bindMulti(
                            context, builtGraph.pool(), compositePipeline,
                            generatedOutputs, realFrames[slot],
                            history[parity], slotImages));
                }
            }
            if (maskCompositePipeline != null) {
                for (int slot = 0; slot < OUTPUT_SLOTS; slot++) {
                    VkImage2D maskOut = composedSlots.get(slot)[0];
                    for (int parity = 0; parity < history.length; parity++) {
                        maskComposites.add(CompositePass.bindMask(
                                context, builtGraph.pool(), maskCompositePipeline,
                                generatedOutputs.get(0), realFrames[slot],
                                history[parity], maskOut));
                    }
                }
            }
            this.graph = builtGraph;
            Flowgen.LOGGER.info(
                    "Frame generation ready at {}x{}: {} generated frame(s) per rendered frame",
                    width, height, generatedFrames);
            Flowgen.LOGGER.info(
                    "Video memory held by the mod: {} MB. This is device-local and it is held "
                            + "whether or not anything is being generated. A card already near "
                            + "its limit will start evicting to system memory once this is "
                            + "added, and evicted memory makes the same shaders several times "
                            + "slower without anything leaking.",
                    VkImage2D.residentBytes() / (1024 * 1024));
        } catch (Throwable throwable) {
            if (builtGraph != null) {
                builtGraph.close();
            }
            closeLists();
            throw throwable;
        }
    }

    double flowScale() {
        return flowScale;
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
        return SessionController.DEFAULT_WARM_UP_PAIRS;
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

        float[] timesteps = inputs.timesteps();
        int wanted = Math.min(inputs.generatedCount(), generatedOutputs.size());
        for (int i = 0; i < wanted && i < timesteps.length; i++) {
            graph.setTimestep(i, timesteps[i]);
        }
        StageTimers stageTimers = timers == null ? StageTimers.NONE : timers;
        FrameMetrics.count("shared_stages");
        graph.recordShared(commandBuffer, inputs.frameSequence());
        stageTimers.afterShared(commandBuffer);

        int parity = inputs.historyIndex();
        if (inputs.maskOnly() && !maskComposites.isEmpty()) {
            FrameMetrics.count("generated_stages");
            graph.recordGenerated(commandBuffer, inputs.frameSequence(), 0);
            stageTimers.afterGenerated(commandBuffer);
            maskComposites.get(slot * 2 + parity).record(
                    commandBuffer, inputs.compositeStrength(), 1, inputs.hasGuiAlpha());
            generalBarrier(
                    stack, commandBuffer, slotComposed[0].image(),
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            return;
        }
        if (wanted > 0) {
            FrameMetrics.add("generated_stages", wanted);
            graph.recordAllGenerated(commandBuffer, inputs.frameSequence(), wanted);
        }
        stageTimers.afterGenerated(commandBuffer);
        if (wanted > 0) {
            composites.get(slot * 2 + parity)
                    .record(commandBuffer, inputs.compositeStrength(), wanted, inputs.hasGuiAlpha());
        }
        if (wanted > 0) {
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
        if (!generatedOutputs.isEmpty()) {
            ChainProbe.report(context, graph, generatedOutputs.get(0));
        }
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
                .baseArrayLayer(0).layerCount(1);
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
    }
}
