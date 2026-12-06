/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.backend.mcflow;

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.backend.BackendSession;
import com.nikenmar.flowgen.backend.FrameInputs;
import com.nikenmar.flowgen.backend.OutputSelection;
import com.nikenmar.flowgen.backend.StageTimers;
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
import static org.lwjgl.vulkan.VK10.VK_REMAINING_ARRAY_LAYERS;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;

/**
 * Active {@code MCFlowNet} compute session with HUD/vignette/crosshair compositing fused
 * directly into {@code FullResSynthesizer} (zero intermediate full-res generated images).
 */
final class McFlowBackendSession implements BackendSession {
    private static final int OUTPUT_SLOTS = 2;

    private final int width;
    private final int height;
    private final int multiplier;
    private final int generatedCount;
    private final double configuredFlowScale;
    private final boolean performance;
    private final McFlowGraph graph;
    private final List<VkImage2D[]> composedSlots = new ArrayList<>();

    McFlowBackendSession(
            VkContext context,
            McFlowPipelines pipelines,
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
        this.generatedCount = Math.max(1, multiplier - 1);
        this.configuredFlowScale = configuredFlowScale;
        this.performance = performance;

        // LSFG's finest flow pyramid runs at flow/4 (688x288 at 3440x1440 @ 80%), while MCFlow's L1
        // runs at flow/2 (trained around 1280px -> L1=640px). Calibrate 100% flow_scale to ~1728px
        // max flow dimension so 80% matches both LSFG's L1 (688x288) and MCFlow's trained receptive
        // field while FullResSynthesizer always warps full native resolution.
        double baseScale = Math.min(1.0, 1728.0 / Math.max(1, Math.max(width, height)));
        double effectiveFlowScale = baseScale * configuredFlowScale * (performance ? 0.75 : 1.0);

        McFlowGraph builtGraph = null;
        try {
            for (int slot = 0; slot < OUTPUT_SLOTS; slot++) {
                VkImage2D[] slotImages = new VkImage2D[generatedCount];
                for (int i = 0; i < generatedCount; i++) {
                    slotImages[i] = VkImage2D.create(context, width, height, FrameImage.FORMAT);
                }
                composedSlots.add(slotImages);
            }

            builtGraph = new McFlowGraph(
                    context, pipelines, history[0], history[1], realFrames, composedSlots, effectiveFlowScale);
            this.graph = builtGraph;

            Flowgen.LOGGER.info(
                    "MCFlow session ready at {}x{} (flow {}x{}, scale={}%, perf={}): {} generated frame(s) per rendered frame (fused HUD composite), resident VRAM {} MB",
                    width, height,
                    builtGraph.flowWidth(), builtGraph.flowHeight(),
                    Math.round(effectiveFlowScale * 100.0),
                    performance,
                    generatedCount,
                    VkImage2D.residentBytes() / (1024 * 1024)
            );
        } catch (Throwable throwable) {
            if (builtGraph != null) {
                builtGraph.close();
            }
            closeLists();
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
        return generatedCount;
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
        long[] all = new long[composedCount + graphHandles.length];
        int offset = 0;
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

        if (inputs.maskOnly()) {
            FrameMetrics.count("generated_stages");
            graph.recordAllGenerated(stack, commandBuffer, inputs, 1);
            stageTimers.afterGenerated(commandBuffer);
            generalBarrier(
                    stack, commandBuffer, slotComposed[0].image(),
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            return;
        }

        int wanted = Math.min(inputs.generatedCount(), generatedCount);
        if (wanted > 0) {
            FrameMetrics.add("generated_stages", wanted);
            graph.recordAllGenerated(stack, commandBuffer, inputs, wanted);
        }
        stageTimers.afterGenerated(commandBuffer);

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
            if (selection.rawDiagnostic() >= 0 && selection.rawDiagnostic() < slotComposed.length) {
                return slotComposed[selection.rawDiagnostic()];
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
                ", graph %d, composed %d",
                graph.memoryBytes() >> 20,
                composedBytes >> 20);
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
