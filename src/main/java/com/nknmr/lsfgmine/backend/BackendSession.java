/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.backend;

import com.nknmr.lsfgmine.vulkan.VkImage2D;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

/**
 * Resolution- and multiplier-bound frame-generation resources for one active session.
 * <p>
 * Created by {@link BackendPipelines#createSession} on resize, multiplier change, parameter
 * change, or wake-up from cold, and closed without touching the device or swapchain.
 */
public interface BackendSession extends AutoCloseable {
    int width();

    int height();

    int multiplier();

    int generatedCount();

    /** Number of pairs that must run through temporal history before generated outputs are shown. */
    int warmUpPairCount();

    /** All backend-owned Vulkan images that must be transitioned to {@code GENERAL} and cleared. */
    long[] imageHandles();

    /** Records compute and UI composite work for one interpolated frame into {@code commandBuffer}. */
    void recordFrame(MemoryStack stack, VkCommandBuffer commandBuffer, FrameInputs inputs);

    /** Records compute and UI composite work with optional per-stage GPU timestamp callbacks. */
    default void recordFrame(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            FrameInputs inputs,
            StageTimers timers
    ) {
        recordFrame(stack, commandBuffer, inputs);
    }

    /** Selects the source image to blit into the swapchain for one step in the present batch. */
    VkImage2D selectOutput(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            VkImage2D realFrame,
            OutputSelection selection
    );

    /** Optional slow diagnostic readback of intermediate stages. */
    default void reportProbe() {
    }

    /** Memory breakdown fragment appended to {@code debug_metrics} pacing logs. */
    String memoryReportFragment();

    @Override
    void close();
}
