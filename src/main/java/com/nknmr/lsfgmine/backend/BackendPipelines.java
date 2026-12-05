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

import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;

/**
 * Device-bound compiled shaders or SDK state for one {@link FrameGeneratorBackend}.
 * <p>
 * Outlives resolution changes, multiplier switches, and cold-memory releases so pipelines do
 * not need to be recompiled unless a pipeline-level setting (such as performance variant or
 * selected backend) changes.
 */
public interface BackendPipelines extends AutoCloseable {
    String backendId();

    /** Whether these compiled pipelines still match the currently active configuration. */
    boolean matchesCurrentConfig();

    /**
     * Whether backend-specific parameters (such as LSFG {@code flow_scale}) require rebuilding
     * the live {@link BackendSession} at the current resolution and multiplier.
     */
    boolean sessionNeedsRebuild(BackendSession session, int width, int height, int multiplier);

    /** Human-readable reason for {@link #sessionNeedsRebuild}, or {@code null} when unchanged. */
    String sessionRebuildReason(BackendSession session, int width, int height, int multiplier);

    /** Allocates a new {@link BackendSession} bound to {@code history} and {@code realFrames}. */
    BackendSession createSession(
            VkContext context,
            VkImage2D[] history,
            VkImage2D[] realFrames,
            int width,
            int height,
            int multiplier
    );

    @Override
    void close();
}
