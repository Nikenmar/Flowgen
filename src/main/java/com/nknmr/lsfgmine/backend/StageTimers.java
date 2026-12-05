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

import org.lwjgl.vulkan.VkCommandBuffer;

/**
 * Optional GPU timestamp hooks invoked by a {@link BackendSession} between its major compute
 * stages so {@code debug_metrics} can break down exact per-stage GPU time without coupling
 * backends to query pool management.
 */
public interface StageTimers {
    StageTimers NONE = new StageTimers() {
        @Override
        public void afterShared(VkCommandBuffer commandBuffer) {
        }

        @Override
        public void afterGenerated(VkCommandBuffer commandBuffer) {
        }
    };

    /** Called immediately after the pair-shared analysis passes finish recording. */
    void afterShared(VkCommandBuffer commandBuffer);

    /** Called immediately after all generated-frame passes finish recording (before HUD composite). */
    void afterGenerated(VkCommandBuffer commandBuffer);
}
