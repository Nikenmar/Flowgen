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

import com.nikenmar.flowgen.backend.BackendPipelines;
import com.nikenmar.flowgen.backend.BackendSession;
import com.nikenmar.flowgen.config.FlowgenConfig;
import com.nikenmar.flowgen.vulkan.VkContext;
import com.nikenmar.flowgen.vulkan.VkImage2D;

import java.util.Objects;

/**
 * Compiled {@code MCFlowNet} pipelines cached per Vulkan device (including fused HUD compositing).
 */
public final class McFlowBackendPipelines implements BackendPipelines {
    private static final long FLOW_SCALE_SETTLE_NANOS = 500_000_000L;

    private final McFlowPipelines pipelines;
    private final String compiledModelPath;

    private long flowScaleSeenAt;
    private double pendingFlowScale;

    McFlowBackendPipelines(McFlowPipelines pipelines, String compiledModelPath) {
        this.pipelines = pipelines;
        this.compiledModelPath = compiledModelPath == null ? "" : compiledModelPath;
    }

    @Override
    public String backendId() {
        return McFlowBackend.ID;
    }

    @Override
    public boolean matchesCurrentConfig() {
        return Objects.equals(compiledModelPath, FlowgenConfig.mcflowModelPath());
    }

    @Override
    public boolean sessionNeedsRebuild(BackendSession session, int width, int height, int multiplier) {
        return sessionRebuildReason(session, width, height, multiplier) != null;
    }

    @Override
    public String sessionRebuildReason(BackendSession session, int width, int height, int multiplier) {
        if (!(session instanceof McFlowBackendSession mcSession)) {
            return "backend changed";
        }
        if (mcSession.width() != width || mcSession.height() != height) {
            return "size changed";
        }
        if (mcSession.multiplier() != multiplier) {
            return "multiplier changed";
        }
        if (mcSession.performance() != FlowgenConfig.performance()) {
            return "performance mode changed";
        }
        if (flowScaleChanged(mcSession.configuredFlowScale())) {
            return "flow scale changed";
        }
        return null;
    }

    private boolean flowScaleChanged(double currentFlowScale) {
        double wanted = FlowgenConfig.flowScale();
        if (wanted == currentFlowScale) {
            flowScaleSeenAt = 0L;
            return false;
        }
        long now = System.nanoTime();
        if (flowScaleSeenAt == 0L || wanted != pendingFlowScale) {
            pendingFlowScale = wanted;
            flowScaleSeenAt = now;
            return false;
        }
        return now - flowScaleSeenAt >= FLOW_SCALE_SETTLE_NANOS;
    }

    @Override
    public BackendSession createSession(
            VkContext ctx,
            VkImage2D[] history,
            VkImage2D[] realFrames,
            int width,
            int height,
            int multiplier
    ) {
        flowScaleSeenAt = 0L;
        return new McFlowBackendSession(
                ctx,
                pipelines,
                history,
                realFrames,
                width,
                height,
                multiplier,
                FlowgenConfig.flowScale(),
                FlowgenConfig.performance()
        );
    }

    @Override
    public void close() {
        pipelines.close();
    }
}
