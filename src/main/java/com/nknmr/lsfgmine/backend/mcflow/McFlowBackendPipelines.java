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

import com.nknmr.lsfgmine.backend.BackendPipelines;
import com.nknmr.lsfgmine.backend.BackendSession;
import com.nknmr.lsfgmine.config.LsfgConfig;
import com.nknmr.lsfgmine.lsfg.CompositePass;
import com.nknmr.lsfgmine.lsfg.LsfgPipeline;
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;

import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/**
 * Compiled {@code MCFlowNet} pipelines and shared UI composite pipelines cached per Vulkan device.
 */
public final class McFlowBackendPipelines implements BackendPipelines {
    private static final long FLOW_SCALE_SETTLE_NANOS = 500_000_000L;

    private final McFlowPipelines pipelines;
    private final String compiledModelPath;

    private final Map<Integer, LsfgPipeline> compositePipelines = new HashMap<>();
    private LsfgPipeline maskCompositePipeline;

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
        return Objects.equals(compiledModelPath, LsfgConfig.mcflowModelPath());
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
        if (mcSession.performance() != LsfgConfig.performance()) {
            return "performance mode changed";
        }
        if (flowScaleChanged(mcSession.configuredFlowScale())) {
            return "flow scale changed";
        }
        return null;
    }

    private boolean flowScaleChanged(double currentFlowScale) {
        double wanted = LsfgConfig.flowScale();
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
        int generatedFrames = Math.max(1, multiplier - 1);
        LsfgPipeline compositePipeline = compositePipelines.computeIfAbsent(
                generatedFrames, count -> CompositePass.createPipeline(ctx, count));
        boolean wantMask = "mask".equals(LsfgConfig.presentTest());
        if (wantMask && maskCompositePipeline == null) {
            maskCompositePipeline = CompositePass.createMaskPipeline(ctx);
        }
        return new McFlowBackendSession(
                ctx,
                pipelines,
                compositePipeline,
                wantMask ? maskCompositePipeline : null,
                history,
                realFrames,
                width,
                height,
                multiplier,
                LsfgConfig.flowScale(),
                LsfgConfig.performance()
        );
    }

    @Override
    public void close() {
        for (LsfgPipeline pipeline : compositePipelines.values()) {
            pipeline.close();
        }
        compositePipelines.clear();
        if (maskCompositePipeline != null) {
            maskCompositePipeline.close();
            maskCompositePipeline = null;
        }
        pipelines.close();
    }
}
