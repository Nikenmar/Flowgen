/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.backend.lsfg;

import com.nknmr.lsfgmine.backend.BackendPipelines;
import com.nknmr.lsfgmine.backend.BackendSession;
import com.nknmr.lsfgmine.config.LsfgConfig;
import com.nknmr.lsfgmine.lsfg.CompositePass;
import com.nknmr.lsfgmine.lsfg.LsfgPipeline;
import com.nknmr.lsfgmine.lsfg.LsfgPipelines;
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;

import java.util.HashMap;
import java.util.Map;

/**
 * Compiled LSFG 3.1 compute passes and shared UI composite pipelines cached per device.
 * <p>
 * Outlives resolution changes, multiplier changes, flow-scale changes, and cold releases.
 */
public final class LsfgBackendPipelines implements BackendPipelines {
    /**
     * How long a new flow scale must remain stable before triggering a session rebuild so
     * dragging the slider does not reallocate the graph on every intermediate tick.
     */
    private static final long FLOW_SCALE_SETTLE_NANOS = 500_000_000L;

    private final VkContext context;
    private final LsfgPipelines pipelines;
    private final boolean compiledPerformance;
    private final boolean compiledHdr;

    private final Map<Integer, LsfgPipeline> compositePipelines = new HashMap<>();
    private LsfgPipeline maskCompositePipeline;

    private long flowScaleSeenAt;
    private double pendingFlowScale;

    LsfgBackendPipelines(
            VkContext context,
            LsfgPipelines pipelines,
            boolean compiledPerformance,
            boolean compiledHdr
    ) {
        this.context = context;
        this.pipelines = pipelines;
        this.compiledPerformance = compiledPerformance;
        this.compiledHdr = compiledHdr;
    }

    @Override
    public String backendId() {
        return LsfgBackend.ID;
    }

    @Override
    public boolean matchesCurrentConfig() {
        return LsfgConfig.performance() == compiledPerformance
                && LsfgConfig.hdr() == compiledHdr;
    }

    @Override
    public boolean sessionNeedsRebuild(BackendSession session, int width, int height, int multiplier) {
        return sessionRebuildReason(session, width, height, multiplier) != null;
    }

    @Override
    public String sessionRebuildReason(BackendSession session, int width, int height, int multiplier) {
        if (!(session instanceof LsfgBackendSession lsfgSession)) {
            return "backend changed";
        }
        if (lsfgSession.width() != width || lsfgSession.height() != height) {
            return "size changed";
        }
        if (lsfgSession.multiplier() != multiplier) {
            return "multiplier changed";
        }
        if (flowScaleChanged(lsfgSession.flowScale())) {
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
        double flowScale = LsfgConfig.flowScale();
        return new LsfgBackendSession(
                ctx,
                pipelines,
                compositePipeline,
                wantMask ? maskCompositePipeline : null,
                history,
                realFrames,
                width,
                height,
                multiplier,
                flowScale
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
