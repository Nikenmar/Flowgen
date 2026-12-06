/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.diag;

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.config.FlowgenConfig;
import com.nikenmar.flowgen.present.FrameMetrics;

/**
 * Throttled runtime diagnostics, render-thread wait reporting, blur-fade tracing, and
 * {@code debug_present_test} selector parsing, kept out of the hot presentation path.
 */
public final class Diagnostics {
    private boolean refusalReported;
    private boolean reportedBlurOutlivingScreen;
    private final char[] closeTrace = new char[300];
    private int closeTraceLength;
    private boolean closeTraceArmed;
    private boolean screenWasOpen;

    private long lastDrawnAt;
    private long drawMin = Long.MAX_VALUE;
    private long drawMax;
    private long drawTotal;
    private int drawCount;

    private long awaitNanos;
    private int awaitCount;
    private long awaitWorst;

    private long slotWaitNanos;
    private long slotWaitWorst;
    private int slotWaitCount;

    private long preFrameWaitNanos;
    private long preFrameWaitWorst;
    private int preFrameWaitCount;

    private int framesOffered;
    private int claimsRefused;
    private long threadReportAt;

    private int stalePairs;
    private long staleReportAt;
    private long stateReportAt;
    private long declineReportAt;

    public void noteFrameOffered() {
        framesOffered++;
    }

    public void noteClaimRefused() {
        claimsRefused++;
        FrameMetrics.count("claim_refusals");
    }

    public void noteDrawTimestamp(long drawnAtNanos) {
        if (lastDrawnAt != 0L) {
            long interval = drawnAtNanos - lastDrawnAt;
            drawMin = Math.min(drawMin, interval);
            drawMax = Math.max(drawMax, interval);
            drawTotal += interval;
            drawCount++;
        }
        lastDrawnAt = drawnAtNanos;
    }

    public void resetDrawTimer() {
        lastDrawnAt = 0L;
    }

    public void noteSlotWait(long waitedNanos) {
        slotWaitNanos += waitedNanos;
        slotWaitWorst = Math.max(slotWaitWorst, waitedNanos);
        slotWaitCount++;
    }

    public void notePreFrameWait(long waitedNanos) {
        preFrameWaitNanos += waitedNanos;
        preFrameWaitWorst = Math.max(preFrameWaitWorst, waitedNanos);
        preFrameWaitCount++;
    }

    public void noteAwait(long waitedNanos) {
        awaitNanos += waitedNanos;
        awaitWorst = Math.max(awaitWorst, waitedNanos);
        awaitCount++;
    }

    public void noteBlurOutlivingScreen() {
        if (reportedBlurOutlivingScreen) {
            return;
        }
        reportedBlurOutlivingScreen = true;
        Flowgen.LOGGER.info(
                "The blur outlived the screen: keeping the finished frame on frames that "
                        + "would otherwise have been reconstructed over a blurred picture");
    }

    public void traceScreenClose(boolean screenOpen, float strength) {
        if (!"blurtrace".equals(FlowgenConfig.presentTest())) {
            return;
        }
        if (screenOpen) {
            screenWasOpen = true;
            closeTraceArmed = false;
            closeTraceLength = 0;
            return;
        }
        if (screenWasOpen) {
            screenWasOpen = false;
            closeTraceArmed = true;
            closeTraceLength = 0;
        }
        if (!closeTraceArmed) {
            return;
        }
        closeTrace[closeTraceLength++] = strength > 0.0f
                ? (char) ('0' + Math.min(9, (int) (strength * 10.0f)))
                : '.';
        boolean settled = closeTraceLength >= 16
                && closeTrace[closeTraceLength - 1] == '.'
                && closeTrace[closeTraceLength - 16] == '.';
        if (settled || closeTraceLength == closeTrace.length) {
            closeTraceArmed = false;
            Flowgen.LOGGER.info(
                    "After the screen closed, one character a frame - digit = composite "
                            + "strength in tenths, dot = zero, so the frame was reconstructed "
                            + "in full: {}",
                    new String(closeTrace, 0, closeTraceLength));
        }
    }

    public void noteRefusal(boolean noGraph, boolean firstFrame, boolean worldWasCaptured) {
        if (firstFrame || refusalReported) {
            return;
        }
        refusalReported = true;
        Flowgen.LOGGER.info(
                "Interpolation refused in a world: noGraph={}, worldNotCaptured={}",
                noGraph, !worldWasCaptured);
    }

    public void noteStalePair(int slot0Seq, int slot1Seq, int currentSeq) {
        stalePairs++;
        long now = System.nanoTime();
        if (now < staleReportAt) {
            return;
        }
        staleReportAt = now + 1_000_000_000L;
        if (FlowgenConfig.debugMetrics()) {
            Flowgen.LOGGER.info(
                    "Refused {} pair(s) whose other half was stale: slots hold frames "
                            + "{} and {}, this frame is {}",
                    stalePairs, slot0Seq, slot1Seq, currentSeq);
        }
        stalePairs = 0;
    }

    public void reportNotInterpolating(
            boolean hasLevel,
            boolean paused,
            String screenName,
            boolean hasGraph,
            int realFrames,
            boolean worldCaptured,
            int multiplier,
            long periodNanos,
            long refreshNanos,
            long graphCostNanos,
            boolean generating
    ) {
        long now = System.nanoTime();
        if (now < stateReportAt) {
            return;
        }
        stateReportAt = now + 1_000_000_000L;
        if (FlowgenConfig.debugMetrics()) {
            Flowgen.LOGGER.info(
                    "Not interpolating: level={}, paused={}, screen={}, graph={}, "
                            + "realFrames={}, worldCaptured={}, multiplier={}, "
                            + "period={} ms, refresh={} ms, graph={} ms, generating={}",
                    hasLevel, paused, screenName, hasGraph, realFrames, worldCaptured,
                    multiplier, periodNanos / 1.0e6, refreshNanos / 1.0e6,
                    graphCostNanos / 1.0e6, generating);
        }
    }

    public void declineInWorld(
            boolean hasLevel,
            String reason,
            boolean generating,
            boolean stoodDown,
            boolean hasGraph,
            int captureSlot,
            boolean worldCaptured
    ) {
        if (!hasLevel) {
            return;
        }
        long now = System.nanoTime();
        if (now < declineReportAt) {
            return;
        }
        declineReportAt = now + 1_000_000_000L;
        FrameMetrics.count("declined_frames");
        if (FlowgenConfig.debugMetrics()) {
            Flowgen.LOGGER.info(
                    "Frame declined: {} (generating={}, stoodDown={}, graph={}, "
                            + "captureSlot={}, worldCaptured={})",
                    reason, generating, stoodDown, hasGraph, captureSlot, worldCaptured);
        }
    }

    public void reportRenderThreadWaitsIfDue() {
        long now = System.nanoTime();
        if (threadReportAt == 0L) {
            threadReportAt = now + 1_000_000_000L;
            return;
        }
        if (now < threadReportAt) {
            return;
        }
        threadReportAt = now + 1_000_000_000L;
        if (FlowgenConfig.debugMetrics()) {
            Flowgen.LOGGER.info(
                    "Render thread: {} frames offered, {} refused a slot, waited {} ms total "
                            + "over {} waits, {} ms worst, pre-input wait {} times ({} ms total, "
                            + "{} ms worst), mid-frame slot wait {} times ({} ms total, {} ms "
                            + "worst); the game drew every {} ms on average, {} shortest, {} longest",
                    framesOffered, claimsRefused, awaitNanos / 1.0e6, awaitCount,
                    awaitWorst / 1.0e6,
                    preFrameWaitCount, preFrameWaitNanos / 1.0e6, preFrameWaitWorst / 1.0e6,
                    slotWaitCount, slotWaitNanos / 1.0e6, slotWaitWorst / 1.0e6,
                    drawCount == 0 ? 0.0 : drawTotal / (double) drawCount / 1.0e6,
                    drawMin == Long.MAX_VALUE ? 0.0 : drawMin / 1.0e6, drawMax / 1.0e6);
        }
        drawMin = Long.MAX_VALUE;
        drawMax = 0L;
        drawTotal = 0L;
        drawCount = 0;
        preFrameWaitNanos = 0L;
        preFrameWaitWorst = 0L;
        preFrameWaitCount = 0;
        slotWaitNanos = 0L;
        slotWaitWorst = 0L;
        slotWaitCount = 0;
        framesOffered = 0;
        claimsRefused = 0;
        awaitNanos = 0L;
        awaitCount = 0;
        awaitWorst = 0L;
    }

    /** Parses {@code generated}, {@code generated0}, {@code raw1}, etc. Returns -1 if invalid. */
    public static int parseIndexed(String name, String test) {
        if (name.equals(test)) {
            return 0;
        }
        try {
            return Integer.parseInt(test.substring(name.length()));
        } catch (NumberFormatException exception) {
            return -1;
        }
    }

    /** Parses {@code probe} or {@code probeN}. Returns -1 for bare or invalid probe names. */
    public static int parseProbe(String test) {
        try {
            return Integer.parseInt(test.substring("probe".length()));
        } catch (NumberFormatException exception) {
            return -1;
        }
    }
}
