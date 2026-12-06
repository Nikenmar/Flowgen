/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.core;

/**
 * Computes evenly spaced software-paced presentation schedules in {@code IMMEDIATE}/{@code MAILBOX}
 * mode without accumulating {@code vkQueuePresentKHR} overhead or stalling behind GPU sync gaps.
 * <p>
 * Pure monotonic-clock math (zero Vulkan/Minecraft dependencies) so closed-loop multi-thousand-frame
 * simulations can verify cadence jitter, zero FPS drift, and fast adaptation to FPS swings offline.
 */
public final class SoftwarePacer {
    private static final long MIN_STEP_NANOS = 1_000_000L;
    /** Maximum per-batch pull-in on the grid base (1/8 of a step) so phase stays smooth. */
    private static final long PULL_BASE_GAIN_DIV = 4L;
    private static final long PULL_BASE_MAX_DIV = 8L;
    /** Maximum per-batch step trim when ahead (1/12 of a step) or late (1/10 of a step). */
    private static final long PULL_STEP_MAX_DIV = 12L;
    private static final long LATE_STEP_MAX_DIV = 10L;

    /**
     * Planned start timestamp (step 0), per-step spacing (steps 1..outputs-1), and raw grid phase
     * ({@code readyAtNanos - prevGridBaseNanos}: negative = early lead, positive = late overshoot,
     * zero = first batch after reset) for one batch.
     */
    public record BatchTiming(long baseNanos, long stepNanos, long phaseNanos) {
    }

    private long nextGridBaseNanos;

    /** Clears the grid anchor (call on quiesce, swapchain rebuild, or leaving interpolation). */
    public void reset() {
        nextGridBaseNanos = 0L;
    }

    /**
     * Plans the step-0 deadline ({@code baseNanos}) and per-step interval ({@code stepNanos}) for
     * one interpolated batch whose GPU compute has already completed at {@code readyAtNanos}.
     *
     * @param readyAtNanos  monotonic timestamp right after the batch's compute timeline finished
     * @param periodNanos   current {@code FramePacer} estimate of the rendered frame period
     * @param stepNanos     nominal output interval ({@code periodNanos / outputs})
     * @param outputs       total frames presented in this batch ({@code >= 2})
     * @param queuePressing whether the next rendered frame is already waiting in the handoff cell
     */
    public BatchTiming planBatch(
            long readyAtNanos,
            long periodNanos,
            long stepNanos,
            int outputs,
            boolean queuePressing
    ) {
        int safeOutputs = Math.max(2, outputs);
        long safeStep = Math.max(MIN_STEP_NANOS, stepNanos);
        long safePeriod = Math.max(safeStep * safeOutputs, periodNanos);

        long base;
        long pacedStep;
        long phaseNanos = 0L;
        if (nextGridBaseNanos == 0L || readyAtNanos - nextGridBaseNanos > safePeriod) {
            base = readyAtNanos;
            pacedStep = safeStep;
        } else if (readyAtNanos <= nextGridBaseNanos) {
            long lead = nextGridBaseNanos - readyAtNanos;
            phaseNanos = -lead;
            long maxLead = safeStep + safeStep / 4L;
            long clampedLead = Math.min(lead, maxLead);
            // Only pull the schedule faster when another rendered frame is already waiting in
            // the handoff cell: that distinguishes genuine uncapped headroom (or recovery after
            // a hitch) from an intentional FPS cap (where the render thread sleeps until the
            // next frame interval and the cell stays empty). Proportional gain with zero
            // deadband converges smoothly to the exact GPU period with zero steady-state lag.
            if (queuePressing && clampedLead > 0L) {
                // When the GPU finished more than half an output step ahead while another
                // rendered frame is already queued in the handoff cell, periodNanos is grossly
                // overestimated (e.g. right after a transient hitch). Shed that stale lead faster
                // so the pacer does not trap the game in a 1-2 s low-FPS ratchet, while keeping
                // gentle steady-state gains whenever lead <= safeStep / 2.
                long basePull;
                long stepTrim;
                if (lead > safeStep / 2L) {
                    basePull = Math.min(clampedLead / 2L, safeStep / 2L);
                    stepTrim = Math.min(clampedLead / (2L * safeOutputs), safeStep / 4L);
                } else {
                    basePull = Math.min(clampedLead / PULL_BASE_GAIN_DIV, safeStep / PULL_BASE_MAX_DIV);
                    stepTrim = Math.min(
                            clampedLead / (PULL_BASE_GAIN_DIV * safeOutputs),
                            safeStep / PULL_STEP_MAX_DIV);
                }
                base = readyAtNanos + clampedLead - basePull;
                pacedStep = Math.max(MIN_STEP_NANOS, safeStep - stepTrim);
            } else {
                base = readyAtNanos + clampedLead;
                pacedStep = safeStep;
            }
        } else {
            // GPU finished past the planned grid slot: show Gen0 immediately and trim the step
            // only mildly when the queue is pressing, avoiding the 9 ms / 2 ms sawtooth collapse.
            base = readyAtNanos;
            long overshoot = readyAtNanos - nextGridBaseNanos;
            phaseNanos = overshoot;
            if (queuePressing) {
                long maxTrim = safeStep / LATE_STEP_MAX_DIV;
                long trim = Math.min(overshoot / (2L * safeOutputs), maxTrim);
                pacedStep = Math.max(MIN_STEP_NANOS, safeStep - trim);
            } else {
                pacedStep = safeStep;
            }
        }

        // Advance the grid strictly by outputs * pacedStep from the planned base, NOT from wall
        // clock after vkQueuePresentKHR, so present-call CPU overhead never accumulates into a
        // downward FPS drift spiral.
        nextGridBaseNanos = base + (long) safeOutputs * pacedStep;
        return new BatchTiming(base, pacedStep, phaseNanos);
    }
}
