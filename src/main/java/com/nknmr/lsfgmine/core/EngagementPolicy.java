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
 * Pure decision policy for whether frame generation is worthwhile at the current GPU cost,
 * delivery ratio, and frame cadence.
 * <p>
 * Keeps no Minecraft, GLFW, or Vulkan references so every edge case (2x/3x/4x budgets,
 * refresh-bound vs uncapped IMMEDIATE mode, exponential retry backoff, immediate first
 * engagement, and hold hysteresis) can be tested directly with synthetic timestamps.
 */
public final class EngagementPolicy {
    public enum Transition {
        NONE,
        ENGAGED_AT_ONCE,
        ENGAGED,
        STOOD_DOWN
    }

    static final long RETRY_AFTER_NANOS = 5_000_000_000L;
    static final long RETRY_CEILING_NANOS = 60_000_000_000L;
    static final long ENGAGE_HOLD_NANOS = 500_000_000L;
    static final long STAND_DOWN_HOLD_NANOS = 1_000_000_000L;
    static final long UNCAPPED_MIN_PERIOD_NANOS = 2_000_000L;
    private static final int MIN_GRAPH_SAMPLES = 8;
    private static final int MIN_RATIO_SAMPLES = 4;

    private volatile long graphCostNanos;
    private volatile int graphCostSamples;
    private volatile long interpolationOverrunNanos;
    private volatile int overrunSamples;
    private volatile double achievedRatio = 1.0d;
    private volatile int ratioSamples;
    private volatile boolean generating;

    private boolean everEngaged;
    private boolean stoodDown;
    private long stoodDownAt;
    private int refusalsInARow;
    private long conditionsHeldSince;

    /** Records a GPU timestamp measurement of pure interpolation + composite cost. */
    public void noteGraphCost(long nanos) {
        if (nanos < 0L) {
            return;
        }
        long previous = graphCostNanos;
        graphCostNanos = graphCostSamples == 0 ? nanos : previous + (nanos - previous) / 5L;
        graphCostSamples = Math.min(graphCostSamples + 1, 16);
    }

    /** Records how long the present worker had to wait for the previous compute submission. */
    public void noteInterpolationOverrun(long nanos) {
        if (nanos < 0L || nanos > 500_000_000L) {
            return;
        }
        long previous = interpolationOverrunNanos;
        interpolationOverrunNanos = previous + (nanos - previous) / 5L;
        overrunSamples = Math.min(overrunSamples + 1, 16);
    }

    /** Records the achieved presented/rendered ratio from genuinely interpolated batches. */
    public void noteAchievedRatio(long shown, long rendered) {
        if (rendered <= 0L) {
            return;
        }
        achievedRatio = (double) shown / (double) rendered;
        ratioSamples = Math.min(ratioSamples + 1, 8);
    }

    /** Clears delivery ratio samples (e.g. after returning from background/hidden). */
    public void resetRatioEvidence() {
        ratioSamples = 0;
        achievedRatio = 1.0d;
    }

    /**
     * Suspends generation without triggering stand-down backoff (used when parking, opening a
     * menu, alt-tabbing away, or rebuilding graph resources).
     */
    public void suspend() {
        generating = false;
        everEngaged = false;
        conditionsHeldSince = 0L;
    }

    /**
     * Evaluates whether generation should engage or stand down at {@code nowNanos}.
     *
     * @param nowNanos           monotonic timestamp
     * @param multiplier         active frame multiplier (2..4)
     * @param periodNanos        estimated rendered frame period
     * @param refreshPeriodNanos display refresh period, or 0 if unknown
     * @param refreshBound       true when display_sync or VSync ties output to monitor Hz
     */
    public Transition evaluate(
            long nowNanos,
            int multiplier,
            long periodNanos,
            long refreshPeriodNanos,
            boolean refreshBound
    ) {
        long retryAfter = Math.min(RETRY_CEILING_NANOS,
                RETRY_AFTER_NANOS << Math.min(4, Math.max(0, refusalsInARow - 1)));
        if (stoodDown && graphCostSamples > 0 && nowNanos - stoodDownAt > retryAfter) {
            graphCostSamples = 0;
            graphCostNanos = 0L;
            overrunSamples = 0;
            interpolationOverrunNanos = 0L;
        }
        if (stoodDown && nowNanos - stoodDownAt > retryAfter) {
            ratioSamples = 0;
            achievedRatio = 1.0d;
        }

        long computeBudget = multiplier <= 1
                ? periodNanos
                : (periodNanos * (multiplier - 1L)) / multiplier;
        boolean fits = graphCostSamples < MIN_GRAPH_SAMPLES || graphCostNanos < computeBudget;
        boolean reaching = !generating || ratioSamples < MIN_RATIO_SAMPLES
                || achievedRatio > 1.0d + (multiplier - 1) * 0.25d;
        boolean roomToShow = refreshBound
                ? (refreshPeriodNanos == 0L || periodNanos > refreshPeriodNanos * 21L / 20L)
                : periodNanos > UNCAPPED_MIN_PERIOD_NANOS;

        boolean wanted = multiplier > 1 && roomToShow && fits && reaching;
        if (wanted == generating) {
            conditionsHeldSince = 0L;
            return Transition.NONE;
        }
        if (conditionsHeldSince == 0L) {
            conditionsHeldSince = nowNanos;
            if (wanted && !everEngaged) {
                everEngaged = true;
                conditionsHeldSince = 0L;
                generating = true;
                stoodDown = false;
                return Transition.ENGAGED_AT_ONCE;
            }
            return Transition.NONE;
        }
        long hold = wanted ? ENGAGE_HOLD_NANOS : STAND_DOWN_HOLD_NANOS;
        if (nowNanos - conditionsHeldSince < hold) {
            return Transition.NONE;
        }
        conditionsHeldSince = 0L;
        generating = wanted;
        stoodDown = !wanted;
        stoodDownAt = nowNanos;
        refusalsInARow = wanted ? 0 : refusalsInARow + 1;
        return wanted ? Transition.ENGAGED : Transition.STOOD_DOWN;
    }

    public boolean isGenerating() {
        return generating;
    }

    public boolean isStoodDown() {
        return stoodDown;
    }

    public long graphCostNanos() {
        return graphCostNanos;
    }

    public long interpolationOverrunNanos() {
        return interpolationOverrunNanos;
    }

    public double achievedRatio() {
        return achievedRatio;
    }
}
