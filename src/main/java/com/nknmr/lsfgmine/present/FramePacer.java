/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.present;

import java.util.Arrays;

/** Estimates rendered-frame cadence without depending on Vulkan or Minecraft. */
final class FramePacer {
    static final long DEFAULT_PERIOD_NANOS = 1_000_000_000L / 60L;
    private static final long MIN_SAMPLE_NANOS = 1_000_000L;
    private static final long MAX_SAMPLE_NANOS = 250_000_000L;
    private static final int SAMPLE_COUNT = 5;

    private final long[] samples = new long[SAMPLE_COUNT];
    private int sampleCount;
    private int nextSample;
    private long previousTimestamp;
    private long periodNanos = DEFAULT_PERIOD_NANOS;

    /** Adds a rendered-frame timestamp and returns the current period estimate. */
    long sample(long timestampNanos) {
        if (previousTimestamp == 0L) {
            previousTimestamp = timestampNanos;
            return periodNanos;
        }

        long sample = timestampNanos - previousTimestamp;
        previousTimestamp = timestampNanos;
        if (sample < MIN_SAMPLE_NANOS || sample > MAX_SAMPLE_NANOS) {
            // Nothing this far outside the range is a frame time - a breakpoint, a stalled
            // clock, a window that was not being drawn. Keep the estimate and start the
            // history again rather than learn from it.
            resetSamples(timestampNanos);
            return periodNanos;
        }
        if (sample > periodNanos * 3L || sample * 3L < periodNanos) {
            // The cadence changed rather than wobbled: a frame rate cap moved, a world
            // loaded, a shader pack came on. Adopt it outright. The smoothing below moves
            // the estimate by at most a quarter per frame and only accepts samples within
            // three times of it, so a cadence this far away can never be reached by
            // walking - and falling back to a fixed guess instead is worse still, because
            // every sample of the new cadence is then rejected against that guess forever.
            // That is what left a 10 fps world being paced against a 60 Hz estimate.
            periodNanos = sample;
            resetSamples(timestampNanos);
            return periodNanos;
        }

        samples[nextSample] = sample;
        nextSample = (nextSample + 1) % SAMPLE_COUNT;
        sampleCount = Math.min(SAMPLE_COUNT, sampleCount + 1);
        if (sampleCount < SAMPLE_COUNT) {
            return periodNanos;
        }

        long[] ordered = samples.clone();
        Arrays.sort(ordered);
        long target = ordered[SAMPLE_COUNT / 2];
        long blended = periodNanos + Math.round((target - periodNanos) * 0.2d);
        long lower = periodNanos - periodNanos / 4L;
        long upper = periodNanos + periodNanos / 4L;
        periodNanos = Math.max(lower, Math.min(upper, blended));
        return periodNanos;
    }

    /** The current estimate of how long the game takes to draw one frame. */
    long periodNanos() {
        return periodNanos;
    }

    /** Returns the spacing between generated outputs for the requested multiplier. */
    long outputStepNanos(int multiplier) {
        return Math.max(1L, periodNanos / Math.max(1, multiplier));
    }

    void reset() {
        periodNanos = DEFAULT_PERIOD_NANOS;
        resetSamples(0L);
    }

    private void resetSamples(long timestampNanos) {
        sampleCount = 0;
        nextSample = 0;
        previousTimestamp = timestampNanos;
    }
}
