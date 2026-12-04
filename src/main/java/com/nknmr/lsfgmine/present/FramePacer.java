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
    /** Consecutive out-of-band samples required before snapping the period estimate. */
    private static final int OUTLIER_SNAP_COUNT = 3;

    private final long[] samples = new long[SAMPLE_COUNT];
    private int sampleCount;
    private int nextSample;
    private long previousTimestamp;
    private long periodNanos = DEFAULT_PERIOD_NANOS;
    private int outlierDirection;
    private int outlierCount;
    private long outlierSum;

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
            // A real cadence change (FPS cap moved, shader pack toggled, world loaded)
            // persists across consecutive frames, whereas a single fast/slow frame after
            // a handoff wait or GC pause is just an outlier. Snapping on one sample made
            // periodNanos ping-pong between 2.3 ms and 23 ms under software pacing.
            int direction = sample > periodNanos * 3L ? 1 : -1;
            if (direction == outlierDirection) {
                outlierCount++;
                outlierSum += sample;
            } else {
                outlierDirection = direction;
                outlierCount = 1;
                outlierSum = sample;
            }
            if (outlierCount >= OUTLIER_SNAP_COUNT) {
                periodNanos = outlierSum / outlierCount;
                resetSamples(timestampNanos);
            }
            return periodNanos;
        }
        outlierDirection = 0;
        outlierCount = 0;
        outlierSum = 0L;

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

    /**
     * What to show between this pair of rendered frames, and when.
     * <p>
     * The output runs at its own even rate rather than at a whole multiple of the game's.
     * A fraction cannot be had by generating on some pairs and not others - that gives
     * intervals of half a step, half a step, then a whole one, and an uneven cadence is
     * more visible than a lower rate. It has to live in where the generated frame sits
     * between the pair, which can be anywhere at all, so the ticks stay evenly spaced and
     * the phase moves instead.
     * <p>
     * At a hundred and twenty rendered and a hundred and eighty wanted, one pair puts its
     * generated frame two thirds of the way along and the next puts it one third, and every
     * interval in the output - and every step of motion in it - is the same 5.56 ms.
     */
    record Plan(int generated, float[] timesteps, long[] offsets, long realOffset) {
    }


    /**
     * Plans one pair. {@code outputStep} is the interval the output should run at, and
     * {@code maxGenerated} the most the graph was built to hold.
     * <p>
     * The last tick inside the pair is the real frame; the ones before it are generated.
     * The real frame has to occupy a tick rather than be added to them, or the output runs
     * at one more frame per pair than was asked for - which is how a hundred and eighteen
     * rendered frames filled toward a hundred and eighty came out at 1.2 times rather than
     * 1.5. Taking the last tick also puts the real frame short of the pair's end, which is
     * where the next rendered frame arrives, so nothing has to be cancelled to make room.
     */
    Plan plan(long outputStep, int maxGenerated) {
        return plan(outputStep, maxGenerated,
                (float) com.nknmr.lsfgmine.config.LsfgConfig.interpolationSkew());
    }

    Plan plan(long outputStep, int maxGenerated, float skew) {
        long period = periodNanos;
        if (period <= 0L || maxGenerated < 1) {
            return new Plan(0, new float[0], new long[0], period);
        }
        int generated = Math.min(maxGenerated, Math.max(0, generatedFor(period, outputStep)));
        float[] timesteps = new float[generated];
        long[] offsets = new long[generated];
        long step = period / (generated + 1);
        float clampedSkew = Math.max(0.0f, Math.min(1.0f, skew));
        for (int i = 0; i < generated; i++) {
            float t = (float) (i + 1) / (float) (generated + 1);
            timesteps[i] = Math.min(1.0f, t + clampedSkew * (1.0f - t));
            offsets[i] = (long) i * step;
        }
        return new Plan(generated, timesteps, offsets, (long) generated * step);
    }

    /** How many frames fit between a pair at this output interval, one of them being real. */
    private static int generatedFor(long period, long outputStep) {
        if (outputStep <= 0L) {
            return 0;
        }
        return (int) (period / outputStep) - 1;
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
        outlierDirection = 0;
        outlierCount = 0;
        outlierSum = 0L;
    }
}
