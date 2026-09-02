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
    record Plan(int generated, float[] timesteps, long[] offsets) {
    }

    private long phaseNanos;

    /**
     * Plans one pair. {@code outputStep} is the interval the output should run at, and
     * {@code maxGenerated} the most the graph was built to hold.
     */
    Plan plan(long outputStep, int maxGenerated) {
        long period = periodNanos;
        if (outputStep <= 0L || outputStep >= period || maxGenerated < 1) {
            phaseNanos = 0L;
            return new Plan(0, new float[0], new long[0]);
        }
        float[] timesteps = new float[maxGenerated];
        long[] offsets = new long[maxGenerated];
        int count = 0;
        // Ticks fall at phase, phase + step, phase + 2*step ... within this pair. One that
        // lands on or past the end of the pair is the next real frame, not a generated one.
        for (long at = phaseNanos; at < period && count < maxGenerated; at += outputStep) {
            if (at <= 0L) {
                continue;
            }
            timesteps[count] = (float) at / (float) period;
            offsets[count] = at;
            count++;
        }
        // Carry what is left into the next pair from where the ticks actually are, not
        // from how many were emitted. The two differ whenever the ceiling clamped the
        // count, and taking the emitted number then walks the clock out of step with the
        // game by a little on every pair.
        long next = phaseNanos;
        while (next < period) {
            next += outputStep;
        }
        phaseNanos = next - period;
        return new Plan(count, timesteps, offsets);
    }

    /** Nudges the clock toward where the game actually is, a tenth of the error at a time. */
    void alignPhase(long errorNanos) {
        phaseNanos = Math.max(0L, phaseNanos + errorNanos / 10L);
    }

    /** Returns the spacing between generated outputs for the requested multiplier. */
    long outputStepNanos(int multiplier) {
        return Math.max(1L, periodNanos / Math.max(1, multiplier));
    }

    void reset() {
        phaseNanos = 0L;
        periodNanos = DEFAULT_PERIOD_NANOS;
        resetSamples(0L);
    }

    private void resetSamples(long timestampNanos) {
        sampleCount = 0;
        nextSample = 0;
        previousTimestamp = timestampNanos;
    }
}
