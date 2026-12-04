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

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FramePacerTest {
    @Test
    void coldStartConvergesTo120Hz() {
        FramePacer pacer = new FramePacer();
        assertEquals(FramePacer.DEFAULT_PERIOD_NANOS, pacer.periodNanos());

        long period120 = 1_000_000_000L / 120L;
        long t = 1_000_000L;
        for (int i = 0; i < 40; i++) {
            pacer.sample(t);
            t += period120;
        }
        assertTrue(Math.abs(pacer.periodNanos() - period120) < period120 / 50L,
                "Expected convergence within 2% of 120 Hz, got " + pacer.periodNanos());
    }

    @Test
    void singleOutlierDoesNotSnapPeriod() {
        FramePacer pacer = new FramePacer();
        long p80 = 12_500_000L;
        long t = 10_000_000L;
        pacer.sample(t);
        for (int i = 0; i < 30; i++) {
            t += p80;
            pacer.sample(t);
        }
        long steady = pacer.periodNanos();

        // One fast frame (2.5 ms, < period/3) after a handoff wait must NOT snap periodNanos.
        t += 2_500_000L;
        pacer.sample(t);
        assertEquals(steady, pacer.periodNanos());

        // Returning to normal cadence resets the outlier counter.
        t += p80;
        pacer.sample(t);
        assertTrue(Math.abs(pacer.periodNanos() - steady) < 500_000L);
    }

    @Test
    void threeConsecutiveOutliersSnapToRealCadenceChange() {
        FramePacer pacer = new FramePacer();
        long t = 10_000_000L;
        pacer.sample(t);

        // Jump from 60 Hz default (16.67 ms) to 10 Hz (100 ms, > 3x).
        long p10 = 100_000_000L;
        t += p10;
        pacer.sample(t);
        assertEquals(FramePacer.DEFAULT_PERIOD_NANOS, pacer.periodNanos());
        t += p10;
        pacer.sample(t);
        assertEquals(FramePacer.DEFAULT_PERIOD_NANOS, pacer.periodNanos());
        t += p10;
        pacer.sample(t);
        assertEquals(p10, pacer.periodNanos());
    }

    @Test
    void exactMultipliersPlanOffsetsAndTimesteps() {
        FramePacer pacer = new FramePacer();
        // Default period = 16_666_666 ns.
        long step2x = pacer.outputStepNanos(2);
        FramePacer.Plan plan2x = pacer.plan(step2x, 1, 0.0f);
        assertEquals(1, plan2x.generated());
        assertArrayEquals(new float[]{0.5f}, plan2x.timesteps(), 1e-5f);
        assertArrayEquals(new long[]{0L}, plan2x.offsets());
        assertEquals(FramePacer.DEFAULT_PERIOD_NANOS / 2L, plan2x.realOffset());

        long step4x = pacer.outputStepNanos(4);
        FramePacer.Plan plan4x = pacer.plan(step4x, 3, 0.0f);
        assertEquals(3, plan4x.generated());
        assertArrayEquals(new float[]{0.25f, 0.5f, 0.75f}, plan4x.timesteps(), 1e-5f);
        long q = FramePacer.DEFAULT_PERIOD_NANOS / 4L;
        assertArrayEquals(new long[]{0L, q, 2L * q}, plan4x.offsets());
        assertEquals(3L * q, plan4x.realOffset());
    }

    @Test
    void skewShiftsTimestepsTowardNewerRealFrame() {
        FramePacer pacer = new FramePacer();
        long step2x = pacer.outputStepNanos(2);
        FramePacer.Plan skewed = pacer.plan(step2x, 1, 0.5f);
        assertArrayEquals(new float[]{0.75f}, skewed.timesteps(), 1e-5f);
    }

    @Test
    void resetRestoresDefaultPeriod() {
        FramePacer pacer = new FramePacer();
        long t = 1_000_000L;
        for (int i = 0; i < 40; i++) {
            pacer.sample(t);
            t += 10_000_000L;
        }
        assertTrue(pacer.periodNanos() < 12_000_000L);
        pacer.reset();
        assertEquals(FramePacer.DEFAULT_PERIOD_NANOS, pacer.periodNanos());
    }
}
