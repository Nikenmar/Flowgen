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

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class JitWakeSchedulerTest {
    private static final long MS = 1_000_000L;

    @Test
    void convergesToSafePhaseShiftWhenGpuBound() {
        JitWakeScheduler scheduler = new JitWakeScheduler();
        // Representative 2x workload: 75 stock FPS (13.4 ms period), 5.5 ms MCFlow GPU,
        // 3.3 ms render-thread CPU draw, 13.1 ms prefetch->done (6.4 ms timeline sync).
        for (int i = 0; i < 40; i++) {
            scheduler.recordRenderCpuDraw(3_300_000L);
            scheduler.recordComputeGpuTime(5_500_000L);
            scheduler.recordPrefetchCompletion(13_100_000L, 6_400_000L, 13_400_000L);
        }
        // Expected target: (13.1 - 5.5) - 3.3 - 1.25 = 3.05 ms
        long delay = scheduler.delayNanos();
        assertTrue(delay >= 2_850_000L && delay <= 3_100_000L,
                "Expected ~3.05 ms JIT delay, got " + (delay / 1e6) + " ms");

        long now = 100 * MS;
        assertTrue(scheduler.scheduleAfterPrefetch(now));
        assertEquals(now + delay, scheduler.wakeNotBeforeNanos());
    }

    @Test
    void delaysMoreUnderFourXWithLongerOpenGlTail() {
        JitWakeScheduler scheduler = new JitWakeScheduler();
        // 4x workload: 57 stock FPS (17.5 ms), 8.3 ms GPU, 3.3 ms CPU, 17.2 ms prefetch->done.
        for (int i = 0; i < 40; i++) {
            scheduler.recordRenderCpuDraw(3_300_000L);
            scheduler.recordComputeGpuTime(8_300_000L);
            scheduler.recordPrefetchCompletion(17_200_000L, 4_100_000L, 17_500_000L);
        }
        // Expected target: (17.2 - 8.3) - 3.3 - 1.25 = 4.35 ms
        long delay = scheduler.delayNanos();
        assertTrue(delay >= 4_150_000L && delay <= 4_400_000L,
                "Expected ~4.35 ms JIT delay, got " + (delay / 1e6) + " ms");
    }

    @Test
    void wakesImmediatelyWhenCpuBound() {
        JitWakeScheduler scheduler = new JitWakeScheduler();
        for (int i = 0; i < 20; i++) {
            scheduler.recordRenderCpuDraw(9_000_000L);
            scheduler.recordComputeGpuTime(5_500_000L);
            scheduler.recordPrefetchCompletion(13_100_000L, 6_400_000L, 13_400_000L);
        }
        assertEquals(0L, scheduler.delayNanos());
        assertFalse(scheduler.scheduleAfterPrefetch(50 * MS));
        assertEquals(0L, scheduler.wakeNotBeforeNanos());
    }

    @Test
    void cpuSpikeImmediatelyClampsScheduledWakeWithoutWaitingABatch() {
        JitWakeScheduler scheduler = new JitWakeScheduler();
        for (int i = 0; i < 40; i++) {
            scheduler.recordRenderCpuDraw(3_300_000L);
            scheduler.recordComputeGpuTime(5_500_000L);
            scheduler.recordPrefetchCompletion(13_100_000L, 6_400_000L, 13_400_000L);
        }
        assertTrue(scheduler.delayNanos() > 2_500_000L);

        // Sudden chunk-rebuild / GC spike on the render thread before the next prefetch.
        scheduler.recordRenderCpuDraw(12_000_000L);
        assertFalse(scheduler.scheduleAfterPrefetch(200 * MS));
        assertEquals(0L, scheduler.wakeNotBeforeNanos());
        assertEquals(0L, scheduler.delayNanos());
    }

    @Test
    void activeReflexSleepImmediatelyYieldsJitDelay() {
        JitWakeScheduler scheduler = new JitWakeScheduler();
        for (int i = 0; i < 40; i++) {
            scheduler.recordRenderFrame(3_300_000L, 40_000L);
            scheduler.recordComputeGpuTime(5_500_000L);
            scheduler.recordPrefetchCompletion(13_100_000L, 6_400_000L, 13_400_000L);
        }
        assertTrue(scheduler.delayNanos() > 2_500_000L);

        // NVIDIA Reflex actively sleeps 4 ms on this frame -> JIT yields immediately.
        scheduler.recordRenderFrame(3_300_000L, 4_000_000L);
        assertFalse(scheduler.scheduleAfterPrefetch(200 * MS));
        assertEquals(0L, scheduler.wakeNotBeforeNanos());
        assertEquals(0L, scheduler.delayNanos());
    }

    @Test
    void sceneLighteningOrZeroSyncImmediatelyPullsDelayBack() {
        JitWakeScheduler scheduler = new JitWakeScheduler();
        for (int i = 0; i < 40; i++) {
            scheduler.recordRenderCpuDraw(3_300_000L);
            scheduler.recordComputeGpuTime(5_500_000L);
            scheduler.recordPrefetchCompletion(13_100_000L, 6_400_000L, 13_400_000L);
        }
        assertTrue(scheduler.delayNanos() > 2_500_000L);

        // GPU finished early (sync = 0): immediate pullback to 0.
        scheduler.recordPrefetchCompletion(6_500_000L, 0L, 13_400_000L);
        assertEquals(0L, scheduler.delayNanos());

        // Re-converge and test sudden scene lightening (looking at sky).
        for (int i = 0; i < 40; i++) {
            scheduler.recordPrefetchCompletion(13_100_000L, 6_400_000L, 13_400_000L);
        }
        assertTrue(scheduler.delayNanos() > 2_500_000L);
        scheduler.recordPrefetchCompletion(8_000_000L, 2_000_000L, 8_500_000L);
        assertEquals(0L, scheduler.delayNanos());
    }

    @Test
    void clearHoldAndParkDurationCompensateTimerGranularity() {
        JitWakeScheduler scheduler = new JitWakeScheduler();
        for (int i = 0; i < 40; i++) {
            scheduler.recordRenderCpuDraw(3_000_000L);
            scheduler.recordComputeGpuTime(5_000_000L);
            scheduler.recordPrefetchCompletion(13_000_000L, 6_000_000L, 13_500_000L);
        }
        assertTrue(scheduler.scheduleAfterPrefetch(100 * MS));
        long wakeAt = scheduler.wakeNotBeforeNanos();
        assertTrue(wakeAt > 102 * MS);

        // Compensates 0.5 ms Windows timer tick overshoot.
        assertEquals(2_500_000L, JitWakeScheduler.parkDurationFor(wakeAt, wakeAt - 3 * MS, 10 * MS));
        // Stops parking inside the final 0.5 ms window.
        assertEquals(0L, JitWakeScheduler.parkDurationFor(wakeAt, wakeAt - 400_000L, 10 * MS));
        // Respects caller budget.
        assertEquals(1_000_000L, JitWakeScheduler.parkDurationFor(wakeAt, wakeAt - 3 * MS, 1 * MS));

        scheduler.clearWakeHold();
        assertEquals(0L, scheduler.wakeNotBeforeNanos());
    }
}
