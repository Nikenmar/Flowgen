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

import static org.junit.jupiter.api.Assertions.assertTrue;

class SoftwarePacerTest {
    private static final long MS = 1_000_000L;

    /**
     * Simulates a closed-loop GPU (OpenGL + LSFG) feeding a double-buffered prefetching
     * PresentThread driven by {@link SoftwarePacer} plus a median+EMA period tracker.
     */
    private static SimResult simulate(
            int multiplier,
            int frames,
            long glGpuNanos,
            long lsfgGpuNanos,
            long presentOverheadNanos,
            long fpsCapNanos
    ) {
        SoftwarePacer pacer = new SoftwarePacer();
        long totalGpuPerFrame = glGpuNanos + lsfgGpuNanos;
        long effectivePeriod = Math.max(totalGpuPerFrame, fpsCapNanos);

        // Simulated clocks
        long gpuFreeAt = 0L;
        long prevPresentAt = -1L;
        long steadyMinInterval = Long.MAX_VALUE;
        long steadyMaxInterval = 0L;
        long steadyRenderedStart = 0L;
        long steadyRenderedEnd = 0L;
        int steadyFrames = 0;

        // Prime frame 0 as already prefetched and ready at t = totalGpuPerFrame
        long nextReadyAt = totalGpuPerFrame;
        gpuFreeAt = totalGpuPerFrame;
        long prevRenderedDoneAt = 0L;
        long estPeriod = Math.max(16 * MS, effectivePeriod);

        for (int f = 0; f < frames; f++) {
            long readyAt = nextReadyAt;
            // FramePacer-style period update on rendered frame arrival
            if (prevRenderedDoneAt > 0L) {
                long dt = readyAt - prevRenderedDoneAt;
                estPeriod = estPeriod + Math.round((dt - estPeriod) * 0.2d);
            }
            prevRenderedDoneAt = readyAt;

            long stepNanos = Math.max(1L, estPeriod / multiplier);
            // Queue is pressing when uncapped (next CPU frame arrives as soon as cell frees).
            boolean queuePressing = fpsCapNanos <= totalGpuPerFrame;
            SoftwarePacer.BatchTiming timing = pacer.planBatch(
                    readyAt, estPeriod, stepNanos, multiplier, queuePressing);

            // Present all outputs of batch f (step 0..multiplier-1)
            long batchEndWall = timing.baseNanos();
            for (int step = 0; step < multiplier; step++) {
                long deadline = timing.baseNanos() + (long) step * timing.stepNanos();
                long shownAt = Math.max(batchEndWall, deadline) + presentOverheadNanos;
                batchEndWall = shownAt;

                if (f >= 60 && prevPresentAt >= 0L) {
                    long interval = shownAt - prevPresentAt;
                    steadyMinInterval = Math.min(steadyMinInterval, interval);
                    steadyMaxInterval = Math.max(steadyMaxInterval, interval);
                }
                prevPresentAt = shownAt;

                // Prefetch next frame during waitUntil after step 0 (before step 1)
                if (step == 0) {
                    long earliestStart = Math.max(gpuFreeAt, readyAt + fpsCapNanos - totalGpuPerFrame);
                    gpuFreeAt = Math.max(earliestStart, timing.baseNanos()) + totalGpuPerFrame;
                    if (fpsCapNanos > 0L) {
                        nextReadyAt = Math.max(gpuFreeAt, readyAt + fpsCapNanos);
                    } else {
                        nextReadyAt = gpuFreeAt;
                    }
                }
            }

            // Next batch cannot start before current batch's last present returned
            nextReadyAt = Math.max(nextReadyAt, batchEndWall);

            if (f == 60) {
                steadyRenderedStart = timing.baseNanos();
            }
            if (f > 60) {
                steadyRenderedEnd = timing.baseNanos();
                steadyFrames++;
            }
        }
        double avgPeriodMs = (steadyRenderedEnd - steadyRenderedStart) / (double) steadyFrames / 1e6;
        double jitterMs = (steadyMaxInterval - steadyMinInterval) / 1e6;
        return new SimResult(avgPeriodMs, jitterMs, steadyMinInterval / 1e6, steadyMaxInterval / 1e6);
    }

    private record SimResult(double avgPeriodMs, double jitterMs, double minStepMs, double maxStepMs) {
    }

    @Test
    void twoXUncappedHasEvenCadenceAndNoSawtooth() {
        // Mirrors user's RTX 4070 SUPER 3440x1440 Eclipse 2x run: ~8.5 ms GL + 2.8 ms LSFG = 11.3 ms
        SimResult res = simulate(2, 400, 8_500_000L, 2_800_000L, 250_000L, 0L);
        assertTrue(res.jitterMs() < 0.5,
                "Expected smooth 2x cadence (jitter < 0.5 ms), got " + res);
        assertTrue(Math.abs(res.avgPeriodMs() - 11.3) < 0.3,
                "Expected no FPS drift from 11.3 ms GPU ceiling, got " + res);
    }

    @Test
    void fourXUncappedHasZeroDownwardFpsDriftAndSmoothCadence() {
        // Mirrors user's 4x run: ~10.5 ms GL + 5.2 ms LSFG = 15.7 ms, 0.25 ms/present overhead.
        // Previously drifted from 16.0 ms -> 19.8 ms (63 -> 51 FPS) with 5-7 ms jitter.
        SimResult res = simulate(4, 500, 10_500_000L, 5_200_000L, 250_000L, 0L);
        assertTrue(res.jitterMs() < 0.5,
                "Expected smooth 4x cadence (jitter < 0.5 ms), got " + res);
        assertTrue(Math.abs(res.avgPeriodMs() - 15.7) < 0.4,
                "Expected zero downward FPS drift from 15.7 ms GPU ceiling, got " + res);
    }

    @Test
    void cappedSixtyFpsStaysLockedWithoutPullInOscillation() {
        // 60 FPS cap (16.67 ms) with fast GPU (8 ms total): must stay steady without pulling in.
        SimResult res = simulate(2, 300, 5_500_000L, 2_500_000L, 250_000L, 16_666_667L);
        assertTrue(res.jitterMs() < 0.3,
                "Expected locked 60->120 cadence (jitter < 0.3 ms), got " + res);
        assertTrue(Math.abs(res.avgPeriodMs() - 16.67) < 0.2,
                "Expected period locked at 16.67 ms, got " + res);
    }

    @Test
    void recoversQuicklyWhenGpuWorkloadDrops() {
        // Start with slow 20 ms period estimate, then GPU actually runs at 12 ms uncapped.
        SoftwarePacer pacer = new SoftwarePacer();
        long estPeriod = 20 * MS;
        long now = 0L;
        for (int i = 0; i < 40; i++) {
            long step = estPeriod / 4;
            SoftwarePacer.BatchTiming t = pacer.planBatch(now, estPeriod, step, 4, true);
            long batchEnd = t.baseNanos() + 3L * t.stepNanos() + 250_000L;
            long actualGpuReady = now + 12 * MS;
            long nextReady = Math.max(batchEnd, actualGpuReady);
            long cycle = nextReady - now;
            estPeriod = estPeriod + Math.round((cycle - estPeriod) * 0.2d);
            now = nextReady;
        }
        assertTrue(estPeriod < 13_500_000L,
                "Expected pacer to accelerate toward 12 ms when GPU frees up, stuck at " + (estPeriod / 1e6) + " ms");
    }

    @Test
    void recoversFastFromPostSpikePeriodOverestimateWithoutLowFpsRatchet() {
        // Mirrors a 2x 50 ms hitch snapping periodNanos to 49 ms while the GPU immediately
        // returns to 13.5 ms uncapped. Must shed the stale lead rapidly instead of stalling
        // at ~30 FPS for 1.5+ seconds.
        SoftwarePacer pacer = new SoftwarePacer();
        long estPeriod = 49 * MS;
        long now = 0L;
        for (int i = 0; i < 15; i++) {
            long step = estPeriod / 2;
            SoftwarePacer.BatchTiming t = pacer.planBatch(now, estPeriod, step, 2, true);
            long batchEnd = t.baseNanos() + t.stepNanos() + 250_000L;
            long actualGpuReady = now + 13_500_000L;
            long nextReady = Math.max(batchEnd, actualGpuReady);
            long cycle = nextReady - now;
            estPeriod = estPeriod + Math.round((cycle - estPeriod) * 0.2d);
            now = nextReady;
        }
        assertTrue(estPeriod < 22_000_000L,
                "Expected rapid recovery from 49 ms post-spike period within 15 frames, stuck at "
                        + (estPeriod / 1e6) + " ms");
    }

    @Test
    void noisyShaderWorkloadMaintainsEvenCadenceWithoutDrift() {
        // Real Iris shader packs fluctuate by +/- 1.0 ms frame to frame around ~11.5 ms (2x)
        // and ~15.7 ms (4x). Verify cadence remains smooth with zero FPS drift.
        for (int mult : new int[]{2, 4}) {
            SoftwarePacer pacer = new SoftwarePacer();
            long baseGpu = mult == 2 ? 11_500_000L : 15_700_000L;
            long estPeriod = baseGpu;
            long gpuFreeAt = baseGpu;
            long nextReadyAt = baseGpu;
            long prevDone = 0L;
            long prevPresent = -1L;
            long minInt = Long.MAX_VALUE;
            long maxInt = 0L;
            long startBase = 0L;
            long endBase = 0L;
            int steadyCount = 0;

            for (int f = 0; f < 400; f++) {
                long readyAt = nextReadyAt;
                if (prevDone > 0L) {
                    long dt = readyAt - prevDone;
                    estPeriod = estPeriod + Math.round((dt - estPeriod) * 0.15d);
                }
                prevDone = readyAt;
                SoftwarePacer.BatchTiming timing = pacer.planBatch(
                        readyAt, estPeriod, Math.max(1L, estPeriod / mult), mult, true);

                long wall = timing.baseNanos();
                for (int step = 0; step < mult; step++) {
                    long deadline = timing.baseNanos() + (long) step * timing.stepNanos();
                    long shown = Math.max(wall, deadline) + 250_000L;
                    wall = shown;
                    if (f >= 80 && prevPresent >= 0L) {
                        long iv = shown - prevPresent;
                        minInt = Math.min(minInt, iv);
                        maxInt = Math.max(maxInt, iv);
                    }
                    prevPresent = shown;
                    if (step == 0) {
                        // Deterministic +/- 0.8 ms shader frame-time wave
                        long noise = (long) (Math.sin(f * 0.7) * 800_000.0);
                        gpuFreeAt = Math.max(gpuFreeAt, timing.baseNanos()) + baseGpu + noise;
                        nextReadyAt = gpuFreeAt;
                    }
                }
                nextReadyAt = Math.max(nextReadyAt, wall);
                if (f == 80) {
                    startBase = timing.baseNanos();
                } else if (f > 80) {
                    endBase = timing.baseNanos();
                    steadyCount++;
                }
            }
            double avgMs = (endBase - startBase) / (double) steadyCount / 1e6;
            double jitterMs = (maxInt - minInt) / 1e6;
            double expectedMs = baseGpu / 1e6;
            assertTrue(jitterMs < 2.2,
                    "Noisy " + mult + "x jitter too high: " + jitterMs + " ms (avg " + avgMs + " ms)");
            assertTrue(Math.abs(avgMs - expectedMs) < 0.6,
                    "Noisy " + mult + "x drifted from " + expectedMs + " ms to " + avgMs + " ms");
        }
    }
}
