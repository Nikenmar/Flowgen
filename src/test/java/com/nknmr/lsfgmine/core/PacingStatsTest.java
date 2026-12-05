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

class PacingStatsTest {
    private static final long MS = 1_000_000L;

    @Test
    void formatsAllTelemetrySectionsAndResetsCleanly() {
        PacingStats stats = new PacingStats();
        assertFalse(stats.hasData());

        for (int i = 0; i < 100; i++) {
            long interval = (i == 99) ? 8 * MS : 4 * MS;
            stats.recordPresentInterval(interval, i % 4 == 0);
            stats.recordWakeOvershoot(i == 99 ? 2_500_000L : 50_000L);
        }
        stats.recordGpuSync(3_000_000L);
        stats.recordGpuSync(4_000_000L);
        stats.recordGridPhase(-500_000L);
        stats.recordGridPhase(1_200_000L);
        stats.recordGpuStages(700_000L, 900_000L, 5_500_000L, 1_100_000L);
        stats.recordLatency(7_000_000L, false);
        stats.recordLatency(18_000_000L, true);
        stats.recordDriverCpu(120_000L, 80_000L, 20_000L);

        assertTrue(stats.hasData());
        String line = stats.formatAndReset();
        assertTrue(line.contains("gpu_avg[copy=0.70, shared=0.90, gen=5.50, comp=1.10, sum=8.20 ms]"), line);
        assertTrue(line.contains("cadence[p50=4.00, p95=4.00, p99=4.00, max=8.00, p99-p50=0.00 ms"), line);
        assertTrue(line.contains("wake[p95=0.05, max=2.50 ms, >1ms=1/100]"), line);
        assertTrue(line.contains("late=1/2 max=1.20 ms"), line);
        assertTrue(line.contains("lat[gen0=7.00/7.00, real=18.00/18.00 ms]"), line);
        assertTrue(line.contains("drv_max[pres=0.12, acq=0.08, fence=0.02 ms]"), line);

        assertFalse(stats.hasData());
        assertEquals("", stats.formatAndReset());
    }
}
