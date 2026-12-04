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

class EngagementPolicyTest {
    private static final long REFRESH_180_HZ = 1_000_000_000L / 180L; // ~5.55 ms
    private static final long PERIOD_80_FPS = 12_500_000L;            // 12.5 ms
    private static final long PERIOD_200_FPS = 5_000_000L;            // 5.0 ms

    @Test
    void engagesImmediatelyOnFirstEligibleEvaluation() {
        EngagementPolicy policy = new EngagementPolicy();
        EngagementPolicy.Transition transition = policy.evaluate(
                1_000_000L, 2, PERIOD_80_FPS, REFRESH_180_HZ, true);
        assertEquals(EngagementPolicy.Transition.ENGAGED_AT_ONCE, transition);
        assertTrue(policy.isGenerating());
        assertFalse(policy.isStoodDown());
    }

    @Test
    void refreshBoundRefusesAboveRefreshWhileUncappedAllowsIt() {
        EngagementPolicy boundPolicy = new EngagementPolicy();
        assertEquals(EngagementPolicy.Transition.NONE,
                boundPolicy.evaluate(1_000_000L, 2, PERIOD_200_FPS, REFRESH_180_HZ, true));
        assertFalse(boundPolicy.isGenerating());

        EngagementPolicy uncappedPolicy = new EngagementPolicy();
        assertEquals(EngagementPolicy.Transition.ENGAGED_AT_ONCE,
                uncappedPolicy.evaluate(1_000_000L, 2, PERIOD_200_FPS, REFRESH_180_HZ, false));
        assertTrue(uncappedPolicy.isGenerating());

        // Still caps uncapped mode above 500 FPS (< 2 ms period).
        EngagementPolicy ceilingPolicy = new EngagementPolicy();
        assertEquals(EngagementPolicy.Transition.NONE,
                ceilingPolicy.evaluate(1_000_000L, 2, 1_500_000L, REFRESH_180_HZ, false));
        assertFalse(ceilingPolicy.isGenerating());
    }

    @Test
    void computeBudgetScalesFor2xAnd4xAndRequiresStandDownHold() {
        EngagementPolicy policy = new EngagementPolicy();
        long t = 1_000_000_000L;
        assertEquals(EngagementPolicy.Transition.ENGAGED_AT_ONCE,
                policy.evaluate(t, 4, 10_000_000L, REFRESH_180_HZ, false));

        // At 4x with 10 ms period, budget is 10 * 3 / 4 = 7.5 ms. 6 ms fits comfortably.
        for (int i = 0; i < 10; i++) {
            policy.noteGraphCost(6_000_000L);
        }
        assertEquals(EngagementPolicy.Transition.NONE,
                policy.evaluate(t + 2_000_000_000L, 4, 10_000_000L, REFRESH_180_HZ, false));
        assertTrue(policy.isGenerating());

        // At 2x with 10 ms period, budget is 5.0 ms, so 6 ms exceeds budget.
        long standDownStart = t + 3_000_000_000L;
        assertEquals(EngagementPolicy.Transition.NONE,
                policy.evaluate(standDownStart, 2, 10_000_000L, REFRESH_180_HZ, false));
        assertTrue(policy.isGenerating());

        // Before 1 s hold elapses, still generating.
        assertEquals(EngagementPolicy.Transition.NONE,
                policy.evaluate(standDownStart + 900_000_000L, 2, 10_000_000L, REFRESH_180_HZ, false));
        assertTrue(policy.isGenerating());

        // After 1 s hold elapses, stands down.
        assertEquals(EngagementPolicy.Transition.STOOD_DOWN,
                policy.evaluate(standDownStart + EngagementPolicy.STAND_DOWN_HOLD_NANOS,
                        2, 10_000_000L, REFRESH_180_HZ, false));
        assertFalse(policy.isGenerating());
        assertTrue(policy.isStoodDown());
    }

    @Test
    void exponentialBackoffExpiresStaleEvidenceAndReEngagesAfterHold() {
        EngagementPolicy policy = new EngagementPolicy();
        long t = 10_000_000_000L;
        policy.evaluate(t, 2, 10_000_000L, REFRESH_180_HZ, false);

        // Push graph cost above 5 ms budget so it stands down.
        for (int i = 0; i < 10; i++) {
            policy.noteGraphCost(8_000_000L);
        }
        t += 100_000_000L;
        policy.evaluate(t, 2, 10_000_000L, REFRESH_180_HZ, false);
        t += EngagementPolicy.STAND_DOWN_HOLD_NANOS;
        assertEquals(EngagementPolicy.Transition.STOOD_DOWN,
                policy.evaluate(t, 2, 10_000_000L, REFRESH_180_HZ, false));

        // Before 5 s retry expires, stale 8 ms evidence keeps it stood down.
        t += 4_000_000_000L;
        assertEquals(EngagementPolicy.Transition.NONE,
                policy.evaluate(t, 2, 10_000_000L, REFRESH_180_HZ, false));
        assertFalse(policy.isGenerating());

        // After 5 s retry expires, evidence resets and 500 ms engage hold begins.
        t += 1_500_000_000L;
        assertEquals(EngagementPolicy.Transition.NONE,
                policy.evaluate(t, 2, 10_000_000L, REFRESH_180_HZ, false));
        assertEquals(0L, policy.graphCostNanos());

        t += EngagementPolicy.ENGAGE_HOLD_NANOS;
        assertEquals(EngagementPolicy.Transition.ENGAGED,
                policy.evaluate(t, 2, 10_000_000L, REFRESH_180_HZ, false));
        assertTrue(policy.isGenerating());
        assertFalse(policy.isStoodDown());
    }

    @Test
    void lowAchievedRatioStandsDownWhileSuspendAvoidsBackoff() {
        EngagementPolicy policy = new EngagementPolicy();
        long t = 1_000_000_000L;
        policy.evaluate(t, 2, PERIOD_80_FPS, REFRESH_180_HZ, true);

        // Four seconds delivering ~1.0x stands down after hold.
        for (int i = 0; i < 4; i++) {
            policy.noteAchievedRatio(60, 60);
        }
        policy.evaluate(t + 100_000_000L, 2, PERIOD_80_FPS, REFRESH_180_HZ, true);
        assertEquals(EngagementPolicy.Transition.STOOD_DOWN,
                policy.evaluate(t + 100_000_000L + EngagementPolicy.STAND_DOWN_HOLD_NANOS,
                        2, PERIOD_80_FPS, REFRESH_180_HZ, true));

        // Suspend clears generating and everEngaged so returning engages immediately when clear.
        EngagementPolicy menuPolicy = new EngagementPolicy();
        assertEquals(EngagementPolicy.Transition.ENGAGED_AT_ONCE,
                menuPolicy.evaluate(t, 2, PERIOD_80_FPS, REFRESH_180_HZ, true));
        menuPolicy.suspend();
        assertFalse(menuPolicy.isGenerating());
        assertFalse(menuPolicy.isStoodDown());
        assertEquals(EngagementPolicy.Transition.ENGAGED_AT_ONCE,
                menuPolicy.evaluate(t + 50_000_000L, 2, PERIOD_80_FPS, REFRESH_180_HZ, true));
    }
}
