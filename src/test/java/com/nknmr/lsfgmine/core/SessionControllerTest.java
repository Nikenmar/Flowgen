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

import com.nknmr.lsfgmine.present.ViewState;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SessionControllerTest {
    @Test
    void viewTransitionsTrackSuspendRestartAndCadenceReset() {
        SessionController session = new SessionController();
        assertEquals(ViewState.MENU, session.viewState());

        // MENU -> ACTIVE restarts pairing but keeps cadence.
        SessionController.ViewTransition enter = session.observe(ViewState.ACTIVE);
        assertTrue(enter.changed());
        assertFalse(enter.suspendGeneration());
        assertTrue(enter.restartPairing());
        assertFalse(enter.forgetCadence());

        // ACTIVE -> MENU suspends generation without away logging.
        SessionController.ViewTransition menu = session.observe(ViewState.MENU);
        assertTrue(menu.changed());
        assertTrue(menu.suspendGeneration());
        assertFalse(menu.wentAway());

        // MENU -> HIDDEN marks windowHidden and wentAway.
        SessionController.ViewTransition hidden = session.observe(ViewState.HIDDEN);
        assertTrue(hidden.changed());
        assertTrue(session.isWindowHidden());
        assertTrue(hidden.wentAway());

        // HIDDEN -> ACTIVE wakes hidden worker, restarts pairing, forgets cadence, returns from away.
        SessionController.ViewTransition restore = session.observe(ViewState.ACTIVE);
        assertTrue(restore.changed());
        assertFalse(session.isWindowHidden());
        assertTrue(restore.wakeHiddenWorker());
        assertTrue(restore.restartPairing());
        assertTrue(restore.forgetCadence());
        assertTrue(restore.returnedFromAway());
    }

    @Test
    void idleTimerRequestsColdReleaseAfterTenSecondsAndWakesOnResume() {
        SessionController session = new SessionController();
        session.observe(ViewState.ACTIVE);
        assertEquals(0, session.tickIdle(1_000_000L));

        assertTrue(session.setParked(true));
        assertFalse(session.setParked(true));
        assertEquals(0, session.tickIdle(1_000_000_000L));
        assertEquals(0, session.tickIdle(10_500_000_000L));
        assertEquals(-1, session.tickIdle(11_000_000_000L));

        session.markCold();
        assertTrue(session.isCold());
        assertEquals(0, session.tickIdle(12_000_000_000L));

        session.setParked(false);
        assertEquals(1, session.tickIdle(12_500_000_000L));
        assertFalse(session.isCold());
    }

    @Test
    void pairFreshnessChecksSequenceAdjacencyAndTimeGap() {
        SessionController session = new SessionController();
        long t = 1_000_000_000L;

        assertFalse(session.checkPair(1, t).fresh());
        session.recordHistory(0, t);

        SessionController.PairCheck fresh = session.checkPair(1, t + 12_000_000L);
        assertTrue(fresh.adjacent());
        assertTrue(fresh.inTime());
        assertTrue(fresh.fresh());

        // Same sequence adjacency but > 250 ms gap is stale in time.
        SessionController.PairCheck staleTime = session.checkPair(1, t + 300_000_000L);
        assertTrue(staleTime.adjacent());
        assertFalse(staleTime.inTime());
        assertFalse(staleTime.fresh());

        // Skipping a frame breaks sequence adjacency.
        SessionController.PairCheck skipped = session.checkPair(2, t + 24_000_000L);
        assertFalse(skipped.adjacent());
        assertFalse(skipped.fresh());
    }

    @Test
    void warmUpCountsDownExactlyThreePairs() {
        SessionController session = new SessionController();
        session.restartPairing(SessionController.DEFAULT_WARM_UP_PAIRS);
        assertTrue(session.consumeWarmUp());
        assertTrue(session.consumeWarmUp());
        assertTrue(session.consumeWarmUp());
        assertFalse(session.consumeWarmUp());
        assertEquals(0, session.warmUpPairs());
    }

    @Test
    void failureWindowResetsAfterExpiryAndTripsAtLimit() {
        SessionController.FailureWindow window =
                new SessionController.FailureWindow(4, 30_000_000_000L);
        long t = 1_000_000_000L;
        assertFalse(window.record(t));
        assertFalse(window.record(t + 1_000_000_000L));
        assertFalse(window.record(t + 2_000_000_000L));
        assertEquals(3, window.count());

        // After window expires, counter restarts at 1 instead of tripping.
        long later = t + 35_000_000_000L;
        assertFalse(window.record(later));
        assertEquals(1, window.count());

        assertFalse(window.record(later + 1_000_000L));
        assertFalse(window.record(later + 2_000_000L));
        assertTrue(window.record(later + 3_000_000L));
        assertEquals(4, window.count());
    }
}
