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

/**
 * Pure state machine for the presentation session: view-state transitions, parking,
 * cold-memory release timing, history-pair freshness, warm-up pairs, and mid-frame failure
 * window tracking.
 */
public final class SessionController {
    /** Pairs interpolated without being displayed after history goes stale. */
    public static final int DEFAULT_WARM_UP_PAIRS = 3;
    /** Maximum gap between adjacent captures that may still form an interpolation pair. */
    public static final long MAX_PAIR_GAP_NANOS = 250_000_000L;
    /** Idle time (parked or hidden) before interpolation images are released. */
    public static final long COLD_AFTER_NANOS = 10_000_000_000L;

    public record ViewTransition(
            ViewState previous,
            ViewState current,
            boolean changed,
            boolean suspendGeneration,
            boolean restartPairing,
            boolean forgetCadence,
            boolean wakeHiddenWorker,
            boolean wentAway,
            boolean returnedFromAway
    ) {
        static ViewTransition unchanged(ViewState state) {
            return new ViewTransition(state, state, false, false, false, false, false, false, false);
        }
    }

    public record PairCheck(boolean adjacent, boolean inTime, boolean fresh) {
    }

    private ViewState viewState = ViewState.MENU;
    private volatile boolean windowHidden;
    private boolean parked;
    private volatile boolean cold;
    private long idleSinceNanos;
    private int warmUpPairs = DEFAULT_WARM_UP_PAIRS;
    private final int[] historySequence = {-1, -1};
    private final long[] historyCapturedAt = new long[2];

    /** Applies a new {@link ViewState} and reports which side effects the caller must run. */
    public ViewTransition observe(ViewState now) {
        windowHidden = now == ViewState.HIDDEN;
        ViewState previous = viewState;
        if (previous == now) {
            return ViewTransition.unchanged(now);
        }
        viewState = now;
        boolean suspendGeneration = previous == ViewState.ACTIVE;
        boolean restartPairing = previous != ViewState.ACTIVE && now == ViewState.ACTIVE;
        boolean forgetCadence = restartPairing
                && (previous == ViewState.HIDDEN || previous == ViewState.UNFOCUSED);
        boolean wakeHiddenWorker = previous == ViewState.HIDDEN && now != ViewState.HIDDEN;
        boolean away = now == ViewState.HIDDEN || now == ViewState.UNFOCUSED;
        boolean wasAway = previous == ViewState.HIDDEN || previous == ViewState.UNFOCUSED;
        return new ViewTransition(
                previous,
                now,
                true,
                suspendGeneration,
                restartPairing,
                forgetCadence,
                wakeHiddenWorker,
                away,
                !away && wasAway
        );
    }

    public ViewState viewState() {
        return viewState;
    }

    /** Safe to read from the present thread. */
    public boolean isWindowHidden() {
        return windowHidden;
    }

    public boolean isParked() {
        return parked;
    }

    /** Updates parked state; returns {@code true} if the value changed. */
    public boolean setParked(boolean value) {
        if (parked == value) {
            return false;
        }
        parked = value;
        return true;
    }

    public boolean isCold() {
        return cold;
    }

    public void markCold() {
        cold = true;
        invalidateHistory();
    }

    public void markWarm() {
        cold = false;
        idleSinceNanos = 0L;
    }

    /**
     * Advances the idle/cold timer.
     *
     * @return {@code 1} if the session just woke back from cold (caller should rebuild),
     *         {@code -1} if it has been idle long enough to release interpolation images,
     *         {@code 0} for no state change
     */
    public int tickIdle(long nowNanos) {
        boolean idle = parked || viewState == ViewState.HIDDEN;
        if (!idle) {
            idleSinceNanos = 0L;
            if (cold) {
                cold = false;
                return 1;
            }
            return 0;
        }
        if (idleSinceNanos == 0L) {
            idleSinceNanos = nowNanos;
            return 0;
        }
        if (cold || nowNanos - idleSinceNanos < COLD_AFTER_NANOS) {
            return 0;
        }
        return -1;
    }

    /** Resets both history slots and arms {@code pairs} warm-up iterations. */
    public void restartPairing(int pairs) {
        invalidateHistory();
        warmUpPairs = Math.max(0, pairs);
    }

    public void invalidateHistory() {
        historySequence[0] = -1;
        historySequence[1] = -1;
    }

    public PairCheck checkPair(int sequence, long capturedAtNanos) {
        int otherSlot = (sequence + 1) & 1;
        boolean adjacent = historySequence[otherSlot] == sequence - 1;
        boolean inTime = capturedAtNanos - historyCapturedAt[otherSlot] < MAX_PAIR_GAP_NANOS;
        return new PairCheck(adjacent, inTime, adjacent && inTime);
    }

    public void recordHistory(int sequence, long capturedAtNanos) {
        int slot = sequence & 1;
        historySequence[slot] = sequence;
        historyCapturedAt[slot] = capturedAtNanos;
    }

    public int historySequence(int slot) {
        return historySequence[slot];
    }

    public int warmUpPairs() {
        return warmUpPairs;
    }

    public void resetWarmUp(int pairs) {
        warmUpPairs = Math.max(0, pairs);
    }

    /** Consumes one warm-up pair if remaining; returns whether this pair is still warming up. */
    public boolean consumeWarmUp() {
        if (warmUpPairs > 0) {
            warmUpPairs--;
            return true;
        }
        return false;
    }

    /**
     * Tracks mid-frame failures within a rolling window so transient glitches recover while
     * repeated crashes trip a permanent refusal.
     */
    public static final class FailureWindow {
        private final int maxFailures;
        private final long windowNanos;
        private int count;
        private long windowStartNanos;

        public FailureWindow(int maxFailures, long windowNanos) {
            this.maxFailures = maxFailures;
            this.windowNanos = windowNanos;
        }

        /** Records a failure and returns {@code true} if the refusal threshold was reached. */
        public boolean record(long nowNanos) {
            if (count == 0 || nowNanos - windowStartNanos > windowNanos) {
                count = 1;
                windowStartNanos = nowNanos;
            } else {
                count++;
            }
            return count >= maxFailures;
        }

        public int count() {
            return count;
        }

        public int maxFailures() {
            return maxFailures;
        }

        public void reset() {
            count = 0;
            windowStartNanos = 0L;
        }
    }
}
