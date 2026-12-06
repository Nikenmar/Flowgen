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

/**
 * Just-In-Time (JIT) phase scheduler for the render thread's pre-input wait.
 * <p>
 * When {@code PresentThread} prefetches job {@code N-1} onto the async compute queue at the
 * start of batch {@code N-2}, the 1-slot handoff cell empties immediately — even though the
 * GPU still has several milliseconds of OpenGL work remaining for job {@code N-1} before it
 * can begin executing job {@code N}. Waking the render thread at that instant makes it sample
 * mouse input early and queue job {@code N} into the driver where it sits idle waiting for the
 * GPU, adding pure queue latency without improving throughput.
 * <p>
 * Instead, this scheduler tracks:
 * <ul>
 *   <li>the render thread's active CPU draw duration ({@code cpuDrawGuardNanos}, fast attack /
 *       slow decay so CPU spikes pull the delay back immediately),</li>
 *   <li>the Vulkan compute GPU duration ({@code computeGpuEmaNanos}), and</li>
 *   <li>the observed wall time from prefetch submit to compute timeline completion
 *       ({@code prefetchToDoneNanos}) whenever the timeline wait was genuinely GPU-bound.</li>
 * </ul>
 * From those three measurements, the remaining OpenGL GPU tail after prefetch is
 * {@code glTail = prefetchToDone - computeGpu}. Waking the render thread at
 * {@code prefetchAt + (glTail - cpuDrawGuard - SAFETY_MARGIN)} shifts the render thread's
 * phase closer to the moment the GPU actually consumes job {@code N}, reducing mouse-to-photon
 * latency while keeping job {@code N}'s entire OpenGL submission ahead of {@code glTail} so
 * the GPU is never starved.
 * <p>
 * Threading: {@link #recordRenderCpuDraw} is called on the render thread; all other mutators
 * are called on {@code PresentThread} (or during quiesce); {@link #wakeNotBeforeNanos} and
 * {@link #delayNanos} are safe to read from either thread without locks.
 */
public final class JitWakeScheduler {
    /** Minimum GPU timeline wait required to treat a prefetch completion as GPU-bound. */
    static final long MIN_SYNC_WAIT_NANOS = 100_000L;
    /** Headroom before the estimated OpenGL tail to absorb driver pipelining and wake jitter. */
    static final long SAFETY_MARGIN_NANOS = 1_250_000L;
    /** Minimum headroom before the next batch's prefetch so the handoff cell is never missed. */
    static final long PREFETCH_MARGIN_NANOS = 2_500_000L;
    /** Reflex sleep duration above which NVIDIA Reflex is considered actively pacing frames. */
    static final long REFLEX_ACTIVE_THRESHOLD_NANOS = 500_000L;
    /** Delays below 0.5 ms are smaller than one Windows timer tick and are skipped. */
    static final long MIN_EFFECTIVE_DELAY_NANOS = 500_000L;
    /** Hard upper bound on any single phase shift. */
    static final long MAX_DELAY_NANOS = 12_000_000L;
    /** Ignore clearly invalid/paused single-frame CPU draw readings. */
    private static final long MAX_VALID_SAMPLE_NANOS = 100_000_000L;

    /** Render-thread active CPU draw time (fast attack, slow decay). Written on render thread. */
    private volatile long cpuDrawGuardNanos;
    /** Recent NVIDIA Reflex sleep duration (immediate attack, slow decay) to avoid double-sleeping. */
    private volatile long reflexSleepGuardNanos;
    /** Vulkan compute total GPU time EMA. Written on present thread. */
    private long computeGpuEmaNanos;
    /** Most recent prefetch timing sample for live CPU-spike clamping. Written on present thread. */
    private long lastPrefetchToDoneNanos;
    private long lastSyncWaitNanos;
    private long lastPeriodNanos;
    /** Smoothed phase delay applied after prefetch. Written on present thread. */
    private volatile long delayNanos;
    /** Monotonic deadline before which the render thread should delay its next frame start. */
    private volatile long wakeNotBeforeNanos;

    /** Records one render-thread frame's active CPU draw time (excluding pre-frame waits). */
    public void recordRenderCpuDraw(long cpuDrawNanos) {
        recordRenderFrame(cpuDrawNanos, 0L);
    }

    /**
     * Records one render-thread frame's active CPU draw time together with any NVIDIA Reflex
     * {@code vkLatencySleepNV} wait on that frame so this scheduler yields immediately instead
     * of stacking sleep on top of Reflex.
     */
    public void recordRenderFrame(long cpuDrawNanos, long reflexSleepNanos) {
        if (cpuDrawNanos > 0L && cpuDrawNanos <= MAX_VALID_SAMPLE_NANOS) {
            long current = cpuDrawGuardNanos;
            if (current <= 0L) {
                cpuDrawGuardNanos = cpuDrawNanos;
            } else if (cpuDrawNanos > current) {
                // Fast upward attack so a CPU spike immediately reduces JIT delay.
                cpuDrawGuardNanos = current + (cpuDrawNanos - current) / 2L;
            } else {
                // Slow downward decay so an isolated light frame never causes late wakes.
                cpuDrawGuardNanos = current - (current - cpuDrawNanos) / 16L;
            }
        }
        long clampedReflex = Math.min(Math.max(0L, reflexSleepNanos), MAX_VALID_SAMPLE_NANOS);
        long currentReflex = reflexSleepGuardNanos;
        if (clampedReflex >= REFLEX_ACTIVE_THRESHOLD_NANOS) {
            reflexSleepGuardNanos = Math.max(currentReflex, clampedReflex);
        } else if (currentReflex > 0L) {
            reflexSleepGuardNanos = Math.max(0L, currentReflex - (currentReflex + 15L) / 16L);
        }
    }

    /** Records one interpolated compute submission's GPU duration from Vulkan timestamps. */
    public void recordComputeGpuTime(long computeTotalNanos) {
        if (computeTotalNanos <= 0L || computeTotalNanos > MAX_VALID_SAMPLE_NANOS) {
            return;
        }
        long current = computeGpuEmaNanos;
        if (current <= 0L) {
            computeGpuEmaNanos = computeTotalNanos;
        } else if (computeTotalNanos > current) {
            // Fast upward attack: larger compute leaves less OpenGL tail.
            computeGpuEmaNanos = current + (computeTotalNanos - current) / 2L;
        } else {
            computeGpuEmaNanos = current - (current - computeTotalNanos) / 8L;
        }
    }

    /**
     * Updates the target JIT wake delay after a prefetched job finishes its compute timeline wait.
     *
     * @param prefetchToDoneNanos elapsed wall time from prefetch submit to compute completion
     * @param syncWaitNanos       how long {@code timeline.await} actually waited (0 if already done)
     * @param periodNanos         current smoothed rendered frame period
     */
    public void recordPrefetchCompletion(
            long prefetchToDoneNanos, long syncWaitNanos, long periodNanos) {
        lastPrefetchToDoneNanos = prefetchToDoneNanos;
        lastSyncWaitNanos = syncWaitNanos;
        lastPeriodNanos = periodNanos;
        long target = computeTargetDelay(prefetchToDoneNanos, syncWaitNanos, periodNanos);
        long current = delayNanos;
        if (target <= current) {
            // Immediate pullback whenever the scene lightens or CPU draw rises.
            delayNanos = target;
        } else {
            // Smooth upward ramp so pacing cadence remains jitter-free while converging.
            delayNanos = current + Math.max(1L, (target - current) / 8L);
        }
    }

    private long computeTargetDelay(
            long prefetchToDoneNanos, long syncWaitNanos, long periodNanos) {
        long cpuGuard = cpuDrawGuardNanos;
        long reflexGuard = reflexSleepGuardNanos;
        long computeGpu = computeGpuEmaNanos;
        if (syncWaitNanos <= MIN_SYNC_WAIT_NANOS
                || prefetchToDoneNanos <= 0L
                || periodNanos <= 0L
                || cpuGuard <= 0L
                || computeGpu <= 0L) {
            return 0L;
        }
        long glTailAfterPrefetch = prefetchToDoneNanos - computeGpu;
        long byGlTail = glTailAfterPrefetch - cpuGuard - reflexGuard - SAFETY_MARGIN_NANOS;
        long byNextPrefetch = periodNanos - cpuGuard - reflexGuard - PREFETCH_MARGIN_NANOS;
        long hardCap = Math.min(MAX_DELAY_NANOS, periodNanos / 2L);
        long clamped = Math.min(byGlTail, Math.min(byNextPrefetch, hardCap));
        return Math.max(0L, clamped);
    }

    /**
     * Schedules a JIT wake deadline right after {@code tryPrefetchNext} consumes the handoff cell.
     *
     * @param prefetchNanos monotonic timestamp of the prefetch
     * @return {@code true} if the render thread should be left parked until the scheduled deadline;
     *         {@code false} if the caller should wake the render thread immediately
     */
    public boolean scheduleAfterPrefetch(long prefetchNanos) {
        // Re-clamp against the freshest render-thread cpuDrawGuardNanos so a CPU spike on the
        // just-finished frame pulls the wake delay back immediately without waiting a batch.
        long liveBound = computeTargetDelay(
                lastPrefetchToDoneNanos, lastSyncWaitNanos, lastPeriodNanos);
        long delay = Math.min(delayNanos, liveBound);
        if (delay < delayNanos) {
            delayNanos = delay;
        }
        if (delay < MIN_EFFECTIVE_DELAY_NANOS) {
            wakeNotBeforeNanos = 0L;
            return false;
        }
        wakeNotBeforeNanos = prefetchNanos + delay;
        return true;
    }

    /** Cancels any pending JIT wake hold so the render thread may wake immediately. */
    public void clearWakeHold() {
        wakeNotBeforeNanos = 0L;
    }

    /** Clears all smoothed state on graph rebuild, quiesce, or pacing reset. */
    public void reset() {
        cpuDrawGuardNanos = 0L;
        reflexSleepGuardNanos = 0L;
        computeGpuEmaNanos = 0L;
        lastPrefetchToDoneNanos = 0L;
        lastSyncWaitNanos = 0L;
        lastPeriodNanos = 0L;
        delayNanos = 0L;
        wakeNotBeforeNanos = 0L;
    }

    /** Current wake deadline (monotonic nanos), or {@code 0} when no hold is active. */
    public long wakeNotBeforeNanos() {
        return wakeNotBeforeNanos;
    }

    /** Current active JIT phase delay in nanoseconds (for telemetry / tests). */
    public long delayNanos() {
        return delayNanos;
    }

    /** Current guarded render-thread CPU draw estimate in nanoseconds (for telemetry / tests). */
    public long cpuDrawGuardNanos() {
        return cpuDrawGuardNanos;
    }

    /**
     * Computes the sleep duration for a single park iteration when waiting on the JIT deadline,
     * subtracting half a millisecond to absorb Windows' 1 ms timer-tick overshoot.
     *
     * @return nanoseconds to park, or {@code 0} if the render thread should wake now
     */
    public static long parkDurationFor(long wakeNotBeforeNanos, long nowNanos, long budgetRemainingNanos) {
        long jitRemaining = wakeNotBeforeNanos - nowNanos;
        if (jitRemaining <= MIN_EFFECTIVE_DELAY_NANOS || budgetRemainingNanos <= 0L) {
            return 0L;
        }
        // Compensate for Windows' ~0.5-1.0 ms parkNanos overshoot so wakeup lands near the target.
        long compensated = Math.max(1L, jitRemaining - 500_000L);
        return Math.min(compensated, budgetRemainingNanos);
    }
}
