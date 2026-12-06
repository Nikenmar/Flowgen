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

import java.util.Arrays;
import java.util.Locale;

/**
 * Zero-allocation per-second telemetry accumulator for objective frame-pacing, GPU-stage,
 * OS-wakeup, grid-phase, and end-to-end latency profiling.
 * <p>
 * Pure monotonic-nanosecond statistics with no Vulkan or Minecraft dependencies so percentile
 * math and formatting are unit-tested directly.
 */
public final class PacingStats {
    private static final int MAX_INTERVALS = 1024;
    private static final int MAX_BATCHES = 512;
    private static final long ONE_MS_NANOS = 1_000_000L;

    // Present-to-present cadence intervals during interpolated batches
    private final long[] allIntervals = new long[MAX_INTERVALS];
    private int allIntervalCount;
    private final long[] interBatchIntervals = new long[MAX_BATCHES];
    private int interBatchCount;
    private final long[] intraBatchIntervals = new long[MAX_INTERVALS];
    private int intraBatchCount;

    // waitUntil wakeup overshoot (isolates OS scheduler / GC delays from GPU delays)
    private final long[] wakeOvershoots = new long[MAX_INTERVALS];
    private int wakeCount;
    private int wakeOver1Ms;

    // pace_gpu_sync + SoftwarePacer grid phase
    private final long[] gpuSyncs = new long[MAX_BATCHES];
    private int gpuSyncCount;
    private long gpuSyncSum;
    private int gridTotal;
    private int gridLateCount;
    private long gridLateMax;
    private long gridEarlySum;
    private int gridEarlyCount;

    // Per-stage GPU timestamps (copies, shared, generated, composite)
    private int gpuStageSamples;
    private long copySum;
    private long copyMax;
    private long sharedSum;
    private long sharedMax;
    private long generatedSum;
    private long generatedMax;
    private long compositeSum;
    private long compositeMax;

    // End-to-end latency from GL capture commit to Vulkan present return
    private long gen0LatSum;
    private int gen0LatCount;
    private long gen0LatMax;
    private long realLatSum;
    private int realLatCount;
    private long realLatMax;

    // Driver call CPU worst-case spikes
    private long presentCpuMax;
    private long acquireCpuMax;
    private long fenceCpuMax;

    // JIT render-thread wake scheduler state
    private int jitSamples;
    private long jitDelaySum;
    private long jitCpuGuardLast;

    public void recordPresentInterval(long intervalNanos, boolean interBatch) {
        if (intervalNanos < 0L) {
            return;
        }
        if (allIntervalCount < MAX_INTERVALS) {
            allIntervals[allIntervalCount++] = intervalNanos;
        }
        if (interBatch) {
            if (interBatchCount < MAX_BATCHES) {
                interBatchIntervals[interBatchCount++] = intervalNanos;
            }
        } else {
            if (intraBatchCount < MAX_INTERVALS) {
                intraBatchIntervals[intraBatchCount++] = intervalNanos;
            }
        }
    }

    public void recordWakeOvershoot(long overshootNanos) {
        long clamped = Math.max(0L, overshootNanos);
        if (wakeCount < MAX_INTERVALS) {
            wakeOvershoots[wakeCount++] = clamped;
        }
        if (clamped >= ONE_MS_NANOS) {
            wakeOver1Ms++;
        }
    }

    public void recordGpuSync(long syncNanos) {
        long clamped = Math.max(0L, syncNanos);
        if (gpuSyncCount < MAX_BATCHES) {
            gpuSyncs[gpuSyncCount++] = clamped;
        }
        gpuSyncSum += clamped;
    }

    public void recordGridPhase(long phaseNanos) {
        gridTotal++;
        if (phaseNanos > 0L) {
            gridLateCount++;
            gridLateMax = Math.max(gridLateMax, phaseNanos);
        } else if (phaseNanos < 0L) {
            gridEarlySum += -phaseNanos;
            gridEarlyCount++;
        }
    }

    public void recordGpuStages(long copyNanos, long sharedNanos, long generatedNanos, long compositeNanos) {
        gpuStageSamples++;
        copySum += copyNanos;
        copyMax = Math.max(copyMax, copyNanos);
        sharedSum += sharedNanos;
        sharedMax = Math.max(sharedMax, sharedNanos);
        generatedSum += generatedNanos;
        generatedMax = Math.max(generatedMax, generatedNanos);
        compositeSum += compositeNanos;
        compositeMax = Math.max(compositeMax, compositeNanos);
    }

    public void recordLatency(long latencyNanos, boolean isReal) {
        if (latencyNanos <= 0L) {
            return;
        }
        if (isReal) {
            realLatSum += latencyNanos;
            realLatCount++;
            realLatMax = Math.max(realLatMax, latencyNanos);
        } else {
            gen0LatSum += latencyNanos;
            gen0LatCount++;
            gen0LatMax = Math.max(gen0LatMax, latencyNanos);
        }
    }

    public void recordDriverCpu(long presentNanos, long acquireNanos, long fenceNanos) {
        presentCpuMax = Math.max(presentCpuMax, presentNanos);
        acquireCpuMax = Math.max(acquireCpuMax, acquireNanos);
        fenceCpuMax = Math.max(fenceCpuMax, fenceNanos);
    }

    public void recordJitWake(long delayNanos, long cpuGuardNanos) {
        jitSamples++;
        jitDelaySum += Math.max(0L, delayNanos);
        jitCpuGuardLast = Math.max(0L, cpuGuardNanos);
    }

    public boolean hasData() {
        return allIntervalCount > 0 || gpuStageSamples > 0 || gpuSyncCount > 0;
    }

    /** Formats a single-line structured telemetry report and clears all accumulators. */
    public String formatAndReset() {
        try {
            if (!hasData()) {
                return "";
            }
            StringBuilder out = new StringBuilder(320);

            if (gpuStageSamples > 0) {
                double n = gpuStageSamples;
                double copyAvg = copySum / n / 1e6;
                double sharedAvg = sharedSum / n / 1e6;
                double genAvg = generatedSum / n / 1e6;
                double compAvg = compositeSum / n / 1e6;
                double sumAvg = copyAvg + sharedAvg + genAvg + compAvg;
                out.append(String.format(Locale.ROOT,
                        "gpu_avg[copy=%.2f, shared=%.2f, gen=%.2f, comp=%.2f, sum=%.2f ms] "
                                + "gpu_max[copy=%.2f, shared=%.2f, gen=%.2f, comp=%.2f ms]",
                        copyAvg, sharedAvg, genAvg, compAvg, sumAvg,
                        copyMax / 1e6, sharedMax / 1e6, generatedMax / 1e6, compositeMax / 1e6));
            }

            if (allIntervalCount > 0) {
                Arrays.sort(allIntervals, 0, allIntervalCount);
                double p50 = percentile(allIntervals, allIntervalCount, 50) / 1e6;
                double p95 = percentile(allIntervals, allIntervalCount, 95) / 1e6;
                double p99 = percentile(allIntervals, allIntervalCount, 99) / 1e6;
                double max = allIntervals[allIntervalCount - 1] / 1e6;
                if (!out.isEmpty()) {
                    out.append(" | ");
                }
                out.append(String.format(Locale.ROOT,
                        "cadence[p50=%.2f, p95=%.2f, p99=%.2f, max=%.2f, p99-p50=%.2f ms",
                        p50, p95, p99, max, p99 - p50));
                if (interBatchCount > 0 && intraBatchCount > 0) {
                    Arrays.sort(interBatchIntervals, 0, interBatchCount);
                    Arrays.sort(intraBatchIntervals, 0, intraBatchCount);
                    double interAvg = average(interBatchIntervals, interBatchCount) / 1e6;
                    double interP95 = percentile(interBatchIntervals, interBatchCount, 95) / 1e6;
                    double intraAvg = average(intraBatchIntervals, intraBatchCount) / 1e6;
                    double intraP95 = percentile(intraBatchIntervals, intraBatchCount, 95) / 1e6;
                    out.append(String.format(Locale.ROOT,
                            " | inter=%.2f/%.2f, intra=%.2f/%.2f ms",
                            interAvg, interP95, intraAvg, intraP95));
                }
                out.append(']');
            }

            if (wakeCount > 0) {
                Arrays.sort(wakeOvershoots, 0, wakeCount);
                double wakeP95 = percentile(wakeOvershoots, wakeCount, 95) / 1e6;
                double wakeMax = wakeOvershoots[wakeCount - 1] / 1e6;
                if (!out.isEmpty()) {
                    out.append(" | ");
                }
                out.append(String.format(Locale.ROOT,
                        "wake[p95=%.2f, max=%.2f ms, >1ms=%d/%d]",
                        wakeP95, wakeMax, wakeOver1Ms, wakeCount));
            }

            if (gpuSyncCount > 0 || gridTotal > 0) {
                if (!out.isEmpty()) {
                    out.append(" | ");
                }
                double syncAvg = gpuSyncCount > 0 ? (gpuSyncSum / (double) gpuSyncCount / 1e6) : 0.0;
                double syncP95 = 0.0;
                double syncMax = 0.0;
                if (gpuSyncCount > 0) {
                    Arrays.sort(gpuSyncs, 0, gpuSyncCount);
                    syncP95 = percentile(gpuSyncs, gpuSyncCount, 95) / 1e6;
                    syncMax = gpuSyncs[gpuSyncCount - 1] / 1e6;
                }
                double earlyAvg = gridEarlyCount > 0 ? (gridEarlySum / (double) gridEarlyCount / 1e6) : 0.0;
                out.append(String.format(Locale.ROOT,
                        "grid[sync=%.2f/%.2f/%.2f ms, early=%.2f ms, late=%d/%d max=%.2f ms]",
                        syncAvg, syncP95, syncMax, earlyAvg, gridLateCount, gridTotal, gridLateMax / 1e6));
            }

            if (gen0LatCount > 0 || realLatCount > 0) {
                if (!out.isEmpty()) {
                    out.append(" | ");
                }
                double gen0Avg = gen0LatCount > 0 ? (gen0LatSum / (double) gen0LatCount / 1e6) : 0.0;
                double realAvg = realLatCount > 0 ? (realLatSum / (double) realLatCount / 1e6) : 0.0;
                out.append(String.format(Locale.ROOT,
                        "lat[gen0=%.2f/%.2f, real=%.2f/%.2f ms]",
                        gen0Avg, gen0LatMax / 1e6, realAvg, realLatMax / 1e6));
            }

            if (presentCpuMax > 0L || acquireCpuMax > 0L || fenceCpuMax > 0L) {
                if (!out.isEmpty()) {
                    out.append(" | ");
                }
                out.append(String.format(Locale.ROOT,
                        "drv_max[pres=%.2f, acq=%.2f, fence=%.2f ms]",
                        presentCpuMax / 1e6, acquireCpuMax / 1e6, fenceCpuMax / 1e6));
            }

            if (jitSamples > 0) {
                if (!out.isEmpty()) {
                    out.append(" | ");
                }
                double jitAvg = jitDelaySum / (double) jitSamples / 1e6;
                out.append(String.format(Locale.ROOT,
                        "jit[delay=%.2f, cpu=%.2f ms]",
                        jitAvg, jitCpuGuardLast / 1e6));
            }

            return out.toString();
        } finally {
            reset();
        }
    }

    public void reset() {
        allIntervalCount = 0;
        interBatchCount = 0;
        intraBatchCount = 0;
        wakeCount = 0;
        wakeOver1Ms = 0;
        gpuSyncCount = 0;
        gpuSyncSum = 0L;
        gridTotal = 0;
        gridLateCount = 0;
        gridLateMax = 0L;
        gridEarlySum = 0L;
        gridEarlyCount = 0;
        gpuStageSamples = 0;
        copySum = 0L;
        copyMax = 0L;
        sharedSum = 0L;
        sharedMax = 0L;
        generatedSum = 0L;
        generatedMax = 0L;
        compositeSum = 0L;
        compositeMax = 0L;
        gen0LatSum = 0L;
        gen0LatCount = 0;
        gen0LatMax = 0L;
        realLatSum = 0L;
        realLatCount = 0;
        realLatMax = 0L;
        presentCpuMax = 0L;
        acquireCpuMax = 0L;
        fenceCpuMax = 0L;
        jitSamples = 0;
        jitDelaySum = 0L;
        jitCpuGuardLast = 0L;
    }

    static long percentile(long[] sorted, int count, int pct) {
        if (count <= 0) {
            return 0L;
        }
        int idx = Math.min(count - 1, Math.max(0, ((count - 1) * pct + 50) / 100));
        return sorted[idx];
    }

    private static double average(long[] values, int count) {
        long sum = 0L;
        for (int i = 0; i < count; i++) {
            sum += values[i];
        }
        return sum / (double) count;
    }
}
