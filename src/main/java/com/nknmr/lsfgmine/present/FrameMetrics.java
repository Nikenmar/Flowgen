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

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.config.LsfgConfig;

import java.util.concurrent.ConcurrentSkipListMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * Counters that keep apart the things every other report here runs together.
 * <p>
 * A pass through Minecraft's loop, an image the game actually drew, a capture, a job the
 * worker accepted and a present that reached the swapchain are five different numbers, and
 * under a throttling mod or with a screen open they stop agreeing. Dynamic FPS, measured:
 * the loop keeps turning fifteen times a second in the background while a new picture is
 * drawn once. A report that counts one of those and calls it the frame rate says whatever
 * the counter it happened to read says.
 * <p>
 * Cumulative, never reset, so two lines a minute apart subtract to what happened between
 * them and a quiet client cannot pass its last busy second off as a new measurement.
 * Written from both threads; logged once a second from the render thread, and only behind
 * {@code debug_metrics}.
 */
public final class FrameMetrics {
    private static final ConcurrentSkipListMap<String, LongAdder> COUNTERS = new ConcurrentSkipListMap<>();
    private static long nextReportNanos;

    private FrameMetrics() {
    }

    public static void count(String name) {
        add(name, 1L);
    }

    public static void add(String name, long value) {
        COUNTERS.computeIfAbsent(name, key -> new LongAdder()).add(value);
    }

    /** Adds one sample of a stage's duration: its total, and how many samples made it. */
    public static void time(String stage, long elapsedNanos) {
        add(stage + "_ns", elapsedNanos);
        add(stage + "_samples", 1L);
    }

    /** Logs every counter, once a second at most, when the diagnostics are switched on. */
    public static void report() {
        long now = System.nanoTime();
        if (now < nextReportNanos) {
            return;
        }
        nextReportNanos = now + 1_000_000_000L;
        if (LsfgConfig.debugMetrics()) {
            LSFGMine.LOGGER.info("Frame metrics (cumulative): {}", COUNTERS);
        }
    }
}
