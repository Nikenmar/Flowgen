/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.config;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Properties;

/**
 * Configuration read straight from disk rather than through NeoForge's config system.
 * <p>
 * Kept out of NeoForge's config system on purpose. These values are read from the render
 * thread on the frame that needs them, including before mod construction has finished, and
 * a flat properties file makes that free of dependencies: no Gson, no NeoForge classes,
 * nothing that may not be loaded yet.
 * <p>
 * Every value takes effect the moment it is set. Nothing here is latched and nothing needs
 * a restart; the file is only where the choice survives to the next session.
 */
public final class FlowgenConfig {
    private static final Path FILE = Paths.get("config", "flowgen.properties");

    private static final String KEY_ENABLED = "enabled";
    private static final String KEY_BACKEND = "backend";
    private static final String KEY_MULTIPLIER = "multiplier";
    private static final String KEY_FLOW_SCALE = "flow_scale";
    private static final String KEY_PERFORMANCE = "performance";
    private static final String KEY_HDR = "hdr";
    private static final String KEY_DLL_PATH = "lossless_dll_path";
    private static final String KEY_MCFLOW_MODEL_PATH = "mcflow_model_path";
    private static final String KEY_PRESENT_TEST = "debug_present_test";
    private static final String KEY_VALIDATION = "debug_validation";
    private static final String KEY_LOW_LATENCY = "low_latency";
    private static final String KEY_SKEW = "interpolation_skew";
    private static final String KEY_DISPLAY_SYNC = "display_sync";
    private static final String KEY_BORDERLESS_FULLSCREEN = "borderless_fullscreen";
    private static final String KEY_DUMP_FRAMES = "debug_dump_frames";
    private static final String KEY_DEBUG_METRICS = "debug_metrics";

    public static final int MIN_MULTIPLIER = 2;
    public static final int MAX_MULTIPLIER = 4;
    public static final double MIN_FLOW_SCALE = 0.25D;
    public static final double MAX_FLOW_SCALE = 1.0D;
    public static final double DEFAULT_FLOW_SCALE = 0.8D;

    private static boolean loaded;

    private static boolean enabled;
    private static String backend = "mcflow";
    private static int multiplier = 2;
    /**
     * How much of the frame the flow search looks at.
     * <p>
     * Eight tenths, which is both what the measured working session ran and what Lossless
     * Scaling itself uses on this machine. Full resolution is the largest search, not the
     * best-looking result, and it costs the whole difference at a resolution where the
     * graph already takes three milliseconds of a six millisecond step.
     */
    private static double flowScale = DEFAULT_FLOW_SCALE;
    private static boolean performance;
    private static boolean hdr;
    private static String dllPath = "";
    private static String mcflowModelPath = "";
    private static String presentTest = "";
    private static boolean validation;
    private static int dumpFrames;
    private static String lowLatency = "on";
    /** How far the generated frame leans toward the newer of the two frames it sits between. */
    private static double interpolationSkew;
    /** Whether the panel is asked to follow our rate rather than the other way round. */
    private static boolean displaySync;
    /** Built-in borderless fullscreen mode: {@code on}, {@code compat} (+1px), or {@code off}. */
    private static String borderlessFullscreen = "on";
    /** Whether the once-a-second measurement lines are written to the log. */
    private static boolean debugMetrics;

    private FlowgenConfig() {
    }

    public static synchronized void load() {
        if (loaded) {
            return;
        }
        loaded = true;
        Properties properties = new Properties();
        if (Files.isRegularFile(FILE)) {
            try (InputStream in = Files.newInputStream(FILE)) {
                properties.load(in);
            } catch (IOException exception) {
                // An unreadable file must not take the game down: fall back to defaults,
                // which leave the mod inert.
                properties.clear();
            }
        }
        enabled = readBoolean(properties, KEY_ENABLED, false);
        backend = normalizeBackend(properties.getProperty(KEY_BACKEND, "mcflow"));
        multiplier = clamp(readInt(properties, KEY_MULTIPLIER, 2), MIN_MULTIPLIER, MAX_MULTIPLIER);
        flowScale = clamp(readDouble(properties, KEY_FLOW_SCALE, DEFAULT_FLOW_SCALE), MIN_FLOW_SCALE, MAX_FLOW_SCALE);
        performance = readBoolean(properties, KEY_PERFORMANCE, false);
        hdr = readBoolean(properties, KEY_HDR, false);
        dllPath = properties.getProperty(KEY_DLL_PATH, "").trim();
        mcflowModelPath = properties.getProperty(KEY_MCFLOW_MODEL_PATH, "").trim();
        presentTest = properties.getProperty(KEY_PRESENT_TEST, "").trim();
        validation = readBoolean(properties, KEY_VALIDATION, false);
        dumpFrames = clamp(readInt(properties, KEY_DUMP_FRAMES, 0), 0, 16);
        lowLatency = normalizeLowLatency(properties.getProperty(KEY_LOW_LATENCY, "on"));
        interpolationSkew = clamp(readDouble(properties, KEY_SKEW, 0.0), 0.0, 1.0);
        displaySync = readBoolean(properties, KEY_DISPLAY_SYNC, false);
        borderlessFullscreen = normalizeBorderlessMode(
                properties.getProperty(KEY_BORDERLESS_FULLSCREEN, "on"));
        debugMetrics = readBoolean(properties, KEY_DEBUG_METRICS, false);
    }

    public static synchronized void save() {
        Properties properties = new Properties();
        properties.setProperty(KEY_ENABLED, Boolean.toString(enabled));
        properties.setProperty(KEY_BACKEND, backend);
        properties.setProperty(KEY_MULTIPLIER, Integer.toString(multiplier));
        properties.setProperty(KEY_FLOW_SCALE, Double.toString(flowScale));
        properties.setProperty(KEY_PERFORMANCE, Boolean.toString(performance));
        properties.setProperty(KEY_HDR, Boolean.toString(hdr));
        properties.setProperty(KEY_DLL_PATH, dllPath);
        properties.setProperty(KEY_MCFLOW_MODEL_PATH, mcflowModelPath);
        properties.setProperty(KEY_PRESENT_TEST, presentTest);
        properties.setProperty(KEY_VALIDATION, Boolean.toString(validation));
        properties.setProperty(KEY_DUMP_FRAMES, Integer.toString(dumpFrames));
        properties.setProperty(KEY_LOW_LATENCY, lowLatency);
        properties.setProperty(KEY_SKEW, Double.toString(interpolationSkew));
        properties.setProperty(KEY_DISPLAY_SYNC, Boolean.toString(displaySync));
        properties.setProperty(KEY_BORDERLESS_FULLSCREEN, borderlessFullscreen);
        properties.setProperty(KEY_DEBUG_METRICS, Boolean.toString(debugMetrics));
        try {
            Path parent = FILE.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            try (OutputStream out = Files.newOutputStream(FILE)) {
                properties.store(out, "Flowgen");
            }
        } catch (IOException exception) {
            // Losing the write only costs the user their edit; nothing downstream depends
            // on the file having been persisted.
        }
    }

    public static synchronized boolean enabled() {
        load();
        return enabled;
    }

    public static synchronized void setEnabled(boolean value) {
        load();
        enabled = value;
    }

    /** Selected frame-generation backend id (default {@code "mcflow"}). */
    public static synchronized String backend() {
        load();
        return backend;
    }

    public static synchronized void setBackend(String value) {
        load();
        backend = normalizeBackend(value);
    }

    private static String normalizeBackend(String value) {
        if (value == null) {
            return "mcflow";
        }
        String normalized = value.trim().toLowerCase(java.util.Locale.ROOT);
        return normalized.isEmpty() ? "mcflow" : normalized;
    }

    public static synchronized int multiplier() {
        load();
        return multiplier;
    }

    public static synchronized void setMultiplier(int value) {
        load();
        multiplier = clamp(value, MIN_MULTIPLIER, MAX_MULTIPLIER);
    }

    public static synchronized double flowScale() {
        load();
        return flowScale;
    }

    public static synchronized void setFlowScale(double value) {
        load();
        flowScale = clamp(value, MIN_FLOW_SCALE, MAX_FLOW_SCALE);
    }

    public static synchronized boolean performance() {
        load();
        return performance;
    }

    public static synchronized void setPerformance(boolean value) {
        load();
        performance = value;
    }

    public static synchronized boolean hdr() {
        load();
        return hdr;
    }

    /** {@code off}, {@code on} (default) or {@code boost}; legacy {@code always} maps to {@code on}. */
    public static synchronized void setLowLatency(String value) {
        load();
        lowLatency = normalizeLowLatency(value);
    }

    private static String normalizeLowLatency(String value) {
        if (value == null) {
            return "on";
        }
        String mode = value.trim().toLowerCase(java.util.Locale.ROOT);
        if (mode.equals("always") || mode.isEmpty()) {
            return "on";
        }
        return mode.equals("off") || mode.equals("on") || mode.equals("boost") ? mode : "on";
    }

    public static synchronized void setHdr(boolean value) {
        load();
        hdr = value;
    }

    /** Configured path to {@code Lossless.dll}, or an empty string to auto-detect. */
    public static synchronized String dllPath() {
        load();
        return dllPath;
    }

    public static synchronized void setDllPath(String value) {
        load();
        dllPath = value == null ? "" : value.trim();
    }

    /** Optional path to an external {@code .mcfw} model file, or empty to use the bundled V1 model. */
    public static synchronized String mcflowModelPath() {
        load();
        return mcflowModelPath;
    }

    public static synchronized void setMcflowModelPath(String value) {
        load();
        mcflowModelPath = value == null ? "" : value.trim();
    }

    /**
     * Diagnostic override, normally empty. {@code clear} presents a flat colour instead of
     * the captured frame, which separates a fault in the swapchain and present path from a
     * fault in the image shared with OpenGL - the two halves are otherwise only
     * distinguishable by staring at corrupted output. {@code generated} selects generated
     * frame zero, {@code generatedN} selects index N, {@code real} selects the real frame,
     * and {@code probeN} selects an intermediate graph image. Each applies to every frame
     * presented, so {@code generated} and {@code real} between them say whether a fault
     * belongs to one of the two pictures or to the alternation between them.
     */
    public static synchronized String presentTest() {
        load();
        return presentTest;
    }

    /**
     * Whether to ask for the Vulkan validation layer. Off by default: it costs real
     * performance, and it exists here because a compute pass that does nothing reports
     * nothing, so without it a silent mistake is invisible.
     */
    public static synchronized boolean validation() {
        load();
        return validation;
    }

    /**
     * NVIDIA Reflex: {@code off}, {@code on}, or {@code boost}.
     * <p>
     * Reflex holds the render thread back until the GPU is ready for it, so the queue of
     * work waiting ahead of a frame stops growing. It does not shorten the half a rendered
     * period the mod holds the real frame back by when generating - that is the price of
     * having somewhere to put a generated frame. {@code boost} additionally keeps the GPU
     * clocks up while the thread is held, which costs power for a little more consistency.
     */
    /**
     * How far the generated frame leans toward the newer real frame, from nothing to all
     * the way. Zero is the true midpoint, which is the arithmetically honest answer and
     * also the one a person could not see at a high frame rate.
     */
    public static synchronized double interpolationSkew() {
        load();
        return interpolationSkew;
    }

    public static synchronized void setInterpolationSkew(double value) {
        load();
        interpolationSkew = clamp(value, 0.0, 1.0);
    }

    /**
     * Ask the display to follow the mod's rate instead of the mod chasing the display.
     * <p>
     * On a variable-refresh panel this is what makes a generated frame last exactly as long
     * as it was meant to: the driver paces the panel to us. Without one it is a plain FIFO
     * chain and a present waits for the next boundary, which is a different and worse
     * trade, so it stays off until someone has looked.
     */
    public static synchronized boolean displaySync() {
        load();
        return displaySync;
    }

    public static synchronized void setDisplaySync(boolean enabled) {
        load();
        displaySync = enabled;
    }

    /**
     * Built-in borderless fullscreen mode: {@code on} (native monitor bounds),
     * {@code compat} (+1 px height fallback), or {@code off} (vanilla/external fullscreen).
     */
    public static synchronized String borderlessFullscreen() {
        load();
        return borderlessFullscreen;
    }

    public static synchronized void setBorderlessFullscreen(String value) {
        load();
        borderlessFullscreen = normalizeBorderlessMode(value);
    }

    private static String normalizeBorderlessMode(String value) {
        if (value == null) {
            return "on";
        }
        String mode = value.trim().toLowerCase(java.util.Locale.ROOT);
        return mode.equals("compat") || mode.equals("off") ? mode : "on";
    }

    public static synchronized String lowLatency() {
        load();
        return lowLatency;
    }

    /**
     * Whether the periodic measurement lines are logged: pacing, readback, render-thread
     * waits, refusals, the cumulative frame metrics.
     * <p>
     * Off by default. Each was worth its line while the thing it measures was being chased,
     * and together they wrote several lines a second into a modpack's log for as long as
     * the game ran - including while frame generation was switched off, which is exactly
     * when nobody reading that log is asking about it. Transitions and errors are not
     * behind this; only the once-a-second reports are.
     */
    public static synchronized boolean debugMetrics() {
        load();
        return debugMetrics;
    }

    /** Number of exact presented sources to dump once, or zero when disabled. */
    public static synchronized int dumpFrames() {
        load();
        return dumpFrames;
    }

    private static boolean readBoolean(Properties properties, String key, boolean fallback) {
        String value = properties.getProperty(key);
        return value == null ? fallback : Boolean.parseBoolean(value.trim());
    }

    private static int readInt(Properties properties, String key, int fallback) {
        try {
            String value = properties.getProperty(key);
            return value == null ? fallback : Integer.parseInt(value.trim());
        } catch (NumberFormatException exception) {
            return fallback;
        }
    }

    private static double readDouble(Properties properties, String key, double fallback) {
        try {
            String value = properties.getProperty(key);
            return value == null ? fallback : Double.parseDouble(value.trim());
        } catch (NumberFormatException exception) {
            return fallback;
        }
    }

    private static int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    private static double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }
}
