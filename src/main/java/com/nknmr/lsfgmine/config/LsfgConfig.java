/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.config;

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
public final class LsfgConfig {
    private static final Path FILE = Paths.get("config", "lsfgmine.properties");

    private static final String KEY_ENABLED = "enabled";
    private static final String KEY_MULTIPLIER = "multiplier";
    private static final String KEY_FLOW_SCALE = "flow_scale";
    private static final String KEY_PERFORMANCE = "performance";
    private static final String KEY_HDR = "hdr";
    private static final String KEY_DLL_PATH = "lossless_dll_path";
    private static final String KEY_PRESENT_TEST = "debug_present_test";
    private static final String KEY_VALIDATION = "debug_validation";
    private static final String KEY_LOW_LATENCY = "low_latency";
    private static final String KEY_DISPLAY_PACED = "display_paced";
    private static final String KEY_DUMP_FRAMES = "debug_dump_frames";

    public static final int MIN_MULTIPLIER = 2;
    public static final int MAX_MULTIPLIER = 4;
    public static final double MIN_FLOW_SCALE = 0.25D;
    public static final double MAX_FLOW_SCALE = 1.0D;

    private static boolean loaded;

    private static boolean enabled;
    private static int multiplier = 2;
    private static double flowScale = 1.0D;
    private static boolean performance;
    private static boolean hdr;
    private static String dllPath = "";
    private static String presentTest = "";
    private static boolean validation;
    private static int dumpFrames;
    private static String lowLatency = "off";
    /** Whether the display engine lays the frames out instead of this mod's own clock. */
    private static boolean displayPaced;

    private LsfgConfig() {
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
        multiplier = clamp(readInt(properties, KEY_MULTIPLIER, 2), MIN_MULTIPLIER, MAX_MULTIPLIER);
        flowScale = clamp(readDouble(properties, KEY_FLOW_SCALE, 1.0D), MIN_FLOW_SCALE, MAX_FLOW_SCALE);
        performance = readBoolean(properties, KEY_PERFORMANCE, false);
        hdr = readBoolean(properties, KEY_HDR, false);
        dllPath = properties.getProperty(KEY_DLL_PATH, "").trim();
        presentTest = properties.getProperty(KEY_PRESENT_TEST, "").trim();
        validation = readBoolean(properties, KEY_VALIDATION, false);
        dumpFrames = clamp(readInt(properties, KEY_DUMP_FRAMES, 0), 0, 16);
        String mode = properties.getProperty(KEY_LOW_LATENCY, "off").trim().toLowerCase(java.util.Locale.ROOT);
        lowLatency = mode.equals("on") || mode.equals("boost") || mode.equals("always") ? mode : "off";
        displayPaced = readBoolean(properties, KEY_DISPLAY_PACED, false);
    }

    public static synchronized void save() {
        Properties properties = new Properties();
        properties.setProperty(KEY_ENABLED, Boolean.toString(enabled));
        properties.setProperty(KEY_MULTIPLIER, Integer.toString(multiplier));
        properties.setProperty(KEY_FLOW_SCALE, Double.toString(flowScale));
        properties.setProperty(KEY_PERFORMANCE, Boolean.toString(performance));
        properties.setProperty(KEY_HDR, Boolean.toString(hdr));
        properties.setProperty(KEY_DLL_PATH, dllPath);
        properties.setProperty(KEY_PRESENT_TEST, presentTest);
        properties.setProperty(KEY_VALIDATION, Boolean.toString(validation));
        properties.setProperty(KEY_DUMP_FRAMES, Integer.toString(dumpFrames));
        properties.setProperty(KEY_LOW_LATENCY, lowLatency);
        properties.setProperty(KEY_DISPLAY_PACED, Boolean.toString(displayPaced));
        try {
            Path parent = FILE.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            try (OutputStream out = Files.newOutputStream(FILE)) {
                properties.store(out, "LSFGMine");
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

    /** {@code off}, {@code on} or {@code boost}; anything else is taken as off. */
    public static synchronized void setLowLatency(String value) {
        load();
        String mode = value == null ? "off" : value.trim().toLowerCase(java.util.Locale.ROOT);
        lowLatency = mode.equals("on") || mode.equals("boost") || mode.equals("always") ? mode : "off";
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
     * Hand the spacing of the frames to the display engine rather than keeping it here.
     * <p>
     * FIFO presents are released at the panel's own boundaries, so the extras land on the
     * refresh grid without this mod computing a deadline for each one. lsfg-vk does exactly
     * this and does no pacing of its own at all. The trade is that a present now blocks
     * until the panel is ready, so the worker's own rhythm is set by the display and a
     * generated frame that is not ready in time waits a whole refresh rather than a
     * fraction of a step.
     */
    public static synchronized boolean displayPaced() {
        load();
        return displayPaced;
    }

    public static synchronized void setDisplayPaced(boolean enabled) {
        load();
        displayPaced = enabled;
    }

    public static synchronized String lowLatency() {
        load();
        return lowLatency;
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
