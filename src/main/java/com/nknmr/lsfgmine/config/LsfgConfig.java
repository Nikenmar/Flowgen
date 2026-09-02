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
    private static final String KEY_ADAPTIVE = "adaptive";
    private static final String KEY_DESIRED_FPS = "desired_fps";
    private static final String KEY_FLOW_SCALE = "flow_scale";
    private static final String KEY_PERFORMANCE = "performance";
    private static final String KEY_HDR = "hdr";
    private static final String KEY_DLL_PATH = "lossless_dll_path";
    private static final String KEY_PRESENT_TEST = "debug_present_test";
    private static final String KEY_VALIDATION = "debug_validation";

    public static final int MIN_MULTIPLIER = 2;
    public static final int MAX_MULTIPLIER = 4;
    public static final double MIN_FLOW_SCALE = 0.25D;
    public static final double MAX_FLOW_SCALE = 1.0D;

    private static boolean loaded;

    private static boolean enabled;
    private static int multiplier = 2;
    private static boolean adaptive;
    private static int desiredFps;
    private static double flowScale = 1.0D;
    private static boolean performance;
    private static boolean hdr;
    private static String dllPath = "";
    private static String presentTest = "";
    private static boolean validation;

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
        // Off until the cadence arithmetic has been proven on numbers rather than by
        // looking at the game. The whole-multiple path is the one that has been confirmed
        // working, and it stays the default while the other is still being settled.
        adaptive = readBoolean(properties, KEY_ADAPTIVE, false);
        // Zero means "as many as the display can show". A rate below thirty is not a rate
        // anyone wants filled toward, and above the ceiling nothing could show it anyway.
        int wanted = readInt(properties, KEY_DESIRED_FPS, 0);
        desiredFps = wanted <= 0 ? 0 : clamp(wanted, 30, 480);
        flowScale = clamp(readDouble(properties, KEY_FLOW_SCALE, 1.0D), MIN_FLOW_SCALE, MAX_FLOW_SCALE);
        performance = readBoolean(properties, KEY_PERFORMANCE, false);
        hdr = readBoolean(properties, KEY_HDR, false);
        dllPath = properties.getProperty(KEY_DLL_PATH, "").trim();
        presentTest = properties.getProperty(KEY_PRESENT_TEST, "").trim();
        validation = readBoolean(properties, KEY_VALIDATION, false);
    }

    public static synchronized void save() {
        Properties properties = new Properties();
        properties.setProperty(KEY_ENABLED, Boolean.toString(enabled));
        properties.setProperty(KEY_MULTIPLIER, Integer.toString(multiplier));
        properties.setProperty(KEY_ADAPTIVE, Boolean.toString(adaptive));
        properties.setProperty(KEY_DESIRED_FPS, Integer.toString(desiredFps));
        properties.setProperty(KEY_FLOW_SCALE, Double.toString(flowScale));
        properties.setProperty(KEY_PERFORMANCE, Boolean.toString(performance));
        properties.setProperty(KEY_HDR, Boolean.toString(hdr));
        properties.setProperty(KEY_DLL_PATH, dllPath);
        properties.setProperty(KEY_PRESENT_TEST, presentTest);
        properties.setProperty(KEY_VALIDATION, Boolean.toString(validation));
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

    /**
     * Whether to fill toward a wanted rate rather than at a whole multiple.
     * <p>
     * The multiplier then becomes a ceiling on how far it may fill rather than the exact
     * ratio, because a whole multiple lands on the wanted rate only by luck: a hundred and
     * twenty rendered frames doubled is two hundred and forty, and a display that shows a
     * hundred and eighty will never present sixty of them.
     */
    public static synchronized boolean adaptive() {
        load();
        return adaptive;
    }

    public static synchronized void setAdaptive(boolean value) {
        load();
        adaptive = value;
    }

    /**
     * The rate to fill toward, or zero to fill toward whatever the display can show.
     * <p>
     * It is a target and not a limit. The game is never held back to reach it, and going
     * past it is allowed where that lands the cadence more evenly - overshooting a hundred
     * and eighty to two hundred costs nothing, while stopping short of it is visible.
     */
    public static synchronized int desiredFps() {
        load();
        return desiredFps;
    }

    public static synchronized void setDesiredFps(int value) {
        load();
        desiredFps = value <= 0 ? 0 : clamp(value, 30, 480);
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
