/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.core;

import com.nikenmar.flowgen.backend.mcflow.McFlowBackend;

import java.util.Locale;

/**
 * Formats Minecraft's F3 frame-rate line when frame generation is active.
 * <p>
 * Kept pure Java (free of Minecraft/LWJGL classes) so formatting is directly unit-testable.
 */
public final class FrameRateFormatter {
    private FrameRateFormatter() {
    }

    /**
     * Rewrites {@code "<raw> fps<rest>"} into {@code "<shown> fps [<ratio>x <TAG> | <raw> raw]<rest>"},
     * using {@code MCFG} for MCFlow and {@code LSFG} for Lossless Scaling.
     */
    public static String format(
            String original, int presented, String backendId, int configuredMultiplier) {
        if (original == null || presented <= 0) {
            return original;
        }
        int fpsIndex = original.indexOf(" fps");
        if (fpsIndex <= 0) {
            return original;
        }
        String rendered = original.substring(0, fpsIndex);
        String rest = original.substring(fpsIndex + " fps".length());
        String tag = McFlowBackend.ID.equals(backendId) ? "MCFG" : "LSFG";
        return presented + " fps [" + ratio(presented, rendered, configuredMultiplier) + "x " + tag
                + " | " + rendered + " raw]" + rest;
    }

    private static String ratio(int presented, String rendered, int configuredMultiplier) {
        try {
            int drawn = Integer.parseInt(rendered.trim());
            if (drawn > 0) {
                return String.format(Locale.ROOT, "%.1f", presented / (double) drawn);
            }
        } catch (NumberFormatException exception) {
            // Vanilla changed the shape of the line; fall through to the setting.
        }
        return String.format(Locale.ROOT, "%.1f", (double) configuredMultiplier);
    }
}
