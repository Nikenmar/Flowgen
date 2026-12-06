/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.backend;

/**
 * Per-frame inputs handed to {@link BackendSession#recordFrame}.
 */
public record FrameInputs(
        int frameSequence,
        int historyIndex,
        int outputSlot,
        float[] timesteps,
        int generatedCount,
        float compositeStrength,
        boolean hasGuiAlpha,
        boolean maskOnly,
        int rawDiagnostic,
        int probeDiagnostic,
        float[] homography01,
        float[] homography10,
        boolean resetCameraHistory
) {
}
