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

/** Immutable handoff of one rendered frame from OpenGL to the present thread. */
record PresentJob(
        long epoch,
        /** Which of the two capture sets this frame was read into. */
        int captureSlot,
        long capturedAtNanos,
        int historyIndex,
        int frameSequence,
        boolean worldCaptured,
        boolean interpolate,
        int multiplier,
        long stepNanos,
        /** How long the game took to draw this pair, which is where the real frame belongs. */
        long periodNanos,
        /** Where each generated frame of this pair sits between it, and how far along it is due. */
        float[] timesteps,
        long[] offsets,
        int generatedCount,
        /** Where in the pair the real frame is due, which is the last tick inside it. */
        long realOffset,
        int generatedDiagnostic,
        int probeDiagnostic,
        int rawDiagnostic,
        boolean realOnly,
        boolean maskOnly,
        /**
         * How much of this frame the composite must keep as the game drew it: one while a
         * screen is open, the blur's own fraction while it fades, zero otherwise.
         */
        float compositeStrength,
        boolean reportProbe,
        boolean solidColour,
        /**
         * The frame id Reflex knows this rendered frame by, carried unchanged to the real
         * present so the markers and the present describe one frame rather than several.
         */
        long presentId
) {
    static PresentJob solid(long epoch, long capturedAtNanos) {
        return new PresentJob(
                epoch, 0, capturedAtNanos, 0, 0, false, false, 1,
                FramePacer.DEFAULT_PERIOD_NANOS, FramePacer.DEFAULT_PERIOD_NANOS, new float[0], new long[0], 0, FramePacer.DEFAULT_PERIOD_NANOS, -1, -1, -1, false, false, 0.0f, false, true, 0L
        );
    }
}
