/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.lsfg;

import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * The parameter block every interpolation pass reads.
 * <p>
 * Its shape belongs to the shaders, so the fields are laid out in their order and the
 * trailing padding is part of the contract rather than slack. Only three values are ever
 * set: the rest exist in the block because the passes expect it to be this size.
 * <p>
 * {@code timestamp} is where a generated frame sits between the two real ones. For a single
 * intermediate frame it is one half; for three it is a quarter, a half, three quarters.
 * That is the only thing distinguishing one generated frame from another.
 */
public final class LsfgConstants {
    /** Bytes. Fixed by the shaders, padding included. */
    public static final int SIZE = 48;

    /** Where the timestep sits in the block. It is the one field that changes per frame. */
    public static final int TIMESTEP_OFFSET = 28;

    /** Where the interface detector's decision boundary sits. */
    public static final int UI_THRESHOLD_OFFSET = 32;

    /**
     * High enough that the interface detector never fires, which is what this mod wants.
     * <p>
     * There is a small neural classifier inside the interpolation chain. It scores every
     * pixel for being interface rather than world, and where the score passes this
     * threshold it forces that pixel's motion vector to zero, so that a hotbar pinned to
     * the screen is not dragged along with what moves behind it. That is the only defence
     * Lossless Scaling has against smearing a crosshair, and it needs one, because it
     * captures a finished window and never sees the interface separately.
     * <p>
     * This mod captures the world before the interface is drawn, so there is no interface
     * in the picture for the detector to find - and a classifier asked to find something
     * that is not there answers with false positives. Every one of those freezes a patch of
     * genuine world in place while the camera moves past it, which tears the frame exactly
     * where the detector fired: on high-contrast, finely detailed, stationary-looking
     * geometry. Foliage against sky is the worst case in Minecraft and it is where the
     * damage was measured.
     * <p>
     * The score is a logistic sigmoid and cannot exceed one, so any threshold above one
     * turns the detector off completely rather than merely making it reluctant.
     */
    public static final float UI_THRESHOLD_OFF = 2.0f;

    private LsfgConstants() {
    }

    /**
     * Builds the block for one generated frame.
     *
     * @param index    which generated frame this is, counting from zero
     * @param total    how many are generated between one pair of real frames
     * @param invScale the reciprocal of the flow scale, which is what the passes want
     * @return a native buffer the caller owns and must free
     */
    public static ByteBuffer create(int index, int total, float invScale) {
        ByteBuffer buffer = MemoryUtil.memCalloc(SIZE).order(ByteOrder.LITTLE_ENDIAN);
        // inputOffset[2], firstIter, firstIterS, advancedColorKind, hdrSupport all stay
        // zero; they belong to paths this mod does not take.
        buffer.putFloat(24, invScale);
        buffer.putFloat(TIMESTEP_OFFSET, (float) (index + 1) / (total + 1));
        buffer.putFloat(UI_THRESHOLD_OFFSET, UI_THRESHOLD_OFF);
        return buffer;
    }
}
