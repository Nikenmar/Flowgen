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
        buffer.putFloat(32, 0.5f);
        return buffer;
    }
}
