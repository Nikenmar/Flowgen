/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.compat;

import net.minecraft.client.Minecraft;
import org.lwjgl.glfw.GLFW;

/**
 * Whether anyone is looking at the window.
 * <p>
 * Dynamic FPS, in the pack this was first played in, already throttles the game
 * to 1 fps when unfocused and to nothing when minimised. This mod kept capturing
 * and interpolating through both, which is the opposite of giving the card back.
 * The bits it uses are GLFW's, so they are read from GLFW rather than from that
 * mod: it is not a dependency, and it already owns the focus/iconify callbacks.
 */
public final class WindowIdle {
    /**
     * Optional probe so a unit test can drive the gate without GLFW. Null means
     * the production read.
     */
    static AwayProbe probe;

    private WindowIdle() {
    }

    /** True when the window is minimised or not focused. */
    public static boolean away() {
        if (probe != null) {
            return probe.get();
        }
        try {
            Minecraft client = Minecraft.getInstance();
            if (client == null || client.getWindow() == null) {
                return false;
            }
            long handle = client.getWindow().getWindow();
            if (handle == 0L) {
                return false;
            }
            return GLFW.glfwGetWindowAttrib(handle, GLFW.GLFW_ICONIFIED) == GLFW.GLFW_TRUE
                    || GLFW.glfwGetWindowAttrib(handle, GLFW.GLFW_FOCUSED) != GLFW.GLFW_TRUE;
        } catch (Throwable throwable) {
            return false;
        }
    }

    interface AwayProbe {
        boolean get();
    }
}