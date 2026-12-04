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

import net.minecraft.client.Minecraft;
import org.lwjgl.glfw.GLFW;

/**
 * Whether anyone is looking at the world, which decides how much of the mod's work is worth
 * doing on this frame.
 * <p>
 * Ordered by how little is wanted, and the first that applies wins. Every state below
 * {@link #ACTIVE} is presented one for one - the window stays with Vulkan in all of them,
 * because handing it back is the thing that cannot be undone - and differs only in what
 * else stops.
 * <p>
 * The window's state is read from GLFW rather than from Dynamic FPS or any other mod that
 * tracks it: none of them is a dependency, and they own the focus and iconify callbacks
 * already, so reading the attributes takes nothing from them.
 */
public enum ViewState {
    /**
     * Minimised, or a window with no area. Nothing drawn now can be seen, so nothing is
     * captured, generated or presented - and no worker is replaced, because a swapchain
     * cannot be made for a window of no size and the out-of-date one is still the window's.
     */
    HIDDEN,
    /**
     * Visible but in the background. Presented one for one at whatever rate the game draws,
     * which is the player's choice: a window watched on a second monitor or streamed is
     * still being looked at, and a throttling mod decides that rate if one is installed.
     */
    UNFOCUSED,
    /**
     * A screen is open, the game is paused, or there is no world. The frame is the
     * interface, and the composite forces a generated frame to be the real one there
     * anyway, so interpolating it was the graph's full cost for a copy of the real frame.
     */
    MENU,
    /** A world is being played. Everything runs. */
    ACTIVE;

    /** Reads the state now. Render thread only. */
    static ViewState read() {
        Minecraft client = Minecraft.getInstance();
        if (client == null || client.getWindow() == null) {
            return MENU;
        }
        long window = client.getWindow().getWindow();
        if (window != 0L) {
            try {
                if (GLFW.glfwGetWindowAttrib(window, GLFW.GLFW_ICONIFIED) == GLFW.GLFW_TRUE) {
                    return HIDDEN;
                }
                int[] width = new int[1];
                int[] height = new int[1];
                GLFW.glfwGetFramebufferSize(window, width, height);
                if (width[0] <= 0 || height[0] <= 0) {
                    return HIDDEN;
                }
                if (GLFW.glfwGetWindowAttrib(window, GLFW.GLFW_FOCUSED) != GLFW.GLFW_TRUE) {
                    return UNFOCUSED;
                }
            } catch (Throwable throwable) {
                // A window GLFW will not describe is treated as the ordinary case below.
            }
        }
        if (client.level == null || client.screen != null || client.isPaused()) {
            return MENU;
        }
        return ACTIVE;
    }
}
