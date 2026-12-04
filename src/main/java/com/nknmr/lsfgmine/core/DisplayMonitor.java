/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.core;

import net.minecraft.client.Minecraft;
import org.lwjgl.PointerBuffer;
import org.lwjgl.glfw.GLFW;
import org.lwjgl.glfw.GLFWVidMode;

/**
 * Caches the refresh period of the monitor currently hosting Minecraft's GLFW window.
 * <p>
 * Avoids per-frame GLFW/Win32 monitor queries and preserves the last valid refresh rate when
 * the window is minimised (where Win32 parks coordinates at {@code -32000, -32000}) so the
 * engagement policy never falls back to a slower primary display's refresh rate.
 */
public final class DisplayMonitor {
    private static final long REFRESH_CACHE_NANOS = 2_000_000_000L;

    private long cachedRefreshPeriodNanos;
    private long checkedAtNanos;

    /** Returns the cached display refresh period in nanoseconds, or 0 if unavailable. */
    public long refreshPeriodNanos(boolean windowHidden) {
        if (windowHidden) {
            return cachedRefreshPeriodNanos;
        }
        long now = System.nanoTime();
        if (checkedAtNanos != 0L && now - checkedAtNanos < REFRESH_CACHE_NANOS) {
            return cachedRefreshPeriodNanos;
        }
        checkedAtNanos = now;
        try {
            long monitor = monitorUnderWindow();
            if (monitor == 0L) {
                return cachedRefreshPeriodNanos;
            }
            GLFWVidMode mode = GLFW.glfwGetVideoMode(monitor);
            if (mode == null || mode.refreshRate() <= 0) {
                return cachedRefreshPeriodNanos;
            }
            cachedRefreshPeriodNanos = 1_000_000_000L / mode.refreshRate();
            return cachedRefreshPeriodNanos;
        } catch (Throwable throwable) {
            return cachedRefreshPeriodNanos;
        }
    }

    private static long monitorUnderWindow() {
        Minecraft client = Minecraft.getInstance();
        long primary = GLFW.glfwGetPrimaryMonitor();
        if (client == null || client.getWindow() == null) {
            return primary;
        }
        long window = client.getWindow().getWindow();
        if (window == 0L) {
            return primary;
        }
        try {
            int[] windowX = new int[1];
            int[] windowY = new int[1];
            int[] windowWidth = new int[1];
            int[] windowHeight = new int[1];
            GLFW.glfwGetWindowPos(window, windowX, windowY);
            GLFW.glfwGetWindowSize(window, windowWidth, windowHeight);
            if (windowWidth[0] <= 0 || windowHeight[0] <= 0
                    || windowX[0] <= -16000 || windowY[0] <= -16000) {
                return 0L;
            }
            int centreX = windowX[0] + windowWidth[0] / 2;
            int centreY = windowY[0] + windowHeight[0] / 2;
            PointerBuffer monitors = GLFW.glfwGetMonitors();
            if (monitors == null) {
                return primary;
            }
            for (int i = 0; i < monitors.limit(); i++) {
                long monitor = monitors.get(i);
                int[] monitorX = new int[1];
                int[] monitorY = new int[1];
                GLFW.glfwGetMonitorPos(monitor, monitorX, monitorY);
                GLFWVidMode mode = GLFW.glfwGetVideoMode(monitor);
                if (mode == null) {
                    continue;
                }
                if (centreX >= monitorX[0] && centreX < monitorX[0] + mode.width()
                        && centreY >= monitorY[0] && centreY < monitorY[0] + mode.height()) {
                    return monitor;
                }
            }
        } catch (Throwable ignored) {
            // Any failure means the window is somewhere GLFW will not describe.
        }
        return primary;
    }
}
