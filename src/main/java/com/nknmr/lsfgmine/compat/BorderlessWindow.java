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

import com.mojang.blaze3d.platform.Monitor;
import com.mojang.blaze3d.platform.ScreenManager;
import com.mojang.blaze3d.platform.VideoMode;
import com.mojang.blaze3d.platform.Window;
import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.config.LsfgConfig;
import net.minecraft.client.Minecraft;
import org.lwjgl.glfw.GLFW;

/**
 * Built-in borderless fullscreen controller for Minecraft's GLFW window.
 * <p>
 * Keeps the window borderless at exact native monitor bounds ({@code on}, e.g. 3440x1440)
 * instead of entering GLFW exclusive fullscreen (which re-partitions Windows VRAM budget
 * and stalls cross-API presentation) and without relying on an external borderless mod or
 * an odd +1 px height overhang. Paired with {@code VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT}
 * on the Vulkan swapchain so Windows keeps the window in Independent Flip / DWM with Alt-Tab
 * and PiP overlays intact.
 * <p>
 * A {@code compat} mode adds +1 px to height as a fallback for any driver or display setup
 * where exact-size borderless still triggers an unwanted compositor transition, and
 * {@code off} hands fullscreen control back to vanilla (or another mod).
 */
public final class BorderlessWindow {
    /** Implemented by {@code WindowMixin} so live config changes re-apply immediately. */
    public interface Controller {
        void lsfgmine$reapplyWindowMode();
    }

    public enum Result {
        /** Borderless or windowed restoration was applied; caller should cancel vanilla setMode. */
        HANDLED,
        /** No suitable monitor was found; caller should drop fullscreen and cancel setMode. */
        NO_MONITOR,
        /** Built-in borderless is inactive and disabled; let vanilla (or another mod) run. */
        DELEGATE_TO_VANILLA
    }

    private static volatile boolean active;
    private static boolean wasMaximized;
    private static String lastLoggedMode = "";
    private static int lastLoggedWidth;
    private static int lastLoggedHeight;

    private BorderlessWindow() {
    }

    /** Whether built-in borderless fullscreen is enabled in configuration. */
    public static boolean isEnabled() {
        return !"off".equals(LsfgConfig.borderlessFullscreen());
    }

    /** Whether LSFGMine currently owns the window in borderless fullscreen. */
    public static boolean isActive() {
        return active;
    }

    /** Resets active state on window shutdown. */
    public static void reset() {
        active = false;
        wasMaximized = false;
        lastLoggedMode = "";
        lastLoggedWidth = 0;
        lastLoggedHeight = 0;
    }

    /**
     * Re-applies the current fullscreen mode immediately on the render thread when the
     * player changes {@code borderless_fullscreen} in settings.
     */
    public static void reapplyCurrentWindow() {
        Minecraft client = Minecraft.getInstance();
        if (client == null) {
            return;
        }
        client.execute(() -> {
            Object candidate = client.getWindow();
            if (candidate instanceof Controller controller) {
                controller.lsfgmine$reapplyWindowMode();
            }
        });
    }

    /**
     * Intercepts {@link Window#setMode()}.
     *
     * @param handle        GLFW window handle
     * @param fullscreen    target {@code Window.fullscreen} state
     * @param screenManager Minecraft's monitor manager
     * @param self          the {@link Window} instance
     * @param bounds        8-element array: {@code [x, y, width, height, windowedX, windowedY, windowedWidth, windowedHeight]}
     * @return how {@code WindowMixin} should proceed
     */
    public static Result applySetMode(
            long handle,
            boolean fullscreen,
            ScreenManager screenManager,
            Window self,
            int[] bounds
    ) {
        if (handle == 0L) {
            return Result.DELEGATE_TO_VANILLA;
        }

        String modeSetting = LsfgConfig.borderlessFullscreen();
        boolean enabled = !"off".equals(modeSetting);
        boolean currentlyExclusive = isGlfwExclusive(handle);

        if (!enabled) {
            if (!active) {
                return Result.DELEGATE_TO_VANILLA;
            }
            if (!fullscreen) {
                // Leaving borderless to windowed after switching the setting off: restore
                // decorations, bounds, and maximized state cleanly ourselves.
                exitBorderless(handle, bounds);
                return Result.HANDLED;
            }
            // User switched borderless_fullscreen to "off" while staying fullscreen.
            // Restore decorations and feed the saved windowed bounds back into x/y/w/h
            // so vanilla setMode() saves the real windowed geometry before entering
            // exclusive fullscreen.
            GLFW.glfwSetWindowAttrib(handle, GLFW.GLFW_DECORATED, GLFW.GLFW_TRUE);
            GLFW.glfwSetWindowAttrib(handle, GLFW.GLFW_AUTO_ICONIFY, GLFW.GLFW_TRUE);
            bounds[0] = bounds[4];
            bounds[1] = bounds[5];
            bounds[2] = bounds[6];
            bounds[3] = bounds[7];
            active = false;
            wasMaximized = false;
            lastLoggedMode = "";
            LSFGMine.LOGGER.info("Built-in borderless fullscreen disabled; delegating to vanilla fullscreen");
            return Result.DELEGATE_TO_VANILLA;
        }

        if (fullscreen) {
            Monitor monitor = findMonitor(screenManager, self);
            if (monitor == null) {
                LSFGMine.LOGGER.warn("Failed to find suitable monitor for borderless fullscreen");
                active = false;
                return Result.NO_MONITOR;
            }

            if (!active && !currentlyExclusive) {
                if (GLFW.glfwGetWindowAttrib(handle, GLFW.GLFW_MAXIMIZED) == GLFW.GLFW_TRUE) {
                    wasMaximized = true;
                    GLFW.glfwRestoreWindow(handle);
                    readWindowRect(handle, bounds, 4);
                } else {
                    wasMaximized = false;
                    bounds[4] = bounds[0];
                    bounds[5] = bounds[1];
                    bounds[6] = bounds[2];
                    bounds[7] = bounds[3];
                }
            }

            VideoMode videoMode = monitor.getCurrentMode();
            int extraHeight = "compat".equals(modeSetting) ? 1 : 0;
            int mx = monitor.getX();
            int my = monitor.getY();
            int mw = videoMode.getWidth();
            int mh = videoMode.getHeight() + extraHeight;

            if (currentlyExclusive) {
                // Leave exclusive fullscreen first so Win32 converts the HWND back to a
                // normal top-level window before stripping decorations.
                GLFW.glfwSetWindowMonitor(handle, 0L, mx, my, mw, mh, GLFW.GLFW_DONT_CARE);
            }

            GLFW.glfwSetWindowAttrib(handle, GLFW.GLFW_DECORATED, GLFW.GLFW_FALSE);
            GLFW.glfwSetWindowAttrib(handle, GLFW.GLFW_AUTO_ICONIFY, GLFW.GLFW_FALSE);
            GLFW.glfwSetWindowAttrib(handle, GLFW.GLFW_FLOATING, GLFW.GLFW_FALSE);
            GLFW.glfwSetWindowMonitor(handle, 0L, mx, my, mw, mh, GLFW.GLFW_DONT_CARE);

            bounds[0] = mx;
            bounds[1] = my;
            bounds[2] = mw;
            bounds[3] = mh;
            active = true;

            if (!modeSetting.equals(lastLoggedMode)
                    || mw != lastLoggedWidth || mh != lastLoggedHeight) {
                lastLoggedMode = modeSetting;
                lastLoggedWidth = mw;
                lastLoggedHeight = mh;
                LSFGMine.LOGGER.info(
                        "Borderless fullscreen ({}): {}x{} at ({}, {})",
                        modeSetting, mw, mh, mx, my
                );
            }
            return Result.HANDLED;
        }

        if (!active) {
            return Result.DELEGATE_TO_VANILLA;
        }

        exitBorderless(handle, bounds);
        return Result.HANDLED;
    }

    private static void exitBorderless(long handle, int[] bounds) {
        GLFW.glfwSetWindowAttrib(handle, GLFW.GLFW_DECORATED, GLFW.GLFW_TRUE);
        GLFW.glfwSetWindowAttrib(handle, GLFW.GLFW_AUTO_ICONIFY, GLFW.GLFW_TRUE);

        int wx = bounds[4];
        int wy = bounds[5];
        int ww = bounds[6];
        int wh = bounds[7];

        // Guard against invalid or fullscreen-sized saved windowed bounds (e.g. if the
        // window was previously captured while borderless) so the titlebar never lands off-screen.
        boolean looksFullscreen = bounds[2] > 0 && bounds[3] > 0
                && wx == bounds[0] && wy == bounds[1]
                && ww >= bounds[2] && wh >= bounds[3] - 1;
        if (ww <= 0 || wh <= 0 || looksFullscreen) {
            int refW = bounds[2] > 0 ? bounds[2] : 1920;
            int refH = bounds[3] > 0 ? bounds[3] : 1080;
            ww = Math.min(1280, Math.max(854, refW * 3 / 4));
            wh = Math.min(720, Math.max(480, refH * 3 / 4));
            wx = bounds[0] + (refW - ww) / 2;
            wy = bounds[1] + (refH - wh) / 2;
            bounds[4] = wx;
            bounds[5] = wy;
            bounds[6] = ww;
            bounds[7] = wh;
        }

        bounds[0] = wx;
        bounds[1] = wy;
        bounds[2] = ww;
        bounds[3] = wh;

        GLFW.glfwSetWindowMonitor(handle, 0L, wx, wy, ww, wh, GLFW.GLFW_DONT_CARE);
        if (wasMaximized) {
            wasMaximized = false;
            GLFW.glfwMaximizeWindow(handle);
        }
        active = false;
        lastLoggedMode = "";
        lastLoggedWidth = 0;
        lastLoggedHeight = 0;
        LSFGMine.LOGGER.info("Exited borderless fullscreen to windowed {}x{} at ({}, {})", ww, wh, wx, wy);
    }

    private static Monitor findMonitor(ScreenManager screenManager, Window self) {
        if (screenManager == null) {
            return null;
        }
        Monitor monitor = screenManager.findBestMonitor(self);
        if (monitor != null) {
            return monitor;
        }
        long primary = GLFW.glfwGetPrimaryMonitor();
        return primary != 0L ? screenManager.getMonitor(primary) : null;
    }

    private static boolean isGlfwExclusive(long handle) {
        long monitor = GLFW.glfwGetWindowMonitor(handle);
        return monitor != 0L && monitor != -1L;
    }

    private static void readWindowRect(long handle, int[] dst, int offset) {
        int[] px = new int[1];
        int[] py = new int[1];
        int[] pw = new int[1];
        int[] ph = new int[1];
        GLFW.glfwGetWindowPos(handle, px, py);
        GLFW.glfwGetWindowSize(handle, pw, ph);
        if (pw[0] > 0 && ph[0] > 0) {
            dst[offset] = px[0];
            dst[offset + 1] = py[0];
            dst[offset + 2] = pw[0];
            dst[offset + 3] = ph[0];
        }
    }
}
