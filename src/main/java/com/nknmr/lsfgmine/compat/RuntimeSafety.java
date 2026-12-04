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

import java.lang.reflect.Method;

/**
 * Live environment checks the loader cannot make.
 * <p>
 * Iris being installed only proves the jar resolved — generation is only clean with a
 * shader pack actually running. Exclusive fullscreen re-partitions the card's memory budget
 * on Windows until the picture decays and looks like a fault here. Both are live settings,
 * so the answers are re-read every frame and never written into
 * {@code Presentation.unavailable}.
 * <p>
 * LSFGMine provides its own built-in borderless fullscreen controller ({@link BorderlessWindow})
 * and verifies the GLFW window directly; optional reflection against Cubes Without Borders is
 * retained only as a fallback when built-in borderless is explicitly turned off.
 */
public final class RuntimeSafety {
    public enum Pack { ACTIVE, INACTIVE, UNVERIFIABLE }
    public enum WindowMode { SAFE, EXCLUSIVE, UNVERIFIABLE }

    /**
     * @param blocked  takeover must not run
     * @param reason   shown to the user; null only when nothing is wrong and nothing is uncertain
     * @param warning  true when we are allowing despite not being able to prove the environment
     */
    public record Decision(boolean blocked, String reason, boolean warning) {
        static Decision block(String reason) {
            return new Decision(true, reason, false);
        }

        static Decision allow() {
            return new Decision(false, null, false);
        }

        static Decision warn(String reason) {
            return new Decision(false, reason, true);
        }
    }

    static final String PACK_REASON = "Enable an Iris shader pack";
    static final String EXCLUSIVE_REASON =
            "Switch off Exclusive Fullscreen (enable Borderless Fullscreen in LSFGMine settings)";
    static final String PACK_UNVERIFIABLE =
            "Could not read whether an Iris shader pack is active";
    static final String WINDOW_UNVERIFIABLE =
            "Could not read the window fullscreen mode";

    /**
     * Optional probes so a unit test can drive the decision table without Iris,
     * CWB, GLFW, or Minecraft. Null means the production probe.
     */
    static PackProbe packProbe;
    static WindowProbe windowProbe;

    private static volatile Handles handles = Handles.unresolved();

    private RuntimeSafety() {
    }

    public static Decision evaluate() {
        WindowMode window = windowProbe != null ? windowProbe.get() : nativeWindow();
        Pack pack = packProbe != null ? packProbe.get() : nativePack();

        if (window == WindowMode.EXCLUSIVE) {
            return Decision.block(EXCLUSIVE_REASON);
        }
        if (pack == Pack.INACTIVE) {
            return Decision.block(PACK_REASON);
        }
        if (pack == Pack.UNVERIFIABLE && window == WindowMode.UNVERIFIABLE) {
            return Decision.warn(PACK_UNVERIFIABLE + "; " + WINDOW_UNVERIFIABLE);
        }
        if (pack == Pack.UNVERIFIABLE) {
            return Decision.warn(PACK_UNVERIFIABLE);
        }
        if (window == WindowMode.UNVERIFIABLE) {
            return Decision.warn(WINDOW_UNVERIFIABLE);
        }
        return Decision.allow();
    }

    private static Pack nativePack() {
        Handles h = handles();
        if (h.packInstance == null || h.packInUse == null) {
            return Pack.UNVERIFIABLE;
        }
        try {
            Object value = h.packInUse.invoke(h.packInstance);
            if (value instanceof Boolean inUse) {
                return inUse ? Pack.ACTIVE : Pack.INACTIVE;
            }
            return Pack.UNVERIFIABLE;
        } catch (Throwable throwable) {
            return Pack.UNVERIFIABLE;
        }
    }

    private static WindowMode nativeWindow() {
        long handle = glfwWindowHandle();
        if (handle == 0L) {
            return WindowMode.UNVERIFIABLE;
        }
        if (BorderlessWindow.isActive()) {
            return isGlfwExclusive(handle) ? WindowMode.EXCLUSIVE : WindowMode.SAFE;
        }
        Handles h = handles();
        if (h.fullscreenInstance != null && h.fullscreenMode != null) {
            try {
                String mode = nameOf(h.fullscreenMode.invoke(h.fullscreenInstance));
                if ("OFF".equals(mode)) {
                    return isGlfwExclusive(handle) ? WindowMode.EXCLUSIVE : WindowMode.SAFE;
                }
                if (mode != null) {
                    WindowMode cwbMode = fromType("BORDERLESS".equals(mode));
                    if (cwbMode != WindowMode.UNVERIFIABLE) {
                        return cwbMode;
                    }
                }
            } catch (Throwable ignored) {
                // Fall through to GLFW's direct monitor check.
            }
        }
        return isGlfwExclusive(handle) ? WindowMode.EXCLUSIVE : WindowMode.SAFE;
    }

    /**
     * The mode says whether the window is fullscreen; the type says how, and only the
     * type decides whether this is safe.
     * <p>
     * Read as a plain enum, {@code ON} looks like exclusive fullscreen and used to be
     * treated as one. It is not: Cubes Without Borders 3 sizes the window itself and
     * hands GLFW a null monitor for every one of its own types, so {@code ON} with
     * {@code windows:windowed} - the shipped default, and what this machine runs - is a
     * window with its border taken off and nothing more. Blocking it turned frame
     * generation off for anyone who presses F11 with the mod configured the ordinary
     * way: one warning at world join, and no generation for the rest of the session.
     * <p>
     * Two types do give the display away. {@code minecraft:default} does nothing at all
     * and leaves vanilla to call {@code glfwSetWindowMonitor} with a real monitor;
     * {@code windows:exclusive} sizes the window to exactly the monitor, which is what
     * Windows looks for before it takes composition away from the desktop. An id we do
     * not know is left to GLFW rather than guessed at.
     */
    private static WindowMode fromType(boolean borderlessMode) {
        Handles h = handles();
        Method reader = borderlessMode ? h.borderlessType : h.fullscreenType;
        if (h.configInstance == null || reader == null || h.typeId == null) {
            return WindowMode.UNVERIFIABLE;
        }
        String id;
        try {
            Object type = reader.invoke(h.configInstance);
            if (type == null) {
                return WindowMode.UNVERIFIABLE;
            }
            id = String.valueOf(h.typeId.invoke(type));
        } catch (Throwable throwable) {
            return WindowMode.UNVERIFIABLE;
        }
        return switch (id) {
            case "minecraft:default", "windows:exclusive" -> WindowMode.EXCLUSIVE;
            case "windows:windowed", "windows:borderless",
                 "linux:borderless", "macos:borderless" -> WindowMode.SAFE;
            default -> glfwExclusive() ? WindowMode.EXCLUSIVE : WindowMode.UNVERIFIABLE;
        };
    }

    private static String nameOf(Object value) {
        if (value == null) {
            return null;
        }
        return value instanceof Enum<?> enumerated ? enumerated.name() : String.valueOf(value);
    }

    private static long glfwWindowHandle() {
        try {
            Minecraft client = Minecraft.getInstance();
            if (client == null || client.getWindow() == null) {
                return 0L;
            }
            return client.getWindow().getWindow();
        } catch (Throwable throwable) {
            return 0L;
        }
    }

    private static boolean isGlfwExclusive(long window) {
        if (window == 0L) {
            return false;
        }
        try {
            long monitor = GLFW.glfwGetWindowMonitor(window);
            return monitor != 0L && monitor != -1L;
        } catch (Throwable throwable) {
            return false;
        }
    }

    /**
     * GLFW's definition of exclusive fullscreen: the window is on a monitor.
     * Borderless, including LSFGMine's built-in mode, is a windowed window
     * and returns 0.
     */
    private static boolean glfwExclusive() {
        return isGlfwExclusive(glfwWindowHandle());
    }

    private static Handles handles() {
        Handles current = handles;
        if (current.resolved) {
            return current;
        }
        Handles created = Handles.resolve();
        handles = created;
        return created;
    }

    interface PackProbe {
        Pack get();
    }

    interface WindowProbe {
        WindowMode get();
    }

    private record Handles(
            boolean resolved,
            Object packInstance,
            Method packInUse,
            Object fullscreenInstance,
            Method fullscreenMode,
            Object configInstance,
            Method fullscreenType,
            Method borderlessType,
            Method typeId
    ) {
        static Handles unresolved() {
            return new Handles(false, null, null, null, null, null, null, null, null);
        }

        static Handles resolve() {
            Object pack = null;
            Method packInUse = null;
            try {
                Class<?> api = Class.forName("net.irisshaders.iris.api.v0.IrisApi");
                pack = api.getMethod("getInstance").invoke(null);
                packInUse = api.getMethod("isShaderPackInUse");
            } catch (Throwable throwable) {
                pack = null;
                packInUse = null;
            }
            Object fullscreen = null;
            Method fullscreenMode = null;
            try {
                Class<?> manager = Class.forName(
                        "dev.kir.cubeswithoutborders.client.FullscreenManager");
                fullscreen = manager.getMethod("getInstance").invoke(null);
                fullscreenMode = manager.getMethod("getFullscreenMode");
            } catch (Throwable throwable) {
                fullscreen = null;
                fullscreenMode = null;
            }
            Object config = null;
            Method fullscreenType = null;
            Method borderlessType = null;
            Method typeId = null;
            try {
                Class<?> settings = Class.forName(
                        "dev.kir.cubeswithoutborders.client.config.CubesWithoutBordersConfig");
                config = settings.getMethod("getInstance").invoke(null);
                fullscreenType = settings.getMethod("getFullscreenType");
                borderlessType = settings.getMethod("getBorderlessFullscreenType");
                typeId = Class.forName("dev.kir.cubeswithoutborders.client.FullscreenType")
                        .getMethod("id");
            } catch (Throwable throwable) {
                config = null;
                fullscreenType = null;
                borderlessType = null;
                typeId = null;
            }
            return new Handles(true, pack, packInUse, fullscreen, fullscreenMode,
                    config, fullscreenType, borderlessType, typeId);
        }
    }
}