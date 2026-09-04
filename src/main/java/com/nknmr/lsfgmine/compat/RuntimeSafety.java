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
 * Iris and Cubes Without Borders being installed only proves the jars resolved.
 * Generation is only clean with a shader pack actually running, and exclusive
 * fullscreen re-partitions the card's memory budget until the picture decays
 * and looks like a fault here. Both are live settings, so the answers are
 * re-read every frame and never written into {@code Presentation.unavailable}.
 * <p>
 * Neither ally is on the compile classpath. The handles are cached; the
 * returned state is not. A missing method is unverifiable, not "inactive":
 * standing down because our reflection missed a renamed {@code v0} method
 * would disable a working install, which is worse than a warning.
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
    static final String EXCLUSIVE_REASON = "Use Cubes Without Borders: Borderless";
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
        Handles h = handles();
        if (h.fullscreenInstance != null && h.fullscreenMode != null) {
            try {
                Object mode = h.fullscreenMode.invoke(h.fullscreenInstance);
                if (mode != null) {
                    String name = mode instanceof Enum<?> enumerated
                            ? enumerated.name()
                            : String.valueOf(mode);
                    if ("ON".equals(name)) {
                        return WindowMode.EXCLUSIVE;
                    }
                    if ("BORDERLESS".equals(name) || "OFF".equals(name)) {
                        return WindowMode.SAFE;
                    }
                }
                return WindowMode.UNVERIFIABLE;
            } catch (Throwable throwable) {
                // Fall through to GLFW. A ClassCastException here is the mixin
                // not applying; that is unverifiable CWB, not "CWB absent".
            }
        }
        return glfwExclusive() ? WindowMode.EXCLUSIVE : WindowMode.UNVERIFIABLE;
    }

    /**
     * GLFW's definition of exclusive fullscreen: the window is on a monitor.
     * Borderless, including CWB's default Windows type, is a windowed window
     * and returns 0. Not used when CWB already answered BORDERLESS, because
     * one configurable CWB type calls glfwSetWindowMonitor with a real monitor
     * and then patches Win32 styles — standing down there is a false positive.
     */
    private static boolean glfwExclusive() {
        try {
            Minecraft client = Minecraft.getInstance();
            if (client == null || client.getWindow() == null) {
                return false;
            }
            long window = client.getWindow().getWindow();
            if (window == 0L) {
                return false;
            }
            long monitor = GLFW.glfwGetWindowMonitor(window);
            return monitor != 0L && monitor != -1L;
        } catch (Throwable throwable) {
            return false;
        }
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
            Method fullscreenMode
    ) {
        static Handles unresolved() {
            return new Handles(false, null, null, null, null);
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
            return new Handles(true, pack, packInUse, fullscreen, fullscreenMode);
        }
    }
}