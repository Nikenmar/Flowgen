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

import com.nknmr.lsfgmine.LSFGMine;

import java.lang.reflect.Field;
import java.lang.reflect.Method;

/**
 * How far through its fade the menu blur currently is, from zero to one.
 *
 * <p>The composite needs this because nothing in the picture carries it. A blurred world and
 * a tinted world differ in frequency and the estimate reads brightness, so the one number
 * that decides how much of a frame may be reconstructed over has to be told rather than
 * measured. Without it the answer can only be on or off, and the step between them is a
 * visible one.
 *
 * <p>Read from Blur+ by reflection rather than compiled against it: this mod has to load and
 * work with Blur+ absent, with a different Blur+ version, and with a fork that renamed
 * things. Every failure resolves to {@link Float#NaN}, which callers read as "no fade to
 * follow" and answer with a plain one whenever the blur ran at all - which is exactly the
 * behaviour this replaced, so a missing coefficient costs the smooth transition and nothing
 * else.
 *
 * <p>Resolved once. A reflective lookup that failed will fail the same way every frame, and
 * the frame it would fail on is one the mod is already busy with.
 */
public final class BlurStrength {

    private static boolean resolved;
    private static Object animation;
    private static Method currentValue;

    private BlurStrength() {
    }

    /**
     * Blur+'s fade coefficient, or {@link Float#NaN} when there is none to read.
     *
     * <p>Called on the render thread from inside the blur post-chain, which is the one moment
     * the value is certain to describe the frame being drawn rather than the one before it.
     */
    public static float current() {
        resolve();
        if (animation == null) {
            return Float.NaN;
        }
        try {
            return ((Number) currentValue.invoke(animation)).floatValue();
        } catch (ReflectiveOperationException | RuntimeException exception) {
            return Float.NaN;
        }
    }

    private static void resolve() {
        if (resolved) {
            return;
        }
        resolved = true;
        try {
            Class<?> blur = Class.forName("eu.midnightdust.blur.Blur");
            Field field = blur.getField("blurRadiusAnimation");
            animation = field.get(null);
            currentValue = animation.getClass().getMethod("getCurrentValue");
            currentValue.setAccessible(true);
            LSFGMine.LOGGER.info(
                    "Blur+ found: the composite will follow its fade instead of switching at "
                            + "the end of it");
        } catch (ReflectiveOperationException | RuntimeException exception) {
            // Not a fault. Vanilla's own menu blur has no animation to follow, and neither
            // does a Blur+ that moved this field; both get the plain answer.
            animation = null;
            currentValue = null;
        }
    }
}
