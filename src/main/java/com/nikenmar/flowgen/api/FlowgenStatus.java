/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.api;

import com.nikenmar.flowgen.present.Presentation;

/**
 * What this mod is doing with the screen, for other mods to read.
 * <p>
 * This is the stable surface of the mod: callers may hold a method reference across
 * versions, so nothing here moves without a deprecation. Everything is a plain static
 * read, safe from any thread, and none of it drains anything - the debug line's counter
 * and this rate are separate by design, so a mod showing figures here can never take the
 * debug line's frames away from it, or the other way round.
 * <p>
 * The intended reader is an overlay that draws its own frame rate line: {@link #isGenerating()}
 * says whether the generated frames are being made at all, and {@link #shownFramesPerSecond()}
 * says whether they are reaching the screen. Those two are different questions whenever
 * the engagement policy stands the generation down, and the difference is the fault
 * reporting itself. {@link #backend()} says which backend makes them.
 */
public final class FlowgenStatus {
    private FlowgenStatus() {
    }

    /**
     * The frames this mod actually put on the screen over its last completed one-second
     * window, or zero when nothing was presented.
     * <p>
     * Measured, not derived from the multiplier: if the extra frames are not arriving,
     * this says so. Zero also covers the mod being absent from the pipeline entirely -
     * stood down, disengaged, or having failed to start - where a fabricated number would
     * read as the feature working at some rate or other.
     */
    public static int shownFramesPerSecond() {
        return Presentation.shownFramesPerSecond();
    }

    /**
     * Whether the interpolation is currently producing frames beyond the ones the game
     * drew.
     * <p>
     * False does not mean the mod is inert: while engaged but stood down it still takes
     * over presentation and passes the game's own frames through, which is why the shown
     * rate can read the game's frame rate with this answering false.
     */
    public static boolean isGenerating() {
        return Presentation.isGenerating();
    }

    /**
     * Which backend makes the generated frames: {@code "mcflow"} for the built-in MCFlow
     * model, {@code "lsfg"} for Lossless Scaling's, or null while no backend is running -
     * nothing presented, stood down, or its pipelines failed to build.
     * <p>
     * The ids are stable. A backend added later gets an id of its own, so a reader should
     * treat an id it does not know as some other backend, not as either of these.
     */
    public static String backend() {
        return Presentation.backendId();
    }
}
