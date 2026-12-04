/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.backend;

/**
 * Snapshot of whether a frame-generation backend is usable on the current machine, suitable
 * for both runtime gating and settings UI status display.
 */
public record BackendAvailability(boolean available, String summary, String detail) {
    public static BackendAvailability ready(String summary, String detail) {
        return new BackendAvailability(true, summary, detail);
    }

    public static BackendAvailability unavailable(String summary, String detail) {
        return new BackendAvailability(false, summary, detail);
    }
}
