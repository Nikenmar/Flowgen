/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.backend;

/**
 * Parameters describing which output image should be blitted to the swapchain for one step
 * inside a present batch.
 */
public record OutputSelection(
        int step,
        int totalSteps,
        int outputSlot,
        boolean interpolate,
        boolean realOnly,
        boolean maskOnly,
        int rawDiagnostic,
        int generatedDiagnostic,
        int probeDiagnostic
) {
}
