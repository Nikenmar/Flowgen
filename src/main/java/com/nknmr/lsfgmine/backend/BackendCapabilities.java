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

import java.util.List;

/**
 * Declares what inputs, presentation model, multiplier range, and Vulkan extensions a
 * {@link FrameGeneratorBackend} requires.
 */
public record BackendCapabilities(
        InputKind inputKind,
        PresentationMode presentationMode,
        boolean supportsUiComposite,
        int minMultiplier,
        int maxMultiplier,
        List<String> requiredInstanceExtensions,
        List<String> requiredDeviceExtensions
) {
    /** Frame inputs needed by the generator. */
    public enum InputKind {
        /** Two sequential color frames (optical flow, e.g. LSFG 3.1). */
        COLOR_ONLY,
        /** Color plus depth buffer, motion vectors, and camera matrices (e.g. DLSS-G / FSR 3 / XeSS-FG). */
        COLOR_DEPTH_MOTION
    }

    /** How generated frames reach the display swapchain. */
    public enum PresentationMode {
        /** Backend writes generated images into caller-owned targets presented by {@code PresentThread}. */
        PRODUCER_IMAGES,
        /** Backend wraps or drives swapchain presentation directly (e.g. NVIDIA Streamline DLSS-G). */
        SWAPCHAIN_WRAPPING
    }

    public BackendCapabilities {
        requiredInstanceExtensions = List.copyOf(requiredInstanceExtensions);
        requiredDeviceExtensions = List.copyOf(requiredDeviceExtensions);
    }
}
