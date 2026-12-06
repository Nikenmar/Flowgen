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

import com.nikenmar.flowgen.vulkan.VkContext;

/**
 * Service-provider interface for a frame-generation engine (LSFG 3.1 today; DLSS-G, FSR 3,
 * XeSS-FG in future stages).
 */
public interface FrameGeneratorBackend {
    /** Stable config identifier (for example {@code "lsfg"} or {@code "dlss-g"}). */
    String id();

    /** Human-readable name for logs and fallbacks. */
    String displayName();

    /** Optional translation key for localized UI display, or {@code null} to use {@link #displayName()}. */
    default String displayNameKey() {
        return null;
    }

    /** Compact label for narrow UI controls (defaults to {@link #displayName()}). */
    default String shortName() {
        return displayName();
    }

    BackendCapabilities capabilities();

    /** Checks whether the required runtime files/hardware for this backend are present. */
    BackendAvailability checkAvailability();

    /**
     * Compiles device-level pipelines/SDK resources for this backend, or returns {@code null}
     * if unavailable.
     */
    BackendPipelines compile(VkContext context);
}
