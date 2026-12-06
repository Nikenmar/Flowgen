/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.config;

import com.nikenmar.flowgen.backend.BackendAvailability;
import com.nikenmar.flowgen.backend.FrameGeneratorBackend;
import com.nikenmar.flowgen.present.Presentation;
import net.minecraft.network.chat.Component;

/**
 * Converts pure-Java backend/safety status records into localized Minecraft {@link Component}s.
 */
public final class FlowgenUiText {
    private FlowgenUiText() {
    }

    public static Component displayName(FrameGeneratorBackend backend) {
        String key = backend.displayNameKey();
        return key != null ? Component.translatable(key) : Component.literal(backend.displayName());
    }

    public static Component summary(BackendAvailability availability) {
        String key = availability.summaryKey();
        return key != null ? Component.translatable(key) : Component.literal(availability.summary());
    }

    public static Component detail(BackendAvailability availability) {
        String key = availability.detailKey();
        return key != null
                ? Component.translatable(key, availability.detailArgs())
                : Component.literal(availability.detail());
    }

    public static Component environmentReason() {
        String key = Presentation.environmentReasonKey();
        if (key != null) {
            return Component.translatable(key);
        }
        String reason = Presentation.environmentReason();
        return reason != null ? Component.literal(reason) : null;
    }
}
