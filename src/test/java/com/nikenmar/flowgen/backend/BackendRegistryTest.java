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

import com.nikenmar.flowgen.backend.lsfg.LsfgBackend;
import com.nikenmar.flowgen.backend.mcflow.McFlowBackend;
import com.nikenmar.flowgen.vulkan.VkContext;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BackendRegistryTest {
    private static FrameGeneratorBackend stubBackend(String id, BackendCapabilities.InputKind inputKind) {
        return new FrameGeneratorBackend() {
            @Override
            public String id() {
                return id;
            }

            @Override
            public String displayName() {
                return id.toUpperCase();
            }

            @Override
            public BackendCapabilities capabilities() {
                return new BackendCapabilities(
                        inputKind,
                        BackendCapabilities.PresentationMode.PRODUCER_IMAGES,
                        true,
                        2,
                        4,
                        List.of(),
                        List.of());
            }

            @Override
            public BackendAvailability checkAvailability() {
                return BackendAvailability.ready("Ready", id);
            }

            @Override
            public BackendPipelines compile(VkContext context) {
                return null;
            }
        };
    }

    @Test
    void globalRegistryContainsMcFlowDefaultAndOptionalLsfg() {
        BackendRegistry registry = BackendRegistry.global();
        assertTrue(registry.find(McFlowBackend.ID).isPresent());
        assertTrue(registry.find(LsfgBackend.ID).isPresent());
        assertSame(McFlowBackend.INSTANCE, registry.resolve(McFlowBackend.ID));
        assertSame(LsfgBackend.INSTANCE, registry.resolve(LsfgBackend.ID));
        assertSame(McFlowBackend.INSTANCE, registry.resolve("unknown-backend"));
        assertSame(McFlowBackend.INSTANCE, registry.resolve(null));
        assertEquals(McFlowBackend.ID, registry.all().get(0).id());
        assertTrue(McFlowBackend.INSTANCE.checkAvailability().available());
        assertEquals(
                BackendCapabilities.InputKind.COLOR_ONLY,
                LsfgBackend.INSTANCE.capabilities().inputKind());
        assertEquals(
                BackendCapabilities.PresentationMode.PRODUCER_IMAGES,
                LsfgBackend.INSTANCE.capabilities().presentationMode());
    }

    @Test
    void multiBackendRegistryResolvesCaseInsensitivelyAndFallsBackToMcFlow() {
        FrameGeneratorBackend mcflow = stubBackend("mcflow", BackendCapabilities.InputKind.COLOR_ONLY);
        FrameGeneratorBackend dlssg = stubBackend("dlss-g", BackendCapabilities.InputKind.COLOR_DEPTH_MOTION);
        BackendRegistry registry = new BackendRegistry(List.of(dlssg, mcflow));

        assertEquals(2, registry.all().size());
        assertSame(dlssg, registry.resolve("DLSS-G"));
        assertSame(dlssg, registry.resolve("  dlss-g  "));
        assertSame(mcflow, registry.resolve("mcflow"));
        // Unknown id falls back to DEFAULT_ID ("mcflow") even when registered second.
        assertSame(mcflow, registry.resolve("fsr3"));
        assertFalse(registry.find("fsr3").isPresent());
    }

    @Test
    void rejectsEmptyRegistry() {
        assertThrows(IllegalArgumentException.class, () -> new BackendRegistry(List.of()));
    }
}
