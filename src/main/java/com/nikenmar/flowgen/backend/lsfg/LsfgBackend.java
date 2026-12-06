/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.backend.lsfg;

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.backend.BackendAvailability;
import com.nikenmar.flowgen.backend.BackendCapabilities;
import com.nikenmar.flowgen.backend.BackendPipelines;
import com.nikenmar.flowgen.backend.FrameGeneratorBackend;
import com.nikenmar.flowgen.config.LosslessLocator;
import com.nikenmar.flowgen.config.FlowgenConfig;
import com.nikenmar.flowgen.lsfg.LsfgPipelines;
import com.nikenmar.flowgen.vulkan.VkContext;

import java.nio.file.Path;
import java.util.List;

/**
 * Lossless Scaling Frame Generation (LSFG 3.1) backend implemented over optical-flow compute
 * shaders extracted from the user's local {@code Lossless.dll}.
 */
public final class LsfgBackend implements FrameGeneratorBackend {
    public static final String ID = "lsfg";
    public static final LsfgBackend INSTANCE = new LsfgBackend();

    private static final BackendCapabilities CAPABILITIES = new BackendCapabilities(
            BackendCapabilities.InputKind.COLOR_ONLY,
            BackendCapabilities.PresentationMode.PRODUCER_IMAGES,
            true,
            FlowgenConfig.MIN_MULTIPLIER,
            FlowgenConfig.MAX_MULTIPLIER,
            List.of(),
            List.of()
    );

    private LsfgBackend() {
    }

    @Override
    public String id() {
        return ID;
    }

    @Override
    public String displayName() {
        return "Lossless Scaling (LSFG 3.1)";
    }

    @Override
    public String shortName() {
        return "LSFG 3.1";
    }

    @Override
    public BackendCapabilities capabilities() {
        return CAPABILITIES;
    }

    @Override
    public BackendAvailability checkAvailability() {
        Path dll = LosslessLocator.find();
        if (dll != null) {
            return BackendAvailability.readyLocalized(
                    "flowgen.backend.status.found", "Found",
                    null, dll.toString()
            );
        }
        return BackendAvailability.unavailableLocalized(
                "flowgen.backend.status.not_found", "Not found",
                "flowgen.backend.lsfg.missing_detail",
                "Lossless.dll not found. Click \"Configure path!\" or place Lossless.dll in .minecraft/flowgen/"
        );
    }

    @Override
    public BackendPipelines compile(VkContext context) {
        Path dll = LosslessLocator.find();
        if (dll == null) {
            Flowgen.LOGGER.info("Lossless Scaling was not found; frames are presented one for one");
            return null;
        }
        boolean performance = FlowgenConfig.performance();
        boolean configuredHdr = FlowgenConfig.hdr();
        if (configuredHdr) {
            // InteropBuffer, FrameImage and CompositePass are 8-bit RGBA8; passing hdr=true
            // would patch the generate shader to rgba16f against an RGBA8 storage image.
            Flowgen.LOGGER.warn(
                    "hdr=true is configured, but the OpenGL capture transport is 8-bit RGBA8; "
                            + "compiling frame generation in 8-bit SDR mode");
        }
        try {
            LsfgPipelines pipelines = LsfgPipelines.create(context, dll, performance, false);
            return new LsfgBackendPipelines(context, pipelines, dll, performance, configuredHdr);
        } catch (Throwable throwable) {
            Flowgen.LOGGER.error("Could not compile the frame generation passes", throwable);
            return null;
        }
    }
}
