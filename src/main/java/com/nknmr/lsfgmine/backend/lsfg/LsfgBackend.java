/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.backend.lsfg;

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.backend.BackendAvailability;
import com.nknmr.lsfgmine.backend.BackendCapabilities;
import com.nknmr.lsfgmine.backend.BackendPipelines;
import com.nknmr.lsfgmine.backend.FrameGeneratorBackend;
import com.nknmr.lsfgmine.config.LosslessLocator;
import com.nknmr.lsfgmine.config.LsfgConfig;
import com.nknmr.lsfgmine.lsfg.LsfgPipelines;
import com.nknmr.lsfgmine.vulkan.VkContext;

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
            LsfgConfig.MIN_MULTIPLIER,
            LsfgConfig.MAX_MULTIPLIER,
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
            return BackendAvailability.ready("Found", dll.toString());
        }
        return BackendAvailability.unavailable(
                "Not found",
                "Install Lossless Scaling or set lossless_dll_path in config/lsfgmine.properties"
        );
    }

    @Override
    public BackendPipelines compile(VkContext context) {
        Path dll = LosslessLocator.find();
        if (dll == null) {
            LSFGMine.LOGGER.info("Lossless Scaling was not found; frames are presented one for one");
            return null;
        }
        boolean performance = LsfgConfig.performance();
        boolean configuredHdr = LsfgConfig.hdr();
        if (configuredHdr) {
            // InteropBuffer, FrameImage and CompositePass are 8-bit RGBA8; passing hdr=true
            // would patch the generate shader to rgba16f against an RGBA8 storage image.
            LSFGMine.LOGGER.warn(
                    "hdr=true is configured, but the OpenGL capture transport is 8-bit RGBA8; "
                            + "compiling frame generation in 8-bit SDR mode");
        }
        try {
            LsfgPipelines pipelines = LsfgPipelines.create(context, dll, performance, false);
            return new LsfgBackendPipelines(context, pipelines, performance, configuredHdr);
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.error("Could not compile the frame generation passes", throwable);
            return null;
        }
    }
}
