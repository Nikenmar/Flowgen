/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.backend.mcflow;

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.backend.BackendAvailability;
import com.nknmr.lsfgmine.backend.BackendCapabilities;
import com.nknmr.lsfgmine.backend.BackendPipelines;
import com.nknmr.lsfgmine.backend.FrameGeneratorBackend;
import com.nknmr.lsfgmine.config.LsfgConfig;
import com.nknmr.lsfgmine.vulkan.VkContext;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/**
 * Built-in, open-source Vulkan FP16 neural frame interpolation backend ({@code MCFlowNet v1}).
 * <p>
 * Runs purely on Vulkan 1.2 compute shaders with bundled FP16 weights (~221 KiB, zero external
 * DLLs), guided by an analytical Camera-Rotation Homography Prior and Temporal Residual Flow
 * History.
 */
public final class McFlowBackend implements FrameGeneratorBackend {
    public static final String ID = "mcflow";
    public static final McFlowBackend INSTANCE = new McFlowBackend();

    private static final BackendCapabilities CAPABILITIES = new BackendCapabilities(
            BackendCapabilities.InputKind.COLOR_ONLY,
            BackendCapabilities.PresentationMode.PRODUCER_IMAGES,
            true,
            LsfgConfig.MIN_MULTIPLIER,
            LsfgConfig.MAX_MULTIPLIER,
            List.of(),
            List.of()
    );

    private McFlowBackend() {
    }

    @Override
    public String id() {
        return ID;
    }

    @Override
    public String displayName() {
        return "MCFlow v1 (Built-in AI)";
    }

    @Override
    public String shortName() {
        return "MCFlow v1";
    }

    @Override
    public BackendCapabilities capabilities() {
        return CAPABILITIES;
    }

    @Override
    public BackendAvailability checkAvailability() {
        String custom = LsfgConfig.mcflowModelPath();
        if (!custom.isEmpty()) {
            Path path = Paths.get(custom);
            if (Files.isRegularFile(path)) {
                return BackendAvailability.ready("Ready", path.toString());
            }
            return BackendAvailability.unavailable(
                    "Model missing",
                    "Configured mcflow_model_path not found: " + path
            );
        }
        if (McFlowBackend.class.getResource(McfwModelLoader.BUNDLED_RESOURCE) != null) {
            return BackendAvailability.ready("Built-in", "mcflow_base_v1.mcfw (221 KiB FP16)");
        }
        return BackendAvailability.unavailable(
                "Model missing",
                "Bundled model resource missing: " + McfwModelLoader.BUNDLED_RESOURCE
        );
    }

    @Override
    public BackendPipelines compile(VkContext context) {
        String custom = LsfgConfig.mcflowModelPath();
        Path externalPath = null;
        if (!custom.isEmpty()) {
            externalPath = Paths.get(custom);
            if (!Files.isRegularFile(externalPath)) {
                LSFGMine.LOGGER.error(
                        "MCFlow custom model file not found at '{}'; falling back to 1:1 presentation",
                        externalPath);
                return null;
            }
        }
        try {
            McFlowPipelines pipelines = McFlowPipelines.create(context, externalPath);
            return new McFlowBackendPipelines(pipelines, custom);
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.error("Could not compile MCFlow compute backend", throwable);
            return null;
        }
    }
}
