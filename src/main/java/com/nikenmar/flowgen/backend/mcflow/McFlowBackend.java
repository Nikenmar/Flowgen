/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.backend.mcflow;

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.backend.BackendAvailability;
import com.nikenmar.flowgen.backend.BackendCapabilities;
import com.nikenmar.flowgen.backend.BackendPipelines;
import com.nikenmar.flowgen.backend.FrameGeneratorBackend;
import com.nikenmar.flowgen.config.FlowgenConfig;
import com.nikenmar.flowgen.vulkan.VkContext;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;

/**
 * Built-in, open-source Vulkan FP16 neural frame interpolation backend ({@code MCFlow 1.1}).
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
            FlowgenConfig.MIN_MULTIPLIER,
            FlowgenConfig.MAX_MULTIPLIER,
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
        return "MCFlow 1.1 (Built-in AI)";
    }

    @Override
    public String displayNameKey() {
        return "flowgen.backend.mcflow.name";
    }

    @Override
    public String shortName() {
        return "MCFlow 1.1";
    }

    @Override
    public BackendCapabilities capabilities() {
        return CAPABILITIES;
    }

    @Override
    public BackendAvailability checkAvailability() {
        String custom = FlowgenConfig.mcflowModelPath();
        if (!custom.isEmpty()) {
            Path path = Paths.get(custom);
            if (Files.isRegularFile(path)) {
                return BackendAvailability.readyLocalized(
                        "flowgen.backend.status.ready", "Ready",
                        null, path.toString()
                );
            }
            return BackendAvailability.unavailableLocalized(
                    "flowgen.backend.status.model_missing", "Model missing",
                    "flowgen.backend.mcflow.custom_missing",
                    "Configured mcflow_model_path not found: " + path,
                    path.toString()
            );
        }
        if (McFlowBackend.class.getResource(McfwModelLoader.BUNDLED_RESOURCE) != null) {
            return BackendAvailability.readyLocalized(
                    "flowgen.backend.status.builtin", "Built-in",
                    "flowgen.backend.mcflow.builtin_detail", "MCFlow 1.1 (221 KiB FP16)"
            );
        }
        return BackendAvailability.unavailableLocalized(
                "flowgen.backend.status.model_missing", "Model missing",
                "flowgen.backend.mcflow.bundled_missing",
                "Bundled model resource missing: " + McfwModelLoader.BUNDLED_RESOURCE,
                McfwModelLoader.BUNDLED_RESOURCE
        );
    }

    @Override
    public BackendPipelines compile(VkContext context) {
        String custom = FlowgenConfig.mcflowModelPath();
        Path externalPath = null;
        if (!custom.isEmpty()) {
            externalPath = Paths.get(custom);
            if (!Files.isRegularFile(externalPath)) {
                Flowgen.LOGGER.error(
                        "MCFlow custom model file not found at '{}'; falling back to 1:1 presentation",
                        externalPath);
                return null;
            }
        }
        try {
            McFlowPipelines pipelines = McFlowPipelines.create(context, externalPath);
            return new McFlowBackendPipelines(pipelines, custom);
        } catch (Throwable throwable) {
            Flowgen.LOGGER.error("Could not compile MCFlow compute backend", throwable);
            return null;
        }
    }
}
