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
import com.nknmr.lsfgmine.vulkan.VkContext;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkFormatProperties;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_R16G16B16A16_SFLOAT;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_R32G32B32A32_SFLOAT;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_R32G32_SFLOAT;
import static org.lwjgl.vulkan.VK10.vkGetPhysicalDeviceFormatProperties;

/**
 * Compiled specialized Vulkan 1.2 compute pipelines and resident weight buffer for {@code MCFlowNet}.
 * <p>
 * Compiles one specialized shader per unique {@code (inVecs, outVecs, stencil)} shape so every
 * convolution accumulator lives in GPU registers with zero local-memory spilling.
 */
final class McFlowPipelines implements AutoCloseable {
    private static final int LEVELS = 5;
    private static final int SSBO = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    private static final int UBO = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    private static final int SAMPLER = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    private static final int IMAGE = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

    private final VkContext context;
    private final McfwModelLoader.ModelConfig config;
    private final McfwModelLoader.WeightTable weights;
    private final McFlowWeightBuffer weightBuffer;
    private final boolean fp16;
    private final boolean flow32f;
    private final String variant;
    private final int flow2Format;
    private final int flow4Format;

    private final List<McFlowPipeline> all = new ArrayList<>();
    private final McFlowPipeline inputPrep;
    private final McFlowPipeline[] encS2 = new McFlowPipeline[LEVELS];
    private final McFlowPipeline[] encS1 = new McFlowPipeline[LEVELS];
    private final McFlowPipeline[] decProj = new McFlowPipeline[LEVELS];
    private final McFlowPipeline[] decBlock = new McFlowPipeline[LEVELS];
    private final McFlowPipeline[] decHead = new McFlowPipeline[LEVELS];
    private final McFlowPipeline[] gateCues = new McFlowPipeline[LEVELS];
    private final McFlowPipeline gateConv1;
    private final McFlowPipeline[] gateSelect = new McFlowPipeline[LEVELS];
    private final McFlowPipeline fbConsistency;
    private final McFlowPipeline refinerPrepProj;
    private final McFlowPipeline refinerBlock;
    private final McFlowPipeline refinerHead;
    private final Map<Integer, McFlowPipeline> fullResSynthByCount = new HashMap<>();

    private McFlowPipelines(
            VkContext context,
            McfwModelLoader.McfwModel model,
            McfwModelLoader.PackedWeights packed,
            boolean fp16,
            boolean flow32f
    ) {
        this.context = context;
        this.config = model.config();
        this.weights = packed.table();
        this.fp16 = fp16;
        this.flow32f = flow32f;
        this.variant = (fp16 ? "fp16" : "fp32") + "_" + (flow32f ? "f32" : "f16");
        this.flow2Format = flow32f ? VK_FORMAT_R32G32_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;
        this.flow4Format = flow32f ? VK_FORMAT_R32G32B32A32_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;

        Map<String, McFlowPipeline> dedup = new HashMap<>();
        McFlowWeightBuffer uploaded = null;
        try {
            uploaded = McFlowWeightBuffer.upload(context, packed);
            this.weightBuffer = uploaded;

            this.inputPrep = add(McFlowPipeline.create(
                    context, "mcflow_v3_input_prep_" + variant, "input_prep.comp",
                    McFlowShaders.inputPrep(fp16, flow32f),
                    new int[]{SAMPLER, IMAGE, IMAGE},
                    4 * Integer.BYTES));

            for (int l = 0; l < LEVELS; l++) {
                int inVecs = (l == 0) ? 1 : config.encVecs(l - 1);
                int outVecs = config.encVecs(l);
                String s2Key = "mcflow_v5_s2_" + inVecs + "_" + outVecs + "_" + variant;
                this.encS2[l] = dedup.computeIfAbsent(s2Key, k -> add(McFlowPipeline.create(
                        context, k, "conv3x3_s2_" + inVecs + "x" + outVecs + ".comp",
                        McFlowShaders.conv3x3S2Act(fp16, flow32f, inVecs, outVecs),
                        new int[]{SSBO, IMAGE, IMAGE},
                        6 * Integer.BYTES)));

                String s1Key = "mcflow_v3_s1_" + outVecs + "_nb_" + variant;
                this.encS1[l] = dedup.computeIfAbsent(s1Key, k -> add(McFlowPipeline.create(
                        context, k, "conv3x3_s1_" + outVecs + ".comp",
                        McFlowShaders.conv3x3S1Act(fp16, flow32f, outVecs, false),
                        new int[]{SSBO, IMAGE, IMAGE},
                        6 * Integer.BYTES)));
            }

            if (config.usePriorGate()) {
                String gConvKey = "mcflow_v3_s1_2_nb_" + variant;
                this.gateConv1 = dedup.computeIfAbsent(gConvKey, k -> add(McFlowPipeline.create(
                        context, k, "conv3x3_s1_2.comp",
                        McFlowShaders.conv3x3S1Act(fp16, flow32f, 2, false),
                        new int[]{SSBO, IMAGE, IMAGE},
                        6 * Integer.BYTES)));
                for (int l = 1; l < LEVELS; l++) {
                    final int level = l;
                    int encV = config.encVecs(level);
                    boolean coarsest = (level == LEVELS - 1);
                    String cueKey = "mcflow_v4_gate_cues_" + (coarsest ? "k2" : "k3") + "_" + encV + "_" + variant;
                    this.gateCues[level] = dedup.computeIfAbsent(cueKey, k -> add(McFlowPipeline.create(
                            context, k, "prior_cues_l" + level + ".comp",
                            McFlowShaders.priorCues(fp16, flow32f, level, encV),
                            new int[]{UBO, IMAGE, SAMPLER, SAMPLER, IMAGE},
                            4 * Integer.BYTES)));

                    String selKey = "mcflow_v4_gate_sel_" + (coarsest ? "k2" : "k3") + "_" + variant;
                    this.gateSelect[level] = dedup.computeIfAbsent(selKey, k -> add(McFlowPipeline.create(
                            context, k, "prior_select_l" + level + ".comp",
                            McFlowShaders.priorSelect(fp16, flow32f, level),
                            new int[]{SSBO, UBO, IMAGE, SAMPLER, IMAGE},
                            5 * Integer.BYTES)));
                }
            } else {
                this.gateConv1 = null;
            }

            for (int l = 0; l < LEVELS; l++) {
                final int level = l;
                int encV = config.encVecs(level);
                int decV = config.decVecs(level);
                int corrMode = (level == 0) ? 0 : (level == LEVELS - 1 ? 2 : 1);
                boolean gated = config.usePriorGate() && level > 0;
                String projKey = (gated ? "mcflow_v5_proj_g_l" : "mcflow_v5_proj_l")
                        + level + "_" + encV + "_" + decV + "_c" + corrMode + "_" + variant;
                this.decProj[level] = dedup.computeIfAbsent(projKey, k -> add(McFlowPipeline.create(
                        context, k, "level_corr_proj_l" + level + ".comp",
                        McFlowShaders.levelCorrProj(fp16, flow32f, level, encV, decV, corrMode, gated),
                        new int[]{SSBO, UBO, IMAGE, SAMPLER, SAMPLER, SAMPLER, SAMPLER, IMAGE, IMAGE},
                        5 * Integer.BYTES)));

                String blkKey = "mcflow_v3_s1_" + decV + "_beta_" + variant;
                this.decBlock[l] = dedup.computeIfAbsent(blkKey, k -> add(McFlowPipeline.create(
                        context, k, "res_conv3x3_" + decV + ".comp",
                        McFlowShaders.conv3x3S1Act(fp16, flow32f, decV, true),
                        new int[]{SSBO, IMAGE, IMAGE},
                        6 * Integer.BYTES)));

                boolean hasCtx = l > 0;
                String headKey = "mcflow_v5_head_" + decV + "_" + (hasCtx ? "ctx" : "noctx") + "_" + variant;
                this.decHead[l] = dedup.computeIfAbsent(headKey, k -> add(McFlowPipeline.create(
                        context, k, "flow_ctx_head_" + decV + ".comp",
                        McFlowShaders.flowCtxHead(fp16, flow32f, decV, hasCtx),
                        new int[]{SSBO, IMAGE, IMAGE, IMAGE, IMAGE},
                        7 * Integer.BYTES)));
            }

            this.fbConsistency = add(McFlowPipeline.create(
                    context, "mcflow_v3_fb_consistency_" + variant, "fb_consistency.comp",
                    McFlowShaders.fbConsistency(fp16, flow32f),
                    new int[]{UBO, IMAGE, IMAGE, SAMPLER, SAMPLER, IMAGE, IMAGE},
                    2 * Integer.BYTES));

            int enc1V = config.encVecs(0);
            int refV = config.refinerVecs();
            this.refinerPrepProj = add(McFlowPipeline.create(
                    context, "mcflow_v5_ref_prep_" + enc1V + "_" + refV + "_" + variant,
                    "refiner_prep_proj.comp",
                    McFlowShaders.refinerPrepProj(fp16, flow32f, enc1V, refV),
                    new int[]{SSBO, SAMPLER, SAMPLER, SAMPLER, SAMPLER, SAMPLER, SAMPLER, SAMPLER, IMAGE, IMAGE},
                    5 * Integer.BYTES));

            String refBlkKey = "mcflow_v3_s1_" + refV + "_beta_" + variant;
            this.refinerBlock = dedup.computeIfAbsent(refBlkKey, k -> add(McFlowPipeline.create(
                    context, k, "res_conv3x3_" + refV + ".comp",
                    McFlowShaders.conv3x3S1Act(fp16, flow32f, refV, true),
                    new int[]{SSBO, IMAGE, IMAGE},
                    6 * Integer.BYTES)));

            this.refinerHead = add(McFlowPipeline.create(
                    context, "mcflow_v5_ref_head_" + refV + "_" + variant, "refiner_head.comp",
                    McFlowShaders.refinerHead(fp16, flow32f, refV),
                    new int[]{SSBO, IMAGE, IMAGE, IMAGE, IMAGE},
                    7 * Integer.BYTES));
        } catch (RuntimeException exception) {
            closeAll();
            if (uploaded != null) {
                uploaded.close();
            }
            throw exception;
        }
    }

    static McFlowPipelines create(VkContext context, Path externalModelPath) throws IOException {
        McfwModelLoader.McfwModel model = externalModelPath != null
                ? McfwModelLoader.loadFile(externalModelPath)
                : McfwModelLoader.loadBundled();
        boolean fp16 = context.float16();
        boolean flow32f = supportsLinearStorageFormat(context, VK_FORMAT_R32G32_SFLOAT)
                && supportsLinearStorageFormat(context, VK_FORMAT_R32G32B32A32_SFLOAT);
        McfwModelLoader.PackedWeights packed = McfwModelLoader.packWeights(model, fp16);
        McFlowPipelines compiled = new McFlowPipelines(context, model, packed, fp16, flow32f);
        LSFGMine.LOGGER.info(
                "MCFlow: {} specialized compute passes compiled for '{}' ({} params, {} KiB {}, {}, flow={}, source={})",
                compiled.all.size(),
                model.modelName(),
                model.totalParams(),
                (compiled.weightBuffer.sizeBytes() + 1023L) / 1024L,
                fp16 ? "fp16" : "fp32",
                compiled.weightBuffer.deviceLocal() ? "DEVICE_LOCAL" : "HOST_VISIBLE",
                flow32f ? "RG32F/RGBA32F" : "RGBA16F",
                externalModelPath != null ? externalModelPath : "bundled"
        );
        return compiled;
    }

    private static boolean supportsLinearStorageFormat(VkContext context, int format) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkFormatProperties props = VkFormatProperties.calloc(stack);
            vkGetPhysicalDeviceFormatProperties(context.physicalDevice(), format, props);
            int required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
                    | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
            return (props.optimalTilingFeatures() & required) == required;
        }
    }

    private McFlowPipeline add(McFlowPipeline pipeline) {
        all.add(pipeline);
        return pipeline;
    }

    McfwModelLoader.ModelConfig config() {
        return config;
    }

    McfwModelLoader.WeightTable weights() {
        return weights;
    }

    McFlowWeightBuffer weightBuffer() {
        return weightBuffer;
    }

    boolean fp16() {
        return fp16;
    }

    int flow2Format() {
        return flow2Format;
    }

    int flow4Format() {
        return flow4Format;
    }

    McFlowPipeline inputPrep() {
        return inputPrep;
    }

    McFlowPipeline encS2(int level) {
        return encS2[level];
    }

    McFlowPipeline encS1(int level) {
        return encS1[level];
    }

    McFlowPipeline decProj(int level) {
        return decProj[level];
    }

    McFlowPipeline decBlock(int level) {
        return decBlock[level];
    }

    McFlowPipeline decHead(int level) {
        return decHead[level];
    }

    McFlowPipeline gateCues(int level) {
        return gateCues[level];
    }

    McFlowPipeline gateConv1() {
        return gateConv1;
    }

    McFlowPipeline gateSelect(int level) {
        return gateSelect[level];
    }

    McFlowPipeline fbConsistency() {
        return fbConsistency;
    }

    McFlowPipeline refinerPrepProj() {
        return refinerPrepProj;
    }

    McFlowPipeline refinerBlock() {
        return refinerBlock;
    }

    McFlowPipeline refinerHead() {
        return refinerHead;
    }

    McFlowPipeline fullResSynth(int outputCount) {
        int count = Math.max(1, outputCount);
        return fullResSynthByCount.computeIfAbsent(count, c -> {
            int[] bindings = new int[4 + 3 * c];
            bindings[0] = SAMPLER; // src0Tex
            bindings[1] = SAMPLER; // src1Tex
            bindings[2] = IMAGE;   // realFrame
            bindings[3] = IMAGE;   // realWorld
            for (int i = 0; i < c; i++) {
                bindings[4 + i] = SAMPLER;         // flowTTex[i]
                bindings[4 + c + i] = SAMPLER;     // maskResTex[i]
                bindings[4 + 2 * c + i] = IMAGE;   // outImg[i]
            }
            return add(McFlowPipeline.create(
                    context, "mcflow_v5_fullres_synth_c" + c + "_" + variant,
                    "fullres_synth_c" + c + ".comp",
                    McFlowShaders.fullResSynth(fp16, flow32f, c),
                    bindings,
                    3 * Integer.BYTES));
        });
    }

    private void closeAll() {
        fullResSynthByCount.clear();
        for (McFlowPipeline p : all) {
            p.close();
        }
        all.clear();
    }

    @Override
    public void close() {
        closeAll();
        weightBuffer.close();
    }
}
