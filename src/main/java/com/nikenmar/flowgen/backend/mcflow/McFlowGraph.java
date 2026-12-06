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

import com.nikenmar.flowgen.backend.FrameInputs;
import com.nikenmar.flowgen.lsfg.LsfgPass;
import com.nikenmar.flowgen.present.CameraRotationTracker;
import com.nikenmar.flowgen.vulkan.VkContext;
import com.nikenmar.flowgen.vulkan.VkImage2D;
import com.nikenmar.flowgen.vulkan.VkImage2DArray;
import com.nikenmar.flowgen.vulkan.VkImageArena;
import com.nikenmar.flowgen.vulkan.VkSampler;
import com.nikenmar.flowgen.vulkan.VkUtil;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDescriptorBufferInfo;
import org.lwjgl.vulkan.VkDescriptorImageInfo;
import org.lwjgl.vulkan.VkDescriptorPoolCreateInfo;
import org.lwjgl.vulkan.VkDescriptorPoolSize;
import org.lwjgl.vulkan.VkDescriptorSetAllocateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryBarrier;
import org.lwjgl.vulkan.VkMemoryRequirements;
import org.lwjgl.vulkan.VkWriteDescriptorSet;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.List;

import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_TRANSFER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_R16G16B16A16_SFLOAT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_GENERAL;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_BIND_POINT_COMPUTE;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TRANSFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_SHADER_STAGE_COMPUTE_BIT;
import static org.lwjgl.vulkan.VK10.VK_SHARING_MODE_EXCLUSIVE;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
import static org.lwjgl.vulkan.VK10.VK_WHOLE_SIZE;
import static org.lwjgl.vulkan.VK10.vkAllocateDescriptorSets;
import static org.lwjgl.vulkan.VK10.vkAllocateMemory;
import static org.lwjgl.vulkan.VK10.vkBindBufferMemory;
import static org.lwjgl.vulkan.VK10.vkCmdBindDescriptorSets;
import static org.lwjgl.vulkan.VK10.vkCmdBindPipeline;
import static org.lwjgl.vulkan.VK10.vkCmdDispatch;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;
import static org.lwjgl.vulkan.VK10.vkCmdPushConstants;
import static org.lwjgl.vulkan.VK10.vkCmdUpdateBuffer;
import static org.lwjgl.vulkan.VK10.vkCreateBuffer;
import static org.lwjgl.vulkan.VK10.vkCreateDescriptorPool;
import static org.lwjgl.vulkan.VK10.vkDestroyBuffer;
import static org.lwjgl.vulkan.VK10.vkDestroyDescriptorPool;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;
import static org.lwjgl.vulkan.VK10.vkGetBufferMemoryRequirements;

/**
 * Full {@code MCFlowNet} Vulkan compute execution graph with lockstep wave batching.
 * <p>
 * Highlights:
 * <ul>
 *   <li>Caches {@code SharedEncoder} 5-level feature pyramids across 2 parity slots matching
 *       {@code history[0..1]}; on consecutive frames only the newest real frame is encoded.</li>
 *   <li>Dispatches forward ({@code 0->1}) and backward ({@code 1->0}) {@code PairFlowEstimator}
 *       branches in lockstep waves across L5..L1 (cutting barriers from 40 to 20 and doubling SM
 *       saturation on coarse levels).</li>
 *   <li>Dispatches all generated frames ({@code PerTimeRefiner} + {@code FullResSynthesizer})
 *       in 6 lockstep waves regardless of multiplier (cutting 4x barriers from 15 to 6 and keeping
 *       all SMs saturated while reusing L1 decoder scratch for the first 2 frames).</li>
 *   <li>Updates per-frame camera-rotation homographies in-order via {@code vkCmdUpdateBuffer}
 *       into a device-local UBO, eliminating CPU/GPU races when 2 compute frames are in flight.</li>
 * </ul>
 */
final class McFlowGraph implements AutoCloseable {
    private static final int LEVELS = 5;
    /** Push-constant bits for fused full-resolution synthesis + HUD composite. */
    private static final int FLAG_HAS_GUI_ALPHA = 1;
    private static final int FLAG_RAW_ONLY = 2;
    private static final int FLAG_MASK_ONLY = 4;
    /** 7 vec4s: H01 rows 0..2, H10 rows 0..2, flags(hasPrevRes, 0, 0, 0). */
    private static final int FRAME_PARAMS_BYTES = 7 * 4 * Float.BYTES;

    private final VkContext context;
    private final McFlowPipelines pipelines;
    private final McfwModelLoader.ModelConfig config;
    private final McfwModelLoader.WeightTable wt;
    private final VkImageArena arena;
    private final List<VkImage2D> images2D = new ArrayList<>();
    private final List<VkImage2DArray> imagesArray = new ArrayList<>();
    private final VkSampler edgeSampler;
    private final long descriptorPool;
    private final long frameParamsBuffer;
    private final long frameParamsMemory;

    private final int sourceWidth;
    private final int sourceHeight;
    private final int flowWidth;
    private final int flowHeight;
    private final int[] levelW = new int[LEVELS];
    private final int[] levelH = new int[LEVELS];
    private final int generatedCount;

    // Key named images (all tracked in images2D / imagesArray for lifetime & clearing)
    private final VkImage2DArray imgFlow;
    private final VkImage2D[] encImgHalf = new VkImage2D[2];
    private final VkImage2DArray[][] encPyr = new VkImage2DArray[2][LEVELS];
    private final VkImage2DArray[][] decPingA = new VkImage2DArray[2][LEVELS]; // [dir][level]
    private final VkImage2DArray[][] decPingB = new VkImage2DArray[2][LEVELS]; // [dir][level]
    private final VkImage2D[][] decFlowInit = new VkImage2D[2][LEVELS];        // [dir][level]
    private final VkImage2D[][] decFlow = new VkImage2D[2][LEVELS];            // [dir][1..4]
    private final VkImage2DArray[][] decCtx = new VkImage2DArray[2][LEVELS];   // [dir][1..4]
    private final VkImage2D flow01;
    private final VkImage2D flow10;
    private final VkImage2D occMap;
    private final VkImage2D[] residualFlow = new VkImage2D[2];
    private final VkImage2DArray[] refPingA;
    private final VkImage2DArray[] refPingB;
    private final VkImage2D[] flowInitT;
    private final VkImage2D[] flowT;
    private final VkImage2D[] maskRes;

    // Pre-built descriptor sets
    private final long[] inputPrepSets = new long[2];
    private final long[][] encS2Sets = new long[2][LEVELS];
    private final long[][] encS1Sets = new long[2][LEVELS];
    private final long[][][] decProjSets = new long[2][2][LEVELS]; // [parity][dir][level]
    private final long[][][] gateCuesSets = new long[2][2][LEVELS]; // [parity][dir][level] (v2 only, l=1..4)
    private final long[][] gateConv1Sets = new long[2][LEVELS];      // [dir][level] (v2 only, l=1..4)
    private final long[][] gateSelectSets = new long[2][LEVELS];     // [dir][level] (v2 only, l=1..4)
    private final long[][] decB1Sets = new long[2][LEVELS];          // [dir][level]
    private final long[][] decB2Sets = new long[2][LEVELS];        // [dir][level]
    private final long[][] decHeadSets = new long[2][LEVELS];      // [dir][level]
    private final long[] fbConsistencySets = new long[2];          // [parity]
    private final long[][] refinerPrepSets;                        // [parity][g]
    private final long[][] refinerBlockSets;                       // [g][0: A->B, 1: B->A]
    private final long[] refinerHeadSets;                          // [g]
    private final long[][] fullResSynthSets = new long[2][2];      // [outputSlot][parity]

    // PresentThread-only temporal cache state
    private final int[] encodedFrameSeq = {-1, -1};
    private int lastFlowSequence = -1;

    McFlowGraph(
            VkContext context,
            McFlowPipelines pipelines,
            VkImage2D sourceA,
            VkImage2D sourceB,
            VkImage2D[] realFrames,
            List<VkImage2D[]> composedSlots,
            double effectiveFlowScale
    ) {
        this.context = context;
        this.pipelines = pipelines;
        this.config = pipelines.config();
        this.wt = pipelines.weights();
        this.sourceWidth = sourceA.width();
        this.sourceHeight = sourceA.height();
        this.generatedCount = composedSlots.get(0).length;

        int[] flowHw = resolveFlowHw(sourceHeight, sourceWidth, effectiveFlowScale);
        this.flowHeight = flowHw[0];
        this.flowWidth = flowHw[1];
        for (int i = 0; i < LEVELS; i++) {
            this.levelW[i] = flowWidth >> (i + 1);
            this.levelH[i] = flowHeight >> (i + 1);
        }

        this.arena = new VkImageArena(context);
        VkSampler createdSampler = null;
        long createdPool = 0L;
        long createdUbo = 0L;
        long createdUboMem = 0L;
        try {
            createdSampler = VkSampler.edge(context);
            this.edgeSampler = createdSampler;

            long[] uboAlloc = createDeviceLocalUbo(context, FRAME_PARAMS_BYTES);
            createdUbo = uboAlloc[0];
            createdUboMem = uboAlloc[1];
            this.frameParamsBuffer = createdUbo;
            this.frameParamsMemory = createdUboMem;

            int f2Fmt = pipelines.flow2Format();
            int f4Fmt = pipelines.flow4Format();

            // 1. Allocate working images
            this.imgFlow = imageArray(flowWidth, flowHeight, 1, VK_FORMAT_R16G16B16A16_SFLOAT);
            for (int s = 0; s < 2; s++) {
                this.encImgHalf[s] = image2D(levelW[0], levelH[0], VK_FORMAT_R16G16B16A16_SFLOAT);
                for (int l = 0; l < LEVELS; l++) {
                    this.encPyr[s][l] = imageArray(
                            levelW[l], levelH[l], config.encVecs(l), VK_FORMAT_R16G16B16A16_SFLOAT);
                }
            }

            // Dual-lane decoder scratch for lockstep 0->1 and 1->0 waves; L1 lanes also back
            // refiner frames 0 and 1 (reused sequentially after PairFlow completes).
            VkImage2D dummyFlow = image2D(4, 4, f2Fmt);
            VkImage2DArray dummyCtx = imageArray(4, 4, config.ctxVecs(), VK_FORMAT_R16G16B16A16_SFLOAT);
            for (int dir = 0; dir < 2; dir++) {
                for (int l = 0; l < LEVELS; l++) {
                    int layersA = Math.max(config.encVecs(l), config.decVecs(l));
                    int layersB = config.decVecs(l);
                    if (l == 0) {
                        layersA = Math.max(layersA, config.refinerVecs());
                        layersB = Math.max(layersB, config.refinerVecs());
                    }
                    this.decPingA[dir][l] = imageArray(
                            levelW[l], levelH[l], layersA, VK_FORMAT_R16G16B16A16_SFLOAT);
                    this.decPingB[dir][l] = imageArray(
                            levelW[l], levelH[l], layersB, VK_FORMAT_R16G16B16A16_SFLOAT);
                    this.decFlowInit[dir][l] = image2D(levelW[l], levelH[l], f2Fmt);
                    if (l > 0) {
                        this.decFlow[dir][l] = image2D(levelW[l], levelH[l], f2Fmt);
                        this.decCtx[dir][l] = imageArray(
                                levelW[l], levelH[l], config.ctxVecs(), VK_FORMAT_R16G16B16A16_SFLOAT);
                    } else {
                        this.decFlow[dir][0] = dummyFlow;
                        this.decCtx[dir][0] = dummyCtx;
                    }
                }
            }

            this.flow01 = image2D(levelW[0], levelH[0], f2Fmt);
            this.flow10 = image2D(levelW[0], levelH[0], f2Fmt);
            this.occMap = image2D(levelW[0], levelH[0], VK_FORMAT_R16G16B16A16_SFLOAT);
            this.residualFlow[0] = image2D(levelW[0], levelH[0], f2Fmt);
            this.residualFlow[1] = image2D(levelW[0], levelH[0], f2Fmt);

            this.refPingA = new VkImage2DArray[generatedCount];
            this.refPingB = new VkImage2DArray[generatedCount];
            this.flowInitT = new VkImage2D[generatedCount];
            this.flowT = new VkImage2D[generatedCount];
            this.maskRes = new VkImage2D[generatedCount];
            for (int g = 0; g < generatedCount; g++) {
                if (g < 2) {
                    this.refPingA[g] = decPingA[g][0];
                    this.refPingB[g] = decPingB[g][0];
                } else {
                    this.refPingA[g] = imageArray(
                            levelW[0], levelH[0], config.refinerVecs(), VK_FORMAT_R16G16B16A16_SFLOAT);
                    this.refPingB[g] = imageArray(
                            levelW[0], levelH[0], config.refinerVecs(), VK_FORMAT_R16G16B16A16_SFLOAT);
                }
                this.flowInitT[g] = image2D(levelW[0], levelH[0], f4Fmt);
                this.flowT[g] = image2D(levelW[0], levelH[0], f4Fmt);
                this.maskRes[g] = image2D(levelW[0], levelH[0], VK_FORMAT_R16G16B16A16_SFLOAT);
            }

            // 2. Create descriptor pool with generous headroom
            int maxSets = 160 + 8 * Math.max(1, generatedCount);
            createdPool = createDescriptorPool(context, maxSets);
            this.descriptorPool = createdPool;

            // 3. Allocate & write all descriptor sets once
            VkImage2D[] sources = {sourceA, sourceB};
            long weightBuf = pipelines.weightBuffer().handle();
            long sampler = edgeSampler.handle();

            for (int s = 0; s < 2; s++) {
                inputPrepSets[s] = allocSet(pipelines.inputPrep());
                updateSet(inputPrepSets[s], new DescWrite[]{
                        DescWrite.sampler(0, sources[s].view(), sampler),
                        DescWrite.image(1, imgFlow.view()),
                        DescWrite.image(2, encImgHalf[s].view())
                });

                for (int l = 0; l < LEVELS; l++) {
                    long inView = (l == 0) ? imgFlow.view() : encPyr[s][l - 1].view();
                    encS2Sets[s][l] = allocSet(pipelines.encS2(l));
                    updateSet(encS2Sets[s][l], new DescWrite[]{
                            DescWrite.ssbo(0, weightBuf),
                            DescWrite.image(1, inView),
                            DescWrite.image(2, decPingA[0][l].view())
                    });

                    encS1Sets[s][l] = allocSet(pipelines.encS1(l));
                    updateSet(encS1Sets[s][l], new DescWrite[]{
                            DescWrite.ssbo(0, weightBuf),
                            DescWrite.image(1, decPingA[0][l].view()),
                            DescWrite.image(2, encPyr[s][l].view())
                    });
                }
            }

            for (int parity = 0; parity < 2; parity++) {
                int curr = parity;
                int prev = parity ^ 1;
                for (int dir = 0; dir < 2; dir++) {
                    int slotA = (dir == 0) ? prev : curr;
                    int slotB = (dir == 0) ? curr : prev;
                    for (int l = 0; l < LEVELS; l++) {
                        long prevFlowView = (l < LEVELS - 1) ? decFlow[dir][l + 1].view() : dummyFlow.view();
                        long prevCtxView = (l < LEVELS - 1) ? decCtx[dir][l + 1].view() : dummyCtx.view();
                        long prevResView = (l == LEVELS - 1) ? residualFlow[prev].view() : dummyFlow.view();
                        boolean gated = config.usePriorGate() && l > 0;
                        if (gated) {
                            gateCuesSets[parity][dir][l] = allocSet(pipelines.gateCues(l));
                            updateSet(gateCuesSets[parity][dir][l], new DescWrite[]{
                                    DescWrite.ubo(0, frameParamsBuffer),
                                    DescWrite.image(1, encPyr[slotA][l].view()),
                                    DescWrite.sampler(2, encPyr[slotB][l].view(), sampler),
                                    DescWrite.sampler(3, prevFlowView, sampler),
                                    DescWrite.image(4, decPingA[dir][l].view())
                            });
                        }
                        decProjSets[parity][dir][l] = allocSet(pipelines.decProj(l));
                        updateSet(decProjSets[parity][dir][l], new DescWrite[]{
                                DescWrite.ssbo(0, weightBuf),
                                DescWrite.ubo(1, frameParamsBuffer),
                                DescWrite.image(2, encPyr[slotA][l].view()),
                                DescWrite.sampler(3, encPyr[slotB][l].view(), sampler),
                                DescWrite.sampler(4, gated ? decFlowInit[dir][l].view() : prevFlowView, sampler),
                                DescWrite.sampler(5, prevCtxView, sampler),
                                DescWrite.sampler(6, prevResView, sampler),
                                DescWrite.image(7, decPingA[dir][l].view()),
                                DescWrite.image(8, gated ? dummyFlow.view() : decFlowInit[dir][l].view())
                        });
                    }
                }
            }

            for (int dir = 0; dir < 2; dir++) {
                for (int l = 0; l < LEVELS; l++) {
                    if (config.usePriorGate() && l > 0) {
                        long prevFlowView = (l < LEVELS - 1) ? decFlow[dir][l + 1].view() : dummyFlow.view();
                        gateConv1Sets[dir][l] = allocSet(pipelines.gateConv1());
                        updateSet(gateConv1Sets[dir][l], new DescWrite[]{
                                DescWrite.ssbo(0, weightBuf),
                                DescWrite.image(1, decPingA[dir][l].view()),
                                DescWrite.image(2, decPingB[dir][l].view())
                        });
                        gateSelectSets[dir][l] = allocSet(pipelines.gateSelect(l));
                        updateSet(gateSelectSets[dir][l], new DescWrite[]{
                                DescWrite.ssbo(0, weightBuf),
                                DescWrite.ubo(1, frameParamsBuffer),
                                DescWrite.image(2, decPingB[dir][l].view()),
                                DescWrite.sampler(3, prevFlowView, sampler),
                                DescWrite.image(4, decFlowInit[dir][l].view())
                        });
                    }
                    decB1Sets[dir][l] = allocSet(pipelines.decBlock(l));
                    updateSet(decB1Sets[dir][l], new DescWrite[]{
                            DescWrite.ssbo(0, weightBuf),
                            DescWrite.image(1, decPingA[dir][l].view()),
                            DescWrite.image(2, decPingB[dir][l].view())
                    });
                    decB2Sets[dir][l] = allocSet(pipelines.decBlock(l));
                    updateSet(decB2Sets[dir][l], new DescWrite[]{
                            DescWrite.ssbo(0, weightBuf),
                            DescWrite.image(1, decPingB[dir][l].view()),
                            DescWrite.image(2, decPingA[dir][l].view())
                    });

                    long flowOutView = (l == 0)
                            ? (dir == 0 ? flow01.view() : flow10.view())
                            : decFlow[dir][l].view();
                    long ctxOutView = (l > 0) ? decCtx[dir][l].view() : dummyCtx.view();
                    decHeadSets[dir][l] = allocSet(pipelines.decHead(l));
                    updateSet(decHeadSets[dir][l], new DescWrite[]{
                            DescWrite.ssbo(0, weightBuf),
                            DescWrite.image(1, decPingA[dir][l].view()),
                            DescWrite.image(2, decFlowInit[dir][l].view()),
                            DescWrite.image(3, flowOutView),
                            DescWrite.image(4, ctxOutView)
                    });
                }
            }

            this.refinerPrepSets = new long[2][generatedCount];
            this.refinerBlockSets = new long[generatedCount][2];
            this.refinerHeadSets = new long[generatedCount];

            for (int parity = 0; parity < 2; parity++) {
                int curr = parity;
                int prev = parity ^ 1;

                fbConsistencySets[parity] = allocSet(pipelines.fbConsistency());
                updateSet(fbConsistencySets[parity], new DescWrite[]{
                        DescWrite.ubo(0, frameParamsBuffer),
                        DescWrite.image(1, flow01.view()),
                        DescWrite.image(2, flow10.view()),
                        DescWrite.sampler(3, flow01.view(), sampler),
                        DescWrite.sampler(4, flow10.view(), sampler),
                        DescWrite.image(5, occMap.view()),
                        DescWrite.image(6, residualFlow[curr].view())
                });

                for (int g = 0; g < generatedCount; g++) {
                    refinerPrepSets[parity][g] = allocSet(pipelines.refinerPrepProj());
                    updateSet(refinerPrepSets[parity][g], new DescWrite[]{
                            DescWrite.ssbo(0, weightBuf),
                            DescWrite.sampler(1, encImgHalf[prev].view(), sampler),
                            DescWrite.sampler(2, encImgHalf[curr].view(), sampler),
                            DescWrite.sampler(3, encPyr[prev][0].view(), sampler),
                            DescWrite.sampler(4, encPyr[curr][0].view(), sampler),
                            DescWrite.sampler(5, occMap.view(), sampler),
                            DescWrite.sampler(6, flow01.view(), sampler),
                            DescWrite.sampler(7, flow10.view(), sampler),
                            DescWrite.image(8, refPingA[g].view()),
                            DescWrite.image(9, flowInitT[g].view())
                    });
                }

                McFlowPipeline synthPipe = pipelines.fullResSynth(generatedCount);
                for (int slot = 0; slot < 2; slot++) {
                    VkImage2D[] slotOut = composedSlots.get(slot);
                    DescWrite[] writes = new DescWrite[4 + 3 * generatedCount];
                    writes[0] = DescWrite.sampler(0, sources[prev].view(), sampler);
                    writes[1] = DescWrite.sampler(1, sources[curr].view(), sampler);
                    writes[2] = DescWrite.image(2, realFrames[slot].view());
                    writes[3] = DescWrite.image(3, sources[curr].view());
                    for (int g = 0; g < generatedCount; g++) {
                        writes[4 + g] = DescWrite.sampler(4 + g, flowT[g].view(), sampler);
                        writes[4 + generatedCount + g] = DescWrite.sampler(
                                4 + generatedCount + g, maskRes[g].view(), sampler);
                        writes[4 + 2 * generatedCount + g] = DescWrite.image(
                                4 + 2 * generatedCount + g, slotOut[g].view());
                    }
                    fullResSynthSets[slot][parity] = allocSet(synthPipe);
                    updateSet(fullResSynthSets[slot][parity], writes);
                }
            }

            boolean oddBlocks = (config.refinerBlocks() % 2 == 1);
            for (int g = 0; g < generatedCount; g++) {
                refinerBlockSets[g][0] = allocSet(pipelines.refinerBlock());
                updateSet(refinerBlockSets[g][0], new DescWrite[]{
                        DescWrite.ssbo(0, weightBuf),
                        DescWrite.image(1, refPingA[g].view()),
                        DescWrite.image(2, refPingB[g].view())
                });
                refinerBlockSets[g][1] = allocSet(pipelines.refinerBlock());
                updateSet(refinerBlockSets[g][1], new DescWrite[]{
                        DescWrite.ssbo(0, weightBuf),
                        DescWrite.image(1, refPingB[g].view()),
                        DescWrite.image(2, refPingA[g].view())
                });

                VkImage2DArray finalRefFeat = oddBlocks ? refPingB[g] : refPingA[g];
                refinerHeadSets[g] = allocSet(pipelines.refinerHead());
                updateSet(refinerHeadSets[g], new DescWrite[]{
                        DescWrite.ssbo(0, weightBuf),
                        DescWrite.image(1, finalRefFeat.view()),
                        DescWrite.image(2, flowInitT[g].view()),
                        DescWrite.image(3, flowT[g].view()),
                        DescWrite.image(4, maskRes[g].view())
                });
            }
        } catch (RuntimeException exception) {
            if (createdPool != 0L) {
                vkDestroyDescriptorPool(context.device(), createdPool, null);
            }
            if (createdUbo != 0L) {
                vkDestroyBuffer(context.device(), createdUbo, null);
            }
            if (createdUboMem != 0L) {
                vkFreeMemory(context.device(), createdUboMem, null);
            }
            if (createdSampler != null) {
                createdSampler.close();
            }
            closeImages();
            throw exception;
        }
    }

    /** Rounds scaled flow resolution to exact multiples of 32 matching {@code MCFlowNet.resolve_flow_hw}. */
    static int[] resolveFlowHw(int height, int width, double flowScale) {
        int hf = Math.max(32, (int) Math.round(height * flowScale / 32.0) * 32);
        int wf = Math.max(32, (int) Math.round(width * flowScale / 32.0) * 32);
        return new int[]{hf, wf};
    }

    int flowWidth() {
        return flowWidth;
    }

    int flowHeight() {
        return flowHeight;
    }

    /**
     * Records the pair-shared work: UBO update, cached {@code SharedEncoder}, lockstep bidirectional
     * {@code PairFlowEstimator} (0->1 and 1->0 together), and {@code fbConsistency}.
     */
    void recordShared(MemoryStack stack, VkCommandBuffer cmd, FrameInputs inputs) {
        int frameSeq = inputs.frameSequence();
        int curr = inputs.historyIndex() & 1;
        int prev = curr ^ 1;
        boolean needEncodePrev = encodedFrameSeq[prev] != frameSeq - 1;
        boolean hasPrevRes = !inputs.resetCameraHistory()
                && !needEncodePrev
                && lastFlowSequence == frameSeq - 1;

        // 1. Upload weights once into pure DEVICE_LOCAL VRAM (if needed) + update FrameParams UBO
        stageBarrier(stack, cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        if (pipelines.weightBuffer().needsUpload()) {
            pipelines.weightBuffer().recordUpload(cmd);
        }
        ByteBuffer uboData = stack.malloc(FRAME_PARAMS_BYTES);
        writeFrameParams(uboData, inputs.homography01(), inputs.homography10(), hasPrevRes);
        vkCmdUpdateBuffer(cmd, frameParamsBuffer, 0L, uboData);
        stageBarrier(stack, cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        // 2. SharedEncoder: encode prev only if missing/stale, always encode curr
        if (needEncodePrev) {
            recordEncodeSlot(stack, cmd, prev);
            encodedFrameSeq[prev] = frameSeq - 1;
        }
        recordEncodeSlot(stack, cmd, curr);
        encodedFrameSeq[curr] = frameSeq;

        // 3. PairFlowEstimator: 0->1 and 1->0 in lockstep waves across L5..L1
        recordEstimateLockstep(stack, cmd, curr);

        // 4. Forward-backward consistency + residual_flow_01 for next frame's temporal prior
        LsfgPass.computeBarrier(cmd);
        McFlowPipeline fbPipe = pipelines.fbConsistency();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fbPipe.pipeline());
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, fbPipe.pipelineLayout(),
                0, stack.longs(fbConsistencySets[curr]), null);
        ByteBuffer fbPush = stack.malloc(2 * Integer.BYTES);
        fbPush.putInt(0, levelW[0]).putInt(4, levelH[0]);
        vkCmdPushConstants(cmd, fbPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, fbPush);
        vkCmdDispatch(cmd, ceilDiv(levelW[0], 16), ceilDiv(levelH[0], 8), 1);

        lastFlowSequence = frameSeq;
    }

    /**
     * Records {@code wanted} intermediate frames in 6 lockstep waves across all generated frames
     * with HUD/vignette/crosshair compositing fused into the final full-resolution synthesis pass.
     */
    void recordAllGenerated(
            MemoryStack stack,
            VkCommandBuffer cmd,
            FrameInputs inputs,
            int wanted
    ) {
        int count = Math.min(wanted, generatedCount);
        if (count <= 0) {
            return;
        }
        int slot = inputs.outputSlot() & 1;
        int curr = inputs.historyIndex() & 1;
        boolean maskOnly = inputs.maskOnly();
        boolean rawOnly = inputs.rawDiagnostic() >= 0;

        if (!maskOnly) {
            float[] timesteps = inputs.timesteps();
            int w1 = levelW[0];
            int h1 = levelH[0];
            int gx1 = ceilDiv(w1, 16);
            int gy1 = ceilDiv(h1, 8);

            float[] clampedT = new float[count];
            for (int g = 0; g < count; g++) {
                float raw = g < timesteps.length
                        ? timesteps[g]
                        : (float) (g + 1) / (float) (count + 1);
                clampedT[g] = Math.max(0.0f, Math.min(1.0f, raw));
            }

            // Wave 1: Refiner prep + proj across all generated frames
            LsfgPass.computeBarrier(cmd);
            McFlowPipeline prepPipe = pipelines.refinerPrepProj();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prepPipe.pipeline());
            ByteBuffer prepPush = stack.malloc(5 * Integer.BYTES);
            prepPush.putInt(0, w1)
                    .putInt(4, h1)
                    .putInt(8, wt.refProjW())
                    .putInt(12, wt.refProjB());
            for (int g = 0; g < count; g++) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prepPipe.pipelineLayout(),
                        0, stack.longs(refinerPrepSets[curr][g]), null);
                prepPush.putFloat(16, clampedT[g]);
                vkCmdPushConstants(cmd, prepPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, prepPush);
                vkCmdDispatch(cmd, gx1, gy1, 1);
            }

            // Waves 2..4: Refiner ResConvBlocks across all generated frames
            McFlowPipeline blkPipe = pipelines.refinerBlock();
            ByteBuffer blockPush = stack.malloc(6 * Integer.BYTES);
            for (int b = 0; b < config.refinerBlocks(); b++) {
                LsfgPass.computeBarrier(cmd);
                if (b == 0) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blkPipe.pipeline());
                }
                blockPush.putInt(0, w1)
                        .putInt(4, h1)
                        .putInt(8, wt.refW()[b])
                        .putInt(12, wt.refB()[b])
                        .putInt(16, wt.refBeta()[b])
                        .putInt(20, 0);
                vkCmdPushConstants(cmd, blkPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, blockPush);
                int pingSlot = b & 1;
                for (int g = 0; g < count; g++) {
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, blkPipe.pipelineLayout(),
                            0, stack.longs(refinerBlockSets[g][pingSlot]), null);
                    vkCmdDispatch(cmd, gx1, gy1, 1);
                }
            }

            // Wave 5: Refiner head across all generated frames
            LsfgPass.computeBarrier(cmd);
            McFlowPipeline headPipe = pipelines.refinerHead();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, headPipe.pipeline());
            ByteBuffer headPush = stack.malloc(7 * Integer.BYTES);
            headPush.putInt(0, w1)
                    .putInt(4, h1)
                    .putInt(8, wt.refHeadW())
                    .putInt(12, wt.refHeadB())
                    .putFloat(20, config.maxLevelDeltaPx())
                    .putFloat(24, config.residualRgbScale());
            for (int g = 0; g < count; g++) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, headPipe.pipelineLayout(),
                        0, stack.longs(refinerHeadSets[g]), null);
                headPush.putFloat(16, clampedT[g]);
                vkCmdPushConstants(cmd, headPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, headPush);
                vkCmdDispatch(cmd, gx1, gy1, 1);
            }
        }

        // Wave 6: Fused multi-output full-res synthesis + HUD compositing in a single pass
        LsfgPass.computeBarrier(cmd);
        McFlowPipeline synthPipe = pipelines.fullResSynth(generatedCount);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, synthPipe.pipeline());
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, synthPipe.pipelineLayout(),
                0, stack.longs(fullResSynthSets[slot][curr]), null);
        int flags = (inputs.hasGuiAlpha() ? FLAG_HAS_GUI_ALPHA : 0)
                | (rawOnly ? FLAG_RAW_ONLY : 0)
                | (maskOnly ? FLAG_MASK_ONLY : 0);
        ByteBuffer synthPush = stack.malloc(3 * Integer.BYTES);
        synthPush.putFloat(0, inputs.compositeStrength())
                .putInt(4, count)
                .putInt(8, flags);
        vkCmdPushConstants(cmd, synthPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, synthPush);
        vkCmdDispatch(cmd, ceilDiv(sourceWidth, 16), ceilDiv(sourceHeight, 8), 1);
    }

    private void recordEncodeSlot(MemoryStack stack, VkCommandBuffer cmd, int slot) {
        LsfgPass.computeBarrier(cmd);
        McFlowPipeline prepPipe = pipelines.inputPrep();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prepPipe.pipeline());
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prepPipe.pipelineLayout(),
                0, stack.longs(inputPrepSets[slot]), null);
        ByteBuffer prepPush = stack.malloc(4 * Integer.BYTES);
        prepPush.putInt(0, flowWidth).putInt(4, flowHeight).putInt(8, 1).putInt(12, 0);
        vkCmdPushConstants(cmd, prepPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, prepPush);
        vkCmdDispatch(cmd, ceilDiv(flowWidth, 16), ceilDiv(flowHeight, 8), 1);

        ByteBuffer push = stack.malloc(6 * Integer.BYTES);
        for (int l = 0; l < LEVELS; l++) {
            int inW = (l == 0) ? flowWidth : levelW[l - 1];
            int inH = (l == 0) ? flowHeight : levelH[l - 1];
            int outW = levelW[l];
            int outH = levelH[l];

            McFlowPipeline s2Pipe = pipelines.encS2(l);
            LsfgPass.computeBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s2Pipe.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s2Pipe.pipelineLayout(),
                    0, stack.longs(encS2Sets[slot][l]), null);
            push.putInt(0, inW)
                    .putInt(4, inH)
                    .putInt(8, outW)
                    .putInt(12, outH)
                    .putInt(16, wt.encS2W()[l])
                    .putInt(20, wt.encS2B()[l]);
            vkCmdPushConstants(cmd, s2Pipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push);
            vkCmdDispatch(cmd, ceilDiv(outW, 8), ceilDiv(outH, 8), 1);

            McFlowPipeline s1Pipe = pipelines.encS1(l);
            LsfgPass.computeBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s1Pipe.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s1Pipe.pipelineLayout(),
                    0, stack.longs(encS1Sets[slot][l]), null);
            push.putInt(0, outW)
                    .putInt(4, outH)
                    .putInt(8, wt.encS1W()[l])
                    .putInt(12, wt.encS1B()[l])
                    .putInt(16, -1)
                    .putInt(20, 0);
            vkCmdPushConstants(cmd, s1Pipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push);
            vkCmdDispatch(cmd, ceilDiv(outW, 16), ceilDiv(outH, 8), 1);
        }
    }

    /** Dispatches both 0->1 and 1->0 flow decoders in lockstep waves from L5 down to L1. */
    private void recordEstimateLockstep(MemoryStack stack, VkCommandBuffer cmd, int parity) {
        ByteBuffer push4 = stack.malloc(4 * Integer.BYTES);
        ByteBuffer push5 = stack.malloc(5 * Integer.BYTES);
        ByteBuffer push6 = stack.malloc(6 * Integer.BYTES);
        ByteBuffer push7 = stack.malloc(7 * Integer.BYTES);

        for (int l = LEVELS - 1; l >= 0; l--) {
            int w = levelW[l];
            int h = levelH[l];
            int gx = ceilDiv(w, 16);
            int gy = ceilDiv(h, 8);

            // Optional MCFlow v2 PriorGate waves (L5..L2): select world H vs hand 0 vs parent flow.
            if (config.usePriorGate() && l > 0) {
                // Wave G1: 8-channel multi-hypothesis cues -> decPingA[dir][l]
                McFlowPipeline cuePipe = pipelines.gateCues(l);
                LsfgPass.computeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cuePipe.pipeline());
                push4.putInt(0, w).putInt(4, h).putInt(12, 0);
                for (int dir = 0; dir < 2; dir++) {
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cuePipe.pipelineLayout(),
                            0, stack.longs(gateCuesSets[parity][dir][l]), null);
                    push4.putInt(8, dir);
                    vkCmdPushConstants(cmd, cuePipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push4);
                    vkCmdDispatch(cmd, gx, gy, 1);
                }

                // Wave G2: Conv3x3(8->8) + LeakyReLU -> decPingB[dir][l]
                McFlowPipeline gConvPipe = pipelines.gateConv1();
                LsfgPass.computeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gConvPipe.pipeline());
                push6.putInt(0, w)
                        .putInt(4, h)
                        .putInt(8, wt.gateC1W()[l])
                        .putInt(12, wt.gateC1B()[l])
                        .putInt(16, -1)
                        .putInt(20, 0);
                vkCmdPushConstants(cmd, gConvPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push6);
                for (int dir = 0; dir < 2; dir++) {
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gConvPipe.pipelineLayout(),
                            0, stack.longs(gateConv1Sets[dir][l]), null);
                    vkCmdDispatch(cmd, gx, gy, 1);
                }

                // Wave G3: Conv3x3(8->K) + hard argmax -> decFlowInit[dir][l]
                McFlowPipeline selPipe = pipelines.gateSelect(l);
                LsfgPass.computeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, selPipe.pipeline());
                push5.putInt(0, w)
                        .putInt(4, h)
                        .putInt(12, wt.gateC2W()[l])
                        .putInt(16, wt.gateC2B()[l]);
                for (int dir = 0; dir < 2; dir++) {
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, selPipe.pipelineLayout(),
                            0, stack.longs(gateSelectSets[dir][l]), null);
                    push5.putInt(8, dir);
                    vkCmdPushConstants(cmd, selPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push5);
                    vkCmdDispatch(cmd, gx, gy, 1);
                }
            }

            // Wave A: Fused warp + corr + proj for both directions
            McFlowPipeline projPipe = pipelines.decProj(l);
            LsfgPass.computeBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, projPipe.pipeline());
            push5.putInt(0, w)
                    .putInt(4, h)
                    .putInt(12, wt.decProjW()[l])
                    .putInt(16, wt.decProjB()[l]);
            for (int dir = 0; dir < 2; dir++) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, projPipe.pipelineLayout(),
                        0, stack.longs(decProjSets[parity][dir][l]), null);
                push5.putInt(8, dir);
                vkCmdPushConstants(cmd, projPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push5);
                vkCmdDispatch(cmd, gx, gy, 1);
            }

            // Wave B: ResConvBlock 1 (A -> B) for both directions
            McFlowPipeline s1Pipe = pipelines.decBlock(l);
            LsfgPass.computeBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s1Pipe.pipeline());
            push6.putInt(0, w)
                    .putInt(4, h)
                    .putInt(8, wt.decB1W()[l])
                    .putInt(12, wt.decB1B()[l])
                    .putInt(16, wt.decB1Beta()[l])
                    .putInt(20, 0);
            vkCmdPushConstants(cmd, s1Pipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push6);
            for (int dir = 0; dir < 2; dir++) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s1Pipe.pipelineLayout(),
                        0, stack.longs(decB1Sets[dir][l]), null);
                vkCmdDispatch(cmd, gx, gy, 1);
            }

            // Wave C: ResConvBlock 2 (B -> A) for both directions (pipeline already bound)
            LsfgPass.computeBarrier(cmd);
            push6.putInt(8, wt.decB2W()[l])
                    .putInt(12, wt.decB2B()[l])
                    .putInt(16, wt.decB2Beta()[l]);
            vkCmdPushConstants(cmd, s1Pipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push6);
            for (int dir = 0; dir < 2; dir++) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s1Pipe.pipelineLayout(),
                        0, stack.longs(decB2Sets[dir][l]), null);
                vkCmdDispatch(cmd, gx, gy, 1);
            }

            // Wave D: Fused flow_head + optional ctx_head for both directions
            McFlowPipeline headPipe = pipelines.decHead(l);
            LsfgPass.computeBarrier(cmd);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, headPipe.pipeline());
            push7.putInt(0, w)
                    .putInt(4, h)
                    .putInt(8, wt.decFlowW()[l])
                    .putInt(12, wt.decFlowB()[l])
                    .putInt(16, wt.decCtxW()[l])
                    .putInt(20, wt.decCtxB()[l])
                    .putFloat(24, config.maxLevelDeltaPx());
            vkCmdPushConstants(cmd, headPipe.pipelineLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push7);
            for (int dir = 0; dir < 2; dir++) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, headPipe.pipelineLayout(),
                        0, stack.longs(decHeadSets[dir][l]), null);
                vkCmdDispatch(cmd, gx, gy, 1);
            }
        }
    }

    private static void writeFrameParams(
            ByteBuffer buf, float[] h01, float[] h10, boolean hasPrevRes) {
        float[] a = (h01 != null && h01.length == 9) ? h01 : CameraRotationTracker.identityHomography();
        float[] b = (h10 != null && h10.length == 9) ? h10 : CameraRotationTracker.identityHomography();
        int off = 0;
        off = putVec4(buf, off, a[0], a[1], a[2], 0.0f);
        off = putVec4(buf, off, a[3], a[4], a[5], 0.0f);
        off = putVec4(buf, off, a[6], a[7], a[8], 0.0f);
        off = putVec4(buf, off, b[0], b[1], b[2], 0.0f);
        off = putVec4(buf, off, b[3], b[4], b[5], 0.0f);
        off = putVec4(buf, off, b[6], b[7], b[8], 0.0f);
        putVec4(buf, off, hasPrevRes ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f);
    }

    private static int putVec4(ByteBuffer buf, int off, float x, float y, float z, float w) {
        buf.putFloat(off, x);
        buf.putFloat(off + 4, y);
        buf.putFloat(off + 8, z);
        buf.putFloat(off + 12, w);
        return off + 16;
    }

    private static void stageBarrier(
            MemoryStack stack, VkCommandBuffer cmd,
            int srcStage, int dstStage, int srcAccess, int dstAccess) {
        VkMemoryBarrier.Buffer barrier = VkMemoryBarrier.calloc(1, stack);
        barrier.get(0)
                .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER)
                .srcAccessMask(srcAccess)
                .dstAccessMask(dstAccess);
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, barrier, null, null);
    }

    /** Diagnostic probe image along the MCFlow chain (for {@code debug_present_test=probeN}). */
    VkImage2D probe(int index) {
        return switch (index) {
            case 0 -> encImgHalf[0];
            case 1 -> encImgHalf[1];
            case 2 -> occMap;
            case 3 -> maskRes[0];
            case 4 -> flow01;
            case 5 -> flow10;
            default -> null;
        };
    }

    /** Every Vulkan image owned by this graph (1-layer 2D and multi-layer 2D-array). */
    long[] imageHandles() {
        long[] handles = new long[images2D.size() + imagesArray.size()];
        int idx = 0;
        for (VkImage2D img : images2D) {
            handles[idx++] = img.image();
        }
        for (VkImage2DArray img : imagesArray) {
            handles[idx++] = img.image();
        }
        return handles;
    }

    long memoryBytes() {
        long total = 0L;
        for (VkImage2D img : images2D) {
            total += img.memoryBytes();
        }
        for (VkImage2DArray img : imagesArray) {
            total += img.memoryBytes();
        }
        return total;
    }

    private VkImage2D image2D(int width, int height, int format) {
        VkImage2D img = VkImage2D.create(context, arena, width, height, format);
        images2D.add(img);
        return img;
    }

    private VkImage2DArray imageArray(int width, int height, int layers, int format) {
        VkImage2DArray img = VkImage2DArray.create(context, arena, width, height, layers, format);
        imagesArray.add(img);
        return img;
    }

    private long allocSet(McFlowPipeline pipeline) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorSetAllocateInfo info = VkDescriptorSetAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
                    .descriptorPool(descriptorPool)
                    .pSetLayouts(stack.longs(pipeline.descriptorSetLayout()));
            LongBuffer pSet = stack.mallocLong(1);
            VkUtil.check(vkAllocateDescriptorSets(context.device(), info, pSet), "vkAllocateDescriptorSets (mcflow)");
            return pSet.get(0);
        }
    }

    private void updateSet(long set, DescWrite[] entries) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(entries.length, stack);
            for (int i = 0; i < entries.length; i++) {
                DescWrite e = entries[i];
                VkWriteDescriptorSet w = writes.get(i)
                        .sType(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                        .dstSet(set)
                        .dstBinding(e.binding)
                        .descriptorCount(1)
                        .descriptorType(e.type);
                if (e.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || e.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
                    VkDescriptorBufferInfo.Buffer bi = VkDescriptorBufferInfo.calloc(1, stack);
                    bi.get(0).buffer(e.handle).offset(0L).range(VK_WHOLE_SIZE);
                    w.pBufferInfo(bi);
                } else {
                    VkDescriptorImageInfo.Buffer ii = VkDescriptorImageInfo.calloc(1, stack);
                    ii.get(0).imageView(e.handle)
                            .sampler(e.sampler)
                            .imageLayout(VK_IMAGE_LAYOUT_GENERAL);
                    w.pImageInfo(ii);
                }
            }
            org.lwjgl.vulkan.VK10.vkUpdateDescriptorSets(context.device(), writes, null);
        }
    }

    private static long createDescriptorPool(VkContext context, int maxSets) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorPoolSize.Buffer sizes = VkDescriptorPoolSize.calloc(4, stack);
            sizes.get(0).type(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).descriptorCount(maxSets);
            sizes.get(1).type(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(maxSets);
            sizes.get(2).type(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).descriptorCount(maxSets * 10);
            sizes.get(3).type(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(maxSets * 6);

            VkDescriptorPoolCreateInfo info = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO)
                    .maxSets(maxSets)
                    .pPoolSizes(sizes);
            LongBuffer pPool = stack.mallocLong(1);
            VkUtil.check(vkCreateDescriptorPool(context.device(), info, null, pPool),
                    "vkCreateDescriptorPool (mcflow)");
            return pPool.get(0);
        }
    }

    private static long[] createDeviceLocalUbo(VkContext context, int sizeBytes) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo info = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(sizeBytes)
                    .usage(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);
            LongBuffer pBuf = stack.mallocLong(1);
            VkUtil.check(vkCreateBuffer(context.device(), info, null, pBuf), "vkCreateBuffer (frameParams)");
            long buf = pBuf.get(0);

            VkMemoryRequirements req = VkMemoryRequirements.malloc(stack);
            vkGetBufferMemoryRequirements(context.device(), buf, req);
            int memType = VkUtil.findMemoryType(
                    context.memoryProperties(), req.memoryTypeBits(), VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (memType < 0) {
                vkDestroyBuffer(context.device(), buf, null);
                throw new VkUtil.VulkanException("No device-local memory type for MCFlow frameParams UBO");
            }
            VkMemoryAllocateInfo alloc = VkMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                    .allocationSize(req.size())
                    .memoryTypeIndex(memType);
            LongBuffer pMem = stack.mallocLong(1);
            int res = vkAllocateMemory(context.device(), alloc, null, pMem);
            if (res != 0) {
                vkDestroyBuffer(context.device(), buf, null);
                VkUtil.check(res, "vkAllocateMemory (frameParams)");
            }
            long mem = pMem.get(0);
            int bind = vkBindBufferMemory(context.device(), buf, mem, 0L);
            if (bind != 0) {
                vkFreeMemory(context.device(), mem, null);
                vkDestroyBuffer(context.device(), buf, null);
                VkUtil.check(bind, "vkBindBufferMemory (frameParams)");
            }
            return new long[]{buf, mem};
        }
    }

    private static int ceilDiv(int value, int by) {
        return Math.max(1, (value + by - 1) / by);
    }

    private void closeImages() {
        for (VkImage2D img : images2D) {
            img.close();
        }
        images2D.clear();
        for (VkImage2DArray img : imagesArray) {
            img.close();
        }
        imagesArray.clear();
        arena.close();
    }

    @Override
    public void close() {
        vkDestroyDescriptorPool(context.device(), descriptorPool, null);
        vkDestroyBuffer(context.device(), frameParamsBuffer, null);
        vkFreeMemory(context.device(), frameParamsMemory, null);
        edgeSampler.close();
        closeImages();
    }

    private record DescWrite(int binding, int type, long handle, long sampler) {
        static DescWrite ssbo(int binding, long buffer) {
            return new DescWrite(binding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, buffer, 0L);
        }

        static DescWrite ubo(int binding, long buffer) {
            return new DescWrite(binding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, buffer, 0L);
        }

        static DescWrite sampler(int binding, long imageView, long sampler) {
            return new DescWrite(binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, imageView, sampler);
        }

        static DescWrite image(int binding, long imageView) {
            return new DescWrite(binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, imageView, 0L);
        }
    }
}
