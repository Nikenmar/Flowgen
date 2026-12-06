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

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class McfwModelLoaderTest {
    @Test
    void loadsAndVerifiesBundledV1Model() throws IOException {
        McfwModelLoader.McfwModel model = McfwModelLoader.loadBundled();
        assertEquals("mcflow-base", model.modelName());
        assertEquals(107_938, model.totalParams());
        assertEquals(91, model.tensors().size());

        McfwModelLoader.ModelConfig cfg = model.config();
        assertArrayEquals(new int[]{12, 16, 20, 24, 24}, cfg.encChannels());
        assertArrayEquals(new int[]{16, 20, 24, 24, 28}, cfg.decChannels());
        assertEquals(8, cfg.ctxChannels());
        assertEquals(24, cfg.refinerChannels());
        assertEquals(3, cfg.refinerBlocks());
        assertEquals(4.0f, cfg.maxLevelDeltaPx(), 1e-6f);
        assertEquals(0.5f, cfg.residualRgbScale(), 1e-6f);
        assertFalse(cfg.usePriorGate());
    }

    @Test
    void rejectsCorruptedPayloadChecksum() throws IOException {
        byte[] raw;
        try (InputStream in = McfwModelLoader.class.getResourceAsStream(McfwModelLoader.BUNDLED_RESOURCE)) {
            assertNotNull(in);
            raw = in.readAllBytes();
        }
        raw[raw.length - 1] ^= 0x01;
        assertThrows(IOException.class, () -> McfwModelLoader.parse(raw));
    }

    @Test
    void repacksWeightsBitExactlyInFp16AndFp32() throws IOException {
        McfwModelLoader.McfwModel model = McfwModelLoader.loadBundled();
        McfwModelLoader.PackedWeights fp16 = McfwModelLoader.packWeights(model, true);
        McfwModelLoader.PackedWeights fp32 = McfwModelLoader.packWeights(model, false);

        assertEquals(fp16.vec4Count(), fp32.vec4Count());
        assertEquals(fp16.vec4Count() * 8, fp16.bufferBytes().length);
        assertEquals(fp32.vec4Count() * 16, fp32.bufferBytes().length);

        ByteBuffer buf16 = ByteBuffer.wrap(fp16.bufferBytes()).order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer buf32 = ByteBuffer.wrap(fp32.bufferBytes()).order(ByteOrder.LITTLE_ENDIAN);

        // Spot-check encoder.l1.0.0.weight [12, 3, 3, 3] column-major 4x4 outer-product blocks
        short[] l1w = model.readHalfTensor("encoder.l1.0.0.weight");
        int baseL1 = fp16.table().encS2W()[0];
        for (int ky = 0; ky < 3; ky++) {
            for (int kx = 0; kx < 3; kx++) {
                for (int ov = 0; ov < 3; ov++) {
                    int wVecBase = baseL1 + (((ky * 3 + kx) * 1 + 0) * 3 + ov) * 4;
                    for (int ic = 0; ic < 4; ic++) {
                        int halfBase = (wVecBase + ic) * 4;
                        for (int ocSub = 0; ocSub < 4; ocSub++) {
                            int oc = ov * 4 + ocSub;
                            short expected = ic < 3 ? l1w[((oc * 3 + ic) * 3 + ky) * 3 + kx] : (short) 0;
                            short actual16 = buf16.getShort((halfBase + ocSub) * 2);
                            assertEquals(expected, actual16);
                            float actual32 = buf32.getFloat((halfBase + ocSub) * 4);
                            assertEquals(Float.float16ToFloat(expected), actual32, 0.0f);
                        }
                    }
                }
            }
        }

        // Spot-check decoders.4.proj.0.weight [28, 78, 1, 1] (Conv1x1ScalarIn: [inC][outVec])
        short[] proj4 = model.readHalfTensor("pair_estimator.decoders.4.proj.0.weight");
        int baseProj4 = fp16.table().decProjW()[4];
        for (int ic : new int[]{0, 24, 50, 77}) {
            for (int ov = 0; ov < 7; ov++) {
                int halfBase = (baseProj4 + ic * 7 + ov) * 4;
                for (int ocSub = 0; ocSub < 4; ocSub++) {
                    int oc = ov * 4 + ocSub;
                    assertEquals(proj4[oc * 78 + ic], buf16.getShort((halfBase + ocSub) * 2));
                }
            }
        }

        // Spot-check refiner.head.weight [8, 24, 3, 3] (inVecs=6, outVecs=2, column-major 4x4)
        short[] refHead = model.readHalfTensor("refiner.head.weight");
        int baseRefHead = fp16.table().refHeadW();
        int ky = 2, kx = 1, iv = 4, ov = 1, ocSub = 3, icSub = 2;
        int wVecIdx = baseRefHead + (((ky * 3 + kx) * 6 + iv) * 2 + ov) * 4 + icSub;
        short expectedRef = refHead[(((ov * 4 + ocSub) * 24 + (iv * 4 + icSub)) * 3 + ky) * 3 + kx];
        assertEquals(expectedRef, buf16.getShort((wVecIdx * 4 + ocSub) * 2));
    }

    @Test
    void allSpecializedComputeShadersCompileToSpirv15AcrossAllVariants() {
        for (boolean fp16 : new boolean[]{true, false}) {
            for (boolean flow32f : new boolean[]{true, false}) {
                assertSpirv("input_prep.comp", McFlowShaders.inputPrep(fp16, flow32f));
                assertSpirv("conv3x3_s2_1x3.comp", McFlowShaders.conv3x3S2Act(fp16, flow32f, 1, 3));
                assertSpirv("conv3x3_s2_6x6.comp", McFlowShaders.conv3x3S2Act(fp16, flow32f, 6, 6));
                assertSpirv("conv3x3_s1_2.comp", McFlowShaders.conv3x3S1Act(fp16, flow32f, 2, false));
                assertSpirv("conv3x3_s1_3.comp", McFlowShaders.conv3x3S1Act(fp16, flow32f, 3, false));
                assertSpirv("res_conv3x3_6.comp", McFlowShaders.conv3x3S1Act(fp16, flow32f, 6, true));
                assertSpirv("res_conv3x3_7.comp", McFlowShaders.conv3x3S1Act(fp16, flow32f, 7, true));
                assertSpirv("prior_cues_l1.comp", McFlowShaders.priorCues(fp16, flow32f, 1, 4));
                assertSpirv("prior_cues_l4.comp", McFlowShaders.priorCues(fp16, flow32f, 4, 6));
                assertSpirv("prior_select_l1.comp", McFlowShaders.priorSelect(fp16, flow32f, 1));
                assertSpirv("prior_select_l4.comp", McFlowShaders.priorSelect(fp16, flow32f, 4));
                assertSpirv("level_corr_proj_l0.comp", McFlowShaders.levelCorrProj(fp16, flow32f, 0, 3, 4, 0, false));
                assertSpirv("level_corr_proj_l2.comp", McFlowShaders.levelCorrProj(fp16, flow32f, 2, 5, 6, 1, false));
                assertSpirv("level_corr_proj_l2_gated.comp", McFlowShaders.levelCorrProj(fp16, flow32f, 2, 5, 6, 1, true));
                assertSpirv("level_corr_proj_l4.comp", McFlowShaders.levelCorrProj(fp16, flow32f, 4, 6, 7, 2, false));
                assertSpirv("level_corr_proj_l4_gated.comp", McFlowShaders.levelCorrProj(fp16, flow32f, 4, 6, 7, 2, true));
                assertSpirv("flow_ctx_head_l0.comp", McFlowShaders.flowCtxHead(fp16, flow32f, 4, false));
                assertSpirv("flow_ctx_head_l4.comp", McFlowShaders.flowCtxHead(fp16, flow32f, 7, true));
                assertSpirv("fb_consistency.comp", McFlowShaders.fbConsistency(fp16, flow32f));
                assertSpirv("refiner_prep_proj.comp", McFlowShaders.refinerPrepProj(fp16, flow32f, 3, 6));
                assertSpirv("refiner_head.comp", McFlowShaders.refinerHead(fp16, flow32f, 6));
                assertSpirv("fullres_synth_c1.comp", McFlowShaders.fullResSynth(fp16, flow32f, 1));
                assertSpirv("fullres_synth_c3.comp", McFlowShaders.fullResSynth(fp16, flow32f, 3));
            }
        }
    }

    private static void assertSpirv(String name, String source) {
        byte[] spirv = McFlowPipeline.compileUncached(name, source);
        assertTrue(spirv.length >= 20 && (spirv.length % 4) == 0, name + " invalid SPIR-V length");
        int magic = ByteBuffer.wrap(spirv, 0, 4).order(ByteOrder.LITTLE_ENDIAN).getInt();
        assertEquals(0x07230203, magic, name + " missing SPIR-V magic");
    }
}
