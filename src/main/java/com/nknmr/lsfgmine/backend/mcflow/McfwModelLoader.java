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

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Loads, verifies, and repacks {@code MCFW} v1 binary model weights exported by
 * {@code ml/mcflow/export.py} into a single vec4-aligned GPU weight buffer layout.
 * <p>
 * Pure Java (no Vulkan dependency), so model validation and weight packing can be
 * exhaustively unit-tested without a GPU.
 */
public final class McfwModelLoader {
    public static final String BUNDLED_RESOURCE = "/assets/lsfgmine/models/mcflow_base_v1.mcfw";
    private static final byte[] MAGIC = {'M', 'C', 'F', 'W'};
    private static final int SUPPORTED_VERSION = 1;
    private static final int LEVELS = 5;

    private McfwModelLoader() {
    }

    public record ModelConfig(
            String name,
            int[] encChannels,
            int[] decChannels,
            int ctxChannels,
            int refinerChannels,
            int refinerBlocks,
            float maxLevelDeltaPx,
            float residualRgbScale,
            boolean usePriorGate
    ) {
        public int encVecs(int level) {
            return (encChannels[level] + 3) / 4;
        }

        public int decVecs(int level) {
            return (decChannels[level] + 3) / 4;
        }

        public int ctxVecs() {
            return (ctxChannels + 3) / 4;
        }

        public int refinerVecs() {
            return (refinerChannels + 3) / 4;
        }
    }

    public record TensorInfo(
            String name,
            int[] shape,
            String dtype,
            int offset,
            int nbytes
    ) {
        public int numel() {
            int n = 1;
            for (int d : shape) {
                n *= d;
            }
            return n;
        }
    }

    public record McfwModel(
            String modelName,
            ModelConfig config,
            int totalParams,
            String payloadSha256,
            Map<String, TensorInfo> tensors,
            byte[] payload
    ) {
        /** Extracts IEEE-754 float16 raw bits of {@code tensorName} as a little-endian {@code short[]}. */
        public short[] readHalfTensor(String tensorName) {
            TensorInfo info = tensors.get(tensorName);
            if (info == null) {
                throw new IllegalArgumentException("Missing tensor in MCFW model: " + tensorName);
            }
            if (!"float16".equals(info.dtype())) {
                throw new IllegalStateException("Unsupported tensor dtype " + info.dtype() + " for " + tensorName);
            }
            int count = info.numel();
            if (info.nbytes() != count * 2 || info.offset() < 0 || info.offset() + info.nbytes() > payload.length) {
                throw new IllegalStateException("Corrupt tensor bounds for " + tensorName);
            }
            short[] out = new short[count];
            ByteBuffer buf = ByteBuffer.wrap(payload, info.offset(), info.nbytes())
                    .order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < count; i++) {
                out[i] = buf.getShort();
            }
            return out;
        }
    }

    /** Offsets in units of {@code W4} ({@code f16vec4} or {@code vec4}) inside the GPU SSBO. */
    public record WeightTable(
            int[] encS2W,
            int[] encS2B,
            int[] encS1W,
            int[] encS1B,
            int[] decProjW,
            int[] decProjB,
            int[] decB1Beta,
            int[] decB1W,
            int[] decB1B,
            int[] decB2Beta,
            int[] decB2W,
            int[] decB2B,
            int[] decFlowW,
            int[] decFlowB,
            int[] decCtxW,
            int[] decCtxB,
            int[] gateC1W,
            int[] gateC1B,
            int[] gateC2W,
            int[] gateC2B,
            int refProjW,
            int refProjB,
            int[] refBeta,
            int[] refW,
            int[] refB,
            int refHeadW,
            int refHeadB
    ) {
    }

    /** Packed GPU-ready weight buffer (FP16 raw bytes when {@code fp16=true}, else FP32 bytes). */
    public record PackedWeights(
            boolean fp16,
            int vec4Count,
            byte[] bufferBytes,
            WeightTable table
    ) {
    }

    /** Loads the bundled {@code mcflow_base_v1.mcfw} model from mod resources. */
    public static McfwModel loadBundled() throws IOException {
        try (InputStream in = McfwModelLoader.class.getResourceAsStream(BUNDLED_RESOURCE)) {
            if (in == null) {
                throw new IOException("Bundled MCFlow model resource not found: " + BUNDLED_RESOURCE);
            }
            return parse(in.readAllBytes());
        }
    }

    /** Loads a custom {@code .mcfw} file from disk. */
    public static McfwModel loadFile(Path path) throws IOException {
        return parse(Files.readAllBytes(path));
    }

    /** Parses and verifies an {@code MCFW} v1 binary buffer (including SHA-256 payload check). */
    public static McfwModel parse(byte[] raw) throws IOException {
        if (raw == null || raw.length < 16) {
            throw new IOException("MCFW file is too short (" + (raw == null ? 0 : raw.length) + " bytes)");
        }
        for (int i = 0; i < 4; i++) {
            if (raw[i] != MAGIC[i]) {
                throw new IOException("Invalid MCFW magic header");
            }
        }
        ByteBuffer headerBuf = ByteBuffer.wrap(raw, 0, 16).order(ByteOrder.LITTLE_ENDIAN);
        int version = headerBuf.getInt(4);
        int headerLen = headerBuf.getInt(8);
        int padLen = headerBuf.getInt(12);
        if (version != SUPPORTED_VERSION) {
            throw new IOException("Unsupported MCFW version: " + version);
        }
        int payloadStart = 16 + headerLen + padLen;
        if (headerLen <= 0 || padLen < 0 || payloadStart > raw.length) {
            throw new IOException("Corrupt MCFW header lengths: header=" + headerLen + ", pad=" + padLen);
        }

        String jsonText = new String(raw, 16, headerLen, StandardCharsets.UTF_8);
        JsonObject root = JsonParser.parseString(jsonText).getAsJsonObject();

        String modelName = root.get("model_name").getAsString();
        int totalParams = root.get("total_params").getAsInt();
        int payloadBytes = root.get("payload_bytes").getAsInt();
        String expectedSha = root.get("payload_sha256").getAsString();

        if (payloadStart + payloadBytes != raw.length) {
            throw new IOException(
                    "MCFW payload size mismatch: expected " + payloadBytes
                            + ", actual " + (raw.length - payloadStart));
        }

        byte[] payload = Arrays.copyOfRange(raw, payloadStart, raw.length);
        String actualSha = sha256Hex(payload);
        if (!actualSha.equalsIgnoreCase(expectedSha)) {
            throw new IOException(
                    "MCFW payload SHA-256 mismatch: expected " + expectedSha + ", got " + actualSha);
        }

        JsonObject cfgObj = root.getAsJsonObject("config");
        boolean usePriorGate = cfgObj.has("use_prior_gate") && cfgObj.get("use_prior_gate").getAsBoolean();
        ModelConfig config = new ModelConfig(
                cfgObj.get("name").getAsString(),
                intArray(cfgObj.getAsJsonArray("enc_channels")),
                intArray(cfgObj.getAsJsonArray("dec_channels")),
                cfgObj.get("ctx_channels").getAsInt(),
                cfgObj.get("refiner_channels").getAsInt(),
                cfgObj.get("refiner_blocks").getAsInt(),
                cfgObj.get("max_level_delta_px").getAsFloat(),
                cfgObj.get("residual_rgb_scale").getAsFloat(),
                usePriorGate
        );
        validateConfig(config);

        Map<String, TensorInfo> tensors = new LinkedHashMap<>();
        for (JsonElement elem : root.getAsJsonArray("tensors")) {
            JsonObject obj = elem.getAsJsonObject();
            String name = obj.get("name").getAsString();
            tensors.put(name, new TensorInfo(
                    name,
                    intArray(obj.getAsJsonArray("shape")),
                    obj.get("dtype").getAsString(),
                    obj.get("offset").getAsInt(),
                    obj.get("nbytes").getAsInt()
            ));
        }

        return new McfwModel(modelName, config, totalParams, actualSha,
                Collections.unmodifiableMap(tensors), payload);
    }

    /**
     * Repacks all 91 tensors into a single contiguous {@code W4}-aligned SSBO buffer matching
     * {@link McFlowShaders} indexing, preserving exact IEEE-754 FP16 bits when {@code fp16=true}.
     */
    public static PackedWeights packWeights(McfwModel model, boolean fp16) {
        ModelConfig cfg = model.config();
        HalfVec4Builder out = new HalfVec4Builder();

        int[] encS2W = new int[LEVELS];
        int[] encS2B = new int[LEVELS];
        int[] encS1W = new int[LEVELS];
        int[] encS1B = new int[LEVELS];
        for (int i = 0; i < LEVELS; i++) {
            int inCh = i == 0 ? 3 : cfg.encChannels()[i - 1];
            int outCh = cfg.encChannels()[i];
            String prefix = "encoder.l" + (i + 1);
            encS2W[i] = out.appendConv3x3(model.readHalfTensor(prefix + ".0.0.weight"), outCh, inCh);
            encS2B[i] = out.appendVec4(model.readHalfTensor(prefix + ".0.0.bias"), outCh);
            encS1W[i] = out.appendConv3x3(model.readHalfTensor(prefix + ".1.0.weight"), outCh, outCh);
            encS1B[i] = out.appendVec4(model.readHalfTensor(prefix + ".1.0.bias"), outCh);
        }

        int[] decProjW = new int[LEVELS];
        int[] decProjB = new int[LEVELS];
        int[] decB1Beta = new int[LEVELS];
        int[] decB1W = new int[LEVELS];
        int[] decB1B = new int[LEVELS];
        int[] decB2Beta = new int[LEVELS];
        int[] decB2W = new int[LEVELS];
        int[] decB2B = new int[LEVELS];
        int[] decFlowW = new int[LEVELS];
        int[] decFlowB = new int[LEVELS];
        int[] decCtxW = new int[LEVELS];
        int[] decCtxB = new int[LEVELS];
        for (int i = 0; i < LEVELS; i++) {
            int midCh = cfg.decChannels()[i];
            String prefix = "pair_estimator.decoders." + i;
            TensorInfo projInfo = model.tensors().get(prefix + ".proj.0.weight");
            if (projInfo == null || projInfo.shape().length != 4) {
                throw new IllegalStateException("Missing or invalid decoder proj tensor: " + prefix);
            }
            int projInCh = projInfo.shape()[1];
            decProjW[i] = out.appendConv1x1ScalarIn(
                    model.readHalfTensor(prefix + ".proj.0.weight"), midCh, projInCh);
            decProjB[i] = out.appendVec4(model.readHalfTensor(prefix + ".proj.0.bias"), midCh);

            decB1Beta[i] = out.appendVec4(model.readHalfTensor(prefix + ".block1.beta"), midCh);
            decB1W[i] = out.appendConv3x3(
                    model.readHalfTensor(prefix + ".block1.conv.weight"), midCh, midCh);
            decB1B[i] = out.appendVec4(model.readHalfTensor(prefix + ".block1.conv.bias"), midCh);

            decB2Beta[i] = out.appendVec4(model.readHalfTensor(prefix + ".block2.beta"), midCh);
            decB2W[i] = out.appendConv3x3(
                    model.readHalfTensor(prefix + ".block2.conv.weight"), midCh, midCh);
            decB2B[i] = out.appendVec4(model.readHalfTensor(prefix + ".block2.conv.bias"), midCh);

            decFlowW[i] = out.appendConv3x3(
                    model.readHalfTensor(prefix + ".flow_head.weight"), 2, midCh);
            decFlowB[i] = out.appendVec4(model.readHalfTensor(prefix + ".flow_head.bias"), 2);

            if (i > 0) {
                decCtxW[i] = out.appendConv1x1Vec4In(
                        model.readHalfTensor(prefix + ".ctx_head.0.weight"), cfg.ctxChannels(), midCh);
                decCtxB[i] = out.appendVec4(
                        model.readHalfTensor(prefix + ".ctx_head.0.bias"), cfg.ctxChannels());
            } else {
                decCtxW[i] = 0;
                decCtxB[i] = 0;
            }
        }

        int[] gateC1W = new int[LEVELS];
        int[] gateC1B = new int[LEVELS];
        int[] gateC2W = new int[LEVELS];
        int[] gateC2B = new int[LEVELS];
        if (cfg.usePriorGate()) {
            for (int i = 1; i < LEVELS; i++) {
                int numCands = (i == LEVELS - 1) ? 2 : 3;
                String prefix = "pair_estimator.prior_gates.l" + (i + 1);
                gateC1W[i] = out.appendConv3x3(model.readHalfTensor(prefix + ".conv1.0.weight"), 8, 8);
                gateC1B[i] = out.appendVec4(model.readHalfTensor(prefix + ".conv1.0.bias"), 8);
                gateC2W[i] = out.appendConv3x3(model.readHalfTensor(prefix + ".conv2.weight"), numCands, 8);
                gateC2B[i] = out.appendVec4(model.readHalfTensor(prefix + ".conv2.bias"), numCands);
            }
        }

        int rCh = cfg.refinerChannels();
        TensorInfo refProjInfo = model.tensors().get("refiner.proj.0.weight");
        if (refProjInfo == null || refProjInfo.shape().length != 4) {
            throw new IllegalStateException("Missing or invalid refiner.proj.0.weight");
        }
        int refProjW = out.appendConv1x1ScalarIn(
                model.readHalfTensor("refiner.proj.0.weight"), rCh, refProjInfo.shape()[1]);
        int refProjB = out.appendVec4(model.readHalfTensor("refiner.proj.0.bias"), rCh);

        int blocks = cfg.refinerBlocks();
        int[] refBeta = new int[blocks];
        int[] refW = new int[blocks];
        int[] refB = new int[blocks];
        for (int b = 0; b < blocks; b++) {
            String prefix = "refiner.blocks." + b;
            refBeta[b] = out.appendVec4(model.readHalfTensor(prefix + ".beta"), rCh);
            refW[b] = out.appendConv3x3(model.readHalfTensor(prefix + ".conv.weight"), rCh, rCh);
            refB[b] = out.appendVec4(model.readHalfTensor(prefix + ".conv.bias"), rCh);
        }
        int refHeadW = out.appendConv3x3(model.readHalfTensor("refiner.head.weight"), 8, rCh);
        int refHeadB = out.appendVec4(model.readHalfTensor("refiner.head.bias"), 8);

        WeightTable table = new WeightTable(
                encS2W, encS2B, encS1W, encS1B,
                decProjW, decProjB,
                decB1Beta, decB1W, decB1B,
                decB2Beta, decB2W, decB2B,
                decFlowW, decFlowB, decCtxW, decCtxB,
                gateC1W, gateC1B, gateC2W, gateC2B,
                refProjW, refProjB, refBeta, refW, refB,
                refHeadW, refHeadB
        );
        return new PackedWeights(fp16, out.vec4Count(), out.toBytes(fp16), table);
    }

    private static void validateConfig(ModelConfig cfg) throws IOException {
        if (cfg.encChannels().length != LEVELS || cfg.decChannels().length != LEVELS) {
            throw new IOException("Expected 5 pyramid levels in MCFW config");
        }
        if (cfg.ctxChannels() != 8) {
            throw new IOException("Expected ctx_channels == 8, got " + cfg.ctxChannels());
        }
        for (int i = 0; i < LEVELS; i++) {
            if (cfg.encChannels()[i] % 4 != 0 || cfg.encChannels()[i] > 24) {
                throw new IOException("Unsupported enc_channels[" + i + "]=" + cfg.encChannels()[i]);
            }
            if (cfg.decChannels()[i] % 4 != 0 || cfg.decChannels()[i] > 28) {
                throw new IOException("Unsupported dec_channels[" + i + "]=" + cfg.decChannels()[i]);
            }
        }
        if (cfg.refinerChannels() % 4 != 0 || cfg.refinerChannels() > 28) {
            throw new IOException("Unsupported refiner_channels=" + cfg.refinerChannels());
        }
        if (cfg.refinerBlocks() < 1 || cfg.refinerBlocks() > 8) {
            throw new IOException("Unsupported refiner_blocks=" + cfg.refinerBlocks());
        }
    }

    private static int[] intArray(JsonArray arr) {
        int[] out = new int[arr.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = arr.get(i).getAsInt();
        }
        return out;
    }

    private static String sha256Hex(byte[] bytes) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(bytes);
            StringBuilder sb = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                sb.append(Character.forDigit((b >>> 4) & 0xF, 16));
                sb.append(Character.forDigit(b & 0xF, 16));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    /** Accumulates packed IEEE-754 half-float {@code W4} elements with bit-exact copy. */
    private static final class HalfVec4Builder {
        private short[] halfs = new short[131072];
        private int count;

        int vec4Count() {
            return count / 4;
        }

        private void ensure(int extraHalfs) {
            int needed = count + extraHalfs;
            if (needed > halfs.length) {
                halfs = Arrays.copyOf(halfs, Math.max(needed, halfs.length * 2));
            }
        }

        private void put(short h) {
            halfs[count++] = h;
        }

        int appendVec4(short[] src, int channels) {
            int start = vec4Count();
            int vecs = (channels + 3) / 4;
            ensure(vecs * 4);
            for (int i = 0; i < vecs * 4; i++) {
                put(i < channels ? src[i] : (short) 0);
            }
            return start;
        }

        /**
         * Packs PyTorch {@code [outC, inC, 3, 3]} into {@code [ky][kx][inVec][outVec][4]} of {@code W4}
         * in column-major 4x4 blocks for outer-product FMA, where the {@code icSub}-th {@code W4}
         * holds {@code w[ov*4 + 0..3, iv*4 + icSub, ky, kx]}.
         */
        int appendConv3x3(short[] src, int outC, int inC) {
            int start = vec4Count();
            int inVecs = (inC + 3) / 4;
            int outVecs = (outC + 3) / 4;
            ensure(9 * inVecs * outVecs * 16);
            for (int ky = 0; ky < 3; ky++) {
                for (int kx = 0; kx < 3; kx++) {
                    for (int iv = 0; iv < inVecs; iv++) {
                        for (int ov = 0; ov < outVecs; ov++) {
                            for (int icSub = 0; icSub < 4; icSub++) {
                                int ic = iv * 4 + icSub;
                                for (int ocSub = 0; ocSub < 4; ocSub++) {
                                    int oc = ov * 4 + ocSub;
                                    short val = (oc < outC && ic < inC)
                                            ? src[((oc * inC + ic) * 3 + ky) * 3 + kx]
                                            : (short) 0;
                                    put(val);
                                }
                            }
                        }
                    }
                }
            }
            return start;
        }

        /**
         * Packs PyTorch {@code [outC, inC, 1, 1]} for scalar-input streaming into
         * {@code [inC][outVec]} of {@code W4}, where each {@code W4} holds {@code w[ov*4 + 0..3, ic]}.
         */
        int appendConv1x1ScalarIn(short[] src, int outC, int inC) {
            int start = vec4Count();
            int outVecs = (outC + 3) / 4;
            ensure(inC * outVecs * 4);
            for (int ic = 0; ic < inC; ic++) {
                for (int ov = 0; ov < outVecs; ov++) {
                    for (int ocSub = 0; ocSub < 4; ocSub++) {
                        int oc = ov * 4 + ocSub;
                        put(oc < outC ? src[oc * inC + ic] : (short) 0);
                    }
                }
            }
            return start;
        }

        /**
         * Packs PyTorch {@code [outC, inC, 1, 1]} into {@code [inVec][outVec][4]} of {@code W4}
         * in column-major 4x4 blocks for outer-product FMA, where the {@code icSub}-th {@code W4}
         * holds {@code w[ov*4 + 0..3, iv*4 + icSub]}.
         */
        int appendConv1x1Vec4In(short[] src, int outC, int inC) {
            int start = vec4Count();
            int inVecs = (inC + 3) / 4;
            int outVecs = (outC + 3) / 4;
            ensure(inVecs * outVecs * 16);
            for (int iv = 0; iv < inVecs; iv++) {
                for (int ov = 0; ov < outVecs; ov++) {
                    for (int icSub = 0; icSub < 4; icSub++) {
                        int ic = iv * 4 + icSub;
                        for (int ocSub = 0; ocSub < 4; ocSub++) {
                            int oc = ov * 4 + ocSub;
                            put((oc < outC && ic < inC) ? src[oc * inC + ic] : (short) 0);
                        }
                    }
                }
            }
            return start;
        }

        byte[] toBytes(boolean fp16) {
            int elemBytes = fp16 ? 2 : 4;
            byte[] bytes = new byte[count * elemBytes];
            ByteBuffer buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
            if (fp16) {
                for (int i = 0; i < count; i++) {
                    buf.putShort(halfs[i]);
                }
            } else {
                for (int i = 0; i < count; i++) {
                    buf.putFloat(Float.float16ToFloat(halfs[i]));
                }
            }
            return bytes;
        }
    }
}
