/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.lsfg;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Map;

/**
 * The LSFG shader set, read out of the user's own copy of Lossless Scaling.
 * <p>
 * The passes are stored as SPIR-V in the DLL's resource table, so there is nothing to
 * translate — they are pulled out and handed to Vulkan as they are. Nothing here is
 * redistributed with the mod; without an installed copy of Lossless Scaling there is
 * simply no frame generation.
 * <p>
 * Resources are addressed by a formula rather than a table because that is how they are
 * laid out: a base of 49, then the pass id, then a fixed stride for the performance
 * variant and another for single precision. The whole set is 49 passes in two precisions.
 */
public final class LsfgShaders {
    private static final int BASE = 49;
    private static final int PERFORMANCE_STRIDE = 23;
    private static final int FP32_STRIDE = 49;

    private static final int MIPMAPS = 255;
    private static final int GENERATE = 256;

    private static final int[] ALPHA = {267, 268, 269, 270};
    private static final int[] BETA = {275, 276, 277, 278, 279};
    private static final int[] GAMMA = {257, 259, 260, 261, 262};
    private static final int[] DELTA = {257, 263, 264, 265, 266, 258, 271, 272, 273, 274};

    private final byte[] mipmaps;
    private final byte[] generate;
    private final byte[][] alpha;
    private final byte[][] beta;
    private final byte[][] gamma;
    private final byte[][] delta;
    private final boolean fp16;

    private LsfgShaders(
            byte[] mipmaps,
            byte[] generate,
            byte[][] alpha,
            byte[][] beta,
            byte[][] gamma,
            byte[][] delta,
            boolean fp16
    ) {
        this.mipmaps = mipmaps;
        this.generate = generate;
        this.alpha = alpha;
        this.beta = beta;
        this.gamma = gamma;
        this.delta = delta;
        this.fp16 = fp16;
    }

    /**
     * Loads one variant of the shader set.
     *
     * @param dll         path to {@code Lossless.dll}
     * @param performance the lighter passes rather than the full-quality ones
     * @param fp16        half-precision passes, which need {@code shaderFloat16}
     * @param hdr         whether the generate pass writes a 16-bit float image
     */
    public static LsfgShaders load(Path dll, boolean performance, boolean fp16, boolean hdr)
            throws IOException {
        Map<Integer, byte[]> resources = PeResources.readRcData(dll);

        // Neither of these has a performance variant: one builds the mipmap pyramid the
        // chains read, the other writes the finished frame.
        byte[] mipmaps = shader(resources, MIPMAPS, false, fp16);
        byte[] generate = patchGenerateShader(shader(resources, GENERATE, false, fp16), hdr);

        return new LsfgShaders(
                mipmaps,
                generate,
                chain(resources, ALPHA, performance, fp16),
                chain(resources, BETA, performance, fp16),
                chain(resources, GAMMA, performance, fp16),
                chain(resources, DELTA, performance, fp16),
                fp16
        );
    }

    private static byte[][] chain(Map<Integer, byte[]> resources, int[] ids, boolean performance, boolean fp16) {
        byte[][] chain = new byte[ids.length][];
        for (int i = 0; i < ids.length; i++) {
            chain[i] = shader(resources, ids[i], performance, fp16);
        }
        return chain;
    }

    private static byte[] shader(Map<Integer, byte[]> resources, int id, boolean performance, boolean fp16) {
        int key = BASE + id + (performance ? PERFORMANCE_STRIDE : 0) + (fp16 ? 0 : FP32_STRIDE);
        byte[] bytes = resources.get(key);
        if (bytes == null) {
            throw new MissingShaderException("Lossless.dll has no resource " + key + " (pass " + id + ")");
        }
        if (!isSpirv(bytes)) {
            throw new MissingShaderException("resource " + key + " (pass " + id + ") is not SPIR-V");
        }
        return bytes;
    }

    /**
     * Rewrites the generate pass so it declares the format it writes.
     * <p>
     * As shipped it relies on {@code StorageImageWriteWithoutFormat}, a capability a driver
     * need not support. Naming the format instead makes the module valid everywhere, and
     * the format has to be named anyway because it differs between the 8-bit and 16-bit
     * float outputs.
     * <p>
     * SPIR-V is a flat stream of instructions after a five-word header, each led by a word
     * carrying its length and opcode, so this is a walk rather than a parse.
     */
    static byte[] patchGenerateShader(byte[] spirv, boolean hdr) {
        final int opCapability = 17;
        final int opTypeImage = 25;
        final int capabilityStorageImageWriteWithoutFormat = 56;
        final int capabilityShader = 1;
        final int imageFormatRgba16f = 2;
        final int imageFormatRgba8 = 4;
        final int headerWords = 5;

        byte[] patched = spirv.clone();
        ByteBuffer words = ByteBuffer.wrap(patched).order(ByteOrder.LITTLE_ENDIAN);
        int wordCount = patched.length / Integer.BYTES;

        int i = headerWords;
        while (i < wordCount) {
            int instruction = words.getInt(i * Integer.BYTES);
            int length = instruction >>> 16;
            int opcode = instruction & 0xFFFF;

            if (opcode == opCapability && length >= 2
                    && words.getInt((i + 1) * Integer.BYTES) == capabilityStorageImageWriteWithoutFormat) {
                words.putInt((i + 1) * Integer.BYTES, capabilityShader);
            }

            // Word 7 is Sampled; 2 means the image is written rather than sampled, and
            // word 8 is the format that then has to be stated.
            if (opcode == opTypeImage && length >= 9 && i + 8 < wordCount
                    && words.getInt((i + 7) * Integer.BYTES) == 2) {
                words.putInt((i + 8) * Integer.BYTES, hdr ? imageFormatRgba16f : imageFormatRgba8);
            }

            // A zero length would not advance and the walk would never end.
            i += length == 0 ? 1 : length;
        }
        return patched;
    }

    private static boolean isSpirv(byte[] bytes) {
        return bytes.length >= 4
                && (bytes[0] & 0xFF) == 0x03
                && (bytes[1] & 0xFF) == 0x02
                && (bytes[2] & 0xFF) == 0x23
                && (bytes[3] & 0xFF) == 0x07;
    }

    public byte[] mipmaps() {
        return mipmaps;
    }

    public byte[] generate() {
        return generate;
    }

    public byte[][] alpha() {
        return alpha;
    }

    public byte[][] beta() {
        return beta;
    }

    public byte[][] gamma() {
        return gamma;
    }

    public byte[][] delta() {
        return delta;
    }

    /** Whether the half-precision variants were loaded. */
    public boolean fp16() {
        return fp16;
    }

    /** The installed copy of Lossless Scaling does not hold the expected passes. */
    public static final class MissingShaderException extends RuntimeException {
        public MissingShaderException(String message) {
            super(message);
        }
    }
}
