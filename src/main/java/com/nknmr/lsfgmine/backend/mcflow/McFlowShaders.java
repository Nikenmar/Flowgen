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

/**
 * Specialized, register-resident GLSL 460 compute shaders implementing {@code MCFlowNet}
 * bit-for-bit against {@code ml/mcflow/models/mcflow.py} and {@code ml/mcflow/geometry.py}.
 * <p>
 * Performance engineering:
 * <ul>
 *   <li>Native FP16 arithmetic ({@code f16vec4} packed {@code HFMA2}, zero {@code F2F} unpacks,
 *       half the register footprint) for all neural feature convolutions when {@code fp16=true},
 *       while keeping UV coordinates, homographies, L2 norms, and optical flows in FP32.</li>
 *   <li>2x1 horizontal pixel coarsening in FP16 {@code conv3x3S1Act} (one 64-thread workgroup
 *       covers 16x8 pixels), cutting weight SSBO loads by 2x and shared-memory loads by 1.5x.</li>
 *   <li>Bank-conflict-free shared-memory layout {@code tile[vecs][H][W]} (consecutive {@code tx}
 *       hits 32 distinct banks per half-warp).</li>
 *   <li>Every channel width and stencil is compile-time specialized with named scalar registers
 *       ({@code acc0..accN}) to guarantee zero GPU local-memory register spilling.</li>
 * </ul>
 */
final class McFlowShaders {
    private McFlowShaders() {
    }

    private static String preamble(boolean fp16, boolean flow32f) {
        StringBuilder sb = new StringBuilder(256);
        sb.append("#version 460\n");
        if (fp16) {
            sb.append("#extension GL_EXT_shader_16bit_storage : require\n");
            sb.append("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n");
            sb.append("#define W1 float16_t\n");
            sb.append("#define W2 f16vec2\n");
            sb.append("#define W4 f16vec4\n");
        } else {
            sb.append("#define W1 float\n");
            sb.append("#define W2 vec2\n");
            sb.append("#define W4 vec4\n");
        }
        sb.append("#define FLOW2_FMT ").append(flow32f ? "rg32f" : "rgba16f").append('\n');
        sb.append("#define FLOW4_FMT ").append(flow32f ? "rgba32f" : "rgba16f").append('\n');
        return sb.toString();
    }

    /**
     * Pass 1: Downsamples OpenGL bottom-up {@code history[curr]} into top-down {@code imgFlow}
     * ({@code W_f x H_f x 1 RGBA16F}) AND computes exact 2x2-box {@code imgHalf}
     * ({@code W_f/2 x H_f/2 RGBA16F}) in a single fused dispatch via workgroup shared memory.
     */
    static String inputPrep(boolean fp16, boolean flow32f) {
        return preamble(fp16, flow32f) + """
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(binding = 0) uniform sampler2D srcTex;
                layout(binding = 1, rgba16f) uniform writeonly image2DArray imgFlowOut;
                layout(binding = 2, rgba16f) uniform writeonly image2D imgHalfOut;
                layout(push_constant) uniform Push {
                    int dstW;
                    int dstH;
                    int flipY;
                    int pad;
                } push;

                shared vec3 sRgb[8][16];

                void main() {
                    int x = int(gl_GlobalInvocationID.x);
                    int y = int(gl_GlobalInvocationID.y);
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);

                    vec3 rgb = vec3(0.0);
                    if (x < push.dstW && y < push.dstH) {
                        vec2 uv = (vec2(x, y) + 0.5) / vec2(push.dstW, push.dstH);
                        if (push.flipY != 0) {
                            uv.y = 1.0 - uv.y;
                        }
                        rgb = textureLod(srcTex, uv, 0.0).rgb;
                        imageStore(imgFlowOut, ivec3(x, y, 0), vec4(rgb, 0.0));
                    }
                    sRgb[ly][lx] = rgb;
                    barrier();

                    if ((lx & 1) == 0 && (ly & 1) == 0) {
                        int hx = x >> 1;
                        int hy = y >> 1;
                        if (hx < (push.dstW >> 1) && hy < (push.dstH >> 1)) {
                            vec3 avg = 0.25 * (
                                    sRgb[ly][lx]
                                    + sRgb[ly][lx + 1]
                                    + sRgb[ly + 1][lx]
                                    + sRgb[ly + 1][lx + 1]);
                            imageStore(imgHalfOut, ivec2(hx, hy), vec4(avg, 0.0));
                        }
                    }
                }
                """;
    }

    /**
     * Pass 2: Specialized Stride-2 {@code Conv3x3(padding=1) + LeakyReLU(0.1)} using native
     * {@code W4} ({@code HFMA2}) outer-product accumulation.
     * <p>
     * In FP16 mode, uses 2x1 horizontal pixel coarsening ({@code local_size_x = 8, local_size_y = 8}
     * covering a {@code 16x8} output tile) with zero shared memory (full SM occupancy) and
     * horizontal input-tap reuse ({@code kx=2} of pixel A reuses {@code kx=0} of pixel B),
     * halving weight SSBO reads.
     */
    static String conv3x3S2Act(boolean fp16, boolean flow32f, int inVecs, int outVecs) {
        if (fp16) {
            return conv3x3S2ActCoarsened2x1(flow32f, inVecs, outVecs);
        }
        return conv3x3S2ActFp32(flow32f, inVecs, outVecs);
    }

    private static String conv3x3S2ActCoarsened2x1(boolean flow32f, int inVecs, int outVecs) {
        StringBuilder sb = new StringBuilder(6144);
        sb.append(preamble(true, flow32f));
        sb.append("""
                layout(local_size_x = 8, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1, rgba16f) uniform readonly image2DArray inImg;
                layout(binding = 2, rgba16f) uniform writeonly image2DArray outImg;
                layout(push_constant) uniform Push {
                    int inW;
                    int inH;
                    int outW;
                    int outH;
                    int weightOff;
                    int biasOff;
                } push;

                W4 loadIn(int gx, int gy, int layer) {
                    if (gx >= 0 && gx < push.inW && gy >= 0 && gy < push.inH) {
                        return W4(imageLoad(inImg, ivec3(gx, gy, layer)));
                    }
                    return W4(0.0);
                }

                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int oxA = int(gl_WorkGroupID.x) * 16 + lx * 2;
                    int oxB = oxA + 1;
                    int oy = int(gl_WorkGroupID.y) * 8 + ly;
                    if (oxA >= push.outW || oy >= push.outH) {
                        return;
                    }

                """);
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    W4 b").append(ov).append(" = weights.data[push.biasOff + ").append(ov).append("];\n");
            sb.append("    W4 aA").append(ov).append(" = b").append(ov).append(";\n");
            sb.append("    W4 aB").append(ov).append(" = b").append(ov).append(";\n");
        }
        sb.append("\n    int gx0 = oxA * 2 - 1;\n");
        sb.append("    int wCursor = push.weightOff;\n");
        sb.append("    for (int ky = 0; ky < 3; ky++) {\n");
        sb.append("        int gy = oy * 2 - 1 + ky;\n");
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("        W4 mid").append(iv).append(";\n");
        }
        for (int kx = 0; kx < 3; kx++) {
            sb.append("        // kx = ").append(kx).append('\n');
            for (int iv = 0; iv < inVecs; iv++) {
                sb.append("        {\n");
                if (kx == 0) {
                    sb.append("            W4 xA = loadIn(gx0 + 0, gy, ").append(iv).append(");\n");
                    sb.append("            W4 xB = loadIn(gx0 + 2, gy, ").append(iv).append(");\n");
                    sb.append("            mid").append(iv).append(" = xB;\n");
                } else if (kx == 1) {
                    sb.append("            W4 xA = loadIn(gx0 + 1, gy, ").append(iv).append(");\n");
                    sb.append("            W4 xB = loadIn(gx0 + 3, gy, ").append(iv).append(");\n");
                } else {
                    sb.append("            W4 xA = mid").append(iv).append(";\n");
                    sb.append("            W4 xB = loadIn(gx0 + 4, gy, ").append(iv).append(");\n");
                }
                for (int ov = 0; ov < outVecs; ov++) {
                    int off = ov * 4;
                    sb.append("            { W4 w0 = weights.data[wCursor + ").append(off)
                            .append("]; aA").append(ov).append(" = fma(W4(xA.x), w0, aA").append(ov)
                            .append("); aB").append(ov).append(" = fma(W4(xB.x), w0, aB").append(ov).append("); }\n");
                    sb.append("            { W4 w1 = weights.data[wCursor + ").append(off + 1)
                            .append("]; aA").append(ov).append(" = fma(W4(xA.y), w1, aA").append(ov)
                            .append("); aB").append(ov).append(" = fma(W4(xB.y), w1, aB").append(ov).append("); }\n");
                    sb.append("            { W4 w2 = weights.data[wCursor + ").append(off + 2)
                            .append("]; aA").append(ov).append(" = fma(W4(xA.z), w2, aA").append(ov)
                            .append("); aB").append(ov).append(" = fma(W4(xB.z), w2, aB").append(ov).append("); }\n");
                    if (inVecs > 1) {
                        sb.append("            { W4 w3 = weights.data[wCursor + ").append(off + 3)
                                .append("]; aA").append(ov).append(" = fma(W4(xA.w), w3, aA").append(ov)
                                .append("); aB").append(ov).append(" = fma(W4(xB.w), w3, aB").append(ov).append("); }\n");
                    }
                }
                sb.append("            wCursor += ").append(outVecs * 4).append(";\n");
                sb.append("        }\n");
            }
        }
        sb.append("    }\n\n");
        sb.append("    const W1 NEG = W1(0.1);\n");
        sb.append("    bool writeB = oxB < push.outW;\n");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    imageStore(outImg, ivec3(oxA, oy, ").append(ov)
                    .append("), vec4(max(aA").append(ov).append(", aA").append(ov).append(" * NEG)));\n");
            sb.append("    if (writeB) imageStore(outImg, ivec3(oxB, oy, ").append(ov)
                    .append("), vec4(max(aB").append(ov).append(", aB").append(ov).append(" * NEG)));\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    private static String conv3x3S2ActFp32(boolean flow32f, int inVecs, int outVecs) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append(preamble(false, flow32f));
        sb.append("""
                layout(local_size_x = 8, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1, rgba16f) uniform readonly image2DArray inImg;
                layout(binding = 2, rgba16f) uniform writeonly image2DArray outImg;
                layout(push_constant) uniform Push {
                    int inW;
                    int inH;
                    int outW;
                    int outH;
                    int weightOff;
                    int biasOff;
                } push;

                """);
        sb.append("shared W4 tile[").append(inVecs).append("][17][17];\n\n");
        sb.append("""
                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int tid = ly * 8 + lx;
                    int baseX = int(gl_WorkGroupID.x) * 16 - 1;
                    int baseY = int(gl_WorkGroupID.y) * 16 - 1;

                    for (int idx = tid; idx < 289; idx += 64) {
                        int ty = idx / 17;
                        int tx = idx % 17;
                        int gx = baseX + tx;
                        int gy = baseY + ty;
                        if (gx >= 0 && gx < push.inW && gy >= 0 && gy < push.inH) {
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(imageLoad(inImg, ivec3(gx, gy, ")
                    .append(iv).append(")));\n");
        }
        sb.append("        } else {\n");
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(0.0);\n");
        }
        sb.append("""
                        }
                    }
                    barrier();

                    int ox = int(gl_GlobalInvocationID.x);
                    int oy = int(gl_GlobalInvocationID.y);
                    if (ox >= push.outW || oy >= push.outH) {
                        return;
                    }

                """);
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    W4 acc").append(ov)
                    .append(" = weights.data[push.biasOff + ").append(ov).append("];\n");
        }
        sb.append("\n    int wCursor = push.weightOff;\n");
        sb.append("    for (int ky = 0; ky < 3; ky++) {\n");
        sb.append("        int ty = ly * 2 + ky;\n");
        sb.append("        for (int kx = 0; kx < 3; kx++) {\n");
        sb.append("            int tx = lx * 2 + kx;\n");
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            {\n");
            sb.append("                W4 x = tile[").append(iv).append("][ty][tx];\n");
            for (int ov = 0; ov < outVecs; ov++) {
                int off = ov * 4;
                sb.append("                acc").append(ov)
                        .append(" = fma(W4(x.x), weights.data[wCursor + ").append(off).append("], acc").append(ov).append(");\n");
                sb.append("                acc").append(ov)
                        .append(" = fma(W4(x.y), weights.data[wCursor + ").append(off + 1).append("], acc").append(ov).append(");\n");
                sb.append("                acc").append(ov)
                        .append(" = fma(W4(x.z), weights.data[wCursor + ").append(off + 2).append("], acc").append(ov).append(");\n");
                if (inVecs > 1) {
                    sb.append("                acc").append(ov)
                            .append(" = fma(W4(x.w), weights.data[wCursor + ").append(off + 3).append("], acc").append(ov).append(");\n");
                }
            }
            sb.append("                wCursor += ").append(outVecs * 4).append(";\n");
            sb.append("            }\n");
        }
        sb.append("        }\n");
        sb.append("    }\n\n");
        sb.append("    const W1 NEG = W1(0.1);\n");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    imageStore(outImg, ivec3(ox, oy, ").append(ov)
                    .append("), vec4(max(acc").append(ov).append(", acc").append(ov).append(" * NEG)));\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    /**
     * Pass 3: Specialized shared-memory tiled Stride-1 {@code Conv3x3(padding=1) + LeakyReLU(0.1)},
     * or {@code ResConvBlock} ({@code LeakyReLU(x + Conv3x3(x) * beta, 0.1)}) when {@code hasBeta=true}.
     * <p>
     * In FP16 mode, uses 2x1 horizontal pixel coarsening ({@code local_size_x = 8, local_size_y = 8}
     * covering a {@code 16x8} pixel tile) to share every weight load across two adjacent output
     * pixels (2x fewer weight loads, 1.5x fewer shared-memory loads) with native {@code HFMA2}.
     */
    static String conv3x3S1Act(boolean fp16, boolean flow32f, int vecs, boolean hasBeta) {
        if (fp16) {
            return conv3x3S1ActCoarsened2x1(flow32f, vecs, hasBeta);
        }
        return conv3x3S1ActFp32(flow32f, vecs, hasBeta);
    }

    private static String conv3x3S1ActCoarsened2x1(boolean flow32f, int vecs, boolean hasBeta) {
        StringBuilder sb = new StringBuilder(6144);
        sb.append(preamble(true, flow32f));
        sb.append("""
                layout(local_size_x = 8, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1, rgba16f) uniform readonly image2DArray inImg;
                layout(binding = 2, rgba16f) uniform writeonly image2DArray outImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int weightOff;
                    int biasOff;
                    int betaOff;
                    int pad;
                } push;

                """);
        sb.append("shared W4 tile[").append(vecs).append("][10][18];\n\n");
        sb.append("""
                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int tid = ly * 8 + lx;
                    int baseX = int(gl_WorkGroupID.x) * 16 - 1;
                    int baseY = int(gl_WorkGroupID.y) * 8 - 1;

                    for (int idx = tid; idx < 180; idx += 64) {
                        int ty = idx / 18;
                        int tx = idx % 18;
                        int gx = baseX + tx;
                        int gy = baseY + ty;
                        if (gx >= 0 && gx < push.w && gy >= 0 && gy < push.h) {
                """);
        for (int iv = 0; iv < vecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(imageLoad(inImg, ivec3(gx, gy, ")
                    .append(iv).append(")));\n");
        }
        sb.append("        } else {\n");
        for (int iv = 0; iv < vecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(0.0);\n");
        }
        sb.append("""
                        }
                    }
                    barrier();

                    int oxA = int(gl_WorkGroupID.x) * 16 + lx * 2;
                    int oxB = oxA + 1;
                    int oy = int(gl_WorkGroupID.y) * 8 + ly;
                    if (oxA >= push.w || oy >= push.h) {
                        return;
                    }

                """);
        for (int ov = 0; ov < vecs; ov++) {
            sb.append("    W4 b").append(ov).append(" = weights.data[push.biasOff + ").append(ov).append("];\n");
            sb.append("    W4 aA").append(ov).append(" = b").append(ov).append(";\n");
            sb.append("    W4 aB").append(ov).append(" = b").append(ov).append(";\n");
        }
        sb.append("\n    int tx0 = lx * 2;\n");
        sb.append("    int wCursor = push.weightOff;\n");
        sb.append("    for (int ky = 0; ky < 3; ky++) {\n");
        sb.append("        int ty = ly + ky;\n");
        // For each ky, loop kx = 0..2; reuse adjacent shared-memory texels across pixel A & B!
        sb.append("        for (int kx = 0; kx < 3; kx++) {\n");
        sb.append("            int txA = tx0 + kx;\n");
        sb.append("            int txB = txA + 1;\n");
        for (int iv = 0; iv < vecs; iv++) {
            sb.append("            {\n");
            sb.append("                W4 xA = tile[").append(iv).append("][ty][txA];\n");
            sb.append("                W4 xB = tile[").append(iv).append("][ty][txB];\n");
            for (int ov = 0; ov < vecs; ov++) {
                int off = ov * 4;
                sb.append("                { W4 w0 = weights.data[wCursor + ").append(off)
                        .append("]; aA").append(ov).append(" = fma(W4(xA.x), w0, aA").append(ov)
                        .append("); aB").append(ov).append(" = fma(W4(xB.x), w0, aB").append(ov).append("); }\n");
                sb.append("                { W4 w1 = weights.data[wCursor + ").append(off + 1)
                        .append("]; aA").append(ov).append(" = fma(W4(xA.y), w1, aA").append(ov)
                        .append("); aB").append(ov).append(" = fma(W4(xB.y), w1, aB").append(ov).append("); }\n");
                sb.append("                { W4 w2 = weights.data[wCursor + ").append(off + 2)
                        .append("]; aA").append(ov).append(" = fma(W4(xA.z), w2, aA").append(ov)
                        .append("); aB").append(ov).append(" = fma(W4(xB.z), w2, aB").append(ov).append("); }\n");
                sb.append("                { W4 w3 = weights.data[wCursor + ").append(off + 3)
                        .append("]; aA").append(ov).append(" = fma(W4(xA.w), w3, aA").append(ov)
                        .append("); aB").append(ov).append(" = fma(W4(xB.w), w3, aB").append(ov).append("); }\n");
            }
            sb.append("                wCursor += ").append(vecs * 4).append(";\n");
            sb.append("            }\n");
        }
        sb.append("        }\n");
        sb.append("    }\n\n");
        sb.append("    const W1 NEG = W1(0.1);\n");
        sb.append("    bool writeB = oxB < push.w;\n");
        for (int ov = 0; ov < vecs; ov++) {
            if (hasBeta) {
                sb.append("    {\n");
                sb.append("        W4 beta = weights.data[push.betaOff + ").append(ov).append("];\n");
                sb.append("        W4 vA = fma(aA").append(ov).append(", beta, tile[").append(ov)
                        .append("][ly + 1][tx0 + 1]);\n");
                sb.append("        imageStore(outImg, ivec3(oxA, oy, ").append(ov)
                        .append("), vec4(max(vA, vA * NEG)));\n");
                sb.append("        if (writeB) {\n");
                sb.append("            W4 vB = fma(aB").append(ov).append(", beta, tile[").append(ov)
                        .append("][ly + 1][tx0 + 2]);\n");
                sb.append("            imageStore(outImg, ivec3(oxB, oy, ").append(ov)
                        .append("), vec4(max(vB, vB * NEG)));\n");
                sb.append("        }\n");
                sb.append("    }\n");
            } else {
                sb.append("    imageStore(outImg, ivec3(oxA, oy, ").append(ov)
                        .append("), vec4(max(aA").append(ov).append(", aA").append(ov).append(" * NEG)));\n");
                sb.append("    if (writeB) imageStore(outImg, ivec3(oxB, oy, ").append(ov)
                        .append("), vec4(max(aB").append(ov).append(", aB").append(ov).append(" * NEG)));\n");
            }
        }
        sb.append("}\n");
        return sb.toString();
    }

    private static String conv3x3S1ActFp32(boolean flow32f, int vecs, boolean hasBeta) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append(preamble(false, flow32f));
        sb.append("""
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1, rgba16f) uniform readonly image2DArray inImg;
                layout(binding = 2, rgba16f) uniform writeonly image2DArray outImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int weightOff;
                    int biasOff;
                    int betaOff;
                    int pad;
                } push;

                """);
        sb.append("shared W4 tile[").append(vecs).append("][10][18];\n\n");
        sb.append("""
                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int tid = ly * 16 + lx;
                    int baseX = int(gl_WorkGroupID.x) * 16 - 1;
                    int baseY = int(gl_WorkGroupID.y) * 8 - 1;

                    for (int idx = tid; idx < 180; idx += 128) {
                        int ty = idx / 18;
                        int tx = idx % 18;
                        int gx = baseX + tx;
                        int gy = baseY + ty;
                        if (gx >= 0 && gx < push.w && gy >= 0 && gy < push.h) {
                """);
        for (int iv = 0; iv < vecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = imageLoad(inImg, ivec3(gx, gy, ")
                    .append(iv).append("));\n");
        }
        sb.append("        } else {\n");
        for (int iv = 0; iv < vecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = vec4(0.0);\n");
        }
        sb.append("""
                        }
                    }
                    barrier();

                    int ox = int(gl_GlobalInvocationID.x);
                    int oy = int(gl_GlobalInvocationID.y);
                    if (ox >= push.w || oy >= push.h) {
                        return;
                    }

                """);
        for (int ov = 0; ov < vecs; ov++) {
            sb.append("    vec4 acc").append(ov).append(" = weights.data[push.biasOff + ").append(ov).append("];\n");
        }
        sb.append("\n    int wCursor = push.weightOff;\n");
        sb.append("    for (int ky = 0; ky < 3; ky++) {\n");
        sb.append("        int ty = ly + ky;\n");
        sb.append("        for (int kx = 0; kx < 3; kx++) {\n");
        sb.append("            int tx = lx + kx;\n");
        for (int iv = 0; iv < vecs; iv++) {
            sb.append("            {\n");
            sb.append("                vec4 x = tile[").append(iv).append("][ty][tx];\n");
            for (int ov = 0; ov < vecs; ov++) {
                int off = ov * 4;
                sb.append("                acc").append(ov)
                        .append(" = fma(vec4(x.x), weights.data[wCursor + ").append(off).append("], acc").append(ov).append(");\n");
                sb.append("                acc").append(ov)
                        .append(" = fma(vec4(x.y), weights.data[wCursor + ").append(off + 1).append("], acc").append(ov).append(");\n");
                sb.append("                acc").append(ov)
                        .append(" = fma(vec4(x.z), weights.data[wCursor + ").append(off + 2).append("], acc").append(ov).append(");\n");
                sb.append("                acc").append(ov)
                        .append(" = fma(vec4(x.w), weights.data[wCursor + ").append(off + 3).append("], acc").append(ov).append(");\n");
            }
            sb.append("                wCursor += ").append(vecs * 4).append(";\n");
            sb.append("            }\n");
        }
        sb.append("        }\n");
        sb.append("    }\n\n");
        for (int ov = 0; ov < vecs; ov++) {
            if (hasBeta) {
                sb.append("    { vec4 v = fma(acc").append(ov)
                        .append(", weights.data[push.betaOff + ").append(ov)
                        .append("], tile[").append(ov).append("][ly + 1][lx + 1]); ")
                        .append("imageStore(outImg, ivec3(ox, oy, ").append(ov)
                        .append("), max(v, v * 0.1)); }\n");
            } else {
                sb.append("    imageStore(outImg, ivec3(ox, oy, ").append(ov)
                        .append("), max(acc").append(ov).append(", acc").append(ov).append(" * 0.1));\n");
            }
        }
        sb.append("}\n");
        return sb.toString();
    }

    /**
     * Pass 3b (MCFlow v2): Computes 8-channel multi-hypothesis cues ({@code 2 x RGBA16F}) for
     * {@code PriorGate} on levels L5..L2 (matching PyTorch {@code PriorGate.forward} bit-for-bit).
     */
    static String priorCues(boolean fp16, boolean flow32f, int levelIdx, int encVecs) {
        boolean coarsest = (levelIdx == 4);
        StringBuilder sb = new StringBuilder(4096);
        sb.append(preamble(fp16, flow32f));
        sb.append("""
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(std140, binding = 0) uniform FrameParams {
                    vec4 h01Row0;
                    vec4 h01Row1;
                    vec4 h01Row2;
                    vec4 h10Row0;
                    vec4 h10Row1;
                    vec4 h10Row2;
                    vec4 flags;
                } frameParams;
                layout(binding = 1, rgba16f) uniform readonly image2DArray featAImg;
                layout(binding = 2) uniform sampler2DArray featBTex;
                layout(binding = 3) uniform sampler2D prevFlowTex;
                layout(binding = 4, rgba16f) uniform writeonly image2DArray outCuesImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int dirFlag;
                    int pad;
                } push;

                vec2 evalHomography(vec2 uv, int dirFlag) {
                    vec4 r0 = (dirFlag == 0) ? frameParams.h01Row0 : frameParams.h10Row0;
                    vec4 r1 = (dirFlag == 0) ? frameParams.h01Row1 : frameParams.h10Row1;
                    vec4 r2 = (dirFlag == 0) ? frameParams.h01Row2 : frameParams.h10Row2;
                    float qx = r0.x * uv.x + r0.y * uv.y + r0.z;
                    float qy = r1.x * uv.x + r1.y * uv.y + r1.z;
                    float qz = r2.x * uv.x + r2.y * uv.y + r2.z;
                    if (qz > 1.0e-4) {
                        return clamp(vec2(qx / qz, qy / qz) - uv, vec2(-0.75), vec2(0.75));
                    }
                    return vec2(0.0);
                }

                void main() {
                    int ox = int(gl_GlobalInvocationID.x);
                    int oy = int(gl_GlobalInvocationID.y);
                    if (ox >= push.w || oy >= push.h) return;

                    vec2 uv = (vec2(ox, oy) + 0.5) / vec2(push.w, push.h);
                    vec2 fRot = evalHomography(uv, push.dirFlag);
                """);
        if (!coarsest) {
            sb.append("    vec2 fParent = textureLod(prevFlowTex, uv, 0.0).xy;\n");
        }
        sb.append("    float invCh = ").append(1.0f / (encVecs * 4)).append(";\n");
        sb.append("    float sumSqA = 0.0;\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    vec4 fa").append(iv)
                    .append(" = imageLoad(featAImg, ivec3(ox, oy, ").append(iv).append("));\n");
            sb.append("    sumSqA += dot(fa").append(iv).append(", fa").append(iv).append(");\n");
        }
        sb.append("    float invNormA = 1.0 / max(sqrt(sumSqA), 1.0e-4);\n\n");

        // Candidate: fRot
        sb.append("    vec2 uvRot = uv + fRot;\n");
        sb.append("    float dotRot = 0.0, sqRot = 0.0, l1Rot = 0.0;\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    { vec4 b = textureLod(featBTex, vec3(uvRot, ").append(iv)
                    .append(".0), 0.0); dotRot += dot(fa").append(iv).append(", b); sqRot += dot(b, b); ")
                    .append("vec4 d = abs(fa").append(iv).append(" - b); l1Rot += d.x + d.y + d.z + d.w; }\n");
        }
        sb.append("    float cosRot = dotRot * invNormA / max(sqrt(sqRot), 1.0e-4);\n");
        sb.append("    l1Rot *= invCh;\n\n");

        // Candidate: fZero (0, 0)
        sb.append("    float dotZero = 0.0, sqZero = 0.0, l1Zero = 0.0;\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    { vec4 b = textureLod(featBTex, vec3(uv, ").append(iv)
                    .append(".0), 0.0); dotZero += dot(fa").append(iv).append(", b); sqZero += dot(b, b); ")
                    .append("vec4 d = abs(fa").append(iv).append(" - b); l1Zero += d.x + d.y + d.z + d.w; }\n");
        }
        sb.append("    float cosZero = dotZero * invNormA / max(sqrt(sqZero), 1.0e-4);\n");
        sb.append("    l1Zero *= invCh;\n\n");

        if (coarsest) {
            sb.append("    vec4 cue0 = vec4(cosRot, l1Rot, cosZero, l1Zero);\n");
            sb.append("    vec4 cue1 = vec4(cosZero - cosRot, l1Rot - l1Zero, abs(fRot.x) * 8.0, abs(fRot.y) * 8.0);\n");
        } else {
            sb.append("    vec2 uvPar = uv + fParent;\n");
            sb.append("    float dotPar = 0.0, sqPar = 0.0, l1Par = 0.0;\n");
            for (int iv = 0; iv < encVecs; iv++) {
                sb.append("    { vec4 b = textureLod(featBTex, vec3(uvPar, ").append(iv)
                        .append(".0), 0.0); dotPar += dot(fa").append(iv).append(", b); sqPar += dot(b, b); ")
                        .append("vec4 d = abs(fa").append(iv).append(" - b); l1Par += d.x + d.y + d.z + d.w; }\n");
            }
            sb.append("    float cosPar = dotPar * invNormA / max(sqrt(sqPar), 1.0e-4);\n");
            sb.append("    l1Par *= invCh;\n");
            sb.append("    vec2 df = fParent - fRot;\n");
            sb.append("    float diffMag = sqrt(dot(df, df) + 1.0e-8) * 8.0;\n");
            sb.append("    float rotMag = sqrt(dot(fRot, fRot) + 1.0e-8) * 8.0;\n");
            sb.append("    vec4 cue0 = vec4(cosPar, l1Par, cosZero, l1Zero);\n");
            sb.append("    vec4 cue1 = vec4(cosRot, l1Rot, diffMag, rotMag);\n");
        }
        sb.append("    imageStore(outCuesImg, ivec3(ox, oy, 0), cue0);\n");
        sb.append("    imageStore(outCuesImg, ivec3(ox, oy, 1), cue1);\n");
        sb.append("}\n");
        return sb.toString();
    }

    /**
     * Pass 3c (MCFlow v2): {@code Conv3x3(8 -> K)} + hard {@code argmax} candidate selection
     * writing the winning initial flow directly into {@code flowInitOutImg}.
     */
    static String priorSelect(boolean fp16, boolean flow32f, int levelIdx) {
        boolean coarsest = (levelIdx == 4);
        StringBuilder sb = new StringBuilder(3072);
        sb.append(preamble(fp16, flow32f));
        sb.append("""
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(std140, binding = 1) uniform FrameParams {
                    vec4 h01Row0;
                    vec4 h01Row1;
                    vec4 h01Row2;
                    vec4 h10Row0;
                    vec4 h10Row1;
                    vec4 h10Row2;
                    vec4 flags;
                } frameParams;
                layout(binding = 2, rgba16f) uniform readonly image2DArray inImg;
                layout(binding = 3) uniform sampler2D prevFlowTex;
                layout(binding = 4, FLOW2_FMT) uniform writeonly image2D flowInitOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int dirFlag;
                    int weightOff;
                    int biasOff;
                } push;

                shared W4 tile[2][10][18];

                vec2 evalHomography(vec2 uv, int dirFlag) {
                    vec4 r0 = (dirFlag == 0) ? frameParams.h01Row0 : frameParams.h10Row0;
                    vec4 r1 = (dirFlag == 0) ? frameParams.h01Row1 : frameParams.h10Row1;
                    vec4 r2 = (dirFlag == 0) ? frameParams.h01Row2 : frameParams.h10Row2;
                    float qx = r0.x * uv.x + r0.y * uv.y + r0.z;
                    float qy = r1.x * uv.x + r1.y * uv.y + r1.z;
                    float qz = r2.x * uv.x + r2.y * uv.y + r2.z;
                    if (qz > 1.0e-4) {
                        return clamp(vec2(qx / qz, qy / qz) - uv, vec2(-0.75), vec2(0.75));
                    }
                    return vec2(0.0);
                }

                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int tid = ly * 16 + lx;
                    int baseX = int(gl_WorkGroupID.x) * 16 - 1;
                    int baseY = int(gl_WorkGroupID.y) * 8 - 1;

                    for (int idx = tid; idx < 180; idx += 128) {
                        int ty = idx / 18;
                        int tx = idx % 18;
                        int gx = baseX + tx;
                        int gy = baseY + ty;
                        if (gx >= 0 && gx < push.w && gy >= 0 && gy < push.h) {
                            tile[0][ty][tx] = W4(imageLoad(inImg, ivec3(gx, gy, 0)));
                            tile[1][ty][tx] = W4(imageLoad(inImg, ivec3(gx, gy, 1)));
                        } else {
                            tile[0][ty][tx] = W4(0.0);
                            tile[1][ty][tx] = W4(0.0);
                        }
                    }
                    barrier();

                    int ox = int(gl_GlobalInvocationID.x);
                    int oy = int(gl_GlobalInvocationID.y);
                    if (ox >= push.w || oy >= push.h) return;

                    W4 acc = weights.data[push.biasOff];
                    int wCursor = push.weightOff;
                    for (int ky = 0; ky < 3; ky++) {
                        int ty = ly + ky;
                        for (int kx = 0; kx < 3; kx++) {
                            int tx = lx + kx;
                            for (int iv = 0; iv < 2; iv++) {
                                W4 x = tile[iv][ty][tx];
                                acc = fma(W4(x.x), weights.data[wCursor + 0], acc);
                                acc = fma(W4(x.y), weights.data[wCursor + 1], acc);
                                acc = fma(W4(x.z), weights.data[wCursor + 2], acc);
                                acc = fma(W4(x.w), weights.data[wCursor + 3], acc);
                                wCursor += 4;
                            }
                        }
                    }

                    vec4 lg = vec4(acc);
                    vec2 uv = (vec2(ox, oy) + 0.5) / vec2(push.w, push.h);
                """);
        if (coarsest) {
            sb.append("    vec2 fSel = (lg.y > lg.x) ? vec2(0.0) : evalHomography(uv, push.dirFlag);\n");
        } else {
            sb.append("""
                        vec2 fSel;
                        if (lg.y > lg.x && lg.y >= lg.z) {
                            fSel = vec2(0.0);
                        } else if (lg.z > lg.x && lg.z > lg.y) {
                            fSel = evalHomography(uv, push.dirFlag);
                        } else {
                            fSel = textureLod(prevFlowTex, uv, 0.0).xy;
                        }
                    """);
        }
        sb.append("    imageStore(flowInitOutImg, ivec2(ox, oy), vec4(fSel, 0.0, 0.0));\n");
        sb.append("}\n");
        return sb.toString();
    }

    /**
     * Pass 4: Specialized fused per-level warp + L2-normalized local correlation + diff +
     * {@code Conv1x1(proj) + LeakyReLU(0.1)} with bank-conflict-free {@code sNormBW[encVecs][H][W]}
     * and native {@code W4} ({@code HFMA2}) projection accumulators.
     */
    static String levelCorrProj(
            boolean fp16, boolean flow32f, int levelIdx, int encVecs, int outVecs, int corrMode) {
        return levelCorrProj(fp16, flow32f, levelIdx, encVecs, outVecs, corrMode, false);
    }

    static String levelCorrProj(
            boolean fp16, boolean flow32f, int levelIdx, int encVecs, int outVecs,
            int corrMode, boolean useGatedInit) {
        if (fp16) {
            return levelCorrProjCoarsened2x1(flow32f, levelIdx, encVecs, outVecs, corrMode, useGatedInit);
        }
        return levelCorrProjFp32(flow32f, levelIdx, encVecs, outVecs, corrMode, useGatedInit);
    }

    private static String levelCorrProjCoarsened2x1(
            boolean flow32f, int levelIdx, int encVecs, int outVecs,
            int corrMode, boolean useGatedInit) {
        int r = (corrMode == 0) ? 1 : 2;
        int tileW = 16 + 2 * r;
        int tileH = 8 + 2 * r;
        int tileTotal = tileW * tileH;
        boolean coarsest = (levelIdx == 4);

        StringBuilder sb = new StringBuilder(8192);
        sb.append(preamble(true, flow32f));
        sb.append("""
                layout(local_size_x = 8, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(std140, binding = 1) uniform FrameParams {
                    vec4 h01Row0;
                    vec4 h01Row1;
                    vec4 h01Row2;
                    vec4 h10Row0;
                    vec4 h10Row1;
                    vec4 h10Row2;
                    vec4 flags;
                } frameParams;
                layout(binding = 2, rgba16f) uniform readonly image2DArray featAImg;
                layout(binding = 3) uniform sampler2DArray featBTex;
                layout(binding = 4) uniform sampler2D prevFlowTex;
                layout(binding = 5) uniform sampler2DArray prevCtxTex;
                layout(binding = 6) uniform sampler2D prevResFlowTex;
                layout(binding = 7, rgba16f) uniform writeonly image2DArray outFeatImg;
                layout(binding = 8, FLOW2_FMT) uniform writeonly image2D flowInitOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int dirFlag;
                    int weightOff;
                    int biasOff;
                } push;

                """);
        if (corrMode == 1) {
            sb.append("""
                    const ivec2 CDDC13[13] = ivec2[13](
                            ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1),
                            ivec2(-1,  0), ivec2(0,  0), ivec2(1,  0),
                            ivec2(-1,  1), ivec2(0,  1), ivec2(1,  1),
                            ivec2( 0, -2), ivec2(-2, 0), ivec2(2,  0), ivec2(0, 2));
                    """);
        }
        sb.append("shared W4 sNormBW[").append(encVecs).append("][").append(tileH)
                .append("][").append(tileW).append("];\n\n");

        if (coarsest && !useGatedInit) {
            sb.append("""
                    vec2 evalHomography(vec2 uv, int dirFlag) {
                        vec4 r0 = (dirFlag == 0) ? frameParams.h01Row0 : frameParams.h10Row0;
                        vec4 r1 = (dirFlag == 0) ? frameParams.h01Row1 : frameParams.h10Row1;
                        vec4 r2 = (dirFlag == 0) ? frameParams.h01Row2 : frameParams.h10Row2;
                        float qx = r0.x * uv.x + r0.y * uv.y + r0.z;
                        float qy = r1.x * uv.x + r1.y * uv.y + r1.z;
                        float qz = r2.x * uv.x + r2.y * uv.y + r2.z;
                        if (qz > 1.0e-4) {
                            return clamp(vec2(qx / qz, qy / qz) - uv, vec2(-0.75), vec2(0.75));
                        }
                        return vec2(0.0);
                    }

                    """);
        }

        sb.append("#define ACCUM2(VA, VB) { W4 _vA = W4(W1(VA)); W4 _vB = W4(W1(VB)); ");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("{ W4 _w = weights.data[wOff + ").append(ov)
                    .append("]; accA").append(ov).append(" = fma(_vA, _w, accA").append(ov)
                    .append("); accB").append(ov).append(" = fma(_vB, _w, accB").append(ov).append("); } ");
        }
        sb.append("wOff += ").append(outVecs).append("; }\n\n");

        sb.append("void main() {\n");
        sb.append("    int lx = int(gl_LocalInvocationID.x);\n");
        sb.append("    int ly = int(gl_LocalInvocationID.y);\n");
        sb.append("    int tid = ly * 8 + lx;\n");
        sb.append("    int baseX = int(gl_WorkGroupID.x) * 16 - ").append(r).append(";\n");
        sb.append("    int baseY = int(gl_WorkGroupID.y) * 8 - ").append(r).append(";\n");
        sb.append("    vec2 invSize = 1.0 / vec2(push.w, push.h);\n\n");

        sb.append("    for (int idx = tid; idx < ").append(tileTotal).append("; idx += 64) {\n");
        sb.append("        int ty = idx / ").append(tileW).append(";\n");
        sb.append("        int tx = idx % ").append(tileW).append(";\n");
        sb.append("        int gx = clamp(baseX + tx, 0, push.w - 1);\n");
        sb.append("        int gy = clamp(baseY + ty, 0, push.h - 1);\n");
        sb.append("        vec2 uv = (vec2(gx, gy) + 0.5) * invSize;\n");
        if (useGatedInit) {
            sb.append("        vec2 fInit = texelFetch(prevFlowTex, ivec2(gx, gy), 0).xy;\n");
        } else if (coarsest) {
            sb.append("        vec2 fInit = evalHomography(uv, push.dirFlag);\n");
        } else {
            sb.append("        vec2 fInit = textureLod(prevFlowTex, uv, 0.0).xy;\n");
        }
        sb.append("        vec2 wuv = uv + fInit;\n");
        sb.append("        float sumSq = 0.0;\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("        vec4 b").append(iv)
                    .append(" = textureLod(featBTex, vec3(wuv, ").append(iv).append(".0), 0.0);\n");
            sb.append("        sumSq += dot(b").append(iv).append(", b").append(iv).append(");\n");
        }
        sb.append("        float invNorm = 1.0 / max(sqrt(sumSq), 1.0e-4);\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("        sNormBW[").append(iv).append("][ty][tx] = W4(b")
                    .append(iv).append(" * invNorm);\n");
        }
        sb.append("    }\n");
        sb.append("    barrier();\n\n");

        sb.append("    int oxA = int(gl_WorkGroupID.x) * 16 + lx * 2;\n");
        sb.append("    int oxB = oxA + 1;\n");
        sb.append("    int oy = int(gl_WorkGroupID.y) * 8 + ly;\n");
        sb.append("    if (oxA >= push.w || oy >= push.h) return;\n");
        sb.append("    bool writeB = oxB < push.w;\n");
        sb.append("    int oxBs = min(oxB, push.w - 1);\n\n");

        sb.append("    vec2 uvA = (vec2(oxA, oy) + 0.5) * invSize;\n");
        sb.append("    vec2 uvB = (vec2(oxBs, oy) + 0.5) * invSize;\n");
        if (useGatedInit) {
            sb.append("    vec2 fInitA = texelFetch(prevFlowTex, ivec2(oxA, oy), 0).xy;\n");
            sb.append("    vec2 fInitB = texelFetch(prevFlowTex, ivec2(oxBs, oy), 0).xy;\n");
        } else if (coarsest) {
            sb.append("    vec2 fInitA = evalHomography(uvA, push.dirFlag);\n");
            sb.append("    vec2 fInitB = evalHomography(uvB, push.dirFlag);\n");
            sb.append("    imageStore(flowInitOutImg, ivec2(oxA, oy), vec4(fInitA, 0.0, 0.0));\n");
            sb.append("    if (writeB) imageStore(flowInitOutImg, ivec2(oxB, oy), vec4(fInitB, 0.0, 0.0));\n");
        } else {
            sb.append("    vec2 fInitA = textureLod(prevFlowTex, uvA, 0.0).xy;\n");
            sb.append("    vec2 fInitB = textureLod(prevFlowTex, uvB, 0.0).xy;\n");
            sb.append("    imageStore(flowInitOutImg, ivec2(oxA, oy), vec4(fInitA, 0.0, 0.0));\n");
            sb.append("    if (writeB) imageStore(flowInitOutImg, ivec2(oxB, oy), vec4(fInitB, 0.0, 0.0));\n");
        }
        sb.append("    vec2 wuvA = uvA + fInitA;\n");
        sb.append("    vec2 wuvB = uvB + fInitB;\n\n");

        sb.append("    float sumSqA = 0.0;\n");
        sb.append("    float sumSqB = 0.0;\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    W4 faA").append(iv)
                    .append(" = W4(imageLoad(featAImg, ivec3(oxA, oy, ").append(iv).append(")));\n");
            sb.append("    { vec4 _f = vec4(faA").append(iv).append("); sumSqA += dot(_f, _f); }\n");
            sb.append("    W4 faB").append(iv)
                    .append(" = W4(imageLoad(featAImg, ivec3(oxBs, oy, ").append(iv).append(")));\n");
            sb.append("    { vec4 _f = vec4(faB").append(iv).append("); sumSqB += dot(_f, _f); }\n");
        }
        sb.append("    float invNormA = 1.0 / max(sqrt(sumSqA), 1.0e-4);\n");
        sb.append("    float invNormB = 1.0 / max(sqrt(sumSqB), 1.0e-4);\n\n");

        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    W4 b").append(ov).append(" = weights.data[push.biasOff + ").append(ov).append("];\n");
            sb.append("    W4 accA").append(ov).append(" = b").append(ov).append(";\n");
            sb.append("    W4 accB").append(ov).append(" = b").append(ov).append(";\n");
        }
        sb.append("    int wOff = push.weightOff;\n");
        sb.append("    int tx0 = lx * 2 + ").append(r).append(";\n\n");

        if (corrMode == 0) {
            sb.append("    for (int dy = -1; dy <= 1; dy++) {\n");
            sb.append("        int ty = ly + ").append(r).append(" + dy;\n");
            sb.append("        for (int dx = -1; dx <= 1; dx++) {\n");
            sb.append("            int txA = tx0 + dx;\n");
            sb.append("            int txB = txA + 1;\n");
            emitCorrDot2(sb, encVecs, "            ");
            sb.append("            ACCUM2(cA, cB);\n");
            sb.append("        }\n");
            sb.append("    }\n\n");
        } else if (corrMode == 1) {
            sb.append("    for (int k = 0; k < 13; k++) {\n");
            sb.append("        int ty = ly + ").append(r).append(" + CDDC13[k].y;\n");
            sb.append("        int txA = tx0 + CDDC13[k].x;\n");
            sb.append("        int txB = txA + 1;\n");
            emitCorrDot2(sb, encVecs, "        ");
            sb.append("        ACCUM2(cA, cB);\n");
            sb.append("    }\n\n");
        } else {
            sb.append("    for (int dy = -2; dy <= 2; dy++) {\n");
            sb.append("        int ty = ly + ").append(r).append(" + dy;\n");
            sb.append("        for (int dx = -2; dx <= 2; dx++) {\n");
            sb.append("            int txA = tx0 + dx;\n");
            sb.append("            int txB = txA + 1;\n");
            emitCorrDot2(sb, encVecs, "            ");
            sb.append("            ACCUM2(cA, cB);\n");
            sb.append("        }\n");
            sb.append("    }\n\n");
        }

        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    ACCUM2(faA").append(iv).append(".x, faB").append(iv).append(".x); ")
                    .append("ACCUM2(faA").append(iv).append(".y, faB").append(iv).append(".y); ")
                    .append("ACCUM2(faA").append(iv).append(".z, faB").append(iv).append(".z); ")
                    .append("ACCUM2(faA").append(iv).append(".w, faB").append(iv).append(".w);\n");
        }
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    { vec4 dA = vec4(faA").append(iv)
                    .append(") - textureLod(featBTex, vec3(wuvA, ").append(iv).append(".0), 0.0); ")
                    .append("vec4 dB = vec4(faB").append(iv)
                    .append(") - textureLod(featBTex, vec3(wuvB, ").append(iv).append(".0), 0.0); ")
                    .append("ACCUM2(dA.x, dB.x); ACCUM2(dA.y, dB.y); ACCUM2(dA.z, dB.z); ACCUM2(dA.w, dB.w); }\n");
        }
        sb.append("    ACCUM2(fInitA.x * 8.0, fInitB.x * 8.0); ACCUM2(fInitA.y * 8.0, fInitB.y * 8.0);\n");

        if (!coarsest) {
            sb.append("    { vec4 c0A = textureLod(prevCtxTex, vec3(uvA, 0.0), 0.0); ")
                    .append("vec4 c0B = textureLod(prevCtxTex, vec3(uvB, 0.0), 0.0); ")
                    .append("ACCUM2(c0A.x, c0B.x); ACCUM2(c0A.y, c0B.y); ACCUM2(c0A.z, c0B.z); ACCUM2(c0A.w, c0B.w); }\n");
            sb.append("    { vec4 c1A = textureLod(prevCtxTex, vec3(uvA, 1.0), 0.0); ")
                    .append("vec4 c1B = textureLod(prevCtxTex, vec3(uvB, 1.0), 0.0); ")
                    .append("ACCUM2(c1A.x, c1B.x); ACCUM2(c1A.y, c1B.y); ACCUM2(c1A.z, c1B.z); ACCUM2(c1A.w, c1B.w); }\n");
        } else {
            sb.append("""
                        float hasPrev = frameParams.flags.x;
                        vec2 prA = vec2(0.0);
                        vec2 prB = vec2(0.0);
                        if (hasPrev > 0.5) {
                            float sign = (push.dirFlag == 0) ? 1.0 : -1.0;
                            prA = textureLod(prevResFlowTex, uvA, 0.0).xy * sign * 8.0;
                            prB = textureLod(prevResFlowTex, uvB, 0.0).xy * sign * 8.0;
                        }
                        ACCUM2(prA.x, prB.x); ACCUM2(prA.y, prB.y); ACCUM2(hasPrev, hasPrev);
                    """);
        }

        sb.append("    const W1 NEG = W1(0.1);\n");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    imageStore(outFeatImg, ivec3(oxA, oy, ").append(ov)
                    .append("), vec4(max(accA").append(ov).append(", accA").append(ov).append(" * NEG)));\n");
            sb.append("    if (writeB) imageStore(outFeatImg, ivec3(oxB, oy, ").append(ov)
                    .append("), vec4(max(accB").append(ov).append(", accB").append(ov).append(" * NEG)));\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    private static void emitCorrDot2(StringBuilder sb, int encVecs, String indent) {
        sb.append(indent).append("float cA = dot(vec4(faA0), vec4(sNormBW[0][ty][txA]));\n");
        sb.append(indent).append("float cB = dot(vec4(faB0), vec4(sNormBW[0][ty][txB]));\n");
        for (int iv = 1; iv < encVecs; iv++) {
            sb.append(indent).append("cA += dot(vec4(faA").append(iv)
                    .append("), vec4(sNormBW[").append(iv).append("][ty][txA]));\n");
            sb.append(indent).append("cB += dot(vec4(faB").append(iv)
                    .append("), vec4(sNormBW[").append(iv).append("][ty][txB]));\n");
        }
        sb.append(indent).append("cA *= invNormA;\n");
        sb.append(indent).append("cB *= invNormB;\n");
    }

    private static String levelCorrProjFp32(
            boolean flow32f, int levelIdx, int encVecs, int outVecs,
            int corrMode, boolean useGatedInit) {
        int r = (corrMode == 0) ? 1 : 2;
        int tileW = 16 + 2 * r;
        int tileH = 8 + 2 * r;
        int tileTotal = tileW * tileH;
        boolean coarsest = (levelIdx == 4);

        StringBuilder sb = new StringBuilder(6144);
        sb.append(preamble(false, flow32f));
        sb.append("""
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(std140, binding = 1) uniform FrameParams {
                    vec4 h01Row0;
                    vec4 h01Row1;
                    vec4 h01Row2;
                    vec4 h10Row0;
                    vec4 h10Row1;
                    vec4 h10Row2;
                    vec4 flags;
                } frameParams;
                layout(binding = 2, rgba16f) uniform readonly image2DArray featAImg;
                layout(binding = 3) uniform sampler2DArray featBTex;
                layout(binding = 4) uniform sampler2D prevFlowTex;
                layout(binding = 5) uniform sampler2DArray prevCtxTex;
                layout(binding = 6) uniform sampler2D prevResFlowTex;
                layout(binding = 7, rgba16f) uniform writeonly image2DArray outFeatImg;
                layout(binding = 8, FLOW2_FMT) uniform writeonly image2D flowInitOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int dirFlag;
                    int weightOff;
                    int biasOff;
                } push;

                """);
        if (corrMode == 1) {
            sb.append("""
                    const ivec2 CDDC13[13] = ivec2[13](
                            ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1),
                            ivec2(-1,  0), ivec2(0,  0), ivec2(1,  0),
                            ivec2(-1,  1), ivec2(0,  1), ivec2(1,  1),
                            ivec2( 0, -2), ivec2(-2, 0), ivec2(2,  0), ivec2(0, 2));
                    """);
        }
        sb.append("shared W4 sNormBW[").append(encVecs).append("][").append(tileH)
                .append("][").append(tileW).append("];\n\n");

        if (coarsest && !useGatedInit) {
            sb.append("""
                    vec2 evalHomography(vec2 uv, int dirFlag) {
                        vec4 r0 = (dirFlag == 0) ? frameParams.h01Row0 : frameParams.h10Row0;
                        vec4 r1 = (dirFlag == 0) ? frameParams.h01Row1 : frameParams.h10Row1;
                        vec4 r2 = (dirFlag == 0) ? frameParams.h01Row2 : frameParams.h10Row2;
                        float qx = r0.x * uv.x + r0.y * uv.y + r0.z;
                        float qy = r1.x * uv.x + r1.y * uv.y + r1.z;
                        float qz = r2.x * uv.x + r2.y * uv.y + r2.z;
                        if (qz > 1.0e-4) {
                            return clamp(vec2(qx / qz, qy / qz) - uv, vec2(-0.75), vec2(0.75));
                        }
                        return vec2(0.0);
                    }

                    """);
        }

        sb.append("#define ACCUM(VAL) { W4 _v = W4(W1(VAL)); ");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("acc").append(ov).append(" = fma(_v, weights.data[wOff + ")
                    .append(ov).append("], acc").append(ov).append("); ");
        }
        sb.append("wOff += ").append(outVecs).append("; }\n\n");

        sb.append("void main() {\n");
        sb.append("    int lx = int(gl_LocalInvocationID.x);\n");
        sb.append("    int ly = int(gl_LocalInvocationID.y);\n");
        sb.append("    int tid = ly * 16 + lx;\n");
        sb.append("    int baseX = int(gl_WorkGroupID.x) * 16 - ").append(r).append(";\n");
        sb.append("    int baseY = int(gl_WorkGroupID.y) * 8 - ").append(r).append(";\n");
        sb.append("    vec2 invSize = 1.0 / vec2(push.w, push.h);\n\n");

        sb.append("    for (int idx = tid; idx < ").append(tileTotal).append("; idx += 128) {\n");
        sb.append("        int ty = idx / ").append(tileW).append(";\n");
        sb.append("        int tx = idx % ").append(tileW).append(";\n");
        sb.append("        int gx = clamp(baseX + tx, 0, push.w - 1);\n");
        sb.append("        int gy = clamp(baseY + ty, 0, push.h - 1);\n");
        sb.append("        vec2 uv = (vec2(gx, gy) + 0.5) * invSize;\n");
        if (useGatedInit) {
            sb.append("        vec2 fInit = texelFetch(prevFlowTex, ivec2(gx, gy), 0).xy;\n");
        } else if (coarsest) {
            sb.append("        vec2 fInit = evalHomography(uv, push.dirFlag);\n");
        } else {
            sb.append("        vec2 fInit = textureLod(prevFlowTex, uv, 0.0).xy;\n");
        }
        sb.append("        vec2 wuv = uv + fInit;\n");
        sb.append("        float sumSq = 0.0;\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("        vec4 b").append(iv)
                    .append(" = textureLod(featBTex, vec3(wuv, ").append(iv).append(".0), 0.0);\n");
            sb.append("        sumSq += dot(b").append(iv).append(", b").append(iv).append(");\n");
        }
        sb.append("        float invNorm = 1.0 / max(sqrt(sumSq), 1.0e-4);\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("        sNormBW[").append(iv).append("][ty][tx] = W4(b")
                    .append(iv).append(" * invNorm);\n");
        }
        sb.append("    }\n");
        sb.append("    barrier();\n\n");

        sb.append("    int ox = int(gl_GlobalInvocationID.x);\n");
        sb.append("    int oy = int(gl_GlobalInvocationID.y);\n");
        sb.append("    if (ox >= push.w || oy >= push.h) return;\n\n");

        sb.append("    vec2 uv = (vec2(ox, oy) + 0.5) * invSize;\n");
        if (useGatedInit) {
            sb.append("    vec2 fInit = texelFetch(prevFlowTex, ivec2(ox, oy), 0).xy;\n");
        } else if (coarsest) {
            sb.append("    vec2 fInit = evalHomography(uv, push.dirFlag);\n");
            sb.append("    imageStore(flowInitOutImg, ivec2(ox, oy), vec4(fInit, 0.0, 0.0));\n");
        } else {
            sb.append("    vec2 fInit = textureLod(prevFlowTex, uv, 0.0).xy;\n");
            sb.append("    imageStore(flowInitOutImg, ivec2(ox, oy), vec4(fInit, 0.0, 0.0));\n");
        }
        sb.append("    vec2 wuv = uv + fInit;\n\n");

        sb.append("    float sumSqA = 0.0;\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    vec4 fa").append(iv)
                    .append(" = imageLoad(featAImg, ivec3(ox, oy, ").append(iv).append("));\n");
            sb.append("    sumSqA += dot(fa").append(iv).append(", fa").append(iv).append(");\n");
        }
        sb.append("    float invNormA = 1.0 / max(sqrt(sumSqA), 1.0e-4);\n");
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    W4 fan").append(iv).append(" = W4(fa").append(iv).append(" * invNormA);\n");
        }
        sb.append('\n');

        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    W4 acc").append(ov)
                    .append(" = weights.data[push.biasOff + ").append(ov).append("];\n");
        }
        sb.append("    int wOff = push.weightOff;\n\n");

        if (corrMode == 0) {
            sb.append("    for (int dy = -1; dy <= 1; dy++) {\n");
            sb.append("        int ty = ly + ").append(r).append(" + dy;\n");
            sb.append("        for (int dx = -1; dx <= 1; dx++) {\n");
            sb.append("            int tx = lx + ").append(r).append(" + dx;\n");
            emitCorrDot(sb, encVecs, "            ");
            sb.append("            ACCUM(c);\n");
            sb.append("        }\n");
            sb.append("    }\n\n");
        } else if (corrMode == 1) {
            sb.append("    for (int k = 0; k < 13; k++) {\n");
            sb.append("        int ty = ly + ").append(r).append(" + CDDC13[k].y;\n");
            sb.append("        int tx = lx + ").append(r).append(" + CDDC13[k].x;\n");
            emitCorrDot(sb, encVecs, "        ");
            sb.append("        ACCUM(c);\n");
            sb.append("    }\n\n");
        } else {
            sb.append("    for (int dy = -2; dy <= 2; dy++) {\n");
            sb.append("        int ty = ly + ").append(r).append(" + dy;\n");
            sb.append("        for (int dx = -2; dx <= 2; dx++) {\n");
            sb.append("            int tx = lx + ").append(r).append(" + dx;\n");
            emitCorrDot(sb, encVecs, "            ");
            sb.append("            ACCUM(c);\n");
            sb.append("        }\n");
            sb.append("    }\n\n");
        }

        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    ACCUM(fa").append(iv).append(".x); ACCUM(fa").append(iv)
                    .append(".y); ACCUM(fa").append(iv).append(".z); ACCUM(fa").append(iv).append(".w);\n");
        }
        for (int iv = 0; iv < encVecs; iv++) {
            sb.append("    { vec4 d = fa").append(iv)
                    .append(" - textureLod(featBTex, vec3(wuv, ").append(iv).append(".0), 0.0); ")
                    .append("ACCUM(d.x); ACCUM(d.y); ACCUM(d.z); ACCUM(d.w); }\n");
        }
        sb.append("    ACCUM(fInit.x * 8.0); ACCUM(fInit.y * 8.0);\n");

        if (!coarsest) {
            sb.append("    { vec4 c0 = textureLod(prevCtxTex, vec3(uv, 0.0), 0.0); ")
                    .append("ACCUM(c0.x); ACCUM(c0.y); ACCUM(c0.z); ACCUM(c0.w); }\n");
            sb.append("    { vec4 c1 = textureLod(prevCtxTex, vec3(uv, 1.0), 0.0); ")
                    .append("ACCUM(c1.x); ACCUM(c1.y); ACCUM(c1.z); ACCUM(c1.w); }\n");
        } else {
            sb.append("""
                        float hasPrev = frameParams.flags.x;
                        vec2 pr = vec2(0.0);
                        if (hasPrev > 0.5) {
                            float sign = (push.dirFlag == 0) ? 1.0 : -1.0;
                            pr = textureLod(prevResFlowTex, uv, 0.0).xy * sign * 8.0;
                        }
                        ACCUM(pr.x); ACCUM(pr.y); ACCUM(hasPrev);
                    """);
        }

        sb.append("    const W1 NEG = W1(0.1);\n");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    imageStore(outFeatImg, ivec3(ox, oy, ").append(ov)
                    .append("), vec4(max(acc").append(ov).append(", acc").append(ov).append(" * NEG)));\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    private static void emitCorrDot(StringBuilder sb, int encVecs, String indent) {
        sb.append(indent).append("W1 c = dot(fan0, sNormBW[0][ty][tx]);\n");
        for (int iv = 1; iv < encVecs; iv++) {
            sb.append(indent).append("c += dot(fan").append(iv)
                    .append(", sNormBW[").append(iv).append("][ty][tx]);\n");
        }
    }

    /**
     * Pass 5: Specialized fused decoder {@code flow_head} (native {@code W2} outer-product FMA +
     * FP32 flow update) + optional {@code ctx_head} (native {@code W4} outer-product FMA).
     * In FP16 mode, uses 2x1 horizontal pixel coarsening ({@code local_size_x = 8, local_size_y = 8}
     * covering a {@code 16x8} tile) to halve weight SSBO reads and reduce shared loads by 1.5x.
     */
    static String flowCtxHead(boolean fp16, boolean flow32f, int inVecs, boolean hasCtx) {
        if (fp16) {
            return flowCtxHeadCoarsened2x1(flow32f, inVecs, hasCtx);
        }
        return flowCtxHeadFp32(flow32f, inVecs, hasCtx);
    }

    private static String flowCtxHeadCoarsened2x1(boolean flow32f, int inVecs, boolean hasCtx) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append(preamble(true, flow32f));
        sb.append("""
                layout(local_size_x = 8, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1, rgba16f) uniform readonly image2DArray inFeatImg;
                layout(binding = 2, FLOW2_FMT) uniform readonly image2D flowInitImg;
                layout(binding = 3, FLOW2_FMT) uniform writeonly image2D flowOutImg;
                layout(binding = 4, rgba16f) uniform writeonly image2DArray ctxOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int flowWOff;
                    int flowBOff;
                    int ctxWOff;
                    int ctxBOff;
                    float maxDeltaPx;
                } push;

                """);
        sb.append("shared W4 tile[").append(inVecs).append("][10][18];\n\n");
        sb.append("""
                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int tid = ly * 8 + lx;
                    int baseX = int(gl_WorkGroupID.x) * 16 - 1;
                    int baseY = int(gl_WorkGroupID.y) * 8 - 1;

                    for (int idx = tid; idx < 180; idx += 64) {
                        int ty = idx / 18;
                        int tx = idx % 18;
                        int gx = baseX + tx;
                        int gy = baseY + ty;
                        if (gx >= 0 && gx < push.w && gy >= 0 && gy < push.h) {
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(imageLoad(inFeatImg, ivec3(gx, gy, ")
                    .append(iv).append(")));\n");
        }
        sb.append("        } else {\n");
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(0.0);\n");
        }
        sb.append("""
                        }
                    }
                    barrier();

                    int oxA = int(gl_WorkGroupID.x) * 16 + lx * 2;
                    int oxB = oxA + 1;
                    int oy = int(gl_WorkGroupID.y) * 8 + ly;
                    if (oxA >= push.w || oy >= push.h) {
                        return;
                    }
                    bool writeB = oxB < push.w;

                    W2 bFlow = weights.data[push.flowBOff].xy;
                    W2 rawDeltaA = bFlow;
                    W2 rawDeltaB = bFlow;
                    int tx0 = lx * 2;
                    int wCursor = push.flowWOff;
                    for (int ky = 0; ky < 3; ky++) {
                        int ty = ly + ky;
                        for (int kx = 0; kx < 3; kx++) {
                            int txA = tx0 + kx;
                            int txB = txA + 1;
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            {\n");
            sb.append("                W4 xA = tile[").append(iv).append("][ty][txA];\n");
            sb.append("                W4 xB = tile[").append(iv).append("][ty][txB];\n");
            sb.append("                { W2 w0 = weights.data[wCursor + 0].xy; rawDeltaA = fma(W2(xA.x), w0, rawDeltaA); rawDeltaB = fma(W2(xB.x), w0, rawDeltaB); }\n");
            sb.append("                { W2 w1 = weights.data[wCursor + 1].xy; rawDeltaA = fma(W2(xA.y), w1, rawDeltaA); rawDeltaB = fma(W2(xB.y), w1, rawDeltaB); }\n");
            sb.append("                { W2 w2 = weights.data[wCursor + 2].xy; rawDeltaA = fma(W2(xA.z), w2, rawDeltaA); rawDeltaB = fma(W2(xB.z), w2, rawDeltaB); }\n");
            sb.append("                { W2 w3 = weights.data[wCursor + 3].xy; rawDeltaA = fma(W2(xA.w), w3, rawDeltaA); rawDeltaB = fma(W2(xB.w), w3, rawDeltaB); }\n");
            sb.append("                wCursor += 4;\n");
            sb.append("            }\n");
        }
        sb.append("""
                        }
                    }

                    vec2 scale = vec2(push.maxDeltaPx / float(push.w), push.maxDeltaPx / float(push.h));
                    vec2 fInitA = imageLoad(flowInitImg, ivec2(oxA, oy)).xy;
                    imageStore(flowOutImg, ivec2(oxA, oy), vec4(fInitA + tanh(vec2(rawDeltaA)) * scale, 0.0, 0.0));
                    if (writeB) {
                        vec2 fInitB = imageLoad(flowInitImg, ivec2(oxB, oy)).xy;
                        imageStore(flowOutImg, ivec2(oxB, oy), vec4(fInitB + tanh(vec2(rawDeltaB)) * scale, 0.0, 0.0));
                    }
                """);
        if (hasCtx) {
            sb.append("\n    W4 cb0 = weights.data[push.ctxBOff + 0];\n");
            sb.append("    W4 cb1 = weights.data[push.ctxBOff + 1];\n");
            sb.append("    W4 c0A = cb0; W4 c0B = cb0;\n");
            sb.append("    W4 c1A = cb1; W4 c1B = cb1;\n");
            sb.append("    int cw = push.ctxWOff;\n");
            for (int iv = 0; iv < inVecs; iv++) {
                sb.append("    {\n");
                sb.append("        W4 xA = tile[").append(iv).append("][ly + 1][tx0 + 1];\n");
                sb.append("        W4 xB = tile[").append(iv).append("][ly + 1][tx0 + 2];\n");
                sb.append("        { W4 w = weights.data[cw + 0]; c0A = fma(W4(xA.x), w, c0A); c0B = fma(W4(xB.x), w, c0B); }\n");
                sb.append("        { W4 w = weights.data[cw + 1]; c0A = fma(W4(xA.y), w, c0A); c0B = fma(W4(xB.y), w, c0B); }\n");
                sb.append("        { W4 w = weights.data[cw + 2]; c0A = fma(W4(xA.z), w, c0A); c0B = fma(W4(xB.z), w, c0B); }\n");
                sb.append("        { W4 w = weights.data[cw + 3]; c0A = fma(W4(xA.w), w, c0A); c0B = fma(W4(xB.w), w, c0B); }\n");
                sb.append("        { W4 w = weights.data[cw + 4]; c1A = fma(W4(xA.x), w, c1A); c1B = fma(W4(xB.x), w, c1B); }\n");
                sb.append("        { W4 w = weights.data[cw + 5]; c1A = fma(W4(xA.y), w, c1A); c1B = fma(W4(xB.y), w, c1B); }\n");
                sb.append("        { W4 w = weights.data[cw + 6]; c1A = fma(W4(xA.z), w, c1A); c1B = fma(W4(xB.z), w, c1B); }\n");
                sb.append("        { W4 w = weights.data[cw + 7]; c1A = fma(W4(xA.w), w, c1A); c1B = fma(W4(xB.w), w, c1B); }\n");
                sb.append("        cw += 8;\n");
                sb.append("    }\n");
            }
            sb.append("    const W1 NEG = W1(0.1);\n");
            sb.append("    imageStore(ctxOutImg, ivec3(oxA, oy, 0), vec4(max(c0A, c0A * NEG)));\n");
            sb.append("    imageStore(ctxOutImg, ivec3(oxA, oy, 1), vec4(max(c1A, c1A * NEG)));\n");
            sb.append("    if (writeB) {\n");
            sb.append("        imageStore(ctxOutImg, ivec3(oxB, oy, 0), vec4(max(c0B, c0B * NEG)));\n");
            sb.append("        imageStore(ctxOutImg, ivec3(oxB, oy, 1), vec4(max(c1B, c1B * NEG)));\n");
            sb.append("    }\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    private static String flowCtxHeadFp32(boolean flow32f, int inVecs, boolean hasCtx) {
        StringBuilder sb = new StringBuilder(3072);
        sb.append(preamble(false, flow32f));
        sb.append("""
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1, rgba16f) uniform readonly image2DArray inFeatImg;
                layout(binding = 2, FLOW2_FMT) uniform readonly image2D flowInitImg;
                layout(binding = 3, FLOW2_FMT) uniform writeonly image2D flowOutImg;
                layout(binding = 4, rgba16f) uniform writeonly image2DArray ctxOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int flowWOff;
                    int flowBOff;
                    int ctxWOff;
                    int ctxBOff;
                    float maxDeltaPx;
                } push;

                """);
        sb.append("shared W4 tile[").append(inVecs).append("][10][18];\n\n");
        sb.append("""
                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int tid = ly * 16 + lx;
                    int baseX = int(gl_WorkGroupID.x) * 16 - 1;
                    int baseY = int(gl_WorkGroupID.y) * 8 - 1;

                    for (int idx = tid; idx < 180; idx += 128) {
                        int ty = idx / 18;
                        int tx = idx % 18;
                        int gx = baseX + tx;
                        int gy = baseY + ty;
                        if (gx >= 0 && gx < push.w && gy >= 0 && gy < push.h) {
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(imageLoad(inFeatImg, ivec3(gx, gy, ")
                    .append(iv).append(")));\n");
        }
        sb.append("        } else {\n");
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(0.0);\n");
        }
        sb.append("""
                        }
                    }
                    barrier();

                    int ox = int(gl_GlobalInvocationID.x);
                    int oy = int(gl_GlobalInvocationID.y);
                    if (ox >= push.w || oy >= push.h) {
                        return;
                    }

                    W2 rawDelta = weights.data[push.flowBOff].xy;
                    int wCursor = push.flowWOff;
                    for (int ky = 0; ky < 3; ky++) {
                        int ty = ly + ky;
                        for (int kx = 0; kx < 3; kx++) {
                            int tx = lx + kx;
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            {\n");
            sb.append("                W4 x = tile[").append(iv).append("][ty][tx];\n");
            sb.append("                rawDelta = fma(W2(x.x), weights.data[wCursor + 0].xy, rawDelta);\n");
            sb.append("                rawDelta = fma(W2(x.y), weights.data[wCursor + 1].xy, rawDelta);\n");
            sb.append("                rawDelta = fma(W2(x.z), weights.data[wCursor + 2].xy, rawDelta);\n");
            sb.append("                rawDelta = fma(W2(x.w), weights.data[wCursor + 3].xy, rawDelta);\n");
            sb.append("                wCursor += 4;\n");
            sb.append("            }\n");
        }
        sb.append("""
                        }
                    }

                    vec2 fInit = imageLoad(flowInitImg, ivec2(ox, oy)).xy;
                    vec2 scale = vec2(push.maxDeltaPx / float(push.w), push.maxDeltaPx / float(push.h));
                    vec2 flowOut = fInit + tanh(vec2(rawDelta)) * scale;
                    imageStore(flowOutImg, ivec2(ox, oy), vec4(flowOut, 0.0, 0.0));
                """);
        if (hasCtx) {
            sb.append("\n    W4 c0 = weights.data[push.ctxBOff + 0];\n");
            sb.append("    W4 c1 = weights.data[push.ctxBOff + 1];\n");
            sb.append("    int cw = push.ctxWOff;\n");
            for (int iv = 0; iv < inVecs; iv++) {
                sb.append("    {\n");
                sb.append("        W4 x = tile[").append(iv).append("][ly + 1][lx + 1];\n");
                sb.append("        c0 = fma(W4(x.x), weights.data[cw + 0], c0);\n");
                sb.append("        c0 = fma(W4(x.y), weights.data[cw + 1], c0);\n");
                sb.append("        c0 = fma(W4(x.z), weights.data[cw + 2], c0);\n");
                sb.append("        c0 = fma(W4(x.w), weights.data[cw + 3], c0);\n");
                sb.append("        c1 = fma(W4(x.x), weights.data[cw + 4], c1);\n");
                sb.append("        c1 = fma(W4(x.y), weights.data[cw + 5], c1);\n");
                sb.append("        c1 = fma(W4(x.z), weights.data[cw + 6], c1);\n");
                sb.append("        c1 = fma(W4(x.w), weights.data[cw + 7], c1);\n");
                sb.append("        cw += 8;\n");
                sb.append("    }\n");
            }
            sb.append("    const W1 NEG = W1(0.1);\n");
            sb.append("    imageStore(ctxOutImg, ivec3(ox, oy, 0), vec4(max(c0, c0 * NEG)));\n");
            sb.append("    imageStore(ctxOutImg, ivec3(ox, oy, 1), vec4(max(c1, c1 * NEG)));\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    /**
     * Pass 6: Computes forward-backward consistency occlusion maps {@code (occ_0, occ_1)} and
     * saves {@code residual_flow_01 = flow_01 - flow_rot_01} for the next real frame's temporal prior.
     */
    static String fbConsistency(boolean fp16, boolean flow32f) {
        return preamble(fp16, flow32f) + """
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(std140, binding = 0) uniform FrameParams {
                    vec4 h01Row0;
                    vec4 h01Row1;
                    vec4 h01Row2;
                    vec4 h10Row0;
                    vec4 h10Row1;
                    vec4 h10Row2;
                    vec4 flags;
                } frameParams;
                layout(binding = 1, FLOW2_FMT) uniform readonly image2D flow01Img;
                layout(binding = 2, FLOW2_FMT) uniform readonly image2D flow10Img;
                layout(binding = 3) uniform sampler2D flow01Tex;
                layout(binding = 4) uniform sampler2D flow10Tex;
                layout(binding = 5, rgba16f) uniform writeonly image2D occOutImg;
                layout(binding = 6, FLOW2_FMT) uniform writeonly image2D residualFlowOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                } push;

                vec2 evalH01(vec2 uv) {
                    float qx = frameParams.h01Row0.x * uv.x + frameParams.h01Row0.y * uv.y + frameParams.h01Row0.z;
                    float qy = frameParams.h01Row1.x * uv.x + frameParams.h01Row1.y * uv.y + frameParams.h01Row1.z;
                    float qz = frameParams.h01Row2.x * uv.x + frameParams.h01Row2.y * uv.y + frameParams.h01Row2.z;
                    if (qz > 1.0e-4) {
                        return clamp(vec2(qx / qz, qy / qz) - uv, vec2(-0.75), vec2(0.75));
                    }
                    return vec2(0.0);
                }

                void main() {
                    int ox = int(gl_GlobalInvocationID.x);
                    int oy = int(gl_GlobalInvocationID.y);
                    if (ox >= push.w || oy >= push.h) {
                        return;
                    }
                    vec2 uv = (vec2(ox, oy) + 0.5) / vec2(push.w, push.h);
                    vec2 f01 = imageLoad(flow01Img, ivec2(ox, oy)).xy;
                    vec2 f10 = imageLoad(flow10Img, ivec2(ox, oy)).xy;
                    vec2 f10w = textureLod(flow10Tex, uv + f01, 0.0).xy;
                    vec2 f01w = textureLod(flow01Tex, uv + f10, 0.0).xy;

                    vec2 d0 = f01 + f10w;
                    vec2 d1 = f10 + f01w;
                    float occ0 = tanh(sqrt(dot(d0, d0) + 1.0e-8) * 60.0);
                    float occ1 = tanh(sqrt(dot(d1, d1) + 1.0e-8) * 60.0);
                    imageStore(occOutImg, ivec2(ox, oy), vec4(occ0, occ1, 0.0, 0.0));

                    vec2 flowRot01 = evalH01(uv);
                    imageStore(residualFlowOutImg, ivec2(ox, oy), vec4(f01 - flowRot01, 0.0, 0.0));
                }
                """;
    }

    /**
     * Pass 7: Specialized per-timestep 1-step fixed-point reversal + warps + 44-ch
     * {@code refiner.proj} into native {@code W4} ({@code HFMA2}) scalar registers.
     * In FP16 mode, uses 2x1 horizontal pixel coarsening ({@code local_size_x = 8, local_size_y = 8}
     * covering a {@code 16x8} tile) to halve the 44 x 6 weight SSBO reads per pixel.
     */
    static String refinerPrepProj(boolean fp16, boolean flow32f, int enc1Vecs, int outVecs) {
        if (fp16) {
            return refinerPrepProjCoarsened2x1(flow32f, enc1Vecs, outVecs);
        }
        return refinerPrepProjFp32(flow32f, enc1Vecs, outVecs);
    }

    private static String refinerPrepProjCoarsened2x1(boolean flow32f, int enc1Vecs, int outVecs) {
        StringBuilder sb = new StringBuilder(6144);
        sb.append(preamble(true, flow32f));
        sb.append("""
                layout(local_size_x = 8, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1) uniform sampler2D imgHalf0Tex;
                layout(binding = 2) uniform sampler2D imgHalf1Tex;
                layout(binding = 3) uniform sampler2DArray feat0Tex;
                layout(binding = 4) uniform sampler2DArray feat1Tex;
                layout(binding = 5) uniform sampler2D occTex;
                layout(binding = 6) uniform sampler2D flow01Tex;
                layout(binding = 7) uniform sampler2D flow10Tex;
                layout(binding = 8, rgba16f) uniform writeonly image2DArray outFeatImg;
                layout(binding = 9, FLOW4_FMT) uniform writeonly image2D flowInitTOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int weightOff;
                    int biasOff;
                    float timestep;
                } push;

                """);
        sb.append("#define ACCUM2(VA, VB) { W4 _vA = W4(W1(VA)); W4 _vB = W4(W1(VB)); ");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("{ W4 _w = weights.data[wOff + ").append(ov)
                    .append("]; accA").append(ov).append(" = fma(_vA, _w, accA").append(ov)
                    .append("); accB").append(ov).append(" = fma(_vB, _w, accB").append(ov).append("); } ");
        }
        sb.append("wOff += ").append(outVecs).append("; }\n\n");

        sb.append("""
                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int oxA = int(gl_WorkGroupID.x) * 16 + lx * 2;
                    int oxB = oxA + 1;
                    int oy = int(gl_WorkGroupID.y) * 8 + ly;
                    if (oxA >= push.w || oy >= push.h) {
                        return;
                    }
                    bool writeB = oxB < push.w;
                    int oxBs = min(oxB, push.w - 1);

                    vec2 invSize = 1.0 / vec2(push.w, push.h);
                    vec2 uvA = (vec2(oxA, oy) + 0.5) * invSize;
                    vec2 uvB = (vec2(oxBs, oy) + 0.5) * invSize;
                    float t = push.timestep;
                    float omt = 1.0 - t;

                    vec2 f01A = textureLod(flow01Tex, uvA, 0.0).xy;
                    vec2 f10A = textureLod(flow10Tex, uvA, 0.0).xy;
                    vec2 f01AtTA = textureLod(flow01Tex, uvA - t * f01A, 0.0).xy;
                    vec2 f10AtTA = textureLod(flow10Tex, uvA - omt * f10A, 0.0).xy;
                    vec2 fT0AA = -t * f01AtTA;
                    vec2 fT1AA = omt * f01AtTA;
                    vec2 fT0BA = t * f10AtTA;
                    vec2 fT1BA = -omt * f10AtTA;
                    vec2 fT0InitA = omt * fT0AA + t * fT0BA;
                    vec2 fT1InitA = omt * fT1AA + t * fT1BA;
                    imageStore(flowInitTOutImg, ivec2(oxA, oy), vec4(fT0InitA, fT1InitA));

                    vec2 f01B = textureLod(flow01Tex, uvB, 0.0).xy;
                    vec2 f10B = textureLod(flow10Tex, uvB, 0.0).xy;
                    vec2 f01AtTB = textureLod(flow01Tex, uvB - t * f01B, 0.0).xy;
                    vec2 f10AtTB = textureLod(flow10Tex, uvB - omt * f10B, 0.0).xy;
                    vec2 fT0AB = -t * f01AtTB;
                    vec2 fT1AB = omt * f01AtTB;
                    vec2 fT0BB = t * f10AtTB;
                    vec2 fT1BB = -omt * f10AtTB;
                    vec2 fT0InitB = omt * fT0AB + t * fT0BB;
                    vec2 fT1InitB = omt * fT1AB + t * fT1BB;
                    if (writeB) {
                        imageStore(flowInitTOutImg, ivec2(oxB, oy), vec4(fT0InitB, fT1InitB));
                    }

                    vec2 uv0A = uvA + fT0InitA;
                    vec2 uv1A = uvA + fT1InitA;
                    vec2 uv0B = uvB + fT0InitB;
                    vec2 uv1B = uvB + fT1InitB;

                    vec3 i0wA = textureLod(imgHalf0Tex, uv0A, 0.0).rgb;
                    vec3 i1wA = textureLod(imgHalf1Tex, uv1A, 0.0).rgb;
                    vec3 iDiffA = i0wA - i1wA;
                    vec3 i0wB = textureLod(imgHalf0Tex, uv0B, 0.0).rgb;
                    vec3 i1wB = textureLod(imgHalf1Tex, uv1B, 0.0).rgb;
                    vec3 iDiffB = i0wB - i1wB;

                    float occ0wA = textureLod(occTex, uv0A, 0.0).r;
                    float occ1wA = textureLod(occTex, uv1A, 0.0).g;
                    float occ0wB = textureLod(occTex, uv0B, 0.0).r;
                    float occ1wB = textureLod(occTex, uv1B, 0.0).g;

                """);
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    W4 b").append(ov).append(" = weights.data[push.biasOff + ").append(ov).append("];\n");
            sb.append("    W4 accA").append(ov).append(" = b").append(ov).append(";\n");
            sb.append("    W4 accB").append(ov).append(" = b").append(ov).append(";\n");
        }
        sb.append("    int wOff = push.weightOff;\n\n");

        sb.append("    ACCUM2(i0wA.r, i0wB.r); ACCUM2(i0wA.g, i0wB.g); ACCUM2(i0wA.b, i0wB.b);\n");
        sb.append("    ACCUM2(i1wA.r, i1wB.r); ACCUM2(i1wA.g, i1wB.g); ACCUM2(i1wA.b, i1wB.b);\n");
        sb.append("    ACCUM2(iDiffA.r, iDiffB.r); ACCUM2(iDiffA.g, iDiffB.g); ACCUM2(iDiffA.b, iDiffB.b);\n");
        for (int iv = 0; iv < enc1Vecs; iv++) {
            sb.append("    { vec4 f0A = textureLod(feat0Tex, vec3(uv0A, ").append(iv)
                    .append(".0), 0.0); vec4 f0B = textureLod(feat0Tex, vec3(uv0B, ").append(iv)
                    .append(".0), 0.0); ACCUM2(f0A.x, f0B.x); ACCUM2(f0A.y, f0B.y); ACCUM2(f0A.z, f0B.z); ACCUM2(f0A.w, f0B.w); }\n");
        }
        for (int iv = 0; iv < enc1Vecs; iv++) {
            sb.append("    { vec4 f1A = textureLod(feat1Tex, vec3(uv1A, ").append(iv)
                    .append(".0), 0.0); vec4 f1B = textureLod(feat1Tex, vec3(uv1B, ").append(iv)
                    .append(".0), 0.0); ACCUM2(f1A.x, f1B.x); ACCUM2(f1A.y, f1B.y); ACCUM2(f1A.z, f1B.z); ACCUM2(f1A.w, f1B.w); }\n");
        }
        sb.append("    ACCUM2(occ0wA, occ0wB); ACCUM2(occ1wA, occ1wB);\n");
        sb.append("    ACCUM2(fT0AA.x * 8.0, fT0AB.x * 8.0); ACCUM2(fT0AA.y * 8.0, fT0AB.y * 8.0);\n");
        sb.append("    ACCUM2(fT1AA.x * 8.0, fT1AB.x * 8.0); ACCUM2(fT1AA.y * 8.0, fT1AB.y * 8.0);\n");
        sb.append("    ACCUM2(fT0BA.x * 8.0, fT0BB.x * 8.0); ACCUM2(fT0BA.y * 8.0, fT0BB.y * 8.0);\n");
        sb.append("    ACCUM2(fT1BA.x * 8.0, fT1BB.x * 8.0); ACCUM2(fT1BA.y * 8.0, fT1BB.y * 8.0);\n");
        sb.append("    ACCUM2(t, t);\n\n");

        sb.append("    const W1 NEG = W1(0.1);\n");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    imageStore(outFeatImg, ivec3(oxA, oy, ").append(ov)
                    .append("), vec4(max(accA").append(ov).append(", accA").append(ov).append(" * NEG)));\n");
            sb.append("    if (writeB) imageStore(outFeatImg, ivec3(oxB, oy, ").append(ov)
                    .append("), vec4(max(accB").append(ov).append(", accB").append(ov).append(" * NEG)));\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    private static String refinerPrepProjFp32(boolean flow32f, int enc1Vecs, int outVecs) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append(preamble(false, flow32f));
        sb.append("""
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1) uniform sampler2D imgHalf0Tex;
                layout(binding = 2) uniform sampler2D imgHalf1Tex;
                layout(binding = 3) uniform sampler2DArray feat0Tex;
                layout(binding = 4) uniform sampler2DArray feat1Tex;
                layout(binding = 5) uniform sampler2D occTex;
                layout(binding = 6) uniform sampler2D flow01Tex;
                layout(binding = 7) uniform sampler2D flow10Tex;
                layout(binding = 8, rgba16f) uniform writeonly image2DArray outFeatImg;
                layout(binding = 9, FLOW4_FMT) uniform writeonly image2D flowInitTOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int weightOff;
                    int biasOff;
                    float timestep;
                } push;

                """);
        sb.append("#define ACCUM(VAL) { W4 _v = W4(W1(VAL)); ");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("acc").append(ov).append(" = fma(_v, weights.data[wOff + ")
                    .append(ov).append("], acc").append(ov).append("); ");
        }
        sb.append("wOff += ").append(outVecs).append("; }\n\n");

        sb.append("""
                void main() {
                    int ox = int(gl_GlobalInvocationID.x);
                    int oy = int(gl_GlobalInvocationID.y);
                    if (ox >= push.w || oy >= push.h) {
                        return;
                    }
                    vec2 uv = (vec2(ox, oy) + 0.5) / vec2(push.w, push.h);
                    float t = push.timestep;
                    float omt = 1.0 - t;

                    vec2 f01 = textureLod(flow01Tex, uv, 0.0).xy;
                    vec2 f10 = textureLod(flow10Tex, uv, 0.0).xy;
                    vec2 f01AtT = textureLod(flow01Tex, uv - t * f01, 0.0).xy;
                    vec2 f10AtT = textureLod(flow10Tex, uv - omt * f10, 0.0).xy;

                    vec2 fT0A = -t * f01AtT;
                    vec2 fT1A = omt * f01AtT;
                    vec2 fT0B = t * f10AtT;
                    vec2 fT1B = -omt * f10AtT;

                    vec2 fT0Init = omt * fT0A + t * fT0B;
                    vec2 fT1Init = omt * fT1A + t * fT1B;
                    imageStore(flowInitTOutImg, ivec2(ox, oy), vec4(fT0Init, fT1Init));

                    vec2 uv0 = uv + fT0Init;
                    vec2 uv1 = uv + fT1Init;
                    vec3 i0w = textureLod(imgHalf0Tex, uv0, 0.0).rgb;
                    vec3 i1w = textureLod(imgHalf1Tex, uv1, 0.0).rgb;
                    vec3 iDiff = i0w - i1w;
                    float occ0w = textureLod(occTex, uv0, 0.0).r;
                    float occ1w = textureLod(occTex, uv1, 0.0).g;

                """);
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    W4 acc").append(ov)
                    .append(" = weights.data[push.biasOff + ").append(ov).append("];\n");
        }
        sb.append("    int wOff = push.weightOff;\n\n");

        sb.append("    ACCUM(i0w.r); ACCUM(i0w.g); ACCUM(i0w.b);\n");
        sb.append("    ACCUM(i1w.r); ACCUM(i1w.g); ACCUM(i1w.b);\n");
        sb.append("    ACCUM(iDiff.r); ACCUM(iDiff.g); ACCUM(iDiff.b);\n");
        for (int iv = 0; iv < enc1Vecs; iv++) {
            sb.append("    { vec4 f0 = textureLod(feat0Tex, vec3(uv0, ").append(iv)
                    .append(".0), 0.0); ACCUM(f0.x); ACCUM(f0.y); ACCUM(f0.z); ACCUM(f0.w); }\n");
        }
        for (int iv = 0; iv < enc1Vecs; iv++) {
            sb.append("    { vec4 f1 = textureLod(feat1Tex, vec3(uv1, ").append(iv)
                    .append(".0), 0.0); ACCUM(f1.x); ACCUM(f1.y); ACCUM(f1.z); ACCUM(f1.w); }\n");
        }
        sb.append("    ACCUM(occ0w); ACCUM(occ1w);\n");
        sb.append("    ACCUM(fT0A.x * 8.0); ACCUM(fT0A.y * 8.0);\n");
        sb.append("    ACCUM(fT1A.x * 8.0); ACCUM(fT1A.y * 8.0);\n");
        sb.append("    ACCUM(fT0B.x * 8.0); ACCUM(fT0B.y * 8.0);\n");
        sb.append("    ACCUM(fT1B.x * 8.0); ACCUM(fT1B.y * 8.0);\n");
        sb.append("    ACCUM(t);\n\n");

        sb.append("    const W1 NEG = W1(0.1);\n");
        for (int ov = 0; ov < outVecs; ov++) {
            sb.append("    imageStore(outFeatImg, ivec3(ox, oy, ").append(ov)
                    .append("), vec4(max(acc").append(ov).append(", acc").append(ov).append(" * NEG)));\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    /**
     * Pass 8: Specialized {@code refiner.head} ({@code Conv3x3(ref_ch -> 8)}) using native
     * {@code W4} ({@code HFMA2}) outer-product FMA and bank-conflict-free shared tiles.
     * In FP16 mode, uses 2x1 horizontal pixel coarsening ({@code local_size_x = 8, local_size_y = 8}
     * covering a {@code 16x8} tile) to halve weight SSBO reads and reduce shared loads by 1.5x.
     */
    static String refinerHead(boolean fp16, boolean flow32f, int inVecs) {
        if (fp16) {
            return refinerHeadCoarsened2x1(flow32f, inVecs);
        }
        return refinerHeadFp32(flow32f, inVecs);
    }

    private static String refinerHeadCoarsened2x1(boolean flow32f, int inVecs) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append(preamble(true, flow32f));
        sb.append("""
                layout(local_size_x = 8, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1, rgba16f) uniform readonly image2DArray inFeatImg;
                layout(binding = 2, FLOW4_FMT) uniform readonly image2D flowInitTImg;
                layout(binding = 3, FLOW4_FMT) uniform writeonly image2D flowTOutImg;
                layout(binding = 4, rgba16f) uniform writeonly image2D maskResOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int weightOff;
                    int biasOff;
                    float timestep;
                    float maxDeltaPx;
                    float residualRgbScale;
                } push;

                """);
        sb.append("shared W4 tile[").append(inVecs).append("][10][18];\n\n");
        sb.append("""
                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int tid = ly * 8 + lx;
                    int baseX = int(gl_WorkGroupID.x) * 16 - 1;
                    int baseY = int(gl_WorkGroupID.y) * 8 - 1;

                    for (int idx = tid; idx < 180; idx += 64) {
                        int ty = idx / 18;
                        int tx = idx % 18;
                        int gx = baseX + tx;
                        int gy = baseY + ty;
                        if (gx >= 0 && gx < push.w && gy >= 0 && gy < push.h) {
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(imageLoad(inFeatImg, ivec3(gx, gy, ")
                    .append(iv).append(")));\n");
        }
        sb.append("        } else {\n");
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(0.0);\n");
        }
        sb.append("""
                        }
                    }
                    barrier();

                    int oxA = int(gl_WorkGroupID.x) * 16 + lx * 2;
                    int oxB = oxA + 1;
                    int oy = int(gl_WorkGroupID.y) * 8 + ly;
                    if (oxA >= push.w || oy >= push.h) {
                        return;
                    }
                    bool writeB = oxB < push.w;

                    W4 b0 = weights.data[push.biasOff + 0];
                    W4 b1 = weights.data[push.biasOff + 1];
                    W4 out0A = b0; W4 out0B = b0;
                    W4 out1A = b1; W4 out1B = b1;
                    int tx0 = lx * 2;
                    int wCursor = push.weightOff;
                    for (int ky = 0; ky < 3; ky++) {
                        int ty = ly + ky;
                        for (int kx = 0; kx < 3; kx++) {
                            int txA = tx0 + kx;
                            int txB = txA + 1;
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            {\n");
            sb.append("                W4 xA = tile[").append(iv).append("][ty][txA];\n");
            sb.append("                W4 xB = tile[").append(iv).append("][ty][txB];\n");
            sb.append("                { W4 w = weights.data[wCursor + 0]; out0A = fma(W4(xA.x), w, out0A); out0B = fma(W4(xB.x), w, out0B); }\n");
            sb.append("                { W4 w = weights.data[wCursor + 1]; out0A = fma(W4(xA.y), w, out0A); out0B = fma(W4(xB.y), w, out0B); }\n");
            sb.append("                { W4 w = weights.data[wCursor + 2]; out0A = fma(W4(xA.z), w, out0A); out0B = fma(W4(xB.z), w, out0B); }\n");
            sb.append("                { W4 w = weights.data[wCursor + 3]; out0A = fma(W4(xA.w), w, out0A); out0B = fma(W4(xB.w), w, out0B); }\n");
            sb.append("                { W4 w = weights.data[wCursor + 4]; out1A = fma(W4(xA.x), w, out1A); out1B = fma(W4(xB.x), w, out1B); }\n");
            sb.append("                { W4 w = weights.data[wCursor + 5]; out1A = fma(W4(xA.y), w, out1A); out1B = fma(W4(xB.y), w, out1B); }\n");
            sb.append("                { W4 w = weights.data[wCursor + 6]; out1A = fma(W4(xA.z), w, out1A); out1B = fma(W4(xB.z), w, out1B); }\n");
            sb.append("                { W4 w = weights.data[wCursor + 7]; out1A = fma(W4(xA.w), w, out1A); out1B = fma(W4(xB.w), w, out1B); }\n");
            sb.append("                wCursor += 8;\n");
            sb.append("            }\n");
        }
        sb.append("""
                        }
                    }

                    vec2 scale = vec2(push.maxDeltaPx / float(push.w), push.maxDeltaPx / float(push.h));
                    float tc = clamp(push.timestep, 1.0e-4, 1.0 - 1.0e-4);
                    float baseLogit = log((1.0 - tc) / tc);

                    vec4 o0A = vec4(out0A);
                    vec4 o1A = vec4(out1A);
                    vec4 fInitA = imageLoad(flowInitTImg, ivec2(oxA, oy));
                    imageStore(flowTOutImg, ivec2(oxA, oy), vec4(
                            fInitA.xy + tanh(o0A.xy) * scale,
                            fInitA.zw + tanh(o0A.zw) * scale));
                    float maskA = 1.0 / (1.0 + exp(-(o1A.x + baseLogit)));
                    vec3 residualRgbA = tanh(o1A.yzw) * push.residualRgbScale;
                    imageStore(maskResOutImg, ivec2(oxA, oy), vec4(residualRgbA, maskA));

                    if (writeB) {
                        vec4 o0B = vec4(out0B);
                        vec4 o1B = vec4(out1B);
                        vec4 fInitB = imageLoad(flowInitTImg, ivec2(oxB, oy));
                        imageStore(flowTOutImg, ivec2(oxB, oy), vec4(
                                fInitB.xy + tanh(o0B.xy) * scale,
                                fInitB.zw + tanh(o0B.zw) * scale));
                        float maskB = 1.0 / (1.0 + exp(-(o1B.x + baseLogit)));
                        vec3 residualRgbB = tanh(o1B.yzw) * push.residualRgbScale;
                        imageStore(maskResOutImg, ivec2(oxB, oy), vec4(residualRgbB, maskB));
                    }
                }
                """);
        return sb.toString();
    }

    private static String refinerHeadFp32(boolean flow32f, int inVecs) {
        StringBuilder sb = new StringBuilder(3072);
        sb.append(preamble(false, flow32f));
        sb.append("""
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(std430, binding = 0) readonly buffer Weights {
                    W4 data[];
                } weights;
                layout(binding = 1, rgba16f) uniform readonly image2DArray inFeatImg;
                layout(binding = 2, FLOW4_FMT) uniform readonly image2D flowInitTImg;
                layout(binding = 3, FLOW4_FMT) uniform writeonly image2D flowTOutImg;
                layout(binding = 4, rgba16f) uniform writeonly image2D maskResOutImg;
                layout(push_constant) uniform Push {
                    int w;
                    int h;
                    int weightOff;
                    int biasOff;
                    float timestep;
                    float maxDeltaPx;
                    float residualRgbScale;
                } push;

                """);
        sb.append("shared W4 tile[").append(inVecs).append("][10][18];\n\n");
        sb.append("""
                void main() {
                    int lx = int(gl_LocalInvocationID.x);
                    int ly = int(gl_LocalInvocationID.y);
                    int tid = ly * 16 + lx;
                    int baseX = int(gl_WorkGroupID.x) * 16 - 1;
                    int baseY = int(gl_WorkGroupID.y) * 8 - 1;

                    for (int idx = tid; idx < 180; idx += 128) {
                        int ty = idx / 18;
                        int tx = idx % 18;
                        int gx = baseX + tx;
                        int gy = baseY + ty;
                        if (gx >= 0 && gx < push.w && gy >= 0 && gy < push.h) {
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(imageLoad(inFeatImg, ivec3(gx, gy, ")
                    .append(iv).append(")));\n");
        }
        sb.append("        } else {\n");
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            tile[").append(iv).append("][ty][tx] = W4(0.0);\n");
        }
        sb.append("""
                        }
                    }
                    barrier();

                    int ox = int(gl_GlobalInvocationID.x);
                    int oy = int(gl_GlobalInvocationID.y);
                    if (ox >= push.w || oy >= push.h) {
                        return;
                    }

                    W4 out0 = weights.data[push.biasOff + 0];
                    W4 out1 = weights.data[push.biasOff + 1];
                    int wCursor = push.weightOff;
                    for (int ky = 0; ky < 3; ky++) {
                        int ty = ly + ky;
                        for (int kx = 0; kx < 3; kx++) {
                            int tx = lx + kx;
                """);
        for (int iv = 0; iv < inVecs; iv++) {
            sb.append("            {\n");
            sb.append("                W4 x = tile[").append(iv).append("][ty][tx];\n");
            sb.append("                out0 = fma(W4(x.x), weights.data[wCursor + 0], out0);\n");
            sb.append("                out0 = fma(W4(x.y), weights.data[wCursor + 1], out0);\n");
            sb.append("                out0 = fma(W4(x.z), weights.data[wCursor + 2], out0);\n");
            sb.append("                out0 = fma(W4(x.w), weights.data[wCursor + 3], out0);\n");
            sb.append("                out1 = fma(W4(x.x), weights.data[wCursor + 4], out1);\n");
            sb.append("                out1 = fma(W4(x.y), weights.data[wCursor + 5], out1);\n");
            sb.append("                out1 = fma(W4(x.z), weights.data[wCursor + 6], out1);\n");
            sb.append("                out1 = fma(W4(x.w), weights.data[wCursor + 7], out1);\n");
            sb.append("                wCursor += 8;\n");
            sb.append("            }\n");
        }
        sb.append("""
                        }
                    }

                    vec4 o0 = vec4(out0);
                    vec4 o1 = vec4(out1);
                    vec2 scale = vec2(push.maxDeltaPx / float(push.w), push.maxDeltaPx / float(push.h));
                    vec4 fInit = imageLoad(flowInitTImg, ivec2(ox, oy));
                    vec2 flowT0 = fInit.xy + tanh(o0.xy) * scale;
                    vec2 flowT1 = fInit.zw + tanh(o0.zw) * scale;
                    imageStore(flowTOutImg, ivec2(ox, oy), vec4(flowT0, flowT1));

                    float tc = clamp(push.timestep, 1.0e-4, 1.0 - 1.0e-4);
                    float baseLogit = log((1.0 - tc) / tc);
                    float mask = 1.0 / (1.0 + exp(-(o1.x + baseLogit)));
                    vec3 residualRgb = tanh(o1.yzw) * push.residualRgbScale;
                    imageStore(maskResOutImg, ivec2(ox, oy), vec4(residualRgb, mask));
                }
                """);
        return sb.toString();
    }

    /**
     * Pass 9: Full-resolution multi-output synthesis with fused HUD/vignette/crosshair
     * compositing directly into the double-buffered presentation slots (zero convolutions at 1x,
     * zero intermediate full-res generated images).
     * <p>
     * Evaluates {@code realFrame}, {@code realWorld}, and the HUD/vignette classification once per
     * pixel across all {@code outputCount} generated frames, skipping all neural texture fetches
     * completely on opaque HUD / open-screen pixels. Supports raw ({@code flags & 2}) and
     * diagnostic HUD mask ({@code flags & 4}) modes via push constants.
     */
    static String fullResSynth(boolean fp16, boolean flow32f, int outputCount) {
        int count = Math.max(1, outputCount);
        StringBuilder sb = new StringBuilder(8192);
        sb.append(preamble(fp16, flow32f));
        sb.append("""
                layout(local_size_x = 16, local_size_y = 8) in;
                layout(binding = 0) uniform sampler2D src0Tex;
                layout(binding = 1) uniform sampler2D src1Tex;
                layout(binding = 2, rgba8) uniform readonly image2D realFrame;
                layout(binding = 3, rgba8) uniform readonly image2D realWorld;
                """);
        for (int i = 0; i < count; i++) {
            sb.append("layout(binding = ").append(4 + i)
                    .append(") uniform sampler2D flowTTex").append(i).append(";\n");
        }
        for (int i = 0; i < count; i++) {
            sb.append("layout(binding = ").append(4 + count + i)
                    .append(") uniform sampler2D maskResTex").append(i).append(";\n");
        }
        for (int i = 0; i < count; i++) {
            sb.append("layout(binding = ").append(4 + 2 * count + i)
                    .append(", rgba8) uniform writeonly image2D outImg").append(i).append(";\n");
        }
        sb.append("""
                layout(push_constant) uniform SynthComposite {
                    float strength;
                    int count;
                    int flags;
                } push;

                const float TINT_RESIDUAL = 32.0 / 255.0;
                const float DRAWN_RESIDUAL = 96.0 / 255.0;
                const float FLOOR = 2.0 / 255.0;
                const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
                const ivec2 AROUND[8] = ivec2[8](
                        ivec2(1, 0), ivec2(1, 1), ivec2(0, 1), ivec2(-1, 1),
                        ivec2(-1, 0), ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1));

                float sampleNeighbourhoodGain(ivec2 at, ivec2 bounds, int r0, int r1, bool skipHudAlpha, out bool ok) {
                    float candidates[16];
                    int found = 0;
                    for (int ring = 0; ring < 2; ring++) {
                        if (ring == 1 && found >= 3) {
                            break;
                        }
                        int r = ring == 0 ? r0 : r1;
                        for (int step = 0; step < 8; step++) {
                            ivec2 tap = clamp(at + AROUND[step] * r, ivec2(0), bounds);
                            vec4 tapRealRgba = imageLoad(realFrame, tap);
                            if (skipHudAlpha && tapRealRgba.a > 0.5 / 255.0) {
                                continue;
                            }
                            vec3 tapWorldRgb = imageLoad(realWorld, tap).rgb;
                            float tapWorld = dot(tapWorldRgb, LUMA) + FLOOR;
                            if (tapWorld <= 20.0 / 255.0) {
                                continue;
                            }
                            vec3 tapRealRgb = tapRealRgba.rgb;
                            float tapReal = dot(tapRealRgb, LUMA) + FLOOR;
                            float tapGain = tapReal / tapWorld;
                            vec3 tapPredicted = tapWorldRgb * tapGain;
                            float tapResidual = max(max(
                                    abs(tapRealRgb.r - tapPredicted.r),
                                    abs(tapRealRgb.g - tapPredicted.g)),
                                    abs(tapRealRgb.b - tapPredicted.b));
                            if (tapResidual < 24.0 / 255.0 && found < 16) {
                                float tapLit = tapWorld - FLOOR;
                                if (tapLit > FLOOR) {
                                    tapGain += (tapGain - 1.0) * FLOOR / tapLit;
                                }
                                tapGain = clamp(tapGain, 0.0, 1.0);
                                int pos = found;
                                while (pos > 0 && candidates[pos - 1] > tapGain) {
                                    candidates[pos] = candidates[pos - 1];
                                    pos--;
                                }
                                candidates[pos] = tapGain;
                                found++;
                            }
                        }
                    }
                    ok = found > 0;
                    return ok ? candidates[found >> 1] : 1.0;
                }

                void main() {
                    ivec2 pxOut = ivec2(gl_GlobalInvocationID.xy);
                    ivec2 size = imageSize(outImg0);
                    if (any(greaterThanEqual(pxOut, size))) {
                        return;
                    }

                    bool hasGuiAlpha = (push.flags & 1) != 0;
                    bool rawOnly = (push.flags & 2) != 0;
                    bool maskOnly = (push.flags & 4) != 0;

                    if (maskOnly) {
                        vec4 realRgba = imageLoad(realFrame, pxOut);
                        vec3 real = realRgba.rgb;
                        float hudAlpha = hasGuiAlpha ? realRgba.a : 0.0;
                        vec3 world = imageLoad(realWorld, pxOut).rgb;
                        float gain = clamp((dot(real, LUMA) + FLOOR) / (dot(world, LUMA) + FLOOR), 0.0, 1.0);
                        vec3 predicted = world * gain;
                        float residual = max(max(abs(real.r - predicted.r), abs(real.g - predicted.g)),
                                             abs(real.b - predicted.b));
                        vec3 shown = vec3(0.0);
                        if (hudAlpha >= 0.999) {
                            shown = vec3(1.0);
                        } else if (hasGuiAlpha && abs(hudAlpha - 1.0 / 255.0) < 0.4 / 255.0
                                && all(lessThan(abs(real + world - vec3(1.0)), vec3(8.0 / 255.0)))) {
                            shown = vec3(1.0, 0.0, 1.0);
                        } else if (hudAlpha > 0.5 / 255.0) {
                            shown = vec3(0.0, hudAlpha, 1.0);
                        } else if (residual > DRAWN_RESIDUAL) {
                            shown = vec3(1.0);
                        } else if (residual > TINT_RESIDUAL || abs(gain - 1.0) > 0.02) {
                            shown = vec3(0.0, 1.0, 0.0);
                        }
                        imageStore(outImg0, pxOut, vec4(shown, 1.0));
                        return;
                    }

                    float w = 1.0;
                    vec3 base = vec3(0.0);
                    if (!rawOnly) {
                        vec4 realRgba = imageLoad(realFrame, pxOut);
                        vec3 real = realRgba.rgb;
                        float hudAlpha = hasGuiAlpha ? realRgba.a : 0.0;
                        float strength = clamp(push.strength, 0.0, 1.0);
                        if (strength >= 0.999 || hudAlpha >= 0.999) {
                            // Opaque HUD or open screen: write real bit-for-bit and skip all warps.
                """);
        for (int i = 0; i < count; i++) {
            sb.append("            if (push.count > ").append(i)
                    .append(") { imageStore(outImg").append(i).append(", pxOut, vec4(real, 1.0)); }\n");
        }
        sb.append("""
                            return;
                        }
                        vec3 world = imageLoad(realWorld, pxOut).rgb;
                        float worldLuma = dot(world, LUMA) + FLOOR;
                        if (hasGuiAlpha && abs(hudAlpha - 1.0 / 255.0) < 0.4 / 255.0) {
                            // Sentinel from GlStateManagerBlendMixin for ONE_MINUS_DST_COLOR crosshair.
                            if (all(lessThan(abs(real + world - vec3(1.0)), vec3(8.0 / 255.0)))) {
                                w = -1.0;
                                base = vec3(1.0);
                            } else if (any(greaterThan(abs(real - world), vec3(4.0 / 255.0)))) {
                                w = 0.0;
                                base = real;
                            } else {
                                float alpha = clamp(max(hudAlpha, strength), 0.0, 1.0);
                                w = 1.0 - alpha;
                                base = real - world * w;
                            }
                        } else if (hudAlpha > 0.5 / 255.0) {
                            bool foundGain;
                            float wide = sampleNeighbourhoodGain(pxOut, size - 1, 24, 112, true, foundGain);
                            float vignetteGain = 1.0;
                            if (foundGain) {
                                float believable = smoothstep(1.0 / 255.0, 6.0 / 255.0, abs(wide - 1.0));
                                vignetteGain = clamp(mix(1.0, wide, believable), 0.0, 1.0);
                            }
                            float wExact = (1.0 - hudAlpha) * vignetteGain;
                            float alpha = clamp(max(1.0 - wExact, strength), 0.0, 1.0);
                            w = 1.0 - alpha;
                            base = real - world * w;
                        } else if (all(equal(real, world)) && worldLuma >= 32.0 / 255.0) {
                            w = 1.0 - strength;
                            base = real - world * w;
                        } else {
                            float realLuma = dot(real, LUMA) + FLOOR;
                            float measured = realLuma / worldLuma;
                            float lit = worldLuma - FLOOR;
                            if (lit > FLOOR) {
                                measured += (measured - 1.0) * FLOOR / lit;
                            }
                            float trust = smoothstep(8.0 / 255.0, 32.0 / 255.0, worldLuma);
                            if (trust < 0.99) {
                                bool foundGain;
                                float wide = sampleNeighbourhoodGain(pxOut, size - 1, 8, 48, hasGuiAlpha, foundGain);
                                if (foundGain) {
                                    measured = mix(wide, measured, trust);
                                    trust = 1.0;
                                }
                            }
                            float believable = smoothstep(1.0 / 255.0, 6.0 / 255.0, abs(measured - 1.0));
                            float gain = clamp(mix(1.0, measured, trust * believable), 0.0, 1.0);
                            vec3 predicted = world * gain;
                            float residual = max(max(abs(real.r - predicted.r), abs(real.g - predicted.g)),
                                                 abs(real.b - predicted.b));
                            float brightened = smoothstep(4.0 / 255.0, 24.0 / 255.0, realLuma - worldLuma);
                            vec3 centredWorld = world - dot(world, vec3(1.0 / 3.0));
                            vec3 centredReal = real - dot(real, vec3(1.0 / 3.0));
                            float spread = dot(centredWorld, centredWorld);
                            float slope = dot(centredWorld, centredReal) / max(spread, 1.0e-6);
                            float chromatic = smoothstep(10.0 / 255.0, 28.0 / 255.0, sqrt(spread));
                            float opacity = chromatic * clamp(1.0 - slope, 0.0, 1.0);
                            float alpha = clamp(max(max(max(max(1.0 - gain, brightened), opacity),
                                    strength),
                                    smoothstep(TINT_RESIDUAL, DRAWN_RESIDUAL, residual)), 0.0, 1.0);
                            w = 1.0 - alpha;
                            base = real - world * w;
                        }
                    }

                    vec2 uvTop = vec2(
                            (float(pxOut.x) + 0.5) / float(size.x),
                            (float(size.y - 1 - pxOut.y) + 0.5) / float(size.y));
                """);
        for (int i = 0; i < count; i++) {
            sb.append("    if (push.count > ").append(i).append(") {\n");
            sb.append("        vec4 flows = textureLod(flowTTex").append(i).append(", uvTop, 0.0);\n");
            sb.append("        vec4 maskRes = textureLod(maskResTex").append(i).append(", uvTop, 0.0);\n");
            sb.append("        vec2 uv0Top = uvTop + flows.xy;\n");
            sb.append("        vec2 uv1Top = uvTop + flows.zw;\n");
            sb.append("        vec3 w0 = textureLod(src0Tex, vec2(uv0Top.x, 1.0 - uv0Top.y), 0.0).rgb;\n");
            sb.append("        vec3 w1 = textureLod(src1Tex, vec2(uv1Top.x, 1.0 - uv1Top.y), 0.0).rgb;\n");
            sb.append("        float m = maskRes.a;\n");
            sb.append("        vec3 pred = clamp(m * w0 + (1.0 - m) * w1 + maskRes.rgb, vec3(0.0), vec3(1.0));\n");
            sb.append("        vec3 rgb = rawOnly ? pred : clamp(base + pred * w, 0.0, 1.0);\n");
            sb.append("        imageStore(outImg").append(i).append(", pxOut, vec4(rgb, 1.0));\n");
            sb.append("    }\n");
        }
        sb.append("}\n");
        return sb.toString();
    }
}
