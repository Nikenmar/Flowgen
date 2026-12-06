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

import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.util.shaderc.Shaderc;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;

import static org.lwjgl.vulkan.VK10.VK_SHADER_STAGE_COMPUTE_BIT;
import static org.lwjgl.vulkan.VK10.vkCmdPushConstants;

/**
 * Puts the interface back onto generated frames in a single multi-output compute pass.
 * <p>
 * Interpolation runs on the HUD-less world alone so motion estimation never drags the
 * crosshair or hotbar across the screen. When in-place GUI alpha tracking is active
 * ({@code flags & 1 != 0}), {@code realFrame.a} carries the exact Porter-Duff HUD coverage
 * accumulated in {@code mainRenderTarget}'s alpha channel (cleared to {@code 0} right before
 * {@code Gui.render}, with vanilla's multiplicative vignette and additive glows preserving
 * alpha). That gives exact separation for both opaque and translucent HUD elements (such as
 * the semi-transparent hotbar slots over grey stone or vignetted corners) with zero extra
 * FBO, zero extra readback, and an untouched vanilla inverse crosshair.
 * <p>
 * On pixels with {@code hudAlpha == 0} (pure world, vanilla vignette, or fallback frames
 * where alpha tracking is off such as Blur+ fades), the luminance-ratio tint estimator +
 * 16-tap dark-pixel median preserves exact vignette transfer and catches any modded HUD
 * pass that did not write alpha.
 */
public final class CompositePass implements AutoCloseable {
    /** Must match the local size declared in the multi-output composite shader. */
    private static final int GROUP_X = 16;
    private static final int GROUP_Y = 8;
    /** Must match the local size declared in the diagnostic mask shader. */
    private static final int MASK_GROUP_SIZE = 8;
    /** Push-constant bit indicating {@code realFrame.a} carries exact in-place HUD coverage. */
    private static final int FLAG_HAS_GUI_ALPHA = 1;

    private static final String MULTI_HEADER = """
            #version 450
            layout(local_size_x = 16, local_size_y = 8) in;
            layout(binding = 48, rgba8) uniform readonly image2D realFrame;
            layout(binding = 49, rgba8) uniform readonly image2D realWorld;
            """;

    private static final String MULTI_BODY = """
            layout(push_constant) uniform Composite {
                float strength;
                int count;
                int flags;
            } composite;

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
                ivec2 size = imageSize(realFrame);
                ivec2 at = ivec2(gl_GlobalInvocationID.xy);
                if (any(greaterThanEqual(at, size))) {
                    return;
                }
                vec4 realRgba = imageLoad(realFrame, at);
                vec3 real = realRgba.rgb;
                bool hasGuiAlpha = (composite.flags & 1) != 0;
                float hudAlpha = hasGuiAlpha ? realRgba.a : 0.0;
                float strength = clamp(composite.strength, 0.0, 1.0);
                vec3 world = imageLoad(realWorld, at).rgb;
                float worldLuma = dot(world, LUMA) + FLOOR;

                float w;
                vec3 base;
                if (strength >= 0.999 || hudAlpha >= 0.999) {
                    // Screen open or opaque HUD pixel: copy real bit-for-bit.
                    w = 0.0;
                    base = real;
                } else if (hasGuiAlpha && abs(hudAlpha - 1.0 / 255.0) < 0.4 / 255.0) {
                    // Sentinel from GlStateManagerBlendMixin for ONE_MINUS_DST_COLOR crosshair
                    // draws: full white crosshair pixels invert each generated frame dynamically
                    // (1 - generatedWorld), while partial attack-indicator pixels stay pinned.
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
                    // Translucent HUD pixel (e.g. hotbar slot, chat box) with exact Porter-Duff
                    // coverage in realFrame.a. Measure any underlying vignette gain from nearby
                    // clean world pixels (tap.a == 0) so w = (1 - hudAlpha) * vignetteGain.
                    bool foundGain;
                    float wide = sampleNeighbourhoodGain(at, size - 1, 24, 112, true, foundGain);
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
                    // Exact fast path for bright non-HUD, non-vignetted pixels.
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
                        float wide = sampleNeighbourhoodGain(at, size - 1, 8, 48, hasGuiAlpha, foundGain);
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
            """;

    private static final LsfgPipeline.Layout MASK_LAYOUT = new LsfgPipeline.Layout(0, 4, 0, 0);
    private static final ConcurrentHashMap<Integer, byte[]> MULTI_SPIRV_CACHE = new ConcurrentHashMap<>();
    private static volatile byte[] maskSpirv;

    private final LsfgPipeline pipeline;
    private final boolean ownsPipeline;
    private final LsfgPass pass;
    private final int groupsX;
    private final int groupsY;
    private final int outputCount;
    private final boolean multiLayout;

    private CompositePass(
            LsfgPipeline pipeline,
            boolean ownsPipeline,
            LsfgPass pass,
            int groupsX,
            int groupsY,
            int outputCount,
            boolean multiLayout
    ) {
        this.pipeline = pipeline;
        this.ownsPipeline = ownsPipeline;
        this.pass = pass;
        this.groupsX = groupsX;
        this.groupsY = groupsY;
        this.outputCount = outputCount;
        this.multiLayout = multiLayout;
    }

    /**
     * Diagnostic view of HUD classification:
     * white = opaque HUD (from exact alpha or fallback residual),
     * cyan = translucent HUD with exact in-place coverage alpha,
     * green = vignette/tint carried onto generated world,
     * black = pure untouched world.
     */
    private static final String MASK_SOURCE = """
            #version 450
            layout(local_size_x = 8, local_size_y = 8) in;
            layout(binding = 48, rgba8) uniform readonly image2D generatedWorld;
            layout(binding = 49, rgba8) uniform readonly image2D realFrame;
            layout(binding = 50, rgba8) uniform readonly image2D realWorld;
            layout(binding = 51, rgba8) uniform writeonly image2D result;
            layout(push_constant) uniform MaskParams {
                float strength;
                int count;
                int flags;
            } mask;

            void main() {
                ivec2 at = ivec2(gl_GlobalInvocationID.xy);
                if (any(greaterThanEqual(at, imageSize(result)))) {
                    return;
                }
                vec4 realRgba = imageLoad(realFrame, at);
                vec3 real = realRgba.rgb;
                bool hasGuiAlpha = (mask.flags & 1) != 0;
                float hudAlpha = hasGuiAlpha ? realRgba.a : 0.0;
                vec3 world = imageLoad(realWorld, at).rgb;
                const vec3 L = vec3(0.2126, 0.7152, 0.0722);
                float gain = clamp((dot(real, L) + 2.0 / 255.0)
                        / (dot(world, L) + 2.0 / 255.0), 0.0, 1.0);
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
                } else if (residual > 96.0 / 255.0) {
                    shown = vec3(1.0);
                } else if (residual > 32.0 / 255.0 || abs(gain - 1.0) > 0.02) {
                    shown = vec3(0.0, 1.0, 0.0);
                }
                imageStore(result, at, vec4(shown, 1.0));
            }
            """;

    /** Compiles the shared single-output composite pipeline (convenience overload). */
    public static LsfgPipeline createPipeline(VkContext context) {
        return createPipeline(context, 1);
    }

    /**
     * Compiles a multi-output composite pipeline for {@code outputCount} generated frames
     * (SPIR-V cached per output count in this JVM). Evaluates {@code realFrame}/{@code realWorld}
     * and the dark-pixel tint median once per pixel and writes all composed frames in one pass.
     */
    public static LsfgPipeline createPipeline(VkContext context, int outputCount) {
        int count = Math.max(1, outputCount);
        LsfgPipeline.Layout layout = new LsfgPipeline.Layout(0, 2 + 2 * count, 0, 0);
        return LsfgPipeline.create(context, multiCompositeSpirv(count), layout, 3 * Integer.BYTES);
    }

    /** Compiles the diagnostic mask pipeline once per Vulkan device (SPIR-V cached per JVM). */
    public static LsfgPipeline createMaskPipeline(VkContext context) {
        return LsfgPipeline.create(context, maskSpirv(), MASK_LAYOUT, 3 * Integer.BYTES);
    }

    /**
     * Binds all generated and composed frames for one {@code (outputSlot, historyParity)} pair
     * onto a shared multi-output composite pipeline.
     */
    public static CompositePass bindMulti(
            VkContext context,
            LsfgDescriptorPool pool,
            LsfgPipeline sharedPipeline,
            List<VkImage2D> generatedWorlds,
            VkImage2D realFrame,
            VkImage2D realWorld,
            VkImage2D[] results
    ) {
        int count = Math.min(generatedWorlds.size(), results.length);
        LsfgPass.Builder builder = new LsfgPass.Builder()
                .storageRead(realFrame)
                .storageRead(realWorld);
        for (int i = 0; i < count; i++) {
            builder.storageRead(generatedWorlds.get(i));
        }
        for (int i = 0; i < count; i++) {
            builder.storage(results[i]);
        }
        LsfgPass pass = builder.build(context, pool, sharedPipeline);
        return new CompositePass(
                sharedPipeline,
                false,
                pass,
                ceilDiv(realFrame.width(), GROUP_X),
                ceilDiv(realFrame.height(), GROUP_Y),
                count,
                true
        );
    }

    /**
     * Binds one set of images to an already-compiled diagnostic mask pipeline.
     */
    public static CompositePass bindMask(
            VkContext context,
            LsfgDescriptorPool pool,
            LsfgPipeline sharedMaskPipeline,
            VkImage2D generatedWorld,
            VkImage2D realFrame,
            VkImage2D realWorld,
            VkImage2D result
    ) {
        LsfgPass pass = new LsfgPass.Builder()
                .storageRead(generatedWorld)
                .storageRead(realFrame)
                .storageRead(realWorld)
                .storage(result)
                .build(context, pool, sharedMaskPipeline);
        return new CompositePass(
                sharedMaskPipeline,
                false,
                pass,
                ceilDiv(result.width(), MASK_GROUP_SIZE),
                ceilDiv(result.height(), MASK_GROUP_SIZE),
                1,
                false
        );
    }

    static byte[] multiCompositeSpirv(int outputCount) {
        return MULTI_SPIRV_CACHE.computeIfAbsent(outputCount, count -> compile(buildMultiSource(count)));
    }

    static String buildMultiSource(int count) {
        StringBuilder sb = new StringBuilder(MULTI_HEADER.length() + MULTI_BODY.length() + 512);
        sb.append(MULTI_HEADER);
        for (int i = 0; i < count; i++) {
            sb.append("layout(binding = ").append(50 + i)
                    .append(", rgba8) uniform readonly image2D generatedWorld").append(i).append(";\n");
        }
        for (int i = 0; i < count; i++) {
            sb.append("layout(binding = ").append(50 + count + i)
                    .append(", rgba8) uniform writeonly image2D result").append(i).append(";\n");
        }
        sb.append(MULTI_BODY);
        for (int i = 0; i < count; i++) {
            sb.append("    if (composite.count > ").append(i).append(") {\n")
                    .append("        imageStore(result").append(i)
                    .append(", at, vec4(clamp(base + imageLoad(generatedWorld").append(i)
                    .append(", at).rgb * w, 0.0, 1.0), 1.0));\n")
                    .append("    }\n");
        }
        sb.append("}\n");
        return sb.toString();
    }

    private static byte[] maskSpirv() {
        byte[] cached = maskSpirv;
        if (cached == null) {
            cached = compile(MASK_SOURCE);
            maskSpirv = cached;
        }
        return cached;
    }

    private static byte[] compile(String source) {
        long compiler = Shaderc.shaderc_compiler_initialize();
        if (compiler == 0L) {
            throw new VkUtil.VulkanException("Could not start the shader compiler");
        }
        long options = 0L;
        long result = 0L;
        try {
            options = Shaderc.shaderc_compile_options_initialize();
            Shaderc.shaderc_compile_options_set_optimization_level(
                    options, Shaderc.shaderc_optimization_level_performance);
            result = Shaderc.shaderc_compile_into_spv(
                    compiler, source, Shaderc.shaderc_compute_shader, "composite.comp", "main", options);

            if (Shaderc.shaderc_result_get_compilation_status(result)
                    != Shaderc.shaderc_compilation_status_success) {
                throw new VkUtil.VulkanException(
                        "Compositing shader failed to compile: "
                                + Shaderc.shaderc_result_get_error_message(result));
            }

            ByteBuffer spirv = Shaderc.shaderc_result_get_bytes(result);
            byte[] code = new byte[spirv.remaining()];
            spirv.get(code);
            return code;
        } finally {
            if (result != 0L) {
                Shaderc.shaderc_result_release(result);
            }
            if (options != 0L) {
                Shaderc.shaderc_compile_options_release(options);
            }
            Shaderc.shaderc_compiler_release(compiler);
        }
    }

    /**
     * @param strength how much of the frame must be kept as the game drew it rather than
     *                 reconstructed over: one while a screen is open, the blur's own
     *                 fraction while it fades, zero otherwise.
     */
    public void record(VkCommandBuffer commandBuffer, float strength) {
        record(commandBuffer, strength, outputCount, false);
    }

    public void record(VkCommandBuffer commandBuffer, float strength, int activeOutputs) {
        record(commandBuffer, strength, activeOutputs, false);
    }

    public void record(
            VkCommandBuffer commandBuffer,
            float strength,
            int activeOutputs,
            boolean hasGuiAlpha
    ) {
        float clampedStrength = Math.max(0.0f, Math.min(1.0f, strength));
        int clampedOutputs = multiLayout ? Math.max(0, Math.min(activeOutputs, outputCount)) : 1;
        int flags = hasGuiAlpha ? FLAG_HAS_GUI_ALPHA : 0;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer push = stack.malloc(3 * Integer.BYTES);
            push.putFloat(0, clampedStrength);
            push.putInt(4, clampedOutputs);
            push.putInt(8, flags);
            vkCmdPushConstants(
                    commandBuffer,
                    pipeline.pipelineLayout(),
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    push);
        }
        LsfgPass.computeBarrier(commandBuffer);
        pass.dispatchBatched(commandBuffer, groupsX, groupsY, 0L);
    }

    private static int ceilDiv(int value, int by) {
        return (value + by - 1) / by;
    }

    @Override
    public void close() {
        if (ownsPipeline) {
            pipeline.close();
        }
    }
}
