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

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.util.shaderc.Shaderc;
import org.lwjgl.vulkan.VkCommandBuffer;

import java.nio.ByteBuffer;

/**
 * Puts the interface back onto a generated frame.
 * <p>
 * Interpolation runs on the world alone. Feeding it the interface as well is what makes
 * frame generation applied from outside the game smear a crosshair across the screen: the
 * motion search has no reason to believe a hotbar is pinned in place, so it drags it along
 * with whatever is moving behind it.
 * <p>
 * Where the interface is, is found by difference: a real frame is the world with the
 * interface drawn over it, so any pixel the two disagree on is one the interface touched.
 * Those pixels are taken from the real frame and the rest from the generated world.
 * <p>
 * Adding the difference back instead — {@code generated + real - world} — is the obvious
 * thing and is wrong wherever the interface is translucent. Half of a hotbar slot's pixel
 * is world, so half the disagreement between the generated world and the real one survives
 * into the result and reads as coloured fringing that follows the motion. The same leak
 * puts the world's lighting through the pause menu's dimming. Choosing per pixel instead of
 * blending costs the world behind a translucent element its interpolation, which is a
 * stutter confined to exactly the pixels an interface is drawn on, and invisible next to
 * the fringing it replaces.
 * <p>
 * This is the one shader the mod writes itself, so it is compiled at runtime — Vulkan
 * accepts only SPIR-V, and the LSFG passes arrive already in that form with no compiler
 * alongside them.
 */
public final class CompositePass implements AutoCloseable {
    /** Must match the local size declared in the shader. */
    private static final int GROUP_SIZE = 8;

    /**
     * Bindings start at 48 to match what the LSFG passes expect of storage images, so one
     * descriptor-writing path serves every pass in the mod.
     */
    private static final String SOURCE = """
            #version 450
            layout(local_size_x = 8, local_size_y = 8) in;
            layout(binding = 48, rgba8) uniform readonly image2D generatedWorld;
            layout(binding = 49, rgba8) uniform readonly image2D realFrame;
            layout(binding = 50, rgba8) uniform readonly image2D realWorld;
            layout(binding = 51, rgba8) uniform writeonly image2D result;

            void main() {
                ivec2 at = ivec2(gl_GlobalInvocationID.xy);
                if (any(greaterThanEqual(at, imageSize(result)))) {
                    return;
                }
                vec3 generated = imageLoad(generatedWorld, at).rgb;
                vec3 real = imageLoad(realFrame, at).rgb;
                vec3 world = imageLoad(realWorld, at).rgb;

                // A pixel the finished frame and the world disagree on is one the interface
                // touched. The threshold is above eight-bit rounding and below anything an
                // interface actually draws.
                float drawn = max(max(abs(real.r - world.r), abs(real.g - world.g)),
                                  abs(real.b - world.b));
                vec3 composed = drawn > (2.0 / 255.0) ? real : generated;
                imageStore(result, at, vec4(composed, 1.0));
            }
            """;

    private final LsfgPipeline pipeline;
    private final LsfgPass pass;
    private final int groupsX;
    private final int groupsY;

    private CompositePass(LsfgPipeline pipeline, LsfgPass pass, int groupsX, int groupsY) {
        this.pipeline = pipeline;
        this.pass = pass;
        this.groupsX = groupsX;
        this.groupsY = groupsY;
    }

    /**
     * @param generatedWorld the interpolated world, with no interface on it
     * @param realFrame      the frame the game drew, interface included
     * @param realWorld      that same frame's world, captured before the interface
     * @param result         where the composed frame is written
     */
    public static CompositePass create(
            VkContext context,
            LsfgDescriptorPool pool,
            VkImage2D generatedWorld,
            VkImage2D realFrame,
            VkImage2D realWorld,
            VkImage2D result
    ) {
        LsfgPipeline pipeline = LsfgPipeline.create(
                context, compile(), new LsfgPipeline.Layout(0, 4, 0, 0));
        try {
            LsfgPass pass = new LsfgPass.Builder()
                    .storage(generatedWorld)
                    .storage(realFrame)
                    .storage(realWorld)
                    .storage(result)
                    .build(context, pool, pipeline);
            return new CompositePass(
                    pipeline,
                    pass,
                    ceilDiv(result.width(), GROUP_SIZE),
                    ceilDiv(result.height(), GROUP_SIZE)
            );
        } catch (RuntimeException exception) {
            pipeline.close();
            throw exception;
        }
    }

    private static byte[] compile() {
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
                    compiler, SOURCE, Shaderc.shaderc_compute_shader, "composite.comp", "main", options);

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

    /** Whether the runtime shader compiler can be loaded at all. */
    public static boolean available() {
        try {
            long compiler = Shaderc.shaderc_compiler_initialize();
            if (compiler == 0L) {
                return false;
            }
            Shaderc.shaderc_compiler_release(compiler);
            return true;
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.warn("The runtime shader compiler is unavailable", throwable);
            return false;
        }
    }

    public void record(VkCommandBuffer commandBuffer) {
        pass.dispatch(commandBuffer, groupsX, groupsY);
    }

    private static int ceilDiv(int value, int by) {
        return (value + by - 1) / by;
    }

    @Override
    public void close() {
        pipeline.close();
    }
}
