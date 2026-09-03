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
 * Where the interface is, is found by what a tint cannot explain. A real frame is the world
 * with the interface over it, so the two disagree wherever it touched — but it touches the
 * frame in two different ways. Most of it is drawn and owes nothing to what is underneath.
 * The rest tints: Minecraft's vignette darkens every pixel on the screen from the same
 * layer, more towards the edges.
 * <p>
 * So the ratio of luminances says how much the pixel was tinted, a tint of that strength is
 * predicted, and whatever the finished frame has beyond that prediction is drawn. Drawn
 * pixels come from the real frame; tinted ones carry their factor onto the generated world.
 * The factor is disbelieved where it means nothing — against a black pixel, and within a
 * level of one — and it can only darken, so no noise in it can brighten anything.
 * <p>
 * Both simpler forms were tried and both are wrong. Adding the difference back leaves half
 * the world's own difference under a translucent hotbar as coloured fringing. Choosing per
 * pixel by how large the difference is cannot tell a strong vignette from a faint interface,
 * and fills most of the screen from a frame half a step away — which is invisible at a high
 * frame rate and is the picture crawling at a low one.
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

            // Above every full-screen tint measured in game and below the faintest thing
            // the interface actually draws. Chosen from the classifier itself: Minecraft's
            // vignette reaches roughly a sixteenth at the corners of a bright scene.
            // Departures of the interface's gain from one. A vignette reaches roughly a
            // third at the corners; anything drawn departs by far more than a whole.
            // How far the interface's gain may tilt between channels, or brighten, before
            // it stops being a tint. A vignette scores zero on both however dark it makes
            // the corner, which is the entire point of measuring it this way.
            // How far the finished frame may sit from a pure tint of the same strength
            // before it counts as something drawn. Below the first it is a tint whatever
            // its strength; above the second it owes nothing to the world beneath it.
            const float TINT_RESIDUAL = %TINT% / 255.0;
            const float DRAWN_RESIDUAL = %DRAWN% / 255.0;
            // Only enough to keep the division defined. A larger floor pulls the estimated
            // gain towards one on dark pixels, and the prediction then misses the finished
            // frame by more the stronger the tint is - which fired the drawn branch on
            // ordinary blocks at the edge of the screen, where the vignette is deepest.
            const float FLOOR = 2.0 / 255.0;
            const vec3 LUMA = vec3(0.2126, 0.7152, 0.0722);
            // The eight neighbours, used to find a pixel bright enough to measure the
            // interface's tint on when this one is not.
            const ivec2 AROUND[8] = ivec2[8](
                    ivec2(1, 0), ivec2(1, 1), ivec2(0, 1), ivec2(-1, 1),
                    ivec2(-1, 0), ivec2(-1, -1), ivec2(0, -1), ivec2(1, -1));

            void main() {
                ivec2 at = ivec2(gl_GlobalInvocationID.xy);
                if (any(greaterThanEqual(at, imageSize(result)))) {
                    return;
                }
                vec3 generated = imageLoad(generatedWorld, at).rgb;
                vec3 real = imageLoad(realFrame, at).rgb;
                vec3 world = imageLoad(realWorld, at).rgb;

                // The interface does two different things to a frame and they need
                // different answers. Most of it is drawn: a hotbar, text, an inventory,
                // pixels that owe nothing to the world underneath and must be taken from
                // the finished frame exactly as they are. But Minecraft also tints the
                // whole picture from the same layer - the vignette darkens every frame,
                // more towards the edges, and overlays and fades work the same way.
                //
                // A tint multiplies. Measured as a difference it is proportional to how
                // bright the pixel was, so a lit cave wall and the shadow beside it
                // disagree by wildly different amounts under one and the same vignette,
                // and no threshold on that difference can tell a bright tinted pixel from
                // something drawn. Measured as a ratio it is the same number everywhere,
                // which is what makes it separable at all.
                //
                // So both the test and the reconstruction are multiplicative: the gain the
                // interface applied is carried onto the generated world, and only a gain
                // too large to be a tint counts as drawn. A pixel nothing touched has a
                // gain of one and comes through untouched by the same arithmetic.
                // Offset before dividing. A ratio carries no information when the pixel
                // it is measured against is black: one step of eight-bit rounding on a
                // channel that reads zero turns its gain into zero or into anything at
                // all, and multiplying the generated world by a gain like that paints a
                // saturated primary. The dark seams between blocks and the shade under a
                // trunk are exactly where that happens, which is why it is seen as
                // coloured fringing along edges rather than as a wrong tint. Adding a few
                // levels to both sides costs nothing where the picture is bright and
                // leaves the gain at one where it is black.
                // One factor, not three. A tint scales the whole pixel by the same
                // number, so ask what that number is, then ask how much of the change it
                // fails to explain. Anything left over is something drawn.
                //
                // Judging it per channel cannot work on a saturated colour. A leaf is
                // (0, 200, 0); darken it neutrally and the two channels sitting at zero do
                // not move while the green one does, so the three gains come out far apart
                // and the pixel is taken for interface - on the most saturated and most
                // detailed thing in the scene, which is foliage. That is why the trees went
                // dark: the finished frame at one instant was punched through an
                // interpolated world half a step behind it.
                //
                // A scalar gain also removes colour fringing by construction: the generated
                // pixel keeps its own hue and only changes brightness.
                float worldLuma = dot(world, LUMA) + FLOOR;
                float realLuma = dot(real, LUMA) + FLOOR;
                // The measured factor, then two reasons to disbelieve it.
                float measured = realLuma / worldLuma;
                // The tint is a smooth, screen-wide function of position. The pixel it is
                // measured on therefore does not have to be this one - and on a dark pixel
                // it must not be, because a ratio against near-black is noise.
                //
                // What the estimate used to do there was fall back to a gain of one,
                // meaning no tint at all, which on a vignetted screen is the one answer
                // guaranteed to be wrong: the corner is darkened by up to half whether or
                // not the pixel is bright enough to say so. A gain of one then makes alpha
                // zero, and alpha zero turns the reconstruction into the plain additive
                // form this composite was written to replace. Measured: on a black seam
                // under a vignette of 0.45, moved a hundred milliseconds toward sky, the
                // finished pixel came out (+0.29, +0.39, +0.53) away from the truth - a
                // bright blue speckle where the picture should have been dark, on exactly
                // the seams and shaded edges that carry the scene's detail. That is the
                // coloured fringing, and it grew with the interval because the error is
                // the gain's error multiplied by how far the interpolation moved the pixel.
                //
                // So the dark pixels borrow from the bright ones beside them. The taps run
                // out to a wide radius because a shaded hollow can be larger than a small
                // kernel, and the estimator is the ratio of the sums rather than the mean
                // of the ratios: a sum is dominated by the brightest tap, which is the one
                // that actually knows the answer, and a tap that strays onto the interface
                // moves it by only its share of the light.
                float trust = smoothstep(8.0 / 255.0, 32.0 / 255.0, worldLuma);
                if (trust < 0.99) {
                    ivec2 bounds = imageSize(result) - 1;
                    float realSum = realLuma * trust;
                    float worldSum = worldLuma * trust;
                    // Eight directions, not four. The dark pixels here are the seams
                    // between blocks and they run along the axes, so a cross laid over
                    // them lands on the same seam every time and comes back knowing
                    // nothing: on a scene of axis-aligned seams a four-tap cross left the
                    // worst pixel exactly as bad as no correction at all, and the
                    // diagonals cut it by a factor of three.
                    //
                    // Two radii. The near one follows the tint where it changes fastest,
                    // the far one reaches out of a shaded hollow that is wider than the
                    // near one can cross.
                    for (int ring = 0; ring < 2; ring++) {
                        int r = ring == 0 ? 8 : 48;
                        for (int step = 0; step < 8; step++) {
                            ivec2 tap = clamp(at + AROUND[step] * r, ivec2(0), bounds);
                            float tapWorld = dot(imageLoad(realWorld, tap).rgb, LUMA) + FLOOR;
                            float tapReal = dot(imageLoad(realFrame, tap).rgb, LUMA) + FLOOR;
                            float weight = smoothstep(8.0 / 255.0, 32.0 / 255.0, tapWorld);
                            realSum += tapReal * weight;
                            worldSum += tapWorld * weight;
                        }
                    }
                    // Only where the neighbourhood found some light at all. If everything
                    // within reach is black there is nothing to learn and the old answer
                    // stands, which is harmless there: a black neighbourhood means the
                    // generated pixel is dark too, so the difference being scaled is small.
                    if (worldSum > 12.0 / 255.0) {
                        // Trusted where this pixel is bright, borrowed where it is not.
                        measured = mix(realSum / worldSum, measured, trust);
                        trust = 1.0;
                    }
                }
                // The factor is now believed everywhere the neighbourhood could speak for
                // it, so what remains is the one test the neighbourhood cannot make:
                // a factor within rounding of one means the interface did nothing here.
                // Without this, eight-bit rounding alone makes every generated frame a
                // shade darker than every real one, which alternates at the presented rate
                // and is seen as a flat surface breathing while you walk over it.
                float believable = smoothstep(1.0 / 255.0, 6.0 / 255.0, abs(measured - 1.0));
                // An overlay drawn over the world can only take light away, never add it,
                // so the tint branch is physically unable to brighten a pixel and no noise
                // in the estimate can produce a white flash. Anything that genuinely
                // brightens has a large residual and is taken from the finished frame.
                // There was once a third reason: refuse the factor where the generated
                // pixel and the world beneath it disagree, on the grounds that a leaf
                // warped across a tenth of a second lands where the sky used to be and
                // should not be multiplied by that pixel's vignette. It is gone, and must
                // not come back. Refusing the factor does not leave the pixel untinted -
                // it sets the gain to one, which sets alpha to zero, which turns the line
                // below into the plain additive reconstruction that this composite exists
                // to replace. It cured black foliage by reaching for the fault that made
                // the foliage black in the first place.
                float gain = clamp(mix(1.0, measured, trust * believable), 0.0, 1.0);
                // What a pure tint of that strength would have produced, and how far the
                // finished frame actually is from it.
                vec3 predicted = world * gain;
                float residual = max(max(abs(real.r - predicted.r), abs(real.g - predicted.g)),
                                     abs(real.b - predicted.b));
                // How opaque the interface is here, which is the only thing that is not
                // already known. A pixel the interface covered reads
                //     real = world * (1 - a) + colour * a
                // and what is wanted is the same blend over the generated world, so
                //     out = real + (generated - world) * (1 - a)
                // and neither the interface's colour nor its alpha is needed on its own.
                // Both of the earlier forms are this one with a guess in place of a: adding
                // the difference back assumes a is always zero, and choosing the pixel from
                // one image or the other assumes it is only ever zero or one. That is where
                // the fringing under a translucent hotbar came from, and the flicker.
                //
                // A neutral darkening tells us a exactly, since colour is black there and
                // a = 1 - gain. Anything the tint fails to explain has to be at least that
                // opaque, so the residual sets a floor under it.
                float alpha = clamp(max(1.0 - gain,
                        smoothstep(TINT_RESIDUAL, DRAWN_RESIDUAL, residual)), 0.0, 1.0);
                // The estimate is never exact, and this is the form in which that costs
                // least: an error in a is multiplied by how far the generated world is from
                // the real one, which at a working frame rate is almost nothing. Deciding
                // between two whole pictures instead made every wobble in the estimate a
                // visible switch between two different moments.
                vec3 composed = clamp(real + (generated - world) * (1.0 - alpha), 0.0, 1.0);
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
    /**
     * The classifier on its own: white where the composite believes the interface is.
     * <p>
     * Diagnostic. The finished frame and the world under it are two reads of one
     * framebuffer, so outside the interface they should agree exactly and this should show
     * nothing but the interface. Anything white out in the scene is the composite taking
     * moving world for interface, which is a fault that looks like doubling rather than
     * like a wrong colour, and is otherwise almost impossible to see.
     */
    private static final String MASK_SOURCE = """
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
                vec3 real = imageLoad(realFrame, at).rgb;
                vec3 world = imageLoad(realWorld, at).rgb;
                const vec3 L = vec3(0.2126, 0.7152, 0.0722);
                float gain = clamp((dot(real, L) + 2.0 / 255.0)
                        / (dot(world, L) + 2.0 / 255.0), 0.0, 1.0);
                vec3 predicted = world * gain;
                float residual = max(max(abs(real.r - predicted.r), abs(real.g - predicted.g)),
                                     abs(real.b - predicted.b));
                // White is taken from the finished frame, green is a tint carried onto the
                // generated world, black is untouched. Green over the whole scene is the
                // vignette and is correct; white anywhere but on the interface is the fault.
                vec3 shown = vec3(0.0);
                if (residual > 96.0 / 255.0) {
                    shown = vec3(1.0);
                } else if (residual > 32.0 / 255.0 || abs(gain - 1.0) > 0.02) {
                    shown = vec3(0.0, 1.0, 0.0);
                }
                imageStore(result, at, vec4(shown, 1.0));
            }
            """;

    public static CompositePass create(
            VkContext context,
            LsfgDescriptorPool pool,
            VkImage2D generatedWorld,
            VkImage2D realFrame,
            VkImage2D realWorld,
            VkImage2D result
    ) {
        return build(context, pool, generatedWorld, realFrame, realWorld, result,
                thresholds(SOURCE, "32.0", "96.0"));
    }

    /** As {@link #create}, but writes the classifier itself instead of the picture. */
    public static CompositePass createMask(
            VkContext context,
            LsfgDescriptorPool pool,
            VkImage2D generatedWorld,
            VkImage2D realFrame,
            VkImage2D realWorld,
            VkImage2D result
    ) {
        return build(context, pool, generatedWorld, realFrame, realWorld, result, MASK_SOURCE);
    }

    /**
     * As {@link #create}, but for frames with a screen open over them.
     *
     * <p>An inventory does not pause the game, so the world keeps being interpolated while a
     * large opaque panel sits over it. There the two kinds of mistake are not equal. Taking
     * a panel for a tint shows the moving world through it, and since the world moves it
     * does so in flashes; taking a little of the world for interface costs that patch its
     * interpolation and nothing else, behind a screen nobody is looking past. So the bar for
     * calling a pixel drawn is set far lower here, and almost anything the interface touched
     * is taken from the finished frame. The screen's own dimming of the world is neutral and
     * still passes as the tint it is.
     */
    public static CompositePass createOverInterface(
            VkContext context,
            LsfgDescriptorPool pool,
            VkImage2D generatedWorld,
            VkImage2D realFrame,
            VkImage2D realWorld,
            VkImage2D result
    ) {
        return build(context, pool, generatedWorld, realFrame, realWorld, result,
                thresholds(SOURCE, "4.0", "14.0"));
    }

    private static String thresholds(String source, String tint, String drawn) {
        return source.replace("%TINT%", tint).replace("%DRAWN%", drawn);
    }

    private static CompositePass build(
            VkContext context,
            LsfgDescriptorPool pool,
            VkImage2D generatedWorld,
            VkImage2D realFrame,
            VkImage2D realWorld,
            VkImage2D result,
            String source
    ) {
        LsfgPipeline pipeline = LsfgPipeline.create(
                context, compile(source), new LsfgPipeline.Layout(0, 4, 0, 0));
        try {
            LsfgPass pass = new LsfgPass.Builder()
                    // The first three are inputs. Declaring them as plain storage images
                    // made this pass barrier them for writing, which is the wrong direction
                    // for the generated world it has just been handed and cancels a correct
                    // barrier placed before it.
                    .storageRead(generatedWorld)
                    .storageRead(realFrame)
                    .storageRead(realWorld)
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
