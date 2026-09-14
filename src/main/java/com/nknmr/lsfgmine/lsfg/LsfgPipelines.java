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

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Every frame generation pass, compiled and ready to dispatch.
 * <p>
 * The four numbers beside each pass are how many uniform buffers, samplers, sampled images
 * and storage images it binds. They belong to the shaders and cannot be derived from them
 * without reflecting the SPIR-V, so they are written out here as a table — the same table
 * lsfg-vk carries, which is the only place this information exists.
 * <p>
 * Building all of them up front is deliberate. A pass that will not compile is worth
 * discovering while switching the feature on, not midway through a frame.
 */
public final class LsfgPipelines implements AutoCloseable {
    private static final LsfgPipeline.Layout MIPMAPS = layout(1, 7, 1, 1);
    private static final LsfgPipeline.Layout GENERATE = layout(5, 1, 1, 2);

    private static final LsfgPipeline.Layout[] QUALITY_ALPHA = {
            layout(1, 2, 0, 1), layout(2, 2, 0, 1), layout(2, 4, 0, 1), layout(4, 4, 0, 1)
    };
    private static final LsfgPipeline.Layout[] QUALITY_BETA = {
            layout(12, 2, 0, 1), layout(2, 2, 0, 1), layout(2, 2, 0, 1), layout(2, 2, 0, 1),
            layout(2, 6, 1, 1)
    };
    private static final LsfgPipeline.Layout[] QUALITY_GAMMA = {
            layout(9, 3, 1, 2), layout(3, 4, 0, 1), layout(4, 4, 0, 1), layout(4, 4, 0, 1),
            layout(6, 1, 1, 2)
    };
    private static final LsfgPipeline.Layout[] QUALITY_DELTA = {
            layout(9, 3, 1, 2), layout(3, 4, 0, 1), layout(4, 4, 0, 1), layout(4, 4, 0, 1),
            layout(6, 1, 1, 2), layout(10, 2, 1, 2), layout(2, 2, 0, 1), layout(2, 2, 0, 1),
            layout(2, 2, 0, 1), layout(3, 1, 1, 2)
    };

    private static final LsfgPipeline.Layout[] PERFORMANCE_ALPHA = {
            layout(1, 1, 0, 1), layout(1, 1, 0, 1), layout(1, 2, 0, 1), layout(2, 2, 0, 1)
    };
    private static final LsfgPipeline.Layout[] PERFORMANCE_BETA = {
            layout(6, 2, 0, 1), layout(2, 2, 0, 1), layout(2, 2, 0, 1), layout(2, 2, 0, 1),
            layout(2, 6, 1, 1)
    };
    private static final LsfgPipeline.Layout[] PERFORMANCE_GAMMA = {
            layout(5, 3, 1, 2), layout(3, 2, 0, 1), layout(2, 2, 0, 1), layout(2, 2, 0, 1),
            layout(4, 1, 1, 2)
    };
    private static final LsfgPipeline.Layout[] PERFORMANCE_DELTA = {
            layout(5, 3, 1, 2), layout(3, 2, 0, 1), layout(2, 2, 0, 1), layout(2, 2, 0, 1),
            layout(4, 1, 1, 2), layout(6, 1, 1, 2), layout(1, 1, 0, 1), layout(1, 1, 0, 1),
            layout(1, 1, 0, 1), layout(2, 1, 1, 2)
    };

    private final List<LsfgPipeline> all = new ArrayList<>();
    private final LsfgPipeline mipmaps;
    private final LsfgPipeline generate;
    private final LsfgPipeline[] alpha;
    private final LsfgPipeline[] beta;
    private final LsfgPipeline[] gamma;
    private final LsfgPipeline[] delta;

    /** Which variant these passes were compiled as, which is what a graph must be laid out for. */
    private boolean performance;
    private boolean hdr;

    private LsfgPipelines(VkContext context, LsfgShaders shaders, boolean performance) {
        this.performance = performance;
        try {
            mipmaps = add(context, shaders.mipmaps(), MIPMAPS);
            generate = add(context, shaders.generate(), GENERATE);
            alpha = chain(context, shaders.alpha(), performance ? PERFORMANCE_ALPHA : QUALITY_ALPHA);
            beta = chain(context, shaders.beta(), performance ? PERFORMANCE_BETA : QUALITY_BETA);
            gamma = chain(context, shaders.gamma(), performance ? PERFORMANCE_GAMMA : QUALITY_GAMMA);
            delta = chain(context, shaders.delta(), performance ? PERFORMANCE_DELTA : QUALITY_DELTA);
        } catch (RuntimeException exception) {
            // Whatever compiled before the failure still owns device objects.
            closeAll();
            throw exception;
        }
    }

    /**
     * Reads the shaders from {@code dll} and compiles every pass.
     *
     * @param performance the lighter passes rather than the full-quality ones
     * @param hdr         whether the final pass writes a 16-bit float image
     */
    public static LsfgPipelines create(VkContext context, Path dll, boolean performance, boolean hdr)
            throws IOException {
        // Half precision is the faster build and is used wherever the device allows it.
        boolean fp16 = context.float16();
        LsfgShaders shaders = LsfgShaders.load(dll, performance, fp16, hdr);
        LsfgPipelines pipelines = new LsfgPipelines(context, shaders, performance);
        pipelines.hdr = hdr;
        LSFGMine.LOGGER.info(
                "LSFG: {} passes compiled from {} ({}, {}{})",
                pipelines.all.size(),
                dll,
                performance ? "performance" : "quality",
                fp16 ? "fp16" : "fp32",
                hdr ? ", HDR" : ""
        );
        return pipelines;
    }

    private LsfgPipeline add(VkContext context, byte[] spirv, LsfgPipeline.Layout layout) {
        LsfgPipeline pipeline = LsfgPipeline.create(context, spirv, layout);
        all.add(pipeline);
        return pipeline;
    }

    private LsfgPipeline[] chain(VkContext context, byte[][] spirv, LsfgPipeline.Layout[] layouts) {
        if (spirv.length != layouts.length) {
            throw new IllegalStateException(
                    "chain has " + spirv.length + " shaders but " + layouts.length + " layouts"
            );
        }
        LsfgPipeline[] pipelines = new LsfgPipeline[spirv.length];
        for (int i = 0; i < spirv.length; i++) {
            pipelines[i] = add(context, spirv[i], layouts[i]);
        }
        return pipelines;
    }

    private static LsfgPipeline.Layout layout(int sampledImages, int storageImages, int buffers, int samplers) {
        return new LsfgPipeline.Layout(sampledImages, storageImages, buffers, samplers);
    }

    /** Whether these are the lighter passes. */
    public boolean performance() {
        return performance;
    }

    /** Whether the final pass writes a 16-bit float image. */
    public boolean hdr() {
        return hdr;
    }

    public LsfgPipeline mipmaps() {
        return mipmaps;
    }

    public LsfgPipeline generate() {
        return generate;
    }

    public LsfgPipeline[] alpha() {
        return alpha;
    }

    public LsfgPipeline[] beta() {
        return beta;
    }

    public LsfgPipeline[] gamma() {
        return gamma;
    }

    public LsfgPipeline[] delta() {
        return delta;
    }

    public int count() {
        return all.size();
    }

    @Override
    public void close() {
        closeAll();
    }

    private void closeAll() {
        for (LsfgPipeline pipeline : all) {
            pipeline.close();
        }
        all.clear();
    }
}
