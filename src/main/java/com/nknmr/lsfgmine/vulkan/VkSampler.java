/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.vulkan;

import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkSamplerCreateInfo;

import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
import static org.lwjgl.vulkan.VK10.VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
import static org.lwjgl.vulkan.VK10.VK_COMPARE_OP_ALWAYS;
import static org.lwjgl.vulkan.VK10.VK_COMPARE_OP_NEVER;
import static org.lwjgl.vulkan.VK10.VK_FILTER_LINEAR;
import static org.lwjgl.vulkan.VK10.VK_LOD_CLAMP_NONE;
import static org.lwjgl.vulkan.VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
import static org.lwjgl.vulkan.VK10.VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
import static org.lwjgl.vulkan.VK10.VK_SAMPLER_MIPMAP_MODE_LINEAR;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.vkCreateSampler;
import static org.lwjgl.vulkan.VK10.vkDestroySampler;

/**
 * One of the three samplers the interpolation passes bind.
 * <p>
 * The passes read outside their images constantly — motion vectors point off the edge of
 * the frame — so what happens at the border is part of the algorithm rather than a detail.
 * Two clamp to a border colour, black or white, and one clamps to the edge pixel.
 */
public final class VkSampler implements AutoCloseable {
    private final VkContext context;
    private final long sampler;

    private VkSampler(VkContext context, long sampler) {
        this.context = context;
        this.sampler = sampler;
    }

    /** Clamps to a transparent black border. */
    public static VkSampler borderBlack(VkContext context) {
        return create(context, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_COMPARE_OP_NEVER, false);
    }

    /** Clamps to an opaque white border. */
    public static VkSampler borderWhite(VkContext context) {
        return create(context, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_COMPARE_OP_NEVER, true);
    }

    /** Clamps to the edge pixel. */
    public static VkSampler edge(VkContext context) {
        return create(context, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_COMPARE_OP_ALWAYS, false);
    }

    private static VkSampler create(VkContext context, int addressMode, int compareOp, boolean white) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSamplerCreateInfo createInfo = VkSamplerCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO)
                    .magFilter(VK_FILTER_LINEAR)
                    .minFilter(VK_FILTER_LINEAR)
                    .mipmapMode(VK_SAMPLER_MIPMAP_MODE_LINEAR)
                    .addressModeU(addressMode)
                    .addressModeV(addressMode)
                    .addressModeW(addressMode)
                    // compareEnable stays false, so the operation is inert. It is set anyway
                    // to match the samplers the passes were built against rather than to
                    // have an effect.
                    .compareOp(compareOp)
                    .maxLod(VK_LOD_CLAMP_NONE)
                    .borderColor(white
                            ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
                            : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);

            LongBuffer pSampler = stack.mallocLong(1);
            VkUtil.check(vkCreateSampler(context.device(), createInfo, null, pSampler), "vkCreateSampler");
            return new VkSampler(context, pSampler.get(0));
        }
    }

    public long handle() {
        return sampler;
    }

    @Override
    public void close() {
        vkDestroySampler(context.device(), sampler, null);
    }
}
