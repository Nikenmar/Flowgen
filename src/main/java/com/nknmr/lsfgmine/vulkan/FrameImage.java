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
import org.lwjgl.vulkan.VkImageCreateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;

import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_FORMAT_R8G8B8A8_UNORM;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_UNDEFINED;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_TILING_OPTIMAL;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_TYPE_2D;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_SAMPLED_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_STORAGE_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
import static org.lwjgl.vulkan.VK10.VK_SAMPLE_COUNT_1_BIT;
import static org.lwjgl.vulkan.VK10.VK_SHARING_MODE_EXCLUSIVE;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateMemory;
import static org.lwjgl.vulkan.VK10.vkBindImageMemory;
import static org.lwjgl.vulkan.VK10.vkCreateImage;
import static org.lwjgl.vulkan.VK10.vkDestroyImage;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;
import static org.lwjgl.vulkan.VK10.vkGetImageMemoryRequirements;

/**
 * A frame held in an image only Vulkan can see.
 * <p>
 * The captured frame arrives as a flat buffer, and everything after that wants an image: a
 * blit can scale and flip where a buffer copy cannot, and the interpolation passes will
 * sample and write these. Because nothing outside Vulkan ever touches it, it is free to use
 * whatever layout the driver prefers, and its usage flags can be widened later without
 * anyone else having to agree.
 */
public final class FrameImage implements AutoCloseable {
    public static final int FORMAT = VK_FORMAT_R8G8B8A8_UNORM;

    private final VkContext context;
    private final int width;
    private final int height;
    private final long image;
    private final long memory;

    private FrameImage(VkContext context, int width, int height, long image, long memory) {
        this.context = context;
        this.width = width;
        this.height = height;
        this.image = image;
        this.memory = memory;
    }

    public static FrameImage create(VkContext context, int width, int height) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageCreateInfo imageInfo = VkImageCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO)
                    .imageType(VK_IMAGE_TYPE_2D)
                    .format(FORMAT)
                    .mipLevels(1)
                    .arrayLayers(1)
                    .samples(VK_SAMPLE_COUNT_1_BIT)
                    .tiling(VK_IMAGE_TILING_OPTIMAL)
                    .usage(VK_IMAGE_USAGE_TRANSFER_DST_BIT
                            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                            | VK_IMAGE_USAGE_SAMPLED_BIT
                            | VK_IMAGE_USAGE_STORAGE_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE)
                    .initialLayout(VK_IMAGE_LAYOUT_UNDEFINED);
            imageInfo.extent().width(width).height(height).depth(1);

            LongBuffer pImage = stack.mallocLong(1);
            VkUtil.check(vkCreateImage(context.device(), imageInfo, null, pImage), "vkCreateImage");
            long image = pImage.get(0);

            VkMemoryRequirements requirements = VkMemoryRequirements.malloc(stack);
            vkGetImageMemoryRequirements(context.device(), image, requirements);
            int memoryType = VkUtil.findMemoryType(
                    context.memoryProperties(),
                    requirements.memoryTypeBits(),
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            );
            if (memoryType < 0) {
                vkDestroyImage(context.device(), image, null);
                throw new VkUtil.VulkanException("No device-local memory type accepts the frame image");
            }

            VkMemoryAllocateInfo allocateInfo = VkMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                    .allocationSize(requirements.size())
                    .memoryTypeIndex(memoryType);
            LongBuffer pMemory = stack.mallocLong(1);
            int allocated = vkAllocateMemory(context.device(), allocateInfo, null, pMemory);
            if (allocated != 0) {
                vkDestroyImage(context.device(), image, null);
                VkUtil.check(allocated, "vkAllocateMemory");
            }
            long memory = pMemory.get(0);

            int bound = vkBindImageMemory(context.device(), image, memory, 0L);
            if (bound != 0) {
                vkFreeMemory(context.device(), memory, null);
                vkDestroyImage(context.device(), image, null);
                VkUtil.check(bound, "vkBindImageMemory");
            }
            return new FrameImage(context, width, height, image, memory);
        }
    }

    public long image() {
        return image;
    }

    public int width() {
        return width;
    }

    public int height() {
        return height;
    }

    public boolean matches(int otherWidth, int otherHeight) {
        return width == otherWidth && height == otherHeight;
    }

    @Override
    public void close() {
        vkDestroyImage(context.device(), image, null);
        vkFreeMemory(context.device(), memory, null);
    }
}
