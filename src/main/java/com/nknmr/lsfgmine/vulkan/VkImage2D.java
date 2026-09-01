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
import org.lwjgl.vulkan.VkImageViewCreateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;

import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_COMPONENT_SWIZZLE_IDENTITY;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_ASPECT_COLOR_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_UNDEFINED;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_TILING_OPTIMAL;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_TYPE_2D;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_SAMPLED_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_STORAGE_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_VIEW_TYPE_2D;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
import static org.lwjgl.vulkan.VK10.VK_SAMPLE_COUNT_1_BIT;
import static org.lwjgl.vulkan.VK10.VK_SHARING_MODE_EXCLUSIVE;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateMemory;
import static org.lwjgl.vulkan.VK10.vkBindImageMemory;
import static org.lwjgl.vulkan.VK10.vkCreateImage;
import static org.lwjgl.vulkan.VK10.vkCreateImageView;
import static org.lwjgl.vulkan.VK10.vkDestroyImage;
import static org.lwjgl.vulkan.VK10.vkDestroyImageView;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;
import static org.lwjgl.vulkan.VK10.vkGetImageMemoryRequirements;

/**
 * A working image for the interpolation passes: storage, sampled, and never seen outside
 * Vulkan.
 * <p>
 * These sit in {@code VK_IMAGE_LAYOUT_GENERAL} for their whole life. Every pass both reads
 * and writes images of this kind, often within one dispatch chain, and the shaders were
 * written against that assumption; moving between optimal layouts per access would mean a
 * transition between nearly every dispatch for no benefit.
 */
public final class VkImage2D implements AutoCloseable {
    private final VkContext context;
    private final long image;
    private final long memory;
    private final long view;
    private final int width;
    private final int height;
    private final int format;

    private VkImage2D(VkContext context, long image, long memory, long view,
                      int width, int height, int format) {
        this.context = context;
        this.image = image;
        this.memory = memory;
        this.view = view;
        this.width = width;
        this.height = height;
        this.format = format;
    }

    public static VkImage2D create(VkContext context, int width, int height, int format) {
        // An extent can be shifted down to nothing by the mip chain; one pixel keeps the
        // image legal and the dispatch harmless.
        int safeWidth = Math.max(1, width);
        int safeHeight = Math.max(1, height);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageCreateInfo imageInfo = VkImageCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO)
                    .imageType(VK_IMAGE_TYPE_2D)
                    .format(format)
                    .mipLevels(1)
                    .arrayLayers(1)
                    .samples(VK_SAMPLE_COUNT_1_BIT)
                    .tiling(VK_IMAGE_TILING_OPTIMAL)
                    // Transfer as well as storage and sampled: the same kind of image
                    // serves as a working surface for the passes and as the frame history
                    // they read, and the history is filled by a copy.
                    .usage(VK_IMAGE_USAGE_STORAGE_BIT
                            | VK_IMAGE_USAGE_SAMPLED_BIT
                            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                            | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE)
                    .initialLayout(VK_IMAGE_LAYOUT_UNDEFINED);
            imageInfo.extent().width(safeWidth).height(safeHeight).depth(1);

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
                throw new VkUtil.VulkanException("No device-local memory type accepts a working image");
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

            VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO)
                    .image(image)
                    .viewType(VK_IMAGE_VIEW_TYPE_2D)
                    .format(format);
            viewInfo.components()
                    .r(VK_COMPONENT_SWIZZLE_IDENTITY)
                    .g(VK_COMPONENT_SWIZZLE_IDENTITY)
                    .b(VK_COMPONENT_SWIZZLE_IDENTITY)
                    .a(VK_COMPONENT_SWIZZLE_IDENTITY);
            viewInfo.subresourceRange()
                    .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);

            LongBuffer pView = stack.mallocLong(1);
            int viewResult = vkCreateImageView(context.device(), viewInfo, null, pView);
            if (viewResult != 0) {
                vkFreeMemory(context.device(), memory, null);
                vkDestroyImage(context.device(), image, null);
                VkUtil.check(viewResult, "vkCreateImageView");
            }

            return new VkImage2D(context, image, memory, pView.get(0), safeWidth, safeHeight, format);
        }
    }

    public long image() {
        return image;
    }

    public long view() {
        return view;
    }

    public int width() {
        return width;
    }

    public int height() {
        return height;
    }

    public int format() {
        return format;
    }

    @Override
    public void close() {
        vkDestroyImageView(context.device(), view, null);
        vkDestroyImage(context.device(), image, null);
        vkFreeMemory(context.device(), memory, null);
    }
}
