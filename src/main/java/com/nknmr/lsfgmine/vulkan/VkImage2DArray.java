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
import static org.lwjgl.vulkan.VK10.VK_IMAGE_VIEW_TYPE_2D_ARRAY;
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
 * Multi-layer device-local 2D array working image ({@code VK_IMAGE_VIEW_TYPE_2D_ARRAY}) for
 * packed neural feature tensors ({@code C/4} layers of {@code RGBA16F}).
 * <p>
 * Stays in {@code VK_IMAGE_LAYOUT_GENERAL} for its entire lifetime and sub-allocates from a
 * shared {@link VkImageArena} to avoid per-tensor kernel memory allocations.
 */
public final class VkImage2DArray implements AutoCloseable {
    private final VkContext context;
    private final long image;
    private final long memory;
    private final boolean ownsMemory;
    private final long view;
    private final int width;
    private final int height;
    private final int layers;
    private final int format;
    private final long memoryBytes;

    private VkImage2DArray(
            VkContext context,
            long image,
            long memory,
            boolean ownsMemory,
            long view,
            int width,
            int height,
            int layers,
            int format,
            long memoryBytes
    ) {
        this.context = context;
        this.image = image;
        this.memory = memory;
        this.ownsMemory = ownsMemory;
        this.view = view;
        this.width = width;
        this.height = height;
        this.layers = layers;
        this.format = format;
        this.memoryBytes = memoryBytes;
        VkImage2D.trackResidentBytes(memoryBytes);
    }

    public static VkImage2DArray create(
            VkContext context,
            VkImageArena arena,
            int width,
            int height,
            int layers,
            int format
    ) {
        int safeWidth = Math.max(1, width);
        int safeHeight = Math.max(1, height);
        int safeLayers = Math.max(1, layers);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkImageCreateInfo imageInfo = VkImageCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO)
                    .imageType(VK_IMAGE_TYPE_2D)
                    .format(format)
                    .mipLevels(1)
                    .arrayLayers(safeLayers)
                    .samples(VK_SAMPLE_COUNT_1_BIT)
                    .tiling(VK_IMAGE_TILING_OPTIMAL)
                    .usage(VK_IMAGE_USAGE_STORAGE_BIT
                            | VK_IMAGE_USAGE_SAMPLED_BIT
                            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                            | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE)
                    .initialLayout(VK_IMAGE_LAYOUT_UNDEFINED);
            imageInfo.extent().width(safeWidth).height(safeHeight).depth(1);

            LongBuffer pImage = stack.mallocLong(1);
            VkUtil.check(vkCreateImage(context.device(), imageInfo, null, pImage), "vkCreateImage (2D array)");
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
                throw new VkUtil.VulkanException("No device-local memory type accepts a 2D array image");
            }

            long allocatedBytes = requirements.size();
            long memory;
            long memoryOffset;
            boolean ownsMemory;
            if (arena != null) {
                VkImageArena.Slice slice;
                try {
                    slice = arena.allocate(memoryType, allocatedBytes, requirements.alignment());
                } catch (RuntimeException exception) {
                    vkDestroyImage(context.device(), image, null);
                    throw exception;
                }
                memory = slice.memory();
                memoryOffset = slice.offset();
                ownsMemory = false;
            } else {
                VkMemoryAllocateInfo allocateInfo = VkMemoryAllocateInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                        .allocationSize(allocatedBytes)
                        .memoryTypeIndex(memoryType);
                LongBuffer pMemory = stack.mallocLong(1);
                int allocated = vkAllocateMemory(context.device(), allocateInfo, null, pMemory);
                if (allocated != 0) {
                    vkDestroyImage(context.device(), image, null);
                    VkUtil.check(allocated, "vkAllocateMemory");
                }
                memory = pMemory.get(0);
                memoryOffset = 0L;
                ownsMemory = true;
            }

            int bound = vkBindImageMemory(context.device(), image, memory, memoryOffset);
            if (bound != 0) {
                if (ownsMemory) {
                    vkFreeMemory(context.device(), memory, null);
                }
                vkDestroyImage(context.device(), image, null);
                VkUtil.check(bound, "vkBindImageMemory");
            }

            VkImageViewCreateInfo viewInfo = VkImageViewCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO)
                    .image(image)
                    .viewType(VK_IMAGE_VIEW_TYPE_2D_ARRAY)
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
                    .layerCount(safeLayers);

            LongBuffer pView = stack.mallocLong(1);
            int viewResult = vkCreateImageView(context.device(), viewInfo, null, pView);
            if (viewResult != 0) {
                if (ownsMemory) {
                    vkFreeMemory(context.device(), memory, null);
                }
                vkDestroyImage(context.device(), image, null);
                VkUtil.check(viewResult, "vkCreateImageView (2D array)");
            }

            return new VkImage2DArray(
                    context, image, memory, ownsMemory, pView.get(0),
                    safeWidth, safeHeight, safeLayers, format, allocatedBytes);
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

    public int layers() {
        return layers;
    }

    public int format() {
        return format;
    }

    public long memoryBytes() {
        return memoryBytes;
    }

    @Override
    public void close() {
        VkImage2D.trackResidentBytes(-memoryBytes);
        vkDestroyImageView(context.device(), view, null);
        vkDestroyImage(context.device(), image, null);
        if (ownsMemory) {
            vkFreeMemory(context.device(), memory, null);
        }
    }
}
