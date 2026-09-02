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

import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
import static org.lwjgl.vulkan.VK10.VK_SHARING_MODE_EXCLUSIVE;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_WHOLE_SIZE;
import static org.lwjgl.vulkan.VK10.vkAllocateMemory;
import static org.lwjgl.vulkan.VK10.vkBindBufferMemory;
import static org.lwjgl.vulkan.VK10.vkCreateBuffer;
import static org.lwjgl.vulkan.VK10.vkDestroyBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;
import static org.lwjgl.vulkan.VK10.vkGetBufferMemoryRequirements;
import static org.lwjgl.vulkan.VK10.vkMapMemory;
import static org.lwjgl.vulkan.VK10.vkUnmapMemory;

/**
 * A small uniform buffer the interpolation passes read their parameters from.
 * <p>
 * Host visible and coherent, and mapped for as long as it exists. These hold a handful of
 * floats that change at most when a setting does, so the cost of keeping them where the CPU
 * can reach them is nothing next to the bookkeeping a staged upload would need.
 */
public final class VkUniformBuffer implements AutoCloseable {
    private final VkContext context;
    private final long buffer;
    private final long memory;
    private final long size;
    private final ByteBuffer mapped;

    private VkUniformBuffer(VkContext context, long buffer, long memory, long size, ByteBuffer mapped) {
        this.context = context;
        this.buffer = buffer;
        this.memory = memory;
        this.size = size;
        this.mapped = mapped;
    }

    public static VkUniformBuffer create(VkContext context, int size) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(size)
                    .usage(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);

            LongBuffer pBuffer = stack.mallocLong(1);
            VkUtil.check(vkCreateBuffer(context.device(), bufferInfo, null, pBuffer), "vkCreateBuffer");
            long buffer = pBuffer.get(0);

            VkMemoryRequirements requirements = VkMemoryRequirements.malloc(stack);
            vkGetBufferMemoryRequirements(context.device(), buffer, requirements);
            int memoryType = VkUtil.findMemoryType(
                    context.memoryProperties(),
                    requirements.memoryTypeBits(),
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            if (memoryType < 0) {
                vkDestroyBuffer(context.device(), buffer, null);
                throw new VkUtil.VulkanException("No host-visible memory type accepts a uniform buffer");
            }

            VkMemoryAllocateInfo allocateInfo = VkMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                    .allocationSize(requirements.size())
                    .memoryTypeIndex(memoryType);
            LongBuffer pMemory = stack.mallocLong(1);
            int allocated = vkAllocateMemory(context.device(), allocateInfo, null, pMemory);
            if (allocated != 0) {
                vkDestroyBuffer(context.device(), buffer, null);
                VkUtil.check(allocated, "vkAllocateMemory");
            }
            long memory = pMemory.get(0);

            int bound = vkBindBufferMemory(context.device(), buffer, memory, 0L);
            if (bound != 0) {
                vkFreeMemory(context.device(), memory, null);
                vkDestroyBuffer(context.device(), buffer, null);
                VkUtil.check(bound, "vkBindBufferMemory");
            }

            PointerBuffer pMapped = stack.mallocPointer(1);
            int mappedResult = vkMapMemory(context.device(), memory, 0L, VK_WHOLE_SIZE, 0, pMapped);
            if (mappedResult != 0) {
                vkFreeMemory(context.device(), memory, null);
                vkDestroyBuffer(context.device(), buffer, null);
                VkUtil.check(mappedResult, "vkMapMemory");
            }

            return new VkUniformBuffer(
                    context, buffer, memory, size, MemoryUtil.memByteBuffer(pMapped.get(0), size));
        }
    }

    /** Overwrites the contents. The memory is coherent, so nothing has to be flushed. */
    public void write(ByteBuffer contents) {
        mapped.clear();
        mapped.put(contents);
        mapped.clear();
    }

    /** Overwrites one float in place, for a parameter that changes every frame. */
    public void writeFloat(int offset, float value) {
        mapped.putFloat(offset, value);
    }

    public long handle() {
        return buffer;
    }

    public long size() {
        return size;
    }

    @Override
    public void close() {
        vkUnmapMemory(context.device(), memory);
        vkDestroyBuffer(context.device(), buffer, null);
        vkFreeMemory(context.device(), memory, null);
    }
}
