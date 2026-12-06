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

import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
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
 * Read-only GPU storage buffer holding the entire packed {@code MCFlowNet} weight payload
 * (~220 KiB in FP16, ~440 KiB in FP32 — permanently resident in GPU L2 cache).
 * <p>
 * Prefers {@code DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT} (PCIe BAR / ReBAR on NVIDIA,
 * AMD, and Intel GPUs) so weights land in device-local VRAM via a single host write with zero
 * queue contention against {@code PresentThread}; falls back to {@code HOST_VISIBLE | HOST_COHERENT}
 * if no host-visible device-local heap exists.
 */
final class McFlowWeightBuffer implements AutoCloseable {
    private final VkContext context;
    private final long buffer;
    private final long memory;
    private final long sizeBytes;
    private final boolean deviceLocal;

    private McFlowWeightBuffer(
            VkContext context, long buffer, long memory, long sizeBytes, boolean deviceLocal) {
        this.context = context;
        this.buffer = buffer;
        this.memory = memory;
        this.sizeBytes = sizeBytes;
        this.deviceLocal = deviceLocal;
    }

    static McFlowWeightBuffer upload(VkContext context, McfwModelLoader.PackedWeights packed) {
        byte[] data = packed.bufferBytes();
        long size = data.length;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(size)
                    .usage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);

            LongBuffer pBuffer = stack.mallocLong(1);
            VkUtil.check(vkCreateBuffer(context.device(), bufferInfo, null, pBuffer), "vkCreateBuffer (weights)");
            long buffer = pBuffer.get(0);

            VkMemoryRequirements req = VkMemoryRequirements.malloc(stack);
            vkGetBufferMemoryRequirements(context.device(), buffer, req);

            boolean deviceLocal = true;
            int memoryType = VkUtil.findMemoryType(
                    context.memoryProperties(),
                    req.memoryTypeBits(),
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            if (memoryType < 0) {
                deviceLocal = false;
                memoryType = VkUtil.findMemoryType(
                        context.memoryProperties(),
                        req.memoryTypeBits(),
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                );
            }
            if (memoryType < 0) {
                vkDestroyBuffer(context.device(), buffer, null);
                throw new VkUtil.VulkanException("No host-visible memory type accepts MCFlow weight SSBO");
            }

            VkMemoryAllocateInfo allocInfo = VkMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                    .allocationSize(req.size())
                    .memoryTypeIndex(memoryType);
            LongBuffer pMemory = stack.mallocLong(1);
            int allocRes = vkAllocateMemory(context.device(), allocInfo, null, pMemory);
            if (allocRes != 0) {
                vkDestroyBuffer(context.device(), buffer, null);
                VkUtil.check(allocRes, "vkAllocateMemory (weights)");
            }
            long memory = pMemory.get(0);

            int bindRes = vkBindBufferMemory(context.device(), buffer, memory, 0L);
            if (bindRes != 0) {
                vkFreeMemory(context.device(), memory, null);
                vkDestroyBuffer(context.device(), buffer, null);
                VkUtil.check(bindRes, "vkBindBufferMemory (weights)");
            }

            PointerBuffer pMapped = stack.mallocPointer(1);
            int mapRes = vkMapMemory(context.device(), memory, 0L, VK_WHOLE_SIZE, 0, pMapped);
            if (mapRes != 0) {
                vkFreeMemory(context.device(), memory, null);
                vkDestroyBuffer(context.device(), buffer, null);
                VkUtil.check(mapRes, "vkMapMemory (weights)");
            }
            try {
                ByteBuffer dst = MemoryUtil.memByteBuffer(pMapped.get(0), data.length);
                dst.put(data);
            } finally {
                vkUnmapMemory(context.device(), memory);
            }
            return new McFlowWeightBuffer(context, buffer, memory, size, deviceLocal);
        }
    }

    long handle() {
        return buffer;
    }

    long sizeBytes() {
        return sizeBytes;
    }

    boolean deviceLocal() {
        return deviceLocal;
    }

    @Override
    public void close() {
        vkDestroyBuffer(context.device(), buffer, null);
        vkFreeMemory(context.device(), memory, null);
    }
}
