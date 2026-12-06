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
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;
import org.lwjgl.vulkan.VkMemoryType;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
import static org.lwjgl.vulkan.VK10.VK_SHARING_MODE_EXCLUSIVE;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateMemory;
import static org.lwjgl.vulkan.VK10.vkBindBufferMemory;
import static org.lwjgl.vulkan.VK10.vkCmdUpdateBuffer;
import static org.lwjgl.vulkan.VK10.vkCreateBuffer;
import static org.lwjgl.vulkan.VK10.vkDestroyBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;
import static org.lwjgl.vulkan.VK10.vkGetBufferMemoryRequirements;

/**
 * Read-only GPU storage buffer holding the entire packed {@code MCFlowNet} weight payload
 * (~215 KiB in FP16, ~430 KiB in FP32 — permanently resident in GPU L2 cache).
 * <p>
 * Strictly prefers a <em>pure</em> {@code DEVICE_LOCAL} heap (without {@code HOST_VISIBLE}) so
 * the weights live in main VRAM rather than the tiny 214 MB PCIe BAR1 aperture on Windows WDDM,
 * where concurrent OpenGL / Distant Horizons chunk uploads could otherwise evict the weights to
 * system memory and trigger 10-14x compute stalls. The payload is uploaded once in-order on the
 * compute command buffer via {@code vkCmdUpdateBuffer} before the first neural dispatch.
 */
final class McFlowWeightBuffer implements AutoCloseable {
    /** Vulkan spec limit for a single {@code vkCmdUpdateBuffer} call. */
    private static final int MAX_UPDATE_BYTES = 65_536;

    private final VkContext context;
    private final long buffer;
    private final long memory;
    private final long sizeBytes;
    private final boolean pureDeviceLocal;
    private byte[] pendingUpload;
    private volatile boolean uploaded;

    private McFlowWeightBuffer(
            VkContext context,
            long buffer,
            long memory,
            long sizeBytes,
            boolean pureDeviceLocal,
            byte[] pendingUpload
    ) {
        this.context = context;
        this.buffer = buffer;
        this.memory = memory;
        this.sizeBytes = sizeBytes;
        this.pureDeviceLocal = pureDeviceLocal;
        this.pendingUpload = pendingUpload;
    }

    static McFlowWeightBuffer upload(VkContext context, McfwModelLoader.PackedWeights packed) {
        byte[] data = packed.bufferBytes();
        if (data.length == 0 || (data.length & 3) != 0) {
            throw new IllegalArgumentException(
                    "MCFlow weight payload must be a positive multiple of 4 bytes, got " + data.length);
        }
        long size = data.length;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(size)
                    .usage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);

            LongBuffer pBuffer = stack.mallocLong(1);
            VkUtil.check(vkCreateBuffer(context.device(), bufferInfo, null, pBuffer), "vkCreateBuffer (weights)");
            long buffer = pBuffer.get(0);

            VkMemoryRequirements req = VkMemoryRequirements.malloc(stack);
            vkGetBufferMemoryRequirements(context.device(), buffer, req);

            boolean pureDeviceLocal = true;
            int memoryType = findPureDeviceLocalMemoryType(
                    context.memoryProperties(), req.memoryTypeBits());
            if (memoryType < 0) {
                pureDeviceLocal = false;
                memoryType = VkUtil.findMemoryType(
                        context.memoryProperties(),
                        req.memoryTypeBits(),
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            }
            if (memoryType < 0) {
                vkDestroyBuffer(context.device(), buffer, null);
                throw new VkUtil.VulkanException("No device-local memory type accepts MCFlow weight SSBO");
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

            return new McFlowWeightBuffer(context, buffer, memory, size, pureDeviceLocal, data);
        }
    }

    private static int findPureDeviceLocalMemoryType(
            VkPhysicalDeviceMemoryProperties props, int typeBits) {
        for (int i = 0; i < props.memoryTypeCount(); i++) {
            if ((typeBits & (1 << i)) == 0) {
                continue;
            }
            VkMemoryType type = props.memoryTypes(i);
            int flags = type.propertyFlags();
            if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
                    && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                return i;
            }
        }
        return -1;
    }

    /** Whether the initial device-local transfer still needs to be recorded on the compute queue. */
    boolean needsUpload() {
        return !uploaded;
    }

    /**
     * Records a one-time inline {@code vkCmdUpdateBuffer} upload into pure {@code DEVICE_LOCAL}
     * VRAM on {@code PresentThread}'s compute command buffer. Caller must issue a
     * {@code TRANSFER_WRITE -> COMPUTE_SHADER / SHADER_READ} barrier afterwards.
     */
    void recordUpload(VkCommandBuffer commandBuffer) {
        byte[] data = pendingUpload;
        if (uploaded || data == null) {
            return;
        }
        int chunkCapacity = Math.min(MAX_UPDATE_BYTES, data.length);
        ByteBuffer staging = MemoryUtil.memAlloc(chunkCapacity);
        try {
            for (int off = 0; off < data.length; off += MAX_UPDATE_BYTES) {
                int len = Math.min(MAX_UPDATE_BYTES, data.length - off);
                staging.clear().limit(len);
                staging.put(data, off, len);
                staging.flip();
                vkCmdUpdateBuffer(commandBuffer, buffer, off, staging);
            }
        } finally {
            MemoryUtil.memFree(staging);
        }
        uploaded = true;
        pendingUpload = null;
    }

    long handle() {
        return buffer;
    }

    long sizeBytes() {
        return sizeBytes;
    }

    boolean pureDeviceLocal() {
        return pureDeviceLocal;
    }

    @Override
    public void close() {
        pendingUpload = null;
        vkDestroyBuffer(context.device(), buffer, null);
        vkFreeMemory(context.device(), memory, null);
    }
}
