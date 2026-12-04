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
import org.lwjgl.vulkan.VkMemoryAllocateInfo;

import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.List;

import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateMemory;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;

/**
 * Simple bump sub-allocator over large {@code VkDeviceMemory} chunks for groups of
 * {@code VK_IMAGE_TILING_OPTIMAL} images that share one lifetime (such as {@code LsfgGraph}).
 * <p>
 * Without sub-allocation, a 7-level pyramid allocates 100-250 individual {@code VkDeviceMemory}
 * blocks (many of them 4x4 to 64x36 pixels), paying a kernel/WDDM allocation round-trip and
 * minimum page rounding on each one. Packing them into 32 MB chunks cuts that to 3-5
 * allocations and makes cold-exit / resize graph rebuilds noticeably faster.
 * <p>
 * Only optimal-tiling images are placed in this arena, so {@code bufferImageGranularity}
 * transitions between linear and optimal resources cannot occur. All bound images must be
 * destroyed before {@link #close()} frees the backing chunks.
 */
public final class VkImageArena implements AutoCloseable {
    private static final long DEFAULT_CHUNK_BYTES = 32L * 1024L * 1024L;

    private final VkContext context;
    private final long chunkBytes;
    private final List<Chunk> chunks = new ArrayList<>();

    public VkImageArena(VkContext context) {
        this(context, DEFAULT_CHUNK_BYTES);
    }

    public VkImageArena(VkContext context, long chunkBytes) {
        this.context = context;
        this.chunkBytes = Math.max(1024L * 1024L, chunkBytes);
    }

    /** Allocates a properly aligned slice inside a chunk of {@code memoryTypeIndex}. */
    public Slice allocate(int memoryTypeIndex, long size, long alignment) {
        long safeAlign = Math.max(1L, alignment);
        for (Chunk chunk : chunks) {
            if (chunk.memoryTypeIndex != memoryTypeIndex) {
                continue;
            }
            long offset = alignUp(chunk.used, safeAlign);
            if (offset + size <= chunk.capacity) {
                chunk.used = offset + size;
                return new Slice(chunk.memory, offset, size);
            }
        }
        long capacity = Math.max(chunkBytes, size);
        long memory;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkMemoryAllocateInfo allocateInfo = VkMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                    .allocationSize(capacity)
                    .memoryTypeIndex(memoryTypeIndex);
            LongBuffer pMemory = stack.mallocLong(1);
            VkUtil.check(vkAllocateMemory(context.device(), allocateInfo, null, pMemory), "vkAllocateMemory");
            memory = pMemory.get(0);
        }
        Chunk created = new Chunk(memoryTypeIndex, memory, capacity);
        created.used = size;
        chunks.add(created);
        return new Slice(memory, 0L, size);
    }

    /** Total device memory currently backing this arena, in bytes. */
    public long allocatedBytes() {
        long total = 0L;
        for (Chunk chunk : chunks) {
            total += chunk.capacity;
        }
        return total;
    }

    /** Number of underlying {@code VkDeviceMemory} blocks allocated. */
    public int chunkCount() {
        return chunks.size();
    }

    @Override
    public void close() {
        for (Chunk chunk : chunks) {
            vkFreeMemory(context.device(), chunk.memory, null);
        }
        chunks.clear();
    }

    private static long alignUp(long value, long alignment) {
        long remainder = value % alignment;
        return remainder == 0L ? value : value + (alignment - remainder);
    }

    public record Slice(long memory, long offset, long size) {
    }

    private static final class Chunk {
        final int memoryTypeIndex;
        final long memory;
        final long capacity;
        long used;

        Chunk(int memoryTypeIndex, long memory, long capacity) {
            this.memoryTypeIndex = memoryTypeIndex;
            this.memory = memory;
            this.capacity = capacity;
        }
    }
}
