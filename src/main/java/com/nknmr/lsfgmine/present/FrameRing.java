/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.present;

import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkFenceCreateInfo;
import org.lwjgl.vulkan.VkSemaphoreCreateInfo;

import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
import static org.lwjgl.vulkan.VK10.VK_FENCE_CREATE_SIGNALED_BIT;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkCreateFence;
import static org.lwjgl.vulkan.VK10.vkCreateSemaphore;
import static org.lwjgl.vulkan.VK10.vkDestroyFence;
import static org.lwjgl.vulkan.VK10.vkDestroySemaphore;
import static org.lwjgl.vulkan.VK10.vkFreeCommandBuffers;

/**
 * Owns the command buffers and synchronisation objects reused by presented frames.
 * <p>
 * The size is supplied by the caller because pacing advances this ring once per frame
 * that reaches the screen, rather than once per frame Minecraft renders.
 */
final class FrameRing implements AutoCloseable {
    private final VkContext context;
    private final FrameSync[] frames;
    private int index;

    FrameRing(VkContext context, int size) {
        if (size <= 0) {
            throw new IllegalArgumentException("Frame ring size must be positive");
        }
        this.context = context;
        this.frames = new FrameSync[size];

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkCommandBufferAllocateInfo allocateInfo = VkCommandBufferAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    .commandPool(context.commandPool())
                    .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    .commandBufferCount(size);
            PointerBuffer pCommandBuffers = stack.mallocPointer(size);
            VkUtil.check(
                    vkAllocateCommandBuffers(context.device(), allocateInfo, pCommandBuffers),
                    "vkAllocateCommandBuffers"
            );

            VkSemaphoreCreateInfo semaphoreInfo = VkSemaphoreCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
            // Created signalled so the first wait on each slot returns immediately.
            VkFenceCreateInfo fenceInfo = VkFenceCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO)
                    .flags(VK_FENCE_CREATE_SIGNALED_BIT);

            for (int i = 0; i < size; i++) {
                LongBuffer pImageAvailable = stack.mallocLong(1);
                LongBuffer pRenderFinished = stack.mallocLong(1);
                LongBuffer pFence = stack.mallocLong(1);
                VkUtil.check(
                        vkCreateSemaphore(context.device(), semaphoreInfo, null, pImageAvailable),
                        "vkCreateSemaphore"
                );
                VkUtil.check(
                        vkCreateSemaphore(context.device(), semaphoreInfo, null, pRenderFinished),
                        "vkCreateSemaphore"
                );
                VkUtil.check(vkCreateFence(context.device(), fenceInfo, null, pFence), "vkCreateFence");

                frames[i] = new FrameSync(
                        new VkCommandBuffer(pCommandBuffers.get(i), context.device()),
                        pImageAvailable.get(0),
                        pRenderFinished.get(0),
                        pFence.get(0)
                );
            }
        }
    }

    /** The slot that the next successful acquire will use. */
    FrameSync current() {
        return frames[index];
    }

    /** Advances after an image has been acquired, leaving failed acquires on this slot. */
    void next() {
        index = (index + 1) % frames.length;
    }

    @Override
    public void close() {
        for (FrameSync frame : frames) {
            if (frame == null) {
                continue;
            }
            vkDestroySemaphore(context.device(), frame.imageAvailable(), null);
            vkDestroySemaphore(context.device(), frame.renderFinished(), null);
            vkDestroyFence(context.device(), frame.fence(), null);
            vkFreeCommandBuffers(context.device(), context.commandPool(), frame.commandBuffer());
        }
    }

    record FrameSync(
            VkCommandBuffer commandBuffer,
            long imageAvailable,
            long renderFinished,
            long fence
    ) {
    }
}
