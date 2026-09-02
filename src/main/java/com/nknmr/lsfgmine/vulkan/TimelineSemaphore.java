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
import org.lwjgl.vulkan.VkSemaphoreCreateInfo;
import org.lwjgl.vulkan.VkSemaphoreTypeCreateInfo;
import org.lwjgl.vulkan.VkSemaphoreWaitInfo;

import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.vkCreateSemaphore;
import static org.lwjgl.vulkan.VK10.vkDestroySemaphore;
import static org.lwjgl.vulkan.VK12.VK_SEMAPHORE_TYPE_TIMELINE;
import static org.lwjgl.vulkan.VK12.VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
import static org.lwjgl.vulkan.VK12.VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
import static org.lwjgl.vulkan.VK12.vkGetSemaphoreCounterValue;
import static org.lwjgl.vulkan.VK12.vkWaitSemaphores;

/**
 * A counter several submissions can wait on, which a binary semaphore cannot be.
 * <p>
 * This is what lets one submission feed many. A binary semaphore is signalled once and
 * waited once, so the single submission that copies, interpolates and composites a frame
 * cannot hand its result to the several blits that put the generated frames on screen at
 * their own moments. A timeline value is not consumed by waiting on it, so every one of
 * those blits can wait for the same value.
 * <p>
 * The interop semaphores stay binary: OpenGL's {@code EXT_semaphore} has no timeline form,
 * and their one-signal-one-wait cycle is what the handover wants anyway.
 * <p>
 * Never exported, so no Win32 handle is involved and nothing outside Vulkan ever sees it.
 */
public final class TimelineSemaphore implements AutoCloseable {
    private final VkContext context;
    private final long semaphore;

    private TimelineSemaphore(VkContext context, long semaphore) {
        this.context = context;
        this.semaphore = semaphore;
    }

    /** Creates a timeline starting at zero, so the first signalled value may be one. */
    public static TimelineSemaphore create(VkContext context) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSemaphoreTypeCreateInfo typeInfo = VkSemaphoreTypeCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO)
                    .semaphoreType(VK_SEMAPHORE_TYPE_TIMELINE)
                    .initialValue(0L);
            VkSemaphoreCreateInfo createInfo = VkSemaphoreCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO)
                    .pNext(typeInfo.address());

            LongBuffer pSemaphore = stack.mallocLong(1);
            VkUtil.check(
                    vkCreateSemaphore(context.device(), createInfo, null, pSemaphore),
                    "vkCreateSemaphore (timeline)"
            );
            return new TimelineSemaphore(context, pSemaphore.get(0));
        }
    }

    public long handle() {
        return semaphore;
    }

    /** The value the GPU has reached, which is only ever read for diagnostics. */
    public long value() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            LongBuffer pValue = stack.mallocLong(1);
            VkUtil.check(
                    vkGetSemaphoreCounterValue(context.device(), semaphore, pValue),
                    "vkGetSemaphoreCounterValue"
            );
            return pValue.get(0);
        }
    }

    /**
     * Blocks until the counter reaches {@code value}, or the timeout expires.
     * <p>
     * Teardown is the reason this exists: work already submitted has to be known finished
     * before the images it reads are destroyed, and a fence per submission would only say
     * so one submission at a time.
     *
     * @return whether the value was reached rather than the wait timing out
     */
    public boolean await(long value, long timeoutNanos) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSemaphoreWaitInfo waitInfo = VkSemaphoreWaitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO)
                    .semaphoreCount(1)
                    .pSemaphores(stack.longs(semaphore))
                    .pValues(stack.longs(value));
            int result = vkWaitSemaphores(context.device(), waitInfo, timeoutNanos);
            if (result == org.lwjgl.vulkan.VK10.VK_TIMEOUT) {
                return false;
            }
            VkUtil.check(result, "vkWaitSemaphores");
            return true;
        }
    }

    @Override
    public void close() {
        vkDestroySemaphore(context.device(), semaphore, null);
    }
}
