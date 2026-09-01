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

import com.nknmr.lsfgmine.LSFGMine;
import org.lwjgl.system.MemoryStack;

import java.lang.reflect.Field;
import java.util.concurrent.Callable;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Runs Vulkan setup on a thread with a bigger off-heap stack than LWJGL's default.
 * <p>
 * LWJGL gives each thread a 64 KB {@code MemoryStack}, which is ample for the small structs
 * Vulkan calls normally need and not quite enough for one case: enumerating a modern
 * driver's device extensions. A {@code VkExtensionProperties} is 260 bytes and a current
 * NVIDIA driver exposes upwards of 230 of them, so that single array sits right at the
 * limit — and LWJGL's own {@code VkInstance} constructor performs exactly that enumeration,
 * on the thread-local stack, out of reach of any caller.
 * <p>
 * {@code Configuration.STACK_SIZE} cannot help: LWJGL reads it into a {@code static final}
 * when {@code MemoryStack} is first loaded, long before a mod exists. What can be changed is
 * which stack a given thread uses, since the thread-local holding it is an ordinary
 * {@link ThreadLocal}. This creates a thread, gives it a megabyte of stack, runs the work
 * and joins — so the effect is confined to a thread nothing else can see, and the call stays
 * synchronous. Vulkan handles have no thread affinity, so what it builds is usable anywhere.
 */
public final class LargeStack {
    private static final int STACK_BYTES = 1024 * 1024;

    private LargeStack() {
    }

    /**
     * Runs {@code work} on a fresh thread with a large stack and returns its result.
     *
     * @throws VkUtil.VulkanException wrapping anything the work threw
     */
    public static <T> T call(String name, Callable<T> work) {
        AtomicReference<T> result = new AtomicReference<>();
        AtomicReference<Throwable> failure = new AtomicReference<>();

        Thread thread = new Thread(() -> {
            enlargeStack();
            try {
                result.set(work.call());
            } catch (Throwable throwable) {
                failure.set(throwable);
            }
        }, "LSFGMine " + name);
        thread.setDaemon(true);
        try {
            thread.start();
            thread.join();
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new VkUtil.VulkanException("Interrupted while " + name, exception);
        }

        Throwable thrown = failure.get();
        if (thrown != null) {
            if (thrown instanceof VkUtil.VulkanException vulkanException) {
                throw vulkanException;
            }
            throw new VkUtil.VulkanException("Failed while " + name + ": " + thrown, thrown);
        }
        return result.get();
    }

    /**
     * Replaces this thread's {@code MemoryStack} with a larger one, before anything has had
     * a chance to use the default.
     * <p>
     * Reaching the thread-local through reflection is the only way in — LWJGL exposes
     * {@code MemoryStack.create(int)} publicly but offers no way to install the result. A
     * failure is not fatal: the default stack is close enough to sufficient that some
     * drivers fit inside it, and where it does not, the caller falls back cleanly.
     */
    @SuppressWarnings("unchecked")
    private static void enlargeStack() {
        try {
            Field field = MemoryStack.class.getDeclaredField("TLS");
            field.setAccessible(true);
            ThreadLocal<MemoryStack> threadLocal = (ThreadLocal<MemoryStack>) field.get(null);
            threadLocal.set(MemoryStack.create(STACK_BYTES));
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.warn(
                    "Could not enlarge the LWJGL memory stack; Vulkan setup may fail on drivers "
                            + "with many extensions",
                    throwable
            );
        }
    }
}
