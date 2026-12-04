/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.transport;

import com.nknmr.lsfgmine.vulkan.VkImage2D;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

/**
 * Abstraction for moving rendered frames across the OpenGL-to-Vulkan boundary with strict
 * binary semaphore synchronisation.
 * <p>
 * The default implementation ({@link BufferTransport}) uses a 2-slot {@code DEVICE_LOCAL}
 * pixel-pack buffer ring so OpenGL and Vulkan never disagree on optimal tiling layouts.
 */
public interface FrameTransport extends AutoCloseable {
    /** Number of capture slots in rotation (2 allows 1 in-flight frame + 1 active readback). */
    int slots();

    /** Currently active slot being filled by the render thread. */
    int currentSlot();

    /** Advances to the next slot in rotation after signalling OpenGL completion. */
    void advanceSlot();

    /** Whether capture buffers are allocated for all slots. */
    boolean hasResources();

    /** Whether any capture buffers or interop semaphores currently exist (guards {@code glFinish}). */
    boolean hasAnyInterop();

    /** Whether the allocated capture buffers match {@code width} x {@code height}. */
    boolean matches(int width, int height);

    int width();

    int height();

    /** Allocates capture buffers (and interop semaphores if absent) for {@code width} x {@code height}. */
    void allocate(int width, int height);

    /** Frees capture buffers while leaving interop semaphores intact until {@link #closeSemaphores()}. */
    void destroyBuffers();

    /** Closes all OpenGL-Vulkan interop semaphores. */
    void closeSemaphores();

    /** Copies the OpenGL world framebuffer into the current slot's world capture storage. */
    void captureWorldFromGl(int sourceFramebuffer, int width, int height);

    /** Copies the OpenGL final framebuffer into the current slot's final capture storage. */
    void captureFinalFromGl(int sourceFramebuffer, int width, int height);

    /** Queues an OpenGL semaphore wait so GL waits for Vulkan to finish reading {@code slot}. */
    void waitOnGl(int slot);

    /** Signals from OpenGL that reads into {@code slot} have been queued and flushes GL. */
    void signalFromGl(int slot);

    /** Raw {@code VkSemaphore} handle signalled by OpenGL when {@code slot} is ready. */
    long glFinishedHandle(int slot);

    /** Raw {@code VkSemaphore} handle signalled by Vulkan when {@code slot} may be reused. */
    long vulkanFinishedHandle(int slot);

    /**
     * Records the Vulkan transfer from {@code slot} into {@code realFrame} (and optionally
     * {@code worldTarget}) followed by per-image {@code TRANSFER_WRITE -> SHADER/TRANSFER_READ}
     * barriers.
     */
    void recordCopyToVulkan(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            VkImage2D realFrame,
            VkImage2D worldTarget,
            boolean copyWorld,
            int slot
    );

    /**
     * Emergency teardown path: signals every {@code vulkanFinished} semaphore on Vulkan's queue
     * so OpenGL cannot deadlock waiting on a stranded worker.
     */
    void releaseOpenGlWaits();

    /** Total allocated bytes for world capture storage across all slots. */
    long worldBytes();

    /** Total allocated bytes for final capture storage across all slots. */
    long finalBytes();

    @Override
    void close();
}
