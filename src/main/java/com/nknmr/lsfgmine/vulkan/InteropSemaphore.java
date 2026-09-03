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

import org.lwjgl.opengl.EXTSemaphore;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.EXTSemaphoreWin32;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkExportSemaphoreCreateInfo;
import org.lwjgl.vulkan.VkExportSemaphoreWin32HandleInfoKHR;
import org.lwjgl.vulkan.VkSemaphoreCreateInfo;
import org.lwjgl.vulkan.VkSemaphoreGetWin32HandleInfoKHR;

import java.nio.IntBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.KHRExternalSemaphoreWin32.VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR;
import static org.lwjgl.vulkan.KHRExternalSemaphoreWin32.VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR;
import static org.lwjgl.vulkan.KHRExternalSemaphoreWin32.vkGetSemaphoreWin32HandleKHR;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.vkCreateSemaphore;
import static org.lwjgl.vulkan.VK10.vkDestroySemaphore;
import static org.lwjgl.vulkan.VK11.VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
import static org.lwjgl.vulkan.VK11.VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;

/**
 * A binary semaphore both OpenGL and Vulkan can operate on.
 * <p>
 * Handing a shared image between the two APIs needs a synchronisation primitive they both
 * understand; without one the only correct alternative is a full pipeline flush on every
 * frame, which serialises the GPU exactly where frame generation cannot afford it.
 * <p>
 * The OpenGL side also carries the image layout across the handover: signalling declares
 * which layout the texture is left in, and waiting declares which layout it is picked up
 * in. Getting those wrong shows up as corrupted frames rather than as an error.
 */
public final class InteropSemaphore implements AutoCloseable {
    /** {@code GENERIC_ALL}; the exported handle never leaves this process. */
    private static final int GENERIC_ALL = 0x10000000;

    private final VkContext context;
    private final long semaphore;
    private final int glSemaphore;

    private InteropSemaphore(VkContext context, long semaphore, int glSemaphore) {
        this.context = context;
        this.semaphore = semaphore;
        this.glSemaphore = glSemaphore;
    }

    /** Must be called on the render thread with Minecraft's OpenGL context current. */
    public static InteropSemaphore create(VkContext context) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkExportSemaphoreWin32HandleInfoKHR win32Info =
                    VkExportSemaphoreWin32HandleInfoKHR.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR)
                            .dwAccess(GENERIC_ALL);
            VkExportSemaphoreCreateInfo exportInfo = VkExportSemaphoreCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO)
                    .pNext(win32Info.address())
                    .handleTypes(VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT);
            VkSemaphoreCreateInfo createInfo = VkSemaphoreCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO)
                    .pNext(exportInfo);

            LongBuffer pSemaphore = stack.mallocLong(1);
            VkUtil.check(
                    vkCreateSemaphore(context.device(), createInfo, null, pSemaphore),
                    "vkCreateSemaphore"
            );
            long semaphore = pSemaphore.get(0);

            VkSemaphoreGetWin32HandleInfoKHR handleInfo =
                    VkSemaphoreGetWin32HandleInfoKHR.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR)
                            .semaphore(semaphore)
                            .handleType(VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT);
            org.lwjgl.PointerBuffer pHandle = stack.mallocPointer(1);
            int result = vkGetSemaphoreWin32HandleKHR(context.device(), handleInfo, pHandle);
            if (result != 0) {
                vkDestroySemaphore(context.device(), semaphore, null);
                VkUtil.check(result, "vkGetSemaphoreWin32HandleKHR");
            }
            long handle = pHandle.get(0);

            int glSemaphore;
            try {
                IntBuffer pGlSemaphore = stack.mallocInt(1);
                EXTSemaphore.glGenSemaphoresEXT(pGlSemaphore);
                glSemaphore = pGlSemaphore.get(0);
                EXTSemaphoreWin32.glImportSemaphoreWin32HandleEXT(
                        glSemaphore,
                        EXTSemaphoreWin32.GL_HANDLE_TYPE_OPAQUE_WIN32_EXT,
                        handle
                );
            } catch (RuntimeException exception) {
                Win32Handles.close(handle);
                vkDestroySemaphore(context.device(), semaphore, null);
                throw new VkUtil.VulkanException(
                        "Failed to import the shared semaphore into OpenGL", exception
                );
            }

            Win32Handles.close(handle);
            return new InteropSemaphore(context, semaphore, glSemaphore);
        }
    }

    public long handle() {
        return semaphore;
    }

    /**
     * Signals from the OpenGL queue once everything already submitted that writes
     * {@code buffers} has finished.
     * <p>
     * Every buffer the frame was read into belongs in one call. This is a binary semaphore:
     * calling it twice leaves a signal outstanding that no wait ever consumes, and from then
     * on every wait is satisfied by the previous frame's signal instead of this one - which
     * is not an error anywhere, and is exactly the kind of fault that shows up as a picture
     * one frame stale rather than as a message.
     * <p>
     * No layouts accompany a buffer - they exist only for images, and avoiding them is part
     * of why the frame crosses as a buffer at all.
     */
    public void signalFromGl(int... buffers) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            // Empty buffers rather than null: LWJGL reads the count off each array before
            // the call reaches the driver, so null is a NullPointerException here rather
            // than "none of these".
            EXTSemaphore.glSignalSemaphoreEXT(
                    glSemaphore,
                    stack.ints(buffers),
                    stack.mallocInt(0),
                    stack.mallocInt(0)
            );
            // And push it. Signalling only writes a token into the client's command
            // stream; it does not submit anything. Ordinarily the buffer swap at the end
            // of the frame does that, and it is also where the driver retires the internal
            // sync objects it uses to track hazards on a pixel buffer being read back. This
            // mod suppresses the swap, because it presents the frame itself.
            //
            // So nothing pushed and nothing retired. The commands and two full-frame
            // readbacks sat in the driver's own buffer, and its hazard bookkeeping grew
            // until it fell back to collecting synchronously - at which point the render
            // thread stalls inside the driver, where none of this mod's own measurements
            // can see it. That is the shape of the fault exactly: a rate decaying over
            // twenty to thirty seconds, unaffected by whether anything was being
            // interpolated, invisible to a render thread that measured microseconds of
            // waiting, and cured only by a teardown - because deleting the buffers is what
            // finally made the driver purge those tables.
            //
            // Vulkan is waiting on this semaphore on another thread, so the work has to
            // reach the GPU now rather than whenever something else happens to flush.
            GL11.glFlush();
        }
    }

    /**
     * Blocks the OpenGL queue until Vulkan has finished reading {@code buffers}.
     * <p>
     * One call per signal, for the reason given above.
     */
    public void waitOnGl(int... buffers) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            EXTSemaphore.glWaitSemaphoreEXT(
                    glSemaphore,
                    stack.ints(buffers),
                    stack.mallocInt(0),
                    stack.mallocInt(0)
            );
        }
    }

    @Override
    public void close() {
        if (glSemaphore != 0) {
            EXTSemaphore.glDeleteSemaphoresEXT(new int[]{glSemaphore});
        }
        vkDestroySemaphore(context.device(), semaphore, null);
    }
}
