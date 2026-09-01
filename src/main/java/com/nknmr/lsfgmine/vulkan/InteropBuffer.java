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
import org.lwjgl.opengl.EXTMemoryObject;
import org.lwjgl.opengl.EXTMemoryObjectWin32;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL21;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkExportMemoryAllocateInfo;
import org.lwjgl.vulkan.VkExportMemoryWin32HandleInfoKHR;
import org.lwjgl.vulkan.VkExternalMemoryBufferCreateInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryDedicatedAllocateInfo;
import org.lwjgl.vulkan.VkMemoryGetWin32HandleInfoKHR;
import org.lwjgl.vulkan.VkMemoryRequirements;

import java.nio.IntBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.KHRExternalMemoryWin32.VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
import static org.lwjgl.vulkan.KHRExternalMemoryWin32.VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR;
import static org.lwjgl.vulkan.KHRExternalMemoryWin32.vkGetMemoryWin32HandleKHR;
import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
import static org.lwjgl.vulkan.VK10.VK_SHARING_MODE_EXCLUSIVE;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateMemory;
import static org.lwjgl.vulkan.VK10.vkBindBufferMemory;
import static org.lwjgl.vulkan.VK10.vkCreateBuffer;
import static org.lwjgl.vulkan.VK10.vkDestroyBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;
import static org.lwjgl.vulkan.VK10.vkGetBufferMemoryRequirements;
import static org.lwjgl.vulkan.VK11.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
import static org.lwjgl.vulkan.VK11.VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK11.VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
import static org.lwjgl.vulkan.VK11.VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;

/**
 * A block of memory both OpenGL and Vulkan can address, used to carry one frame across.
 * <p>
 * A buffer rather than a shared texture, and that is the whole point. Two APIs sharing an
 * <em>image</em> must independently agree on how its pixels are arranged in memory, and
 * "optimal tiling" is not one layout but whatever each driver considers best — they can and
 * do disagree, silently, producing a picture shredded into strips rather than an error.
 * There is nothing to disagree about here: {@code glReadPixels} writes tightly packed rows
 * because the OpenGL specification says so, and {@code vkCmdCopyBufferToImage} reads
 * tightly packed rows because the Vulkan specification says so.
 * <p>
 * The cost is one full-frame copy on each side, which at these sizes is a fraction of a
 * millisecond of bandwidth and buys a transport that cannot be wrong.
 */
public final class InteropBuffer implements AutoCloseable {
    /** {@code GENERIC_ALL}; the exported handle never leaves this process. */
    private static final int GENERIC_ALL = 0x10000000;

    private static final int BYTES_PER_PIXEL = 4;

    private final VkContext context;
    private final int width;
    private final int height;
    private final long buffer;
    private final long memory;
    private final long size;
    private final int glMemoryObject;
    private final int glBuffer;

    private InteropBuffer(
            VkContext context,
            int width,
            int height,
            long buffer,
            long memory,
            long size,
            int glMemoryObject,
            int glBuffer
    ) {
        this.context = context;
        this.width = width;
        this.height = height;
        this.buffer = buffer;
        this.memory = memory;
        this.size = size;
        this.glMemoryObject = glMemoryObject;
        this.glBuffer = glBuffer;
    }

    /**
     * Allocates storage for one {@code width} x {@code height} RGBA8 frame. Must be called
     * on the render thread with Minecraft's OpenGL context current.
     */
    public static InteropBuffer create(VkContext context, int width, int height) {
        long pixelBytes = (long) width * height * BYTES_PER_PIXEL;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkExternalMemoryBufferCreateInfo externalInfo = VkExternalMemoryBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
                    .handleTypes(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT);

            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .pNext(externalInfo)
                    .size(pixelBytes)
                    .usage(VK_BUFFER_USAGE_TRANSFER_SRC_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);

            LongBuffer pBuffer = stack.mallocLong(1);
            VkUtil.check(vkCreateBuffer(context.device(), bufferInfo, null, pBuffer), "vkCreateBuffer");
            long buffer = pBuffer.get(0);

            VkMemoryRequirements requirements = VkMemoryRequirements.malloc(stack);
            vkGetBufferMemoryRequirements(context.device(), buffer, requirements);
            long size = requirements.size();

            int memoryType = VkUtil.findMemoryType(
                    context.memoryProperties(),
                    requirements.memoryTypeBits(),
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            );
            if (memoryType < 0) {
                vkDestroyBuffer(context.device(), buffer, null);
                throw new VkUtil.VulkanException("No device-local memory type accepts the shared buffer");
            }

            VkMemoryDedicatedAllocateInfo dedicatedInfo = VkMemoryDedicatedAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO)
                    .buffer(buffer);
            VkExportMemoryWin32HandleInfoKHR win32Info = VkExportMemoryWin32HandleInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR)
                    .pNext(dedicatedInfo.address())
                    .dwAccess(GENERIC_ALL);
            VkExportMemoryAllocateInfo exportInfo = VkExportMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO)
                    .pNext(win32Info.address())
                    .handleTypes(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT);
            VkMemoryAllocateInfo allocateInfo = VkMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                    .pNext(exportInfo)
                    .allocationSize(size)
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

            VkMemoryGetWin32HandleInfoKHR handleInfo = VkMemoryGetWin32HandleInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR)
                    .memory(memory)
                    .handleType(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT);
            org.lwjgl.PointerBuffer pHandle = stack.mallocPointer(1);
            int gotHandle = vkGetMemoryWin32HandleKHR(context.device(), handleInfo, pHandle);
            if (gotHandle != 0) {
                vkFreeMemory(context.device(), memory, null);
                vkDestroyBuffer(context.device(), buffer, null);
                VkUtil.check(gotHandle, "vkGetMemoryWin32HandleKHR");
            }
            long handle = pHandle.get(0);

            int glMemoryObject;
            int glBuffer;
            int glError;
            int previousBuffer = GL11.glGetInteger(GL21.GL_PIXEL_PACK_BUFFER_BINDING);
            try {
                IntBuffer pMemoryObject = stack.mallocInt(1);
                EXTMemoryObject.glCreateMemoryObjectsEXT(pMemoryObject);
                glMemoryObject = pMemoryObject.get(0);
                // Vulkan made a dedicated allocation, so OpenGL has to be told the memory
                // object backs exactly one resource.
                EXTMemoryObject.glMemoryObjectParameterivEXT(
                        glMemoryObject,
                        EXTMemoryObject.GL_DEDICATED_MEMORY_OBJECT_EXT,
                        stack.ints(GL11.GL_TRUE)
                );
                EXTMemoryObjectWin32.glImportMemoryWin32HandleEXT(
                        glMemoryObject,
                        size,
                        EXTMemoryObjectWin32.GL_HANDLE_TYPE_OPAQUE_WIN32_EXT,
                        handle
                );

                glBuffer = GL15.glGenBuffers();
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, glBuffer);
                GL11.glGetError();
                EXTMemoryObject.glBufferStorageMemEXT(GL21.GL_PIXEL_PACK_BUFFER, size, glMemoryObject, 0L);
                glError = GL11.glGetError();
            } catch (RuntimeException exception) {
                Win32Handles.close(handle);
                vkFreeMemory(context.device(), memory, null);
                vkDestroyBuffer(context.device(), buffer, null);
                throw new VkUtil.VulkanException("Failed to import the shared buffer into OpenGL", exception);
            } finally {
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, previousBuffer);
            }

            // Importing under OPAQUE_WIN32 duplicates the handle rather than consuming it,
            // so this copy is ours to release.
            Win32Handles.close(handle);

            if (glError != GL11.GL_NO_ERROR) {
                throw new VkUtil.VulkanException(
                        "OpenGL refused the shared frame buffer: error 0x" + Integer.toHexString(glError)
                );
            }
            LSFGMine.LOGGER.debug(
                    "Shared frame buffer {}x{}: {} bytes ({} needed)",
                    width, height, size, pixelBytes
            );

            return new InteropBuffer(context, width, height, buffer, memory, size, glMemoryObject, glBuffer);
        }
    }

    public int width() {
        return width;
    }

    public int height() {
        return height;
    }

    /** The {@code VkBuffer} aliasing the shared storage. */
    public long buffer() {
        return buffer;
    }

    /** The OpenGL buffer name aliasing the shared storage. */
    public int glBuffer() {
        return glBuffer;
    }

    public long size() {
        return size;
    }

    public boolean matches(int otherWidth, int otherHeight) {
        return width == otherWidth && height == otherHeight;
    }

    @Override
    public void close() {
        // The OpenGL objects go first: they reference the imported memory.
        if (glBuffer != 0) {
            GL15.glDeleteBuffers(glBuffer);
        }
        if (glMemoryObject != 0) {
            EXTMemoryObject.glDeleteMemoryObjectsEXT(new int[]{glMemoryObject});
        }
        vkDestroyBuffer(context.device(), buffer, null);
        vkFreeMemory(context.device(), memory, null);
    }
}
