/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.transport;

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.config.FlowgenConfig;
import com.nikenmar.flowgen.vulkan.InteropBuffer;
import com.nikenmar.flowgen.vulkan.InteropSemaphore;
import com.nikenmar.flowgen.vulkan.VkContext;
import com.nikenmar.flowgen.vulkan.VkImage2D;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL21;
import org.lwjgl.opengl.GL30;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkImageMemoryBarrier;
import org.lwjgl.vulkan.VkSubmitInfo;

import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_TRANSFER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_TRANSFER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_ASPECT_COLOR_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_GENERAL;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TRANSFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_QUEUE_FAMILY_IGNORED;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SUBMIT_INFO;
import static org.lwjgl.vulkan.VK10.vkCmdCopyBufferToImage;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;
import static org.lwjgl.vulkan.VK10.vkQueueSubmit;
import static org.lwjgl.vulkan.VK10.vkQueueWaitIdle;

/**
 * 2-slot {@code DEVICE_LOCAL} OpenGL PBO <-> Vulkan buffer transport with per-slot binary
 * interop semaphores.
 * <p>
 * Two capture sets rotate strictly so OpenGL can read frame N+1 while Vulkan consumes frame N
 * without adding extra queue latency or relying on cross-API optimal image tiling agreement.
 */
public final class BufferTransport implements FrameTransport {
    public static final int SLOTS = 2;

    private final VkContext context;
    private final InteropBuffer[] worldCapture = new InteropBuffer[SLOTS];
    private final InteropBuffer[] finalCapture = new InteropBuffer[SLOTS];
    private final InteropSemaphore[] glFinished = new InteropSemaphore[SLOTS];
    private final InteropSemaphore[] vulkanFinished = new InteropSemaphore[SLOTS];
    private int captureSlot;

    private long readbackNanos;
    private int readbackCount;
    private long readbackWorst;
    private long readbackReportAt;

    public BufferTransport(VkContext context) {
        this.context = context;
    }

    @Override
    public int slots() {
        return SLOTS;
    }

    @Override
    public int currentSlot() {
        return captureSlot;
    }

    @Override
    public void advanceSlot() {
        captureSlot = (captureSlot + 1) % SLOTS;
    }

    @Override
    public boolean hasResources() {
        return worldCapture[captureSlot] != null && finalCapture[captureSlot] != null;
    }

    @Override
    public boolean hasAnyInterop() {
        return worldCapture[0] != null || glFinished[0] != null;
    }

    @Override
    public boolean matches(int width, int height) {
        return worldCapture[0] != null && worldCapture[0].matches(width, height);
    }

    @Override
    public int width() {
        return worldCapture[0] == null ? 0 : worldCapture[0].width();
    }

    @Override
    public int height() {
        return worldCapture[0] == null ? 0 : worldCapture[0].height();
    }

    @Override
    public void allocate(int width, int height) {
        for (int slot = 0; slot < SLOTS; slot++) {
            if (glFinished[slot] == null) {
                glFinished[slot] = InteropSemaphore.create(context);
                vulkanFinished[slot] = InteropSemaphore.create(context);
            }
        }
        captureSlot = 0;
        for (int slot = 0; slot < SLOTS; slot++) {
            worldCapture[slot] = InteropBuffer.create(context, width, height);
            finalCapture[slot] = InteropBuffer.create(context, width, height);
        }
    }

    @Override
    public void destroyBuffers() {
        for (int slot = 0; slot < SLOTS; slot++) {
            if (worldCapture[slot] != null) {
                worldCapture[slot].close();
                worldCapture[slot] = null;
            }
            if (finalCapture[slot] != null) {
                finalCapture[slot].close();
                finalCapture[slot] = null;
            }
        }
    }

    @Override
    public void closeSemaphores() {
        for (int slot = 0; slot < SLOTS; slot++) {
            if (glFinished[slot] != null) {
                glFinished[slot].close();
                glFinished[slot] = null;
            }
            if (vulkanFinished[slot] != null) {
                vulkanFinished[slot].close();
                vulkanFinished[slot] = null;
            }
        }
    }

    @Override
    public void captureWorldFromGl(int sourceFramebuffer, int width, int height) {
        InteropBuffer target = worldCapture[captureSlot];
        if (target == null) {
            throw new IllegalStateException("World capture buffer is not allocated");
        }
        readIntoSharedBuffer(sourceFramebuffer, target.glBuffer(), width, height);
    }

    @Override
    public void captureFinalFromGl(int sourceFramebuffer, int width, int height) {
        InteropBuffer target = finalCapture[captureSlot];
        if (target == null) {
            throw new IllegalStateException("Final capture buffer is not allocated");
        }
        readIntoSharedBuffer(sourceFramebuffer, target.glBuffer(), width, height);
    }

    @Override
    public void waitOnGl(int slot) {
        vulkanFinished[slot].waitOnGl(
                worldCapture[slot].glBuffer(), finalCapture[slot].glBuffer());
    }

    @Override
    public void signalFromGl(int slot) {
        glFinished[slot].signalFromGl(
                worldCapture[slot].glBuffer(), finalCapture[slot].glBuffer());
    }

    @Override
    public long glFinishedHandle(int slot) {
        return glFinished[slot].handle();
    }

    @Override
    public long vulkanFinishedHandle(int slot) {
        return vulkanFinished[slot].handle();
    }

    @Override
    public void recordCopyToVulkan(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            VkImage2D realFrame,
            VkImage2D worldTarget,
            boolean copyWorld,
            int slot
    ) {
        VkBufferImageCopy.Buffer copy = VkBufferImageCopy.calloc(1, stack);
        copy.get(0).bufferOffset(0L).bufferRowLength(0).bufferImageHeight(0);
        copy.get(0).imageSubresource(it -> it
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0)
                .baseArrayLayer(0).layerCount(1));
        copy.get(0).imageOffset().set(0, 0, 0);
        copy.get(0).imageExtent().set(realFrame.width(), realFrame.height(), 1);
        boolean hasWorld = copyWorld && worldTarget != null;
        if (hasWorld) {
            vkCmdCopyBufferToImage(
                    commandBuffer, worldCapture[slot].buffer(), worldTarget.image(),
                    VK_IMAGE_LAYOUT_GENERAL, copy);
        }
        vkCmdCopyBufferToImage(
                commandBuffer, finalCapture[slot].buffer(), realFrame.image(),
                VK_IMAGE_LAYOUT_GENERAL, copy);
        VkImageMemoryBarrier.Buffer copyBarriers =
                VkImageMemoryBarrier.calloc(hasWorld ? 2 : 1, stack);
        fillGeneralBarrier(
                copyBarriers.get(0), realFrame.image(),
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        if (hasWorld) {
            fillGeneralBarrier(
                    copyBarriers.get(1), worldTarget.image(),
                    VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        }
        vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, null, null, copyBarriers);
    }

    @Override
    public void releaseOpenGlWaits() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            for (int slot = 0; slot < SLOTS; slot++) {
                if (vulkanFinished[slot] == null) {
                    continue;
                }
                VkSubmitInfo submit = VkSubmitInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                        .pSignalSemaphores(stack.longs(vulkanFinished[slot].handle()));
                int result = vkQueueSubmit(context.queue(), submit, 0L);
                if (result != 0) {
                    Flowgen.LOGGER.warn(
                            "Could not release OpenGL's wait on capture set {}: {}", slot, result);
                }
            }
            vkQueueWaitIdle(context.queue());
        } catch (Throwable throwable) {
            Flowgen.LOGGER.error("Could not release OpenGL's waits before teardown", throwable);
        }
    }

    @Override
    public long worldBytes() {
        long total = 0L;
        for (int slot = 0; slot < SLOTS; slot++) {
            InteropBuffer buffer = worldCapture[slot];
            total += buffer == null ? 0L : buffer.size();
        }
        return total;
    }

    @Override
    public long finalBytes() {
        long total = 0L;
        for (int slot = 0; slot < SLOTS; slot++) {
            InteropBuffer buffer = finalCapture[slot];
            total += buffer == null ? 0L : buffer.size();
        }
        return total;
    }

    @Override
    public void close() {
        destroyBuffers();
        closeSemaphores();
    }

    private void readIntoSharedBuffer(int sourceFramebuffer, int sharedBuffer, int width, int height) {
        long startedAt = System.nanoTime();
        try {
            readIntoSharedBufferTimed(sourceFramebuffer, sharedBuffer, width, height);
        } finally {
            long took = System.nanoTime() - startedAt;
            readbackNanos += took;
            readbackWorst = Math.max(readbackWorst, took);
            readbackCount++;
            reportReadback();
        }
    }

    private void reportReadback() {
        long now = System.nanoTime();
        if (readbackReportAt == 0L) {
            readbackReportAt = now + 1_000_000_000L;
            return;
        }
        if (now < readbackReportAt) {
            return;
        }
        readbackReportAt = now + 1_000_000_000L;
        if (FlowgenConfig.debugMetrics()) {
            Flowgen.LOGGER.info(
                    "Frame readback: {} reads, {} ms total, {} ms worst",
                    readbackCount, readbackNanos / 1.0e6, readbackWorst / 1.0e6);
        }
        readbackNanos = 0L;
        readbackCount = 0;
        readbackWorst = 0L;
    }

    /**
     * Reads Minecraft's OpenGL framebuffer into a shared PBO using OpenGL 3.0 entry points
     * (compatible with Minecraft's 3.2 core context) and restores only state that differed.
     */
    private static void readIntoSharedBufferTimed(
            int sourceFramebuffer, int sharedBuffer, int width, int height) {
        int previousRead = GL11.glGetInteger(GL30.GL_READ_FRAMEBUFFER_BINDING);
        int previousPackBuffer = GL11.glGetInteger(GL21.GL_PIXEL_PACK_BUFFER_BINDING);
        int previousAlignment = GL11.glGetInteger(GL11.GL_PACK_ALIGNMENT);
        int previousRowLength = GL11.glGetInteger(GL11.GL_PACK_ROW_LENGTH);
        int previousSkipPixels = GL11.glGetInteger(GL11.GL_PACK_SKIP_PIXELS);
        int previousSkipRows = GL11.glGetInteger(GL11.GL_PACK_SKIP_ROWS);
        try {
            if (previousRead != sourceFramebuffer) {
                GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, sourceFramebuffer);
            }
            if (previousPackBuffer != sharedBuffer) {
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, sharedBuffer);
            }
            if (previousAlignment != 4) {
                GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 4);
            }
            if (previousRowLength != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_ROW_LENGTH, 0);
            }
            if (previousSkipPixels != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_SKIP_PIXELS, 0);
            }
            if (previousSkipRows != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_SKIP_ROWS, 0);
            }
            GL11.glReadPixels(0, 0, width, height, GL11.GL_RGBA, GL11.GL_UNSIGNED_BYTE, 0L);
        } finally {
            if (previousSkipRows != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_SKIP_ROWS, previousSkipRows);
            }
            if (previousSkipPixels != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_SKIP_PIXELS, previousSkipPixels);
            }
            if (previousRowLength != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_ROW_LENGTH, previousRowLength);
            }
            if (previousAlignment != 4) {
                GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, previousAlignment);
            }
            if (previousPackBuffer != sharedBuffer) {
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, previousPackBuffer);
            }
            if (previousRead != sourceFramebuffer) {
                GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, previousRead);
            }
        }
    }

    private static void fillGeneralBarrier(
            VkImageMemoryBarrier barrier, long image, int srcAccess, int dstAccess) {
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER)
                .srcAccessMask(srcAccess)
                .dstAccessMask(dstAccess)
                .oldLayout(VK_IMAGE_LAYOUT_GENERAL)
                .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(image);
        barrier.subresourceRange()
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(1);
    }
}
