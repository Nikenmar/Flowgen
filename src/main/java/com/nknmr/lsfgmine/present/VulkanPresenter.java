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

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.config.LsfgConfig;
import com.nknmr.lsfgmine.lsfg.CompositePass;
import com.nknmr.lsfgmine.lsfg.LsfgGraph;
import com.nknmr.lsfgmine.lsfg.LsfgPipelines;
import com.nknmr.lsfgmine.vulkan.FrameImage;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import com.nknmr.lsfgmine.vulkan.InteropBuffer;
import com.nknmr.lsfgmine.vulkan.InteropSemaphore;
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkSwapchain;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBufferBeginInfo;
import org.lwjgl.vulkan.VkFenceCreateInfo;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkImageBlit;
import org.lwjgl.vulkan.VkImageMemoryBarrier;
import org.lwjgl.vulkan.VkImageSubresourceRange;
import org.lwjgl.vulkan.VkSemaphoreCreateInfo;
import org.lwjgl.vulkan.VkSubmitInfo;

import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.List;

import static org.lwjgl.vulkan.KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_MEMORY_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_TRANSFER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_TRANSFER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
import static org.lwjgl.vulkan.VK10.VK_FENCE_CREATE_SIGNALED_BIT;
import static org.lwjgl.vulkan.VK10.VK_FILTER_LINEAR;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_ASPECT_COLOR_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_GENERAL;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_UNDEFINED;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TRANSFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_QUEUE_FAMILY_IGNORED;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SUBMIT_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkBeginCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkCmdBlitImage;
import static org.lwjgl.vulkan.VK10.vkCmdCopyBufferToImage;
import static org.lwjgl.vulkan.VK10.vkCmdClearColorImage;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;
import static org.lwjgl.vulkan.VK10.vkCreateFence;
import static org.lwjgl.vulkan.VK10.vkCreateSemaphore;
import static org.lwjgl.vulkan.VK10.vkDestroyFence;
import static org.lwjgl.vulkan.VK10.vkDestroySemaphore;
import static org.lwjgl.vulkan.VK10.vkDeviceWaitIdle;
import static org.lwjgl.vulkan.VK10.vkEndCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkQueueSubmit;
import static org.lwjgl.vulkan.VK10.vkResetCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkResetFences;
import static org.lwjgl.vulkan.VK10.vkWaitForFences;

/**
 * Owns the swapchain and puts one captured frame on screen per game frame.
 * <p>
 * A frame is committed in two steps. {@link #beginFrame} performs every check that can
 * fail — swapchain state, shared image size, an available swapchain image — before OpenGL
 * is asked to do anything, and only then hands back a texture to draw into. {@link
 * #endFrame} assumes that groundwork and cannot back out.
 * <p>
 * The split is not stylistic. Handover between the two APIs runs on binary semaphores, and
 * a frame abandoned after OpenGL has already signalled would leave one signal outstanding
 * and the next OpenGL wait with nothing to wake it: a GPU-side deadlock that no timeout
 * recovers from. Deciding first and signalling second makes skipping a frame free.
 * <p>
 * Everything here runs on the render thread with Minecraft's OpenGL context current.
 */
public final class VulkanPresenter implements AutoCloseable {
    /** Frames the CPU may run ahead of the GPU. */
    private static final int FRAMES_IN_FLIGHT = 2;

    private final VkContext context;
    private final long surface;

    private final FrameSync[] frames = new FrameSync[FRAMES_IN_FLIGHT];
    private int frameIndex;

    private VkSwapchain swapchain;
    /**
     * Two captures per frame: the world on its own, which is what gets interpolated, and
     * the finished frame with the interface on it, which is what gets shown.
     */
    private InteropBuffer worldCapture;
    private InteropBuffer finalCapture;
    private boolean worldCaptured;

    /**
     * The two most recent frames. Interpolation needs a pair, and the newer of them is
     * also what the real frame is presented from, so no separate staging image exists.
     */
    private VkImage2D[] history;
    private VkImage2D realFrame;
    private int realFrames;
    private boolean probed;
    private boolean needsProbeReport;

    /** Built beside the frame image, and only when there are passes to build it from. */
    private LsfgPipelines lsfgPipelines;
    private LsfgGraph lsfgGraph;
    private final List<VkImage2D> generatedOutputs = new ArrayList<>();
    private final List<VkImage2D> composedOutputs = new ArrayList<>();
    private final List<CompositePass> composites = new ArrayList<>();
    private InteropSemaphore glFinished;
    private InteropSemaphore vulkanFinished;

    private boolean vsync = true;
    private boolean swapchainOutOfDate;

    /** Set once a submission has been made that reads the shared image. */
    private boolean vulkanHoldsCapture;

    /** Non-null between {@link #beginFrame} and {@link #endFrame}. */
    private FrameSync pendingFrame;
    private int pendingImageIndex;

    public VulkanPresenter(VkContext context, long surface) {
        this.context = context;
        this.surface = surface;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkCommandBufferAllocateInfo allocateInfo = VkCommandBufferAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    .commandPool(context.commandPool())
                    .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    .commandBufferCount(FRAMES_IN_FLIGHT);
            PointerBuffer pCommandBuffers = stack.mallocPointer(FRAMES_IN_FLIGHT);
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

            for (int i = 0; i < FRAMES_IN_FLIGHT; i++) {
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

    /**
     * Supplies the compiled passes, which lets the interpolation graph be built whenever
     * the frame size settles. Passing {@code null} leaves the presenter showing every frame
     * once.
     */
    public void setFrameGeneration(LsfgPipelines pipelines) {
        this.lsfgPipelines = pipelines;
    }

    /** The buffer the world, without any interface, is read into. */
    public int worldGlBuffer() {
        return worldCapture == null ? 0 : worldCapture.glBuffer();
    }

    /** The buffer the finished frame is read into. */
    public int finalGlBuffer() {
        return finalCapture == null ? 0 : finalCapture.glBuffer();
    }

    /** Records that the world was captured this frame, which is what makes it eligible. */
    public void markWorldCaptured() {
        worldCaptured = true;
    }

    public void setVsync(boolean enabled) {
        if (vsync != enabled) {
            vsync = enabled;
            swapchainOutOfDate = true;
        }
    }

    /**
     * Prepares a frame and returns the OpenGL texture it must be drawn into.
     * <p>
     * Returns {@code 0} when this frame cannot be presented — a minimised window, a
     * swapchain being rebuilt — in which case the caller must draw nothing and not call
     * {@link #endFrame}. Skipping is always safe here, because no handover has begun.
     */
    public int beginFrame(int width, int height) {
        // Called twice a frame now — once when the world is ready and once when the
        // finished frame is — and the preparation belongs to the first of them.
        if (pendingFrame != null) {
            return worldCapture.glBuffer();
        }
        if (width <= 0 || height <= 0) {
            return 0;
        }

        if (swapchainOutOfDate || swapchain == null) {
            recreateSwapchain();
        }
        if (swapchain == null) {
            return 0;
        }
        if (worldCapture == null || !worldCapture.matches(width, height)) {
            recreateCapture(width, height);
        }
        if (worldCapture == null || finalCapture == null || history == null) {
            return 0;
        }

        FrameSync frame = frames[frameIndex];
        VkUtil.check(
                vkWaitForFences(context.device(), frame.fence(), true, Long.MAX_VALUE),
                "vkWaitForFences"
        );

        int imageIndex = swapchain.acquire(frame.imageAvailable());
        if (imageIndex == VkSwapchain.OUT_OF_DATE) {
            // The acquire signalled nothing, so the slot is untouched and can be reused as
            // it stands once the chain has been rebuilt.
            swapchainOutOfDate = true;
            return 0;
        }

        pendingFrame = frame;
        pendingImageIndex = imageIndex;
        frameIndex = (frameIndex + 1) % FRAMES_IN_FLIGHT;

        if (vulkanHoldsCapture) {
            // The previous frame's blit reads this same image. There is deliberately only
            // one shared image: a ring would let the game run ahead of what is actually on
            // screen, which is latency the mod cannot afford to add.
            vulkanFinished.waitOnGl(worldCapture.glBuffer());
            vulkanFinished.waitOnGl(finalCapture.glBuffer());
        }
        return worldCapture.glBuffer();
    }

    /**
     * Presents a flat colour, touching neither the shared image nor the OpenGL semaphores.
     * <p>
     * Purely diagnostic. If this shows a clean colour, then the surface, the swapchain, the
     * present queue and the hooks that suppress Minecraft's own presentation are all
     * correct, and any corruption belongs to the image shared with OpenGL. If it does not,
     * the fault is here instead. Nothing else distinguishes the two.
     *
     * @return whether a frame was presented
     */
    public boolean presentSolidColour() {
        if (swapchainOutOfDate || swapchain == null) {
            recreateSwapchain();
        }
        if (swapchain == null) {
            return false;
        }

        FrameSync frame = frames[frameIndex];
        VkUtil.check(
                vkWaitForFences(context.device(), frame.fence(), true, Long.MAX_VALUE),
                "vkWaitForFences"
        );
        int imageIndex = swapchain.acquire(frame.imageAvailable());
        if (imageIndex == VkSwapchain.OUT_OF_DATE) {
            swapchainOutOfDate = true;
            return false;
        }
        frameIndex = (frameIndex + 1) % FRAMES_IN_FLIGHT;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkUtil.check(vkResetFences(context.device(), frame.fence()), "vkResetFences");
            VkUtil.check(vkResetCommandBuffer(frame.commandBuffer(), 0), "vkResetCommandBuffer");

            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                    .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            VkUtil.check(vkBeginCommandBuffer(frame.commandBuffer(), beginInfo), "vkBeginCommandBuffer");

            long image = swapchain.image(imageIndex);
            transition(
                    stack, frame.commandBuffer(), image,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    0, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT
            );

            VkClearColorValue colour = VkClearColorValue.calloc(stack);
            colour.float32(0, 0.15f).float32(1, 0.55f).float32(2, 0.85f).float32(3, 1.0f);
            VkImageSubresourceRange range = VkImageSubresourceRange.calloc(stack)
                    .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .baseMipLevel(0)
                    .levelCount(1)
                    .baseArrayLayer(0)
                    .layerCount(1);
            vkCmdClearColorImage(
                    frame.commandBuffer(),
                    image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    colour,
                    VkImageSubresourceRange.calloc(1, stack).put(0, range)
            );

            transition(
                    stack, frame.commandBuffer(), image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
            );
            VkUtil.check(vkEndCommandBuffer(frame.commandBuffer()), "vkEndCommandBuffer");

            VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .waitSemaphoreCount(1)
                    .pWaitSemaphores(stack.longs(frame.imageAvailable()))
                    .pWaitDstStageMask(stack.ints(VK_PIPELINE_STAGE_TRANSFER_BIT))
                    .pCommandBuffers(stack.pointers(frame.commandBuffer()))
                    .pSignalSemaphores(stack.longs(frame.renderFinished()));
            VkUtil.check(vkQueueSubmit(context.queue(), submitInfo, frame.fence()), "vkQueueSubmit");

            if (!swapchain.present(imageIndex, frame.renderFinished())) {
                swapchainOutOfDate = true;
            }
        }
        return true;
    }

    /** Hands the drawn frame to Vulkan, blits it into the swapchain image and presents. */
    public void endFrame() {
        FrameSync frame = pendingFrame;
        if (frame == null) {
            throw new IllegalStateException("endFrame called without a prepared frame");
        }
        pendingFrame = null;

        glFinished.signalFromGl(worldCapture.glBuffer());
        glFinished.signalFromGl(finalCapture.glBuffer());

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkUtil.check(vkResetFences(context.device(), frame.fence()), "vkResetFences");
            VkUtil.check(vkResetCommandBuffer(frame.commandBuffer(), 0), "vkResetCommandBuffer");

            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                    .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            VkUtil.check(vkBeginCommandBuffer(frame.commandBuffer(), beginInfo), "vkBeginCommandBuffer");

            // The captured rows land in the history slot for this frame. Every image this
            // mod owns lives in VK_IMAGE_LAYOUT_GENERAL, which both a buffer copy and a
            // blit accept as-is, so nothing is transitioned between stages.
            VkImage2D current = history[realFrames % 2];
            recordCaptureCopies(stack, frame.commandBuffer(), current);

            // Interpolation needs a pair, so the first frame after a resize only fills
            // history and is shown as it is.
            // The finished frame is what a real frame shows; the world capture only ever
            // feeds the interpolation.
            VkImage2D presented = realFrame;
            // Diagnostic: show the interpolated frame in place of the real one. A frame
            // that is merely half a step behind proves the whole chain, where showing both
            // would need pacing to be in place first.
            String test = LsfgConfig.presentTest();
            boolean showGenerated = "generated".equals(test);
            // probe0..probe8 walk the chain in order, so the first one that comes back
            // black names the stage that stopped producing.
            int probeIndex = test.startsWith("probe") ? parseProbe(test) : -1;
            // Only in a world. A menu has nothing to smooth between, and the history it
            // would leave behind is a frame the next world frame must not be blended with.
            boolean inWorld = net.minecraft.client.Minecraft.getInstance().level != null;
            boolean interpolate = lsfgGraph != null && realFrames > 0 && inWorld && worldCaptured;
            if (!inWorld) {
                realFrames = 0;
            }
            if (interpolate) {
                lsfgGraph.recordShared(frame.commandBuffer(), realFrames);
                lsfgGraph.recordGenerated(frame.commandBuffer(), realFrames, 0);

                // The composite reads what the interpolation just wrote, then the blit
                // reads what the composite wrote.
                composites.get(0).record(frame.commandBuffer());

                VkImage2D output = composedOutputs.get(0);
                generalBarrier(
                        stack,
                        frame.commandBuffer(),
                        output.image(),
                        VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT
                );
                if (showGenerated) {
                    presented = output;
                } else if (probeIndex >= 0) {
                    VkImage2D probe = lsfgGraph.probe(probeIndex);
                    if (probe != null) {
                        generalBarrier(
                                stack,
                                frame.commandBuffer(),
                                probe.image(),
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_TRANSFER_READ_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT
                        );
                        presented = probe;
                    }
                }
            }

            realFrames++;
            worldCaptured = false;

            // Once, after the temporal history has had a few frames to fill, so a probe
            // reports what the chain settles at rather than what it starts with.
            if (interpolate && !probed && realFrames > 8) {
                probed = true;
                needsProbeReport = true;
            }

            recordPresentBlit(stack, frame.commandBuffer(), presented, pendingImageIndex);

            VkUtil.check(vkEndCommandBuffer(frame.commandBuffer()), "vkEndCommandBuffer");

            VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .waitSemaphoreCount(2)
                    .pWaitSemaphores(stack.longs(glFinished.handle(), frame.imageAvailable()))
                    .pWaitDstStageMask(stack.ints(
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT
                    ))
                    .pCommandBuffers(stack.pointers(frame.commandBuffer()))
                    .pSignalSemaphores(stack.longs(frame.renderFinished(), vulkanFinished.handle()));

            VkUtil.check(vkQueueSubmit(context.queue(), submitInfo, frame.fence()), "vkQueueSubmit");
            vulkanHoldsCapture = true;

            if (!swapchain.present(pendingImageIndex, frame.renderFinished())) {
                swapchainOutOfDate = true;
            }
        }

        if (needsProbeReport) {
            needsProbeReport = false;
            ChainProbe.report(context, lsfgGraph, generatedOutputs.get(0));
        }
    }

    /**
     * Moves both captures into images: the world into this frame's history slot, and the
     * finished frame into the image a real frame is shown from.
     * <p>
     * The world copy is skipped on frames where no world was drawn, which leaves the
     * history holding the last frame that had one.
     */
    private void recordCaptureCopies(MemoryStack stack, VkCommandBuffer commandBuffer, VkImage2D world) {
        VkBufferImageCopy.Buffer copy = VkBufferImageCopy.calloc(1, stack);
        copy.get(0)
                .bufferOffset(0L)
                // Zero means tightly packed, which is exactly what glReadPixels wrote.
                .bufferRowLength(0)
                .bufferImageHeight(0);
        copy.get(0).imageSubresource(it -> it
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .mipLevel(0)
                .baseArrayLayer(0)
                .layerCount(1));
        copy.get(0).imageOffset().set(0, 0, 0);
        copy.get(0).imageExtent().set(world.width(), world.height(), 1);

        if (worldCaptured) {
            vkCmdCopyBufferToImage(
                    commandBuffer, worldCapture.buffer(), world.image(), VK_IMAGE_LAYOUT_GENERAL, copy);
        }
        vkCmdCopyBufferToImage(
                commandBuffer, finalCapture.buffer(), realFrame.image(), VK_IMAGE_LAYOUT_GENERAL, copy);

        // Both are read by the interpolation and by the blit that follows it, so the copies
        // have to be finished before either starts.
        for (long image : new long[]{world.image(), realFrame.image()}) {
            generalBarrier(
                    stack,
                    commandBuffer,
                    image,
                    VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT
            );
        }
    }

    /**
     * Puts one image on a swapchain image and leaves it ready to present.
     * <p>
     * Separate from the rest because pacing will call it several times per rendered frame,
     * once per frame that reaches the screen, while everything above it happens once.
     */
    private void recordPresentBlit(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            VkImage2D source,
            int imageIndex
    ) {
        long swapchainImage = swapchain.image(imageIndex);
        transition(
                stack,
                commandBuffer,
                swapchainImage,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT
        );

        VkImageBlit.Buffer blit = VkImageBlit.calloc(1, stack);
        blit.get(0).srcSubresource(it -> it
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .mipLevel(0)
                .baseArrayLayer(0)
                .layerCount(1));
        blit.get(0).dstSubresource(it -> it
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .mipLevel(0)
                .baseArrayLayer(0)
                .layerCount(1));
        // OpenGL reads pixels bottom-up and Vulkan images are top-down, so the source
        // rectangle is inverted rather than the rows being reordered anywhere else.
        blit.get(0).srcOffsets(0).set(0, source.height(), 0);
        blit.get(0).srcOffsets(1).set(source.width(), 0, 1);
        blit.get(0).dstOffsets(0).set(0, 0, 0);
        blit.get(0).dstOffsets(1).set(swapchain.width(), swapchain.height(), 1);

        vkCmdBlitImage(
                commandBuffer,
                source.image(),
                VK_IMAGE_LAYOUT_GENERAL,
                swapchainImage,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                blit,
                VK_FILTER_LINEAR
        );

        transition(
                stack,
                commandBuffer,
                swapchainImage,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_MEMORY_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
        );
    }

    private void recreateCapture(int width, int height) {
        // Any submission still reading the old image has to finish first, and the semaphore
        // pairing starts over with the new one.
        vkDeviceWaitIdle(context.device());
        vulkanHoldsCapture = false;

        if (worldCapture != null) {
            worldCapture.close();
            worldCapture = null;
        }
        if (finalCapture != null) {
            finalCapture.close();
            finalCapture = null;
        }
        if (realFrame != null) {
            realFrame.close();
            realFrame = null;
        }
        if (history != null) {
            for (VkImage2D image : history) {
                image.close();
            }
            history = null;
        }
        destroyFrameGeneration();
        if (glFinished == null) {
            glFinished = InteropSemaphore.create(context);
            vulkanFinished = InteropSemaphore.create(context);
        }
        try {
            worldCapture = InteropBuffer.create(context, width, height);
            finalCapture = InteropBuffer.create(context, width, height);
            realFrame = VkImage2D.create(context, width, height, FrameImage.FORMAT);
            history = new VkImage2D[]{
                    VkImage2D.create(context, width, height, FrameImage.FORMAT),
                    VkImage2D.create(context, width, height, FrameImage.FORMAT)
            };
            realFrames = 0;
            buildFrameGeneration(width, height);
            moveEverythingToGeneral();
        } catch (RuntimeException exception) {
            LSFGMine.LOGGER.error("Could not allocate the {}x{} frame transport", width, height, exception);
            worldCapture = null;
            finalCapture = null;
            history = null;
        }
    }

    /**
     * Builds the interpolation for the current frame size.
     * <p>
     * Everything it allocates depends on the extent, so it is rebuilt alongside the frame
     * image rather than kept across a resize. Failure is contained here: the presenter goes
     * on showing every frame once, which is what it does without any of this.
     */
    private void buildFrameGeneration(int width, int height) {
        if (lsfgPipelines == null) {
            return;
        }
        int generatedFrames = Math.max(1, LsfgConfig.multiplier() - 1);
        try {
            for (int i = 0; i < generatedFrames; i++) {
                generatedOutputs.add(VkImage2D.create(context, width, height, FrameImage.FORMAT));
                composedOutputs.add(VkImage2D.create(context, width, height, FrameImage.FORMAT));
            }
            lsfgGraph = new LsfgGraph(
                    context,
                    lsfgPipelines,
                    // The very images the captured frame is copied into. Giving the graph
                    // its own pair would leave it reading two images nobody ever writes.
                    history[0],
                    history[1],
                    generatedOutputs,
                    LsfgConfig.flowScale(),
                    LsfgConfig.performance(),
                    LsfgConfig.hdr()
            );
            for (int i = 0; i < generatedFrames; i++) {
                composites.add(CompositePass.create(
                        context,
                        lsfgGraph.pool(),
                        generatedOutputs.get(i),
                        realFrame,
                        history[0],
                        composedOutputs.get(i)
                ));
            }

            LSFGMine.LOGGER.info(
                    "Frame generation ready at {}x{}: {} generated frame(s) per rendered frame, "
                            + "runtime shader compiler {}",
                    width, height, generatedFrames,
                    com.nknmr.lsfgmine.lsfg.CompositePass.available() ? "available" : "MISSING"
            );
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.error("Could not build the frame generation graph", throwable);
            destroyFrameGeneration();
        }
    }

    /**
     * Moves every image this mod owns into {@code VK_IMAGE_LAYOUT_GENERAL}, once.
     * <p>
     * They are created undefined and the passes expect general; since nothing ever moves
     * them out again, one submission at setup replaces a transition per image per frame.
     * The wait is acceptable here because this only happens when the frame size changes.
     */
    private void moveEverythingToGeneral() {
        List<Long> all = new ArrayList<>();
        for (VkImage2D image : history) {
            all.add(image.image());
        }
        for (VkImage2D output : generatedOutputs) {
            all.add(output.image());
        }
        for (VkImage2D output : composedOutputs) {
            all.add(output.image());
        }
        all.add(realFrame.image());
        if (lsfgGraph != null) {
            for (long image : lsfgGraph.imageHandles()) {
                all.add(image);
            }
        }

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkCommandBufferAllocateInfo allocateInfo = VkCommandBufferAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    .commandPool(context.commandPool())
                    .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    .commandBufferCount(1);
            PointerBuffer pCommandBuffer = stack.mallocPointer(1);
            VkUtil.check(
                    vkAllocateCommandBuffers(context.device(), allocateInfo, pCommandBuffer),
                    "vkAllocateCommandBuffers"
            );
            VkCommandBuffer commandBuffer = new VkCommandBuffer(pCommandBuffer.get(0), context.device());

            try {
                VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                        .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
                VkUtil.check(vkBeginCommandBuffer(commandBuffer, beginInfo), "vkBeginCommandBuffer");
                for (long image : all) {
                    transition(
                            stack, commandBuffer, image,
                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                            0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                    );
                }
                VkUtil.check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");

                VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                        .pCommandBuffers(stack.pointers(commandBuffer));
                VkUtil.check(vkQueueSubmit(context.queue(), submitInfo, 0L), "vkQueueSubmit");
                vkDeviceWaitIdle(context.device());
            } finally {
                vkFreeCommandBuffers(context.device(), context.commandPool(), commandBuffer);
            }
        }
        LSFGMine.LOGGER.debug("Moved {} images into the general layout", all.size());
    }

    private static int parseProbe(String test) {
        try {
            return Integer.parseInt(test.substring("probe".length()));
        } catch (NumberFormatException exception) {
            return -1;
        }
    }

    private void destroyFrameGeneration() {
        if (lsfgGraph != null) {
            lsfgGraph.close();
            lsfgGraph = null;
        }
        for (CompositePass composite : composites) {
            composite.close();
        }
        composites.clear();
        for (VkImage2D output : generatedOutputs) {
            output.close();
        }
        generatedOutputs.clear();
        for (VkImage2D output : composedOutputs) {
            output.close();
        }
        composedOutputs.clear();
    }

    private void recreateSwapchain() {
        vkDeviceWaitIdle(context.device());
        if (swapchain != null) {
            swapchain.close();
            swapchain = null;
        }
        swapchain = VkSwapchain.create(context, surface, vsync, 0);
        swapchainOutOfDate = swapchain == null;
    }

    /**
     * Orders access to an image without moving it out of {@code VK_IMAGE_LAYOUT_GENERAL}.
     * <p>
     * Every image this mod owns stays in that layout for its whole life, so what has to be
     * expressed between a copy, a dispatch and a blit is only which access finishes before
     * which begins.
     */
    private static void generalBarrier(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            long image,
            int srcAccess,
            int dstAccess,
            int srcStage,
            int dstStage
    ) {
        transition(stack, commandBuffer, image,
                VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                srcAccess, dstAccess, srcStage, dstStage);
    }

    private static void transition(
            MemoryStack stack,
            VkCommandBuffer commandBuffer,
            long image,
            int oldLayout,
            int newLayout,
            int srcAccess,
            int dstAccess,
            int srcStage,
            int dstStage
    ) {
        VkImageMemoryBarrier.Buffer barrier = VkImageMemoryBarrier.calloc(1, stack);
        barrier.get(0)
                .sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER)
                .srcAccessMask(srcAccess)
                .dstAccessMask(dstAccess)
                .oldLayout(oldLayout)
                .newLayout(newLayout)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(image);
        barrier.get(0).subresourceRange()
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0)
                .levelCount(1)
                .baseArrayLayer(0)
                .layerCount(1);

        vkCmdPipelineBarrier(commandBuffer, srcStage, dstStage, 0, null, null, barrier);
    }

    @Override
    public void close() {
        vkDeviceWaitIdle(context.device());
        if (swapchain != null) {
            swapchain.close();
            swapchain = null;
        }
        if (worldCapture != null) {
            worldCapture.close();
            worldCapture = null;
        }
        if (finalCapture != null) {
            finalCapture.close();
            finalCapture = null;
        }
        if (realFrame != null) {
            realFrame.close();
            realFrame = null;
        }
        if (history != null) {
            for (VkImage2D image : history) {
                image.close();
            }
            history = null;
        }
        destroyFrameGeneration();
        if (glFinished != null) {
            glFinished.close();
            glFinished = null;
        }
        if (vulkanFinished != null) {
            vulkanFinished.close();
            vulkanFinished = null;
        }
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

    private record FrameSync(
            VkCommandBuffer commandBuffer,
            long imageAvailable,
            long renderFinished,
            long fence
    ) {
    }
}
