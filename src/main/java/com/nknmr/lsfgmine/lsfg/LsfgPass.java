/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.lsfg;

import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import com.nknmr.lsfgmine.vulkan.VkSampler;
import com.nknmr.lsfgmine.vulkan.VkUniformBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDescriptorBufferInfo;
import org.lwjgl.vulkan.VkDescriptorImageInfo;
import org.lwjgl.vulkan.VkImageMemoryBarrier;
import org.lwjgl.vulkan.VkMemoryBarrier;
import org.lwjgl.vulkan.VkWriteDescriptorSet;

import java.util.ArrayList;
import java.util.List;

import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_SAMPLER;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_ASPECT_COLOR_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_GENERAL;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_BIND_POINT_COMPUTE;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
import static org.lwjgl.vulkan.VK10.VK_QUEUE_FAMILY_IGNORED;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
import static org.lwjgl.vulkan.VK10.VK_WHOLE_SIZE;
import static org.lwjgl.vulkan.VK10.vkCmdBindDescriptorSets;
import static org.lwjgl.vulkan.VK10.vkCmdBindPipeline;
import static org.lwjgl.vulkan.VK10.vkCmdDispatch;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;
import static org.lwjgl.vulkan.VK10.vkUpdateDescriptorSets;

/**
 * One dispatchable pass: a pipeline with its resources already bound and the barriers its
 * inputs and outputs need.
 * <p>
 * Built once and dispatched every frame. The chains are long and every image in them is
 * both written by one pass and read by the next, so the barriers are decided here rather
 * than reasoned about at the call site: everything this pass samples is made available to
 * read, and everything it writes is made available to write. Both stay in
 * {@code VK_IMAGE_LAYOUT_GENERAL} throughout — the images are only ever touched by compute.
 */
public final class LsfgPass {
    private final LsfgPipeline pipeline;
    private final long descriptorSet;
    private final long[] readImages;
    private final long[] writtenImages;

    private LsfgPass(LsfgPipeline pipeline, long descriptorSet, long[] readImages, long[] writtenImages) {
        this.pipeline = pipeline;
        this.descriptorSet = descriptorSet;
        this.readImages = readImages;
        this.writtenImages = writtenImages;
    }

    /**
     * Emits a single compute-to-compute memory barrier covering every image in
     * {@code VK_IMAGE_LAYOUT_GENERAL}. Safe because all graph intermediates stay in
     * {@code GENERAL} without layout transitions between compute passes.
     */
    public static void computeBarrier(VkCommandBuffer commandBuffer) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkMemoryBarrier.Buffer barrier = VkMemoryBarrier.calloc(1, stack);
            barrier.get(0)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER)
                    .srcAccessMask(VK_ACCESS_SHADER_WRITE_BIT)
                    .dstAccessMask(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    barrier,
                    null,
                    null
            );
        }
    }

    /**
     * Binds the pipeline (only when it differs from {@code boundPipeline}) and descriptor set,
     * then dispatches without issuing a barrier. Callers place {@link #computeBarrier} once
     * before each wave of mutually independent passes.
     */
    public long dispatchBatched(
            VkCommandBuffer commandBuffer, int groupsX, int groupsY, long boundPipeline) {
        long handle = pipeline.pipeline();
        if (handle != boundPipeline) {
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, handle);
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            vkCmdBindDescriptorSets(
                    commandBuffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline.pipelineLayout(),
                    0,
                    stack.longs(descriptorSet),
                    null
            );
        }
        vkCmdDispatch(commandBuffer, Math.max(1, groupsX), Math.max(1, groupsY), 1);
        return handle;
    }

    /** Records the barriers, binds everything and dispatches {@code groupsX} x {@code groupsY}. */
    public void dispatch(VkCommandBuffer commandBuffer, int groupsX, int groupsY) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            int count = readImages.length + writtenImages.length;
            VkImageMemoryBarrier.Buffer barriers = VkImageMemoryBarrier.calloc(count, stack);

            int index = 0;
            for (long image : readImages) {
                barrier(barriers.get(index++), image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
            }
            for (long image : writtenImages) {
                barrier(barriers.get(index++), image, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            }

            vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    null,
                    null,
                    barriers
            );
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline());
            vkCmdBindDescriptorSets(
                    commandBuffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline.pipelineLayout(),
                    0,
                    stack.longs(descriptorSet),
                    null
            );
            vkCmdDispatch(commandBuffer, Math.max(1, groupsX), Math.max(1, groupsY), 1);
        }
    }

    private static void barrier(VkImageMemoryBarrier barrier, long image, int srcAccess, int dstAccess) {
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER)
                .srcAccessMask(srcAccess)
                .dstAccessMask(dstAccess)
                .oldLayout(VK_IMAGE_LAYOUT_GENERAL)
                .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(image);
        barrier.subresourceRange()
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0)
                .levelCount(1)
                .baseArrayLayer(0)
                .layerCount(1);
    }

    /**
     * Collects the resources a pass binds, in the order the shader expects them.
     * <p>
     * Order is the whole interface: within each kind, the first added lands on the first
     * binding of that kind's range. There is nothing to name them by.
     */
    public static final class Builder {
        private final List<VkImage2D> sampled = new ArrayList<>();
        private final List<VkImage2D> storage = new ArrayList<>();
        /** Storage-bound images this pass only reads; see {@link #storageRead}. */
        private final List<VkImage2D> storageReadOnly = new ArrayList<>();
        private final List<VkSampler> samplers = new ArrayList<>();
        private final List<VkUniformBuffer> buffers = new ArrayList<>();

        public Builder sampled(VkImage2D image) {
            sampled.add(image);
            return this;
        }

        public Builder sampled(List<VkImage2D> images) {
            sampled.addAll(images);
            return this;
        }

        public Builder sampled(List<VkImage2D> images, int from, int count) {
            sampled.addAll(images.subList(from, from + count));
            return this;
        }

        public Builder storage(VkImage2D image) {
            storage.add(image);
            return this;
        }

        /**
         * A storage image this pass reads rather than writes.
         * <p>
         * The distinction is not cosmetic. {@link #dispatch} barriers a written image for
         * being written to, which does nothing to make an earlier pass's writes visible to
         * a read - and because visibility in Vulkan does not accumulate, that barrier also
         * cancels any correct one placed before it. A pass that declared an input as
         * storage would therefore read whatever had landed so far, a workgroup at a time,
         * with no error anywhere.
         */
        public Builder storageRead(VkImage2D image) {
            storage.add(image);
            storageReadOnly.add(image);
            return this;
        }

        public Builder storage(List<VkImage2D> images) {
            storage.addAll(images);
            return this;
        }

        public Builder storage(List<VkImage2D> images, int from, int count) {
            storage.addAll(images.subList(from, from + count));
            return this;
        }

        public Builder sampler(VkSampler sampler) {
            samplers.add(sampler);
            return this;
        }

        public Builder buffer(VkUniformBuffer buffer) {
            buffers.add(buffer);
            return this;
        }

        /** Allocates the descriptor set, writes it, and returns the pass ready to dispatch. */
        public LsfgPass build(VkContext context, LsfgDescriptorPool pool, LsfgPipeline pipeline) {
            LsfgPipeline.Layout layout = pipeline.layout();
            expect(buffers.size(), layout.buffers(), "uniform buffers");
            expect(samplers.size(), layout.samplers(), "samplers");
            expect(sampled.size(), layout.sampledImages(), "sampled images");
            expect(storage.size(), layout.storageImages(), "storage images");

            long descriptorSet = pool.allocate(pipeline.descriptorSetLayout());

            try (MemoryStack stack = MemoryStack.stackPush()) {
                int total = buffers.size() + samplers.size() + sampled.size() + storage.size();
                VkWriteDescriptorSet.Buffer writes = VkWriteDescriptorSet.calloc(total, stack);
                int index = 0;

                for (int i = 0; i < buffers.size(); i++) {
                    VkDescriptorBufferInfo.Buffer info = VkDescriptorBufferInfo.calloc(1, stack);
                    info.get(0).buffer(buffers.get(i).handle()).offset(0).range(VK_WHOLE_SIZE);
                    writes.get(index++)
                            .sType(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                            .dstSet(descriptorSet)
                            .dstBinding(i)
                            .descriptorCount(1)
                            .descriptorType(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
                            .pBufferInfo(info);
                }
                for (int i = 0; i < samplers.size(); i++) {
                    VkDescriptorImageInfo.Buffer info = VkDescriptorImageInfo.calloc(1, stack);
                    info.get(0).sampler(samplers.get(i).handle());
                    writes.get(index++)
                            .sType(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                            .dstSet(descriptorSet)
                            .dstBinding(16 + i)
                            .descriptorCount(1)
                            .descriptorType(VK_DESCRIPTOR_TYPE_SAMPLER)
                            .pImageInfo(info);
                }
                for (int i = 0; i < sampled.size(); i++) {
                    VkDescriptorImageInfo.Buffer info = VkDescriptorImageInfo.calloc(1, stack);
                    info.get(0).imageView(sampled.get(i).view()).imageLayout(VK_IMAGE_LAYOUT_GENERAL);
                    writes.get(index++)
                            .sType(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                            .dstSet(descriptorSet)
                            .dstBinding(32 + i)
                            .descriptorCount(1)
                            .descriptorType(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
                            .pImageInfo(info);
                }
                for (int i = 0; i < storage.size(); i++) {
                    VkDescriptorImageInfo.Buffer info = VkDescriptorImageInfo.calloc(1, stack);
                    info.get(0).imageView(storage.get(i).view()).imageLayout(VK_IMAGE_LAYOUT_GENERAL);
                    writes.get(index++)
                            .sType(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
                            .dstSet(descriptorSet)
                            .dstBinding(48 + i)
                            .descriptorCount(1)
                            .descriptorType(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
                            .pImageInfo(info);
                }

                vkUpdateDescriptorSets(context.device(), writes, null);
            }

            List<VkImage2D> read = new ArrayList<>(sampled);
            read.addAll(storageReadOnly);
            List<VkImage2D> written = new ArrayList<>(storage);
            written.removeAll(storageReadOnly);
            return new LsfgPass(pipeline, descriptorSet, handles(read), handles(written));
        }

        private static void expect(int actual, int expected, String what) {
            if (actual != expected) {
                throw new IllegalStateException(
                        "pass binds " + actual + " " + what + " but its shader declares " + expected
                );
            }
        }

        private static long[] handles(List<VkImage2D> images) {
            long[] handles = new long[images.size()];
            for (int i = 0; i < images.size(); i++) {
                handles[i] = images.get(i).image();
            }
            return handles;
        }
    }
}
