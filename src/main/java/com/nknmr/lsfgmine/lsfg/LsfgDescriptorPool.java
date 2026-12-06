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
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkDescriptorPoolCreateInfo;
import org.lwjgl.vulkan.VkDescriptorPoolSize;
import org.lwjgl.vulkan.VkDescriptorSetAllocateInfo;

import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_SAMPLER;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateDescriptorSets;
import static org.lwjgl.vulkan.VK10.vkCreateDescriptorPool;
import static org.lwjgl.vulkan.VK10.vkDestroyDescriptorPool;

/**
 * The pool every descriptor set for the interpolation comes from.
 * <p>
 * Vulkan wants the number of descriptors of each kind stated before the first set is
 * allocated, and the chains build hundreds of them. The figures below are the capacities
 * lsfg-vk reserves: a fixed cost for the parts built once, plus a block for each frame
 * generated between a pair of real ones. Both halves shrink in performance mode, where the
 * passes bind fewer images. They are deliberately a little larger than what the chains
 * actually allocate, so a pass gained or lost does not have to be counted again — but the
 * slack is small, and anything new sharing this pool has to be added to them.
 * <p>
 * Sets are never freed individually — the whole pool goes when the interpolation is torn
 * down — so the pool is created without that capability.
 */
public final class LsfgDescriptorPool implements AutoCloseable {
    private static final Limits BASE = new Limits(53, 3, 51, 165, 180);
    private static final Limits BASE_PERFORMANCE = new Limits(53, 3, 51, 91, 110);
    private static final Limits GENERATED = new Limits(95, 54, 147, 567, 269);
    private static final Limits GENERATED_PERFORMANCE = new Limits(95, 54, 147, 339, 191);

    private final VkContext context;
    private final long pool;

    private LsfgDescriptorPool(VkContext context, long pool) {
        this.context = context;
        this.pool = pool;
    }

    /**
     * @param generatedFrames how many frames are produced between a pair of real ones
     * @param performance     whether the lighter passes are in use
     */
    public static LsfgDescriptorPool create(VkContext context, int generatedFrames, boolean performance) {
        Limits base = performance ? BASE_PERFORMANCE : BASE;
        Limits perFrame = performance ? GENERATED_PERFORMANCE : GENERATED;
        Limits limits = base.plus(perFrame, generatedFrames);

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorPoolSize.Buffer sizes = VkDescriptorPoolSize.calloc(4, stack);
            sizes.get(0).type(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER).descriptorCount(limits.uniformBuffers());
            sizes.get(1).type(VK_DESCRIPTOR_TYPE_SAMPLER).descriptorCount(limits.samplers());
            sizes.get(2).type(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).descriptorCount(limits.sampledImages());
            sizes.get(3).type(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(limits.storageImages());

            VkDescriptorPoolCreateInfo createInfo = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO)
                    .maxSets(limits.sets())
                    .pPoolSizes(sizes);

            LongBuffer pPool = stack.mallocLong(1);
            VkUtil.check(
                    vkCreateDescriptorPool(context.device(), createInfo, null, pPool),
                    "vkCreateDescriptorPool"
            );
            return new LsfgDescriptorPool(context, pPool.get(0));
        }
    }

    /** Creates a minimal descriptor pool sized solely for {@link CompositePass} bindings. */
    public static LsfgDescriptorPool createForComposite(VkContext context, int generatedFrames) {
        int count = Math.max(1, generatedFrames);
        int sets = 12;
        int storageImages = 4 * (2 + 2 * count) + 4 * 4 + 8;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorPoolSize.Buffer sizes = VkDescriptorPoolSize.calloc(1, stack);
            sizes.get(0).type(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE).descriptorCount(storageImages);

            VkDescriptorPoolCreateInfo createInfo = VkDescriptorPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO)
                    .maxSets(sets)
                    .pPoolSizes(sizes);

            LongBuffer pPool = stack.mallocLong(1);
            VkUtil.check(
                    vkCreateDescriptorPool(context.device(), createInfo, null, pPool),
                    "vkCreateDescriptorPool (composite)"
            );
            return new LsfgDescriptorPool(context, pPool.get(0));
        }
    }

    /** Allocates one set for {@code layout}. */
    public long allocate(long layout) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDescriptorSetAllocateInfo allocateInfo = VkDescriptorSetAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
                    .descriptorPool(pool)
                    .pSetLayouts(stack.longs(layout));
            LongBuffer pSet = stack.mallocLong(1);
            VkUtil.check(
                    vkAllocateDescriptorSets(context.device(), allocateInfo, pSet),
                    "vkAllocateDescriptorSets"
            );
            return pSet.get(0);
        }
    }

    @Override
    public void close() {
        vkDestroyDescriptorPool(context.device(), pool, null);
    }

    private record Limits(int sets, int uniformBuffers, int samplers, int sampledImages, int storageImages) {
        Limits plus(Limits other, int times) {
            return new Limits(
                    sets + other.sets * times,
                    uniformBuffers + other.uniformBuffers * times,
                    samplers + other.samplers * times,
                    sampledImages + other.sampledImages * times,
                    storageImages + other.storageImages * times
            );
        }
    }
}
