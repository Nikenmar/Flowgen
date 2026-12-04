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
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkComputePipelineCreateInfo;
import org.lwjgl.vulkan.VkDescriptorSetLayoutBinding;
import org.lwjgl.vulkan.VkDescriptorSetLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkPushConstantRange;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_SAMPLER;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
import static org.lwjgl.vulkan.VK10.VK_SHADER_STAGE_COMPUTE_BIT;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.vkCreateComputePipelines;
import static org.lwjgl.vulkan.VK10.vkCreateDescriptorSetLayout;
import static org.lwjgl.vulkan.VK10.vkCreatePipelineLayout;
import static org.lwjgl.vulkan.VK10.vkCreateShaderModule;
import static org.lwjgl.vulkan.VK10.vkDestroyDescriptorSetLayout;
import static org.lwjgl.vulkan.VK10.vkDestroyPipeline;
import static org.lwjgl.vulkan.VK10.vkDestroyPipelineLayout;
import static org.lwjgl.vulkan.VK10.vkDestroyShaderModule;

/**
 * One frame generation pass: its shader module, descriptor layout and compute pipeline.
 * <p>
 * The descriptor bindings are not chosen here — they are dictated by the shaders, which
 * expect each kind of resource in its own fixed range: uniform buffers from binding 0,
 * samplers from 16, sampled images from 32, storage images from 48. Only the counts differ
 * between passes, which is why a pass is described by four numbers and nothing else.
 */
public final class LsfgPipeline implements AutoCloseable {
    /** Where each descriptor kind starts. Fixed by the shaders, not by preference. */
    private static final int BUFFER_BINDING_BASE = 0;
    private static final int SAMPLER_BINDING_BASE = 16;
    private static final int SAMPLED_IMAGE_BINDING_BASE = 32;
    private static final int STORAGE_IMAGE_BINDING_BASE = 48;

    private final VkContext context;
    private final long shaderModule;
    private final long descriptorSetLayout;
    private final long pipelineLayout;
    private final long pipeline;
    private final Layout layout;

    private LsfgPipeline(
            VkContext context,
            long shaderModule,
            long descriptorSetLayout,
            long pipelineLayout,
            long pipeline,
            Layout layout
    ) {
        this.context = context;
        this.shaderModule = shaderModule;
        this.descriptorSetLayout = descriptorSetLayout;
        this.pipelineLayout = pipelineLayout;
        this.pipeline = pipeline;
        this.layout = layout;
    }

    public static LsfgPipeline create(VkContext context, byte[] spirv, Layout layout) {
        return create(context, spirv, layout, 0);
    }

    /**
     * @param pushConstantBytes how many bytes of push constants the compute stage declares,
     *                          or zero for none. Push constants rather than a uniform buffer
     *                          for anything that changes every frame: they touch neither the
     *                          descriptor pool, whose sizes are exact figures, nor the
     *                          descriptor set, which is written once when the resources are
     *                          built and never again.
     */
    public static LsfgPipeline create(
            VkContext context, byte[] spirv, Layout layout, int pushConstantBytes) {
        // Off the stack: LWJGL gives a thread 64 KB in total and the larger passes are
        // 15 KB apiece, so a shader is data to be allocated, not a transient struct.
        ByteBuffer code = MemoryUtil.memAlloc(spirv.length);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            code.put(spirv).flip();

            VkShaderModuleCreateInfo moduleInfo = VkShaderModuleCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
                    .pCode(code);
            LongBuffer pModule = stack.mallocLong(1);
            VkUtil.check(
                    vkCreateShaderModule(context.device(), moduleInfo, null, pModule),
                    "vkCreateShaderModule"
            );
            long shaderModule = pModule.get(0);

            VkDescriptorSetLayoutBinding.Buffer bindings =
                    VkDescriptorSetLayoutBinding.calloc(layout.descriptorCount(), stack);
            int index = 0;
            index = fill(bindings, index, BUFFER_BINDING_BASE, layout.buffers(), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
            index = fill(bindings, index, SAMPLER_BINDING_BASE, layout.samplers(), VK_DESCRIPTOR_TYPE_SAMPLER);
            index = fill(bindings, index, SAMPLED_IMAGE_BINDING_BASE, layout.sampledImages(),
                    VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
            fill(bindings, index, STORAGE_IMAGE_BINDING_BASE, layout.storageImages(),
                    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);

            VkDescriptorSetLayoutCreateInfo setLayoutInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
                    .pBindings(bindings);
            LongBuffer pSetLayout = stack.mallocLong(1);
            int setLayoutResult =
                    vkCreateDescriptorSetLayout(context.device(), setLayoutInfo, null, pSetLayout);
            if (setLayoutResult != 0) {
                vkDestroyShaderModule(context.device(), shaderModule, null);
                VkUtil.check(setLayoutResult, "vkCreateDescriptorSetLayout");
            }
            long descriptorSetLayout = pSetLayout.get(0);

            VkPipelineLayoutCreateInfo pipelineLayoutInfo = VkPipelineLayoutCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO)
                    .pSetLayouts(stack.longs(descriptorSetLayout));
            if (pushConstantBytes > 0) {
                pipelineLayoutInfo.pPushConstantRanges(
                        VkPushConstantRange.calloc(1, stack)
                                .stageFlags(VK_SHADER_STAGE_COMPUTE_BIT)
                                .offset(0)
                                .size(pushConstantBytes));
            }
            LongBuffer pPipelineLayout = stack.mallocLong(1);
            int pipelineLayoutResult =
                    vkCreatePipelineLayout(context.device(), pipelineLayoutInfo, null, pPipelineLayout);
            if (pipelineLayoutResult != 0) {
                vkDestroyDescriptorSetLayout(context.device(), descriptorSetLayout, null);
                vkDestroyShaderModule(context.device(), shaderModule, null);
                VkUtil.check(pipelineLayoutResult, "vkCreatePipelineLayout");
            }
            long pipelineLayout = pPipelineLayout.get(0);

            VkPipelineShaderStageCreateInfo stage = VkPipelineShaderStageCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
                    .stage(VK_SHADER_STAGE_COMPUTE_BIT)
                    .module(shaderModule)
                    .pName(stack.UTF8("main"));
            VkComputePipelineCreateInfo.Buffer pipelineInfo = VkComputePipelineCreateInfo.calloc(1, stack);
            pipelineInfo.get(0)
                    .sType(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO)
                    .stage(stage)
                    .layout(pipelineLayout);

            LongBuffer pPipeline = stack.mallocLong(1);
            int pipelineResult = vkCreateComputePipelines(
                    context.device(), context.pipelineCache(), pipelineInfo, null, pPipeline);
            if (pipelineResult != 0) {
                vkDestroyPipelineLayout(context.device(), pipelineLayout, null);
                vkDestroyDescriptorSetLayout(context.device(), descriptorSetLayout, null);
                vkDestroyShaderModule(context.device(), shaderModule, null);
                VkUtil.check(pipelineResult, "vkCreateComputePipelines");
            }

            return new LsfgPipeline(
                    context, shaderModule, descriptorSetLayout, pipelineLayout, pPipeline.get(0), layout);
        } finally {
            MemoryUtil.memFree(code);
        }
    }

    private static int fill(
            VkDescriptorSetLayoutBinding.Buffer bindings,
            int index,
            int base,
            int count,
            int type
    ) {
        for (int i = 0; i < count; i++) {
            bindings.get(index++)
                    .binding(base + i)
                    .descriptorType(type)
                    .descriptorCount(1)
                    .stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
        }
        return index;
    }

    public long pipeline() {
        return pipeline;
    }

    public long pipelineLayout() {
        return pipelineLayout;
    }

    public long descriptorSetLayout() {
        return descriptorSetLayout;
    }

    public Layout layout() {
        return layout;
    }

    @Override
    public void close() {
        vkDestroyPipeline(context.device(), pipeline, null);
        vkDestroyPipelineLayout(context.device(), pipelineLayout, null);
        vkDestroyDescriptorSetLayout(context.device(), descriptorSetLayout, null);
        vkDestroyShaderModule(context.device(), shaderModule, null);
    }

    /** How many descriptors of each kind a pass binds. */
    public record Layout(int sampledImages, int storageImages, int buffers, int samplers) {
        public int descriptorCount() {
            return sampledImages + storageImages + buffers + samplers;
        }
    }
}
