/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.backend.mcflow;

import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.util.shaderc.Shaderc;
import org.lwjgl.vulkan.VkComputePipelineCreateInfo;
import org.lwjgl.vulkan.VkDescriptorSetLayoutBinding;
import org.lwjgl.vulkan.VkDescriptorSetLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineLayoutCreateInfo;
import org.lwjgl.vulkan.VkPipelineShaderStageCreateInfo;
import org.lwjgl.vulkan.VkPushConstantRange;
import org.lwjgl.vulkan.VkShaderModuleCreateInfo;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import java.util.concurrent.ConcurrentHashMap;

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
 * One compiled MCFlow Vulkan 1.2 compute pipeline with arbitrary typed descriptor bindings
 * (SSBO, UBO, combined image samplers, storage images) and optional push constants.
 * <p>
 * Compiled SPIR-V is cached per shader key across live backend switches in the same JVM.
 */
final class McFlowPipeline implements AutoCloseable {
    private static final ConcurrentHashMap<String, byte[]> SPIRV_CACHE = new ConcurrentHashMap<>();

    private final VkContext context;
    private final long shaderModule;
    private final long descriptorSetLayout;
    private final long pipelineLayout;
    private final long pipeline;
    private final int pushConstantBytes;

    private McFlowPipeline(
            VkContext context,
            long shaderModule,
            long descriptorSetLayout,
            long pipelineLayout,
            long pipeline,
            int pushConstantBytes
    ) {
        this.context = context;
        this.shaderModule = shaderModule;
        this.descriptorSetLayout = descriptorSetLayout;
        this.pipelineLayout = pipelineLayout;
        this.pipeline = pipeline;
        this.pushConstantBytes = pushConstantBytes;
    }

    /** Compiles GLSL 460 compute source to Vulkan 1.2 / SPIR-V 1.5 (cached per cacheKey). */
    static byte[] compileSpirv(String cacheKey, String shaderName, String source) {
        return SPIRV_CACHE.computeIfAbsent(cacheKey, ignored -> compileUncached(shaderName, source));
    }

    static byte[] compileUncached(String shaderName, String source) {
        long compiler = Shaderc.shaderc_compiler_initialize();
        if (compiler == 0L) {
            throw new VkUtil.VulkanException("Could not initialize Shaderc compiler");
        }
        long options = 0L;
        long result = 0L;
        try {
            options = Shaderc.shaderc_compile_options_initialize();
            Shaderc.shaderc_compile_options_set_target_env(
                    options, Shaderc.shaderc_target_env_vulkan, Shaderc.shaderc_env_version_vulkan_1_2);
            Shaderc.shaderc_compile_options_set_target_spirv(
                    options, Shaderc.shaderc_spirv_version_1_5);
            Shaderc.shaderc_compile_options_set_optimization_level(
                    options, Shaderc.shaderc_optimization_level_performance);
            result = Shaderc.shaderc_compile_into_spv(
                    compiler, source, Shaderc.shaderc_compute_shader, shaderName, "main", options);

            if (Shaderc.shaderc_result_get_compilation_status(result)
                    != Shaderc.shaderc_compilation_status_success) {
                throw new VkUtil.VulkanException(
                        "MCFlow shader '" + shaderName + "' failed to compile:\n"
                                + Shaderc.shaderc_result_get_error_message(result));
            }

            ByteBuffer spirv = Shaderc.shaderc_result_get_bytes(result);
            byte[] code = new byte[spirv.remaining()];
            spirv.get(code);
            return code;
        } finally {
            if (result != 0L) {
                Shaderc.shaderc_result_release(result);
            }
            if (options != 0L) {
                Shaderc.shaderc_compile_options_release(options);
            }
            Shaderc.shaderc_compiler_release(compiler);
        }
    }

    /**
     * @param bindingTypes descriptor types in binding order {@code 0..bindingTypes.length - 1}
     */
    static McFlowPipeline create(
            VkContext context,
            String cacheKey,
            String shaderName,
            String glslSource,
            int[] bindingTypes,
            int pushConstantBytes
    ) {
        byte[] spirv = compileSpirv(cacheKey, shaderName, glslSource);
        ByteBuffer code = MemoryUtil.memAlloc(spirv.length);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            code.put(spirv).flip();

            VkShaderModuleCreateInfo moduleInfo = VkShaderModuleCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO)
                    .pCode(code);
            LongBuffer pModule = stack.mallocLong(1);
            VkUtil.check(
                    vkCreateShaderModule(context.device(), moduleInfo, null, pModule),
                    "vkCreateShaderModule (" + shaderName + ")");
            long shaderModule = pModule.get(0);

            VkDescriptorSetLayoutBinding.Buffer bindings =
                    VkDescriptorSetLayoutBinding.calloc(bindingTypes.length, stack);
            for (int i = 0; i < bindingTypes.length; i++) {
                bindings.get(i)
                        .binding(i)
                        .descriptorType(bindingTypes[i])
                        .descriptorCount(1)
                        .stageFlags(VK_SHADER_STAGE_COMPUTE_BIT);
            }

            VkDescriptorSetLayoutCreateInfo setLayoutInfo = VkDescriptorSetLayoutCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
                    .pBindings(bindings);
            LongBuffer pSetLayout = stack.mallocLong(1);
            int setRes = vkCreateDescriptorSetLayout(context.device(), setLayoutInfo, null, pSetLayout);
            if (setRes != 0) {
                vkDestroyShaderModule(context.device(), shaderModule, null);
                VkUtil.check(setRes, "vkCreateDescriptorSetLayout (" + shaderName + ")");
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
            int layoutRes = vkCreatePipelineLayout(context.device(), pipelineLayoutInfo, null, pPipelineLayout);
            if (layoutRes != 0) {
                vkDestroyDescriptorSetLayout(context.device(), descriptorSetLayout, null);
                vkDestroyShaderModule(context.device(), shaderModule, null);
                VkUtil.check(layoutRes, "vkCreatePipelineLayout (" + shaderName + ")");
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
            int pipeRes = vkCreateComputePipelines(
                    context.device(), context.pipelineCache(), pipelineInfo, null, pPipeline);
            if (pipeRes != 0) {
                vkDestroyPipelineLayout(context.device(), pipelineLayout, null);
                vkDestroyDescriptorSetLayout(context.device(), descriptorSetLayout, null);
                vkDestroyShaderModule(context.device(), shaderModule, null);
                VkUtil.check(pipeRes, "vkCreateComputePipelines (" + shaderName + ")");
            }

            return new McFlowPipeline(
                    context, shaderModule, descriptorSetLayout, pipelineLayout,
                    pPipeline.get(0), pushConstantBytes);
        } finally {
            MemoryUtil.memFree(code);
        }
    }

    long pipeline() {
        return pipeline;
    }

    long pipelineLayout() {
        return pipelineLayout;
    }

    long descriptorSetLayout() {
        return descriptorSetLayout;
    }

    int pushConstantBytes() {
        return pushConstantBytes;
    }

    @Override
    public void close() {
        vkDestroyPipeline(context.device(), pipeline, null);
        vkDestroyPipelineLayout(context.device(), pipelineLayout, null);
        vkDestroyDescriptorSetLayout(context.device(), descriptorSetLayout, null);
        vkDestroyShaderModule(context.device(), shaderModule, null);
    }
}
