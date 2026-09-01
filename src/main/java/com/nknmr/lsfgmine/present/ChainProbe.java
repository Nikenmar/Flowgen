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
import com.nknmr.lsfgmine.lsfg.LsfgGraph;
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkCommandBufferBeginInfo;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;
import org.lwjgl.vulkan.VkSubmitInfo;

import java.nio.ByteBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.VK10.VK_BUFFER_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_ASPECT_COLOR_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_GENERAL;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
import static org.lwjgl.vulkan.VK10.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
import static org.lwjgl.vulkan.VK10.VK_SHARING_MODE_EXCLUSIVE;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SUBMIT_INFO;
import static org.lwjgl.vulkan.VK10.VK_WHOLE_SIZE;
import static org.lwjgl.vulkan.VK10.vkAllocateCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkAllocateMemory;
import static org.lwjgl.vulkan.VK10.vkBeginCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkBindBufferMemory;
import static org.lwjgl.vulkan.VK10.vkCmdCopyImageToBuffer;
import static org.lwjgl.vulkan.VK10.vkCreateBuffer;
import static org.lwjgl.vulkan.VK10.vkDestroyBuffer;
import static org.lwjgl.vulkan.VK10.vkDeviceWaitIdle;
import static org.lwjgl.vulkan.VK10.vkEndCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkFreeMemory;
import static org.lwjgl.vulkan.VK10.vkGetBufferMemoryRequirements;
import static org.lwjgl.vulkan.VK10.vkMapMemory;
import static org.lwjgl.vulkan.VK10.vkQueueSubmit;
import static org.lwjgl.vulkan.VK10.vkUnmapMemory;

/**
 * Reads intermediate images back and says whether anything is in them.
 * <p>
 * A chain of compute passes that produces a black frame reports nothing at all: every
 * dispatch succeeds, the driver stays up, and the only symptom is the absence of an image.
 * The one way to find where it stops is to look at what each stage left behind, and doing
 * that by eye costs a game restart per guess. This walks the whole chain in one pass and
 * says which stage is the first to hold nothing.
 * <p>
 * Diagnostic only, and slow by construction: it stalls the device for each image.
 */
final class ChainProbe {
    private ChainProbe() {
    }

    static void report(VkContext context, LsfgGraph graph, VkImage2D output) {
        LSFGMine.LOGGER.info("LSFG chain probe:");
        for (int i = 0; ; i++) {
            VkImage2D image = graph.probe(i);
            if (image == null) {
                break;
            }
            LSFGMine.LOGGER.info("  probe {}: {}", i, describe(context, image));
        }
        LSFGMine.LOGGER.info("  output : {}", describe(context, output));
    }

    private static String describe(VkContext context, VkImage2D image) {
        long bytes = (long) image.width() * image.height() * 8;
        long buffer = 0;
        long memory = 0;
        VkCommandBuffer commandBuffer = null;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(bytes)
                    .usage(VK_BUFFER_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);
            LongBuffer pBuffer = stack.mallocLong(1);
            VkUtil.check(vkCreateBuffer(context.device(), bufferInfo, null, pBuffer), "vkCreateBuffer");
            buffer = pBuffer.get(0);

            VkMemoryRequirements requirements = VkMemoryRequirements.malloc(stack);
            vkGetBufferMemoryRequirements(context.device(), buffer, requirements);
            int type = VkUtil.findMemoryType(
                    context.memoryProperties(),
                    requirements.memoryTypeBits(),
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            );
            VkMemoryAllocateInfo allocateInfo = VkMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                    .allocationSize(requirements.size())
                    .memoryTypeIndex(type);
            LongBuffer pMemory = stack.mallocLong(1);
            VkUtil.check(vkAllocateMemory(context.device(), allocateInfo, null, pMemory), "vkAllocateMemory");
            memory = pMemory.get(0);
            VkUtil.check(vkBindBufferMemory(context.device(), buffer, memory, 0L), "vkBindBufferMemory");

            VkCommandBufferAllocateInfo commandInfo = VkCommandBufferAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    .commandPool(context.commandPool())
                    .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    .commandBufferCount(1);
            PointerBuffer pCommandBuffer = stack.mallocPointer(1);
            VkUtil.check(
                    vkAllocateCommandBuffers(context.device(), commandInfo, pCommandBuffer),
                    "vkAllocateCommandBuffers"
            );
            commandBuffer = new VkCommandBuffer(pCommandBuffer.get(0), context.device());

            VkCommandBufferBeginInfo beginInfo = VkCommandBufferBeginInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                    .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            VkUtil.check(vkBeginCommandBuffer(commandBuffer, beginInfo), "vkBeginCommandBuffer");

            VkBufferImageCopy.Buffer copy = VkBufferImageCopy.calloc(1, stack);
            copy.get(0).bufferOffset(0L).bufferRowLength(0).bufferImageHeight(0);
            copy.get(0).imageSubresource(it -> it
                    .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                    .mipLevel(0)
                    .baseArrayLayer(0)
                    .layerCount(1));
            copy.get(0).imageOffset().set(0, 0, 0);
            copy.get(0).imageExtent().set(image.width(), image.height(), 1);
            vkCmdCopyImageToBuffer(commandBuffer, image.image(), VK_IMAGE_LAYOUT_GENERAL, buffer, copy);
            VkUtil.check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");

            VkSubmitInfo submitInfo = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .pCommandBuffers(stack.pointers(commandBuffer));
            VkUtil.check(vkQueueSubmit(context.queue(), submitInfo, 0L), "vkQueueSubmit");
            vkDeviceWaitIdle(context.device());

            PointerBuffer pMapped = stack.mallocPointer(1);
            VkUtil.check(vkMapMemory(context.device(), memory, 0L, VK_WHOLE_SIZE, 0, pMapped), "vkMapMemory");
            ByteBuffer mapped = MemoryUtil.memByteBuffer(pMapped.get(0), (int) Math.min(bytes, Integer.MAX_VALUE));

            long nonZero = 0;
            long sum = 0;
            int max = 0;
            int limit = mapped.remaining();
            for (int i = 0; i < limit; i++) {
                int value = mapped.get(i) & 0xFF;
                if (value != 0) {
                    nonZero++;
                }
                sum += value;
                max = Math.max(max, value);
            }
            vkUnmapMemory(context.device(), memory);

            return String.format(
                    "%dx%d  non-zero %.1f%%  mean %.1f  max %d",
                    image.width(), image.height(),
                    100.0 * nonZero / limit,
                    (double) sum / limit,
                    max
            );
        } catch (RuntimeException exception) {
            return "unreadable: " + exception.getMessage();
        } finally {
            if (commandBuffer != null) {
                vkFreeCommandBuffers(context.device(), context.commandPool(), commandBuffer);
            }
            if (buffer != 0) {
                vkDestroyBuffer(context.device(), buffer, null);
            }
            if (memory != 0) {
                vkFreeMemory(context.device(), memory, null);
            }
        }
    }
}
