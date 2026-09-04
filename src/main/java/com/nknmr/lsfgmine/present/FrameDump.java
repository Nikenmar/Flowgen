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
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCreateInfo;
import org.lwjgl.vulkan.VkBufferImageCopy;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkMemoryAllocateInfo;
import org.lwjgl.vulkan.VkMemoryRequirements;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import static org.lwjgl.vulkan.VK10.*;

/** Captures one bounded run of the exact images selected for presentation. */
final class FrameDump implements AutoCloseable {
    private static final int BYTES_PER_PIXEL = 4;
    private static final DateTimeFormatter DIRECTORY_TIME =
            DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss-SSS", Locale.ROOT);

    record Tag(String kind, int sequence, float timestep, long periodNanos) {
    }

    private final VkContext context;
    private final int width;
    private final int height;
    private final int limit;
    private final int bytesPerFrame;
    private final long buffer;
    private final long memory;
    private final ByteBuffer mapped;
    private final List<Tag> tags = new ArrayList<>();
    private boolean started;
    private boolean finished;

    private FrameDump(
            VkContext context, int width, int height, int limit, int bytesPerFrame,
            long buffer, long memory, ByteBuffer mapped) {
        this.context = context;
        this.width = width;
        this.height = height;
        this.limit = limit;
        this.bytesPerFrame = bytesPerFrame;
        this.buffer = buffer;
        this.memory = memory;
        this.mapped = mapped;
    }

    static FrameDump create(VkContext context, int width, int height, int limit) {
        long frameBytes = Math.multiplyExact(Math.multiplyExact((long) width, height), BYTES_PER_PIXEL);
        long totalBytes = Math.multiplyExact(frameBytes, limit);
        if (frameBytes > Integer.MAX_VALUE || totalBytes > Integer.MAX_VALUE) {
            throw new VkUtil.VulkanException("Debug frame dump exceeds Java mapped-buffer limit");
        }
        long buffer = 0L;
        long memory = 0L;
        boolean mappedMemory = false;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkBufferCreateInfo bufferInfo = VkBufferCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO)
                    .size(totalBytes)
                    .usage(VK_BUFFER_USAGE_TRANSFER_DST_BIT)
                    .sharingMode(VK_SHARING_MODE_EXCLUSIVE);
            LongBuffer pBuffer = stack.mallocLong(1);
            VkUtil.check(vkCreateBuffer(context.device(), bufferInfo, null, pBuffer), "vkCreateBuffer");
            buffer = pBuffer.get(0);

            VkMemoryRequirements requirements = VkMemoryRequirements.malloc(stack);
            vkGetBufferMemoryRequirements(context.device(), buffer, requirements);
            int memoryType = VkUtil.findMemoryType(
                    context.memoryProperties(), requirements.memoryTypeBits(),
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (memoryType < 0) {
                throw new VkUtil.VulkanException("No host-visible coherent memory for frame dump");
            }
            VkMemoryAllocateInfo allocation = VkMemoryAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO)
                    .allocationSize(requirements.size())
                    .memoryTypeIndex(memoryType);
            LongBuffer pMemory = stack.mallocLong(1);
            VkUtil.check(vkAllocateMemory(context.device(), allocation, null, pMemory), "vkAllocateMemory");
            memory = pMemory.get(0);
            VkUtil.check(vkBindBufferMemory(context.device(), buffer, memory, 0L), "vkBindBufferMemory");

            PointerBuffer pMapped = stack.mallocPointer(1);
            VkUtil.check(vkMapMemory(context.device(), memory, 0L, totalBytes, 0, pMapped), "vkMapMemory");
            mappedMemory = true;
            return new FrameDump(
                    context, width, height, limit, (int) frameBytes, buffer, memory,
                    MemoryUtil.memByteBuffer(pMapped.get(0), (int) totalBytes));
        } catch (RuntimeException | Error throwable) {
            if (mappedMemory) {
                vkUnmapMemory(context.device(), memory);
            }
            if (memory != 0L) {
                vkFreeMemory(context.device(), memory, null);
            }
            if (buffer != 0L) {
                vkDestroyBuffer(context.device(), buffer, null);
            }
            throw throwable;
        }
    }

    void record(
            MemoryStack stack, VkCommandBuffer commandBuffer, VkImage2D image,
            boolean generated, int sequence, float timestep, long periodNanos) {
        if (finished || tags.size() >= limit || (!started && !generated)) {
            return;
        }
        started = true;
        int ordinal = tags.size();
        VkBufferImageCopy.Buffer copy = VkBufferImageCopy.calloc(1, stack);
        copy.get(0).bufferOffset((long) ordinal * bytesPerFrame)
                .bufferRowLength(0).bufferImageHeight(0);
        copy.get(0).imageSubresource(it -> it
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0)
                .baseArrayLayer(0).layerCount(1));
        copy.get(0).imageOffset().set(0, 0, 0);
        copy.get(0).imageExtent().set(width, height, 1);
        vkCmdCopyImageToBuffer(
                commandBuffer, image.image(), VK_IMAGE_LAYOUT_GENERAL, buffer, copy);
        tags.add(new Tag(generated ? "generated" : "real", sequence, timestep, periodNanos));
    }

    /** Where the last dump landed, so whoever asked for it can be told. */
    private Path writtenTo;

    Path writtenTo() {
        return writtenTo;
    }

    boolean ready() {
        return !finished && tags.size() == limit;
    }

    void finish() {
        if (!ready()) {
            return;
        }
        try {
            VkUtil.check(vkQueueWaitIdle(context.queue()), "vkQueueWaitIdle (frame dump)");
            write();
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.error("Could not write frame dump", throwable);
        } finally {
            finished = true;
        }
    }

    private void write() throws IOException {
        Path directory = Path.of(
                "debug", "lsfgmine-frames", DIRECTORY_TIME.format(LocalDateTime.now()));
        Files.createDirectories(directory);
        writtenTo = directory.toAbsolutePath();
        try (BufferedWriter csv = Files.newBufferedWriter(directory.resolve("frames.csv"))) {
            csv.write("ordinal,kind,sequence,timestep,period_ms,file\n");
            for (int ordinal = 0; ordinal < tags.size(); ordinal++) {
                Tag tag = tags.get(ordinal);
                String fileName = String.format(
                        Locale.ROOT, "%06d-%s-s%06d-t%.4f.png",
                        ordinal, tag.kind(), tag.sequence(), tag.timestep());
                if (!ImageIO.write(image(ordinal), "png", directory.resolve(fileName).toFile())) {
                    throw new IOException("No PNG writer available");
                }
                csv.write(String.format(
                        Locale.ROOT, "%d,%s,%d,%.6f,%.6f,%s%n",
                        ordinal, tag.kind(), tag.sequence(), tag.timestep(),
                        tag.periodNanos() / 1.0e6, fileName));
            }
        }
        LSFGMine.LOGGER.info("Frame dump written to {}", directory.toAbsolutePath());
    }

    private BufferedImage image(int ordinal) {
        BufferedImage result = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        int base = ordinal * bytesPerFrame;
        int[] row = new int[width];
        for (int y = 0; y < height; y++) {
            int rowBase = base + (height - 1 - y) * width * BYTES_PER_PIXEL;
            for (int x = 0; x < width; x++) {
                int at = rowBase + x * BYTES_PER_PIXEL;
                int r = mapped.get(at) & 0xff;
                int g = mapped.get(at + 1) & 0xff;
                int b = mapped.get(at + 2) & 0xff;
                row[x] = 0xff000000 | r << 16 | g << 8 | b;
            }
            result.setRGB(0, y, width, 1, row, 0, width);
        }
        return result;
    }

    @Override
    public void close() {
        if (!finished && !tags.isEmpty()) {
            try {
                VkUtil.check(vkDeviceWaitIdle(context.device()), "vkDeviceWaitIdle (frame dump)");
                write();
            } catch (Throwable throwable) {
                LSFGMine.LOGGER.error("Could not write partial frame dump", throwable);
            }
        }
        vkUnmapMemory(context.device(), memory);
        vkDestroyBuffer(context.device(), buffer, null);
        vkFreeMemory(context.device(), memory, null);
    }
}
