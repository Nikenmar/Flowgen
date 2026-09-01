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

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Reads the {@code RT_RCDATA} resources out of a 64-bit Windows DLL.
 * <p>
 * This is how the frame generation shaders are obtained: they sit in Lossless Scaling's own
 * resource table as SPIR-V, and nothing is shipped with this mod. Windows would hand them
 * over through {@code FindResource}, but that needs the library loaded into the process,
 * which is a far heavier thing to ask than reading a few tables out of a file.
 * <p>
 * Only the path to the resource directory is implemented — enough to enumerate one resource
 * type — because that is all this needs and every unimplemented branch is one that cannot
 * be wrong.
 */
public final class PeResources {
    /** {@code MZ}. */
    private static final int DOS_MAGIC = 0x5A4D;
    /** {@code PE\0\0}. */
    private static final int PE_SIGNATURE = 0x00004550;
    /** {@code PE32+}; the 32-bit optional header has a different data directory offset. */
    private static final int OPTIONAL_MAGIC_PE32_PLUS = 0x20B;

    /** Data directory entry 2, at offset 112 of a PE32+ optional header. */
    private static final int RESOURCE_DIRECTORY_OFFSET = 128;

    private static final int RT_RCDATA = 10;

    /** Set on a directory entry's offset when it points at a subdirectory. */
    private static final int SUBDIRECTORY_BIT = 0x80000000;
    private static final int OFFSET_MASK = 0x7FFFFFFF;

    private static final int SECTION_HEADER_SIZE = 40;
    private static final int DIRECTORY_HEADER_SIZE = 16;
    private static final int DIRECTORY_ENTRY_SIZE = 8;

    private PeResources() {
    }

    /**
     * Reads every {@code RT_RCDATA} resource, keyed by its numeric id.
     *
     * @throws IOException          if the file cannot be read
     * @throws MalformedPeException if it is not a PE32+ image or its tables do not agree
     */
    public static Map<Integer, byte[]> readRcData(Path file) throws IOException {
        ByteBuffer data = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);

        if (u16(data, 0) != DOS_MAGIC) {
            throw new MalformedPeException("not a DOS executable");
        }
        int peOffset = data.getInt(60);
        if (u32(data, peOffset) != PE_SIGNATURE) {
            throw new MalformedPeException("not a PE image");
        }

        int sectionCount = u16(data, peOffset + 6);
        int optionalHeaderSize = u16(data, peOffset + 20);
        int optionalHeader = peOffset + 24;
        if (u16(data, optionalHeader) != OPTIONAL_MAGIC_PE32_PLUS) {
            throw new MalformedPeException("not a 64-bit image");
        }

        long resourceRva = u32(data, optionalHeader + RESOURCE_DIRECTORY_OFFSET);
        long resourceSize = u32(data, optionalHeader + RESOURCE_DIRECTORY_OFFSET + 4);
        if (resourceRva == 0 || resourceSize == 0) {
            throw new MalformedPeException("the image has no resource directory");
        }

        // Resource offsets are relative addresses; everything below works in file offsets,
        // so the section holding the directory supplies the translation between them.
        int sectionHeaders = optionalHeader + optionalHeaderSize;
        long resourceBase = -1;
        for (int i = 0; i < sectionCount; i++) {
            int section = sectionHeaders + i * SECTION_HEADER_SIZE;
            long virtualSize = u32(data, section + 8);
            long virtualAddress = u32(data, section + 12);
            long rawOffset = u32(data, section + 20);
            if (resourceRva >= virtualAddress && resourceRva <= virtualAddress + virtualSize) {
                resourceBase = (resourceRva - virtualAddress) + rawOffset;
                break;
            }
        }
        if (resourceBase < 0) {
            throw new MalformedPeException("no section contains the resource directory");
        }

        long typeDirectory = -1;
        for (Entry type : entries(data, resourceBase, resourceBase)) {
            if (type.id() == RT_RCDATA) {
                if (!type.isDirectory()) {
                    throw new MalformedPeException("RT_RCDATA is not a directory");
                }
                typeDirectory = resourceBase + type.offset();
            }
        }
        if (typeDirectory < 0) {
            throw new MalformedPeException("the image has no RT_RCDATA resources");
        }

        Map<Integer, byte[]> resources = new LinkedHashMap<>();
        for (Entry resource : entries(data, typeDirectory, resourceBase)) {
            if (!resource.isDirectory()) {
                throw new MalformedPeException("resource " + resource.id() + " is not a directory");
            }
            // Every resource is nested under a directory of languages. Only the first is
            // taken: these carry no locale, and the shaders are the same either way.
            Entry[] languages = entries(data, resourceBase + resource.offset(), resourceBase);
            if (languages.length == 0) {
                throw new MalformedPeException("resource " + resource.id() + " has no language entry");
            }
            if (languages[0].isDirectory()) {
                throw new MalformedPeException("resource " + resource.id() + " nests too deeply");
            }

            long entry = resourceBase + languages[0].offset();
            long dataRva = u32(data, (int) entry);
            int size = (int) u32(data, (int) entry + 4);
            if (dataRva < resourceRva || dataRva > resourceRva + resourceSize) {
                throw new MalformedPeException("resource " + resource.id() + " points outside the section");
            }

            long start = (dataRva - resourceRva) + resourceBase;
            if (size < 0 || start < 0 || start + size > data.capacity()) {
                throw new MalformedPeException("resource " + resource.id() + " points outside the file");
            }
            byte[] bytes = new byte[size];
            data.get((int) start, bytes);
            resources.put(resource.id(), bytes);
        }
        return resources;
    }

    private static Entry[] entries(ByteBuffer data, long directory, long resourceBase) {
        int header = checkedOffset(data, directory, DIRECTORY_HEADER_SIZE);
        int named = u16(data, header + 12);
        int numbered = u16(data, header + 14);
        int count = named + numbered;

        Entry[] entries = new Entry[count];
        for (int i = 0; i < count; i++) {
            int offset = checkedOffset(
                    data,
                    directory + DIRECTORY_HEADER_SIZE + (long) i * DIRECTORY_ENTRY_SIZE,
                    DIRECTORY_ENTRY_SIZE
            );
            int raw = data.getInt(offset + 4);
            entries[i] = new Entry(data.getInt(offset), raw & OFFSET_MASK, (raw & SUBDIRECTORY_BIT) != 0);
        }
        return entries;
    }

    private static int checkedOffset(ByteBuffer data, long offset, int length) {
        if (offset < 0 || offset + length > data.capacity()) {
            throw new MalformedPeException("a resource table points outside the file");
        }
        return (int) offset;
    }

    private static int u16(ByteBuffer data, int offset) {
        return data.getShort(offset) & 0xFFFF;
    }

    private static long u32(ByteBuffer data, int offset) {
        return data.getInt(offset) & 0xFFFFFFFFL;
    }

    private record Entry(int id, int offset, boolean isDirectory) {
    }

    /** The file is not a PE32+ image, or its resource tables contradict each other. */
    public static final class MalformedPeException extends RuntimeException {
        public MalformedPeException(String message) {
            super(message);
        }
    }
}
