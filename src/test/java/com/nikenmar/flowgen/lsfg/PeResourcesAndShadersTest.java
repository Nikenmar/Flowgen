/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.lsfg;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PeResourcesAndShadersTest {
    private static final int PE_OFFSET = 64;
    private static final int OPTIONAL_HEADER_SIZE = 240;
    private static final int SECTION_HEADERS_OFFSET = PE_OFFSET + 24 + OPTIONAL_HEADER_SIZE;
    private static final int RESOURCE_RAW_OFFSET = SECTION_HEADERS_OFFSET + 40;
    private static final int RESOURCE_RVA = 0x1000;

    @Test
    void extractsValidRcDataPayload() {
        byte[] payload = validSpirvHeaderWords(6);
        byte[] pe = buildSyntheticPe(1, payload);

        Map<Integer, byte[]> resources = PeResources.readRcData(pe);
        assertEquals(1, resources.size());
        assertArrayEquals(payload, resources.get(304));
    }

    @Test
    void rejectsTruncatedAndOutOfBoundsHeadersWithMalformedPeException() {
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(new byte[0]));
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(new byte[10]));
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(new byte[63]));

        // Negative peOffset
        byte[] negPe = new byte[128];
        ByteBuffer.wrap(negPe).order(ByteOrder.LITTLE_ENDIAN)
                .putShort(0, (short) 0x5A4D)
                .putInt(60, -16);
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(negPe));

        // Out-of-bounds peOffset
        byte[] oobPe = new byte[128];
        ByteBuffer.wrap(oobPe).order(ByteOrder.LITTLE_ENDIAN)
                .putShort(0, (short) 0x5A4D)
                .putInt(60, 10_000);
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(oobPe));

        // Optional header too small for resource data directory
        byte[] tinyOpt = new byte[256];
        ByteBuffer.wrap(tinyOpt).order(ByteOrder.LITTLE_ENDIAN)
                .putShort(0, (short) 0x5A4D)
                .putInt(60, 64)
                .putInt(64, 0x00004550)
                .putShort(64 + 6, (short) 1)
                .putShort(64 + 20, (short) 32);
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(tinyOpt));

        // Truncated right before the data entry table
        byte[] valid = buildSyntheticPe(1, validSpirvHeaderWords(6));
        byte[] truncated = new byte[RESOURCE_RAW_OFFSET + 60];
        System.arraycopy(valid, 0, truncated, 0, truncated.length);
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(truncated));
    }

    @Test
    void rejectsOversizedFileBeforeReadingIntoHeap(@TempDir Path tempDir) throws Exception {
        Path huge = tempDir.resolve("Lossless.dll");
        try (RandomAccessFile raf = new RandomAccessFile(huge.toFile(), "rw")) {
            raf.setLength(PeResources.MAX_FILE_BYTES + 1);
        }
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(huge));
    }

    @Test
    void rejectsAliasedResourceHeapBomb() {
        // 80 entries all aliasing a single 1 MiB payload inside a ~1 MiB file -> 80 MiB > 64 MiB cap
        byte[] oneMeg = new byte[1024 * 1024];
        byte[] bomb = buildSyntheticPe(80, oneMeg);
        assertTrue(bomb.length < 2 * 1024 * 1024);
        assertThrows(PeResources.MalformedPeException.class, () -> PeResources.readRcData(bomb));
    }

    @Test
    void validatesSpirvMinimumHeaderLengthAndWordAlignment() {
        assertTrue(LsfgShaders.isSpirv(validSpirvHeaderWords(5)));
        assertTrue(LsfgShaders.isSpirv(validSpirvHeaderWords(8)));

        // Too short (old check accepted 4 bytes)
        assertFalse(LsfgShaders.isSpirv(new byte[]{0x03, 0x02, 0x23, 0x07}));
        assertFalse(LsfgShaders.isSpirv(validSpirvHeaderWords(4)));

        // Not a multiple of 4 bytes
        byte[] unaligned = new byte[22];
        System.arraycopy(validSpirvHeaderWords(5), 0, unaligned, 0, 20);
        assertFalse(LsfgShaders.isSpirv(unaligned));

        // Wrong magic
        byte[] badMagic = validSpirvHeaderWords(5);
        badMagic[0] = 0;
        assertFalse(LsfgShaders.isSpirv(badMagic));
    }

    @Test
    void patchGenerateShaderHandlesTruncatedTrailingInstructionSafely() {
        // 5-word header + 1 word claiming OpCapability(17) with length 2, but missing operand word
        byte[] truncatedOp = validSpirvHeaderWords(6);
        ByteBuffer.wrap(truncatedOp).order(ByteOrder.LITTLE_ENDIAN)
                .putInt(5 * 4, (2 << 16) | 17);

        byte[] patched = LsfgShaders.patchGenerateShader(truncatedOp, false);
        assertArrayEquals(truncatedOp, patched);

        // Valid OpCapability StorageImageWriteWithoutFormat (56) gets rewritten to Shader (1)
        byte[] validOp = validSpirvHeaderWords(7);
        ByteBuffer.wrap(validOp).order(ByteOrder.LITTLE_ENDIAN)
                .putInt(5 * 4, (2 << 16) | 17)
                .putInt(6 * 4, 56);
        byte[] rewritten = LsfgShaders.patchGenerateShader(validOp, false);
        assertEquals(1, ByteBuffer.wrap(rewritten).order(ByteOrder.LITTLE_ENDIAN).getInt(6 * 4));
    }

    private static byte[] validSpirvHeaderWords(int words) {
        byte[] out = new byte[words * 4];
        ByteBuffer buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN);
        if (words >= 1) {
            buf.putInt(0, 0x07230203);
        }
        return out;
    }

    /**
     * Builds a minimal PE32+ image whose RT_RCDATA directory contains {@code entryCount}
     * numbered resources all pointing to the same {@code sharedPayload} slice.
     */
    private static byte[] buildSyntheticPe(int entryCount, byte[] sharedPayload) {
        int typeDirOff = 0;
        int idDirOff = 16 + 8; // 24
        int langDirOff = idDirOff + 16 + entryCount * 8;
        int dataEntryOff = langDirOff + 16 + 8;
        int payloadOff = dataEntryOff + 16;
        int resourceSize = payloadOff + sharedPayload.length;

        byte[] image = new byte[RESOURCE_RAW_OFFSET + resourceSize];
        ByteBuffer buf = ByteBuffer.wrap(image).order(ByteOrder.LITTLE_ENDIAN);

        // DOS header
        buf.putShort(0, (short) 0x5A4D);
        buf.putInt(60, PE_OFFSET);

        // COFF header
        buf.putInt(PE_OFFSET, 0x00004550);
        buf.putShort(PE_OFFSET + 6, (short) 1);
        buf.putShort(PE_OFFSET + 20, (short) OPTIONAL_HEADER_SIZE);

        // PE32+ optional header
        int opt = PE_OFFSET + 24;
        buf.putShort(opt, (short) 0x20B);
        buf.putInt(opt + 128, RESOURCE_RVA);
        buf.putInt(opt + 132, resourceSize);

        // Section header covering the resource directory
        buf.putInt(SECTION_HEADERS_OFFSET + 8, resourceSize);
        buf.putInt(SECTION_HEADERS_OFFSET + 12, RESOURCE_RVA);
        buf.putInt(SECTION_HEADERS_OFFSET + 20, RESOURCE_RAW_OFFSET);

        int base = RESOURCE_RAW_OFFSET;

        // Root type directory: 1 numbered entry RT_RCDATA (10) -> idDirOff
        buf.putShort(base + typeDirOff + 14, (short) 1);
        buf.putInt(base + typeDirOff + 16, 10);
        buf.putInt(base + typeDirOff + 20, 0x80000000 | idDirOff);

        // Resource ID directory: entryCount numbered entries -> shared langDirOff
        buf.putShort(base + idDirOff + 14, (short) entryCount);
        for (int i = 0; i < entryCount; i++) {
            int entryPos = base + idDirOff + 16 + i * 8;
            buf.putInt(entryPos, 304 + i);
            buf.putInt(entryPos + 4, 0x80000000 | langDirOff);
        }

        // Language directory: 1 numbered entry -> dataEntryOff
        buf.putShort(base + langDirOff + 14, (short) 1);
        buf.putInt(base + langDirOff + 16, 0);
        buf.putInt(base + langDirOff + 20, dataEntryOff);

        // Data entry -> payloadOff
        buf.putInt(base + dataEntryOff, RESOURCE_RVA + payloadOff);
        buf.putInt(base + dataEntryOff + 4, sharedPayload.length);

        System.arraycopy(sharedPayload, 0, image, base + payloadOff, sharedPayload.length);
        return image;
    }
}
