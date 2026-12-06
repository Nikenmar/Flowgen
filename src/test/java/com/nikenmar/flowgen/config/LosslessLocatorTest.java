/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.config;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LosslessLocatorTest {
    @Test
    void cleansQuotesAndWhitespace() {
        assertEquals("", LosslessLocator.cleanUserInput(null));
        assertEquals("", LosslessLocator.cleanUserInput("   \"\"  "));
        assertEquals("C:\\Games\\Lossless Scaling\\Lossless.dll",
                LosslessLocator.cleanUserInput("  \"C:\\Games\\Lossless Scaling\\Lossless.dll\"  "));
        assertEquals("D:\\LS", LosslessLocator.cleanUserInput("'D:\\LS'"));
    }

    @Test
    void resolvesDirectFileAppFolderCommonFolderAndSteamRoot(@TempDir Path tempDir) throws IOException {
        Path steamRoot = tempDir.resolve("SteamLibrary");
        Path commonDir = steamRoot.resolve("steamapps").resolve("common");
        Path appDir = commonDir.resolve("Lossless Scaling");
        Files.createDirectories(appDir);
        Path dll = appDir.resolve("Lossless.dll");
        Files.writeString(dll, "stub");
        Path expected = dll.toAbsolutePath().normalize();

        assertEquals(expected, LosslessLocator.resolveConfiguredPath(dll.toString()));
        assertEquals(expected, LosslessLocator.resolveConfiguredPath("\"" + dll + "\""));
        assertEquals(expected, LosslessLocator.resolveConfiguredPath(appDir.toString()));
        assertEquals(expected, LosslessLocator.resolveConfiguredPath(commonDir.toString()));
        assertEquals(expected, LosslessLocator.resolveConfiguredPath(steamRoot.toString()));
    }

    @Test
    void returnsNullForMissingOrInvalidPath(@TempDir Path tempDir) {
        assertNull(LosslessLocator.resolveConfiguredPath(""));
        assertNull(LosslessLocator.resolveConfiguredPath(tempDir.toString()));
        assertNull(LosslessLocator.resolveConfiguredPath(tempDir.resolve("missing.dll").toString()));
        assertNull(LosslessLocator.resolveConfiguredPath("bad\0path"));
    }

    @Test
    void invalidateIncrementsGenerationCounter() {
        long before = LosslessLocator.generation();
        LosslessLocator.invalidate();
        assertTrue(LosslessLocator.generation() > before);
    }
}
