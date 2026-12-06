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

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.InvalidPathException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicLong;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Finds the installed copy of Lossless Scaling.
 * <p>
 * The frame generation shaders are read out of the user's own {@code Lossless.dll} at
 * runtime and are never shipped with this mod, so the file has to be located on the
 * machine. Steam rarely installs it where you would guess: libraries live on whichever
 * drives the user added, and the list of them is only recorded in Steam's own
 * {@code libraryfolders.vdf}.
 * <p>
 * The instance directory ({@code flowgen/Lossless.dll} and {@code Lossless.dll}) is
 * searched before Steam. A copy dropped next to the game is the one the player meant,
 * travels with a Modrinth or CurseForge profile, and works even when Steam is not installed.
 */
public final class LosslessLocator {
    private static final String DLL_NAME = "Lossless.dll";
    private static final String APP_DIR_NAME = "Lossless Scaling";
    private static final String RELATIVE_DLL = "steamapps/common/Lossless Scaling/Lossless.dll";
    /**
     * Where to look inside the instance directory, in order.
     * <p>
     * Relative, and deliberately so: Minecraft runs with the instance directory as its
     * working directory, which is the same assumption {@link FlowgenConfig} already makes to
     * find {@code config/flowgen.properties}. Resolving it through NeoForge instead would
     * mean loading NeoForge classes to answer a question about a file on disk.
     */
    private static final String[] GAME_DIR_DLL = {
            "flowgen/Lossless.dll",
            "Lossless.dll"
    };
    private static final Pattern VDF_PATH = Pattern.compile("\"path\"\\s*\"(.*?)\"");
    private static final AtomicLong GENERATION = new AtomicLong();

    private static Path cached;
    private static boolean searched;
    private static String cachedConfiguredKey;
    private static Path cachedConfiguredPath;

    private LosslessLocator() {
    }

    /**
     * The configured path when one is set and resolves to {@code Lossless.dll}, otherwise
     * the first auto-detected copy (instance directory before Steam), otherwise {@code null}.
     * The auto-search result is cached; an explicit configured path is resolved directly so
     * editing it takes effect without a restart.
     */
    public static synchronized Path find() {
        String configured = FlowgenConfig.dllPath();
        if (!configured.isEmpty()) {
            if (configured.equals(cachedConfiguredKey)) {
                return cachedConfiguredPath;
            }
            Path resolved = resolveConfiguredPath(configured);
            cachedConfiguredKey = configured;
            cachedConfiguredPath = resolved;
            return resolved;
        }
        return findAutoDetected();
    }

    /**
     * Resolves a candidate user input for live UI preview: when blank, runs auto-detection
     * (ignoring any currently saved config override); otherwise resolves the typed path.
     */
    public static synchronized Path resolveForPreview(String rawInput) {
        String cleaned = cleanUserInput(rawInput);
        if (cleaned.isEmpty()) {
            return findAutoDetected();
        }
        return resolveConfiguredPath(cleaned);
    }

    /**
     * Strips surrounding whitespace and matching single/double quotes (such as from Windows
     * "Copy as path") without modifying inner characters.
     */
    public static String cleanUserInput(String raw) {
        if (raw == null) {
            return "";
        }
        String trimmed = raw.trim();
        while (trimmed.length() >= 2
                && ((trimmed.startsWith("\"") && trimmed.endsWith("\""))
                || (trimmed.startsWith("'") && trimmed.endsWith("'")))) {
            trimmed = trimmed.substring(1, trimmed.length() - 1).trim();
        }
        return trimmed;
    }

    /**
     * Resolves a user-provided path string to a readable {@code Lossless.dll}.
     * Accepts a direct file path, the {@code Lossless Scaling} folder, a Steam
     * {@code steamapps/common} folder, or a Steam library root folder, with or without quotes.
     */
    public static Path resolveConfiguredPath(String raw) {
        String cleaned = cleanUserInput(raw);
        if (cleaned.isEmpty()) {
            return null;
        }
        Path base;
        try {
            base = Paths.get(cleaned);
        } catch (InvalidPathException exception) {
            return null;
        }
        try {
            if (Files.isRegularFile(base)) {
                return base.toAbsolutePath().normalize();
            }
            if (Files.isDirectory(base)) {
                Path direct = base.resolve(DLL_NAME);
                if (Files.isRegularFile(direct)) {
                    return direct.toAbsolutePath().normalize();
                }
                Path inAppDir = base.resolve(APP_DIR_NAME).resolve(DLL_NAME);
                if (Files.isRegularFile(inAppDir)) {
                    return inAppDir.toAbsolutePath().normalize();
                }
                Path inSteamRoot = base.resolve(RELATIVE_DLL);
                if (Files.isRegularFile(inSteamRoot)) {
                    return inSteamRoot.toAbsolutePath().normalize();
                }
            }
        } catch (RuntimeException exception) {
            return null;
        }
        return null;
    }

    /** Returns the instance-local {@code .minecraft/flowgen} drop folder for {@code Lossless.dll}. */
    public static Path defaultDropFolder() {
        return Paths.get("flowgen").toAbsolutePath().normalize();
    }

    /** Monotonic counter incremented on every {@link #invalidate()} to drive live pipeline reload. */
    public static long generation() {
        return GENERATION.get();
    }

    /** Forgets a cached search result, so a newly installed or moved copy is picked up live. */
    public static synchronized void invalidate() {
        searched = false;
        cached = null;
        cachedConfiguredKey = null;
        cachedConfiguredPath = null;
        GENERATION.incrementAndGet();
    }

    private static Path findAutoDetected() {
        if (!searched) {
            searched = true;
            cached = search();
        }
        return cached;
    }

    private static Path search() {
        Path beside = besideTheGame();
        if (beside != null) {
            return beside;
        }
        for (Path root : steamRoots()) {
            Path direct = root.resolve(RELATIVE_DLL);
            if (Files.isRegularFile(direct)) {
                return direct.toAbsolutePath().normalize();
            }
            for (Path library : libraryFolders(root)) {
                Path candidate = library.resolve(RELATIVE_DLL);
                if (Files.isRegularFile(candidate)) {
                    return candidate.toAbsolutePath().normalize();
                }
            }
        }
        return null;
    }

    /** A copy the player put in the instance directory, which beats anything Steam has. */
    private static Path besideTheGame() {
        for (String relative : GAME_DIR_DLL) {
            try {
                Path candidate = Paths.get(relative).toAbsolutePath().normalize();
                if (Files.isRegularFile(candidate)) {
                    return candidate;
                }
            } catch (RuntimeException exception) {
                // A path the filesystem will not even parse is simply not a candidate.
            }
        }
        return null;
    }

    private static Set<Path> steamRoots() {
        Set<Path> roots = new LinkedHashSet<>();
        addIfDirectory(roots, Paths.get("C:", "Program Files (x86)", "Steam"));
        addIfDirectory(roots, Paths.get("C:", "Program Files", "Steam"));

        String programFilesX86 = System.getenv("ProgramFiles(x86)");
        if (programFilesX86 != null) {
            addIfDirectory(roots, Paths.get(programFilesX86, "Steam"));
        }
        String programFiles = System.getenv("ProgramFiles");
        if (programFiles != null) {
            addIfDirectory(roots, Paths.get(programFiles, "Steam"));
        }

        // Secondary drives usually hold a library rather than the client itself, and both
        // layouts are common enough to be worth probing directly.
        for (char drive = 'A'; drive <= 'Z'; drive++) {
            addIfDirectory(roots, Paths.get(drive + ":", "Steam"));
            addIfDirectory(roots, Paths.get(drive + ":", "SteamLibrary"));
        }
        return roots;
    }

    private static void addIfDirectory(Set<Path> roots, Path path) {
        try {
            if (Files.isDirectory(path)) {
                roots.add(path);
            }
        } catch (RuntimeException exception) {
            // An unreadable or disconnected drive is simply not a candidate.
        }
    }

    private static List<Path> libraryFolders(Path steamRoot) {
        List<Path> folders = new ArrayList<>();
        Path vdf = steamRoot.resolve("steamapps").resolve("libraryfolders.vdf");
        if (!Files.isRegularFile(vdf)) {
            return folders;
        }
        try {
            String content = Files.readString(vdf, StandardCharsets.UTF_8);
            Matcher matcher = VDF_PATH.matcher(content);
            while (matcher.find()) {
                // Paths in the VDF are written with escaped separators.
                String raw = matcher.group(1).replace("\\\\", "\\");
                Path path = Paths.get(raw);
                if (Files.isDirectory(path)) {
                    folders.add(path);
                }
            }
        } catch (IOException | RuntimeException exception) {
            // A malformed library list only costs auto-detection; the user can still set
            // the path by hand.
        }
        return folders;
    }
}
