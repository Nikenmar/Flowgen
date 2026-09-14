/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.config;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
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
 * The instance directory is searched before any of that. A copy dropped next to the game
 * is the one the player meant, it travels with a Modrinth or CurseForge profile the way
 * the rest of the pack does, and it is the only location that answers at all when Steam
 * is not installed - Lossless Scaling itself needs no Steam client to run.
 */
public final class LosslessLocator {
    private static final String RELATIVE_DLL = "steamapps/common/Lossless Scaling/Lossless.dll";
    /**
     * Where to look inside the instance directory, in order.
     * <p>
     * Relative, and deliberately so: Minecraft runs with the instance directory as its
     * working directory, which is the same assumption {@link LsfgConfig} already makes to
     * find {@code config/lsfgmine.properties}. Resolving it through NeoForge instead would
     * mean loading NeoForge classes to answer a question about a file on disk.
     */
    private static final String[] GAME_DIR_DLL = {
            "lsfgmine/Lossless.dll",
            "Lossless.dll"
    };
    private static final Pattern VDF_PATH = Pattern.compile("\"path\"\\s*\"(.*?)\"");

    private static Path cached;
    private static boolean searched;

    private LosslessLocator() {
    }

    /**
     * The configured path when one is set and exists, otherwise the first copy found -
     * the instance directory before Steam - otherwise {@code null}. The search result is
     * cached; the configured path is not, so editing it takes effect without a restart.
     */
    public static Path find() {
        String configured = LsfgConfig.dllPath();
        if (!configured.isEmpty()) {
            Path path = Paths.get(configured);
            return Files.isRegularFile(path) ? path : null;
        }
        if (!searched) {
            searched = true;
            cached = search();
        }
        return cached;
    }

    /** Forgets a cached search result, so a newly installed copy can be picked up. */
    public static void invalidate() {
        searched = false;
        cached = null;
    }

    private static Path search() {
        Path beside = besideTheGame();
        if (beside != null) {
            return beside;
        }
        for (Path root : steamRoots()) {
            Path direct = root.resolve(RELATIVE_DLL);
            if (Files.isRegularFile(direct)) {
                return direct;
            }
            for (Path library : libraryFolders(root)) {
                Path candidate = library.resolve(RELATIVE_DLL);
                if (Files.isRegularFile(candidate)) {
                    return candidate;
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
