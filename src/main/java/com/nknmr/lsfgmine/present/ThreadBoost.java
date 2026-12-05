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
import org.lwjgl.system.JNI;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.system.Platform;
import org.lwjgl.system.windows.WindowsLibrary;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;

/**
 * Elevates the calling thread's OS scheduling priority and registers it with the Windows
 * Multimedia Class Scheduler Service ({@code MMCSS "Games"}) so background chunk meshing
 * and JVM GC threads cannot preempt present-deadline wakeups.
 */
final class ThreadBoost implements AutoCloseable {
    private static volatile boolean avrtProbed;
    private static volatile long fnAvSetMmThreadCharacteristicsW;
    private static volatile long fnAvRevertMmThreadCharacteristics;
    @SuppressWarnings("unused") // Kept alive for the lifetime of the JVM so avrt.dll stays loaded
    private static WindowsLibrary avrtLibrary;

    private long mmcssHandle;

    private ThreadBoost(long mmcssHandle) {
        this.mmcssHandle = mmcssHandle;
    }

    static ThreadBoost enterCurrentThread() {
        try {
            Thread.currentThread().setPriority(Thread.MAX_PRIORITY);
        } catch (Throwable ignored) {
        }
        long handle = 0L;
        if (Platform.get() == Platform.WINDOWS) {
            ensureAvrtLoaded();
            long fnSet = fnAvSetMmThreadCharacteristicsW;
            if (fnSet != 0L) {
                try (MemoryStack stack = MemoryStack.stackPush()) {
                    ByteBuffer taskName = stack.UTF16("Games", true);
                    IntBuffer taskIndex = stack.callocInt(1);
                    handle = JNI.callPPP(
                            MemoryUtil.memAddress(taskName),
                            MemoryUtil.memAddress(taskIndex),
                            fnSet);
                    if (handle != 0L) {
                        LSFGMine.LOGGER.info(
                                "Present thread registered with Windows MMCSS (Games, taskIndex={})",
                                taskIndex.get(0));
                    }
                } catch (Throwable throwable) {
                    LSFGMine.LOGGER.debug("Could not register MMCSS task for present thread", throwable);
                }
            }
        }
        return new ThreadBoost(handle);
    }

    private static synchronized void ensureAvrtLoaded() {
        if (avrtProbed) {
            return;
        }
        avrtProbed = true;
        try {
            avrtLibrary = new WindowsLibrary("avrt.dll");
            fnAvSetMmThreadCharacteristicsW =
                    avrtLibrary.getFunctionAddress("AvSetMmThreadCharacteristicsW");
            fnAvRevertMmThreadCharacteristics =
                    avrtLibrary.getFunctionAddress("AvRevertMmThreadCharacteristics");
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.debug("Windows avrt.dll (MMCSS) unavailable", throwable);
        }
    }

    @Override
    public void close() {
        long handle = mmcssHandle;
        mmcssHandle = 0L;
        long fnRevert = fnAvRevertMmThreadCharacteristics;
        if (handle != 0L && fnRevert != 0L) {
            try {
                JNI.callPI(handle, fnRevert);
            } catch (Throwable ignored) {
            }
        }
    }
}
