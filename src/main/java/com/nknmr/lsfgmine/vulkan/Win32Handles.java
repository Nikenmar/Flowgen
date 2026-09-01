/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.vulkan;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;

/**
 * Releases the Win32 handles Vulkan hands out for shared memory and semaphores.
 * <p>
 * Exporting under {@code OPAQUE_WIN32} gives the caller a handle it owns; OpenGL's import
 * duplicates rather than consumes it, so every export has to be closed or the process
 * leaks one kernel handle per shared resource — which a window being dragged turns into a
 * steady leak.
 * <p>
 * {@code CloseHandle} is reached through LWJGL's Kernel32 bindings, which are present in
 * the Windows build but are not part of any API this mod is compiled against. Binding it
 * lazily keeps a missing class from being fatal: leaking a handle is far better than
 * failing to present.
 */
final class Win32Handles {
    private static final MethodHandle CLOSE_HANDLE = bindCloseHandle();

    private Win32Handles() {
    }

    private static MethodHandle bindCloseHandle() {
        try {
            Class<?> kernel32 = Class.forName("org.lwjgl.system.windows.Kernel32");
            return MethodHandles.lookup()
                    .findStatic(kernel32, "CloseHandle", MethodType.methodType(boolean.class, long.class));
        } catch (ReflectiveOperationException | RuntimeException exception) {
            return null;
        }
    }

    static void close(long handle) {
        if (handle == 0L || CLOSE_HANDLE == null) {
            return;
        }
        try {
            boolean ignored = (boolean) CLOSE_HANDLE.invokeExact(handle);
        } catch (Throwable throwable) {
            // Nothing useful to do: the handle stays open for the life of the process.
        }
    }
}
