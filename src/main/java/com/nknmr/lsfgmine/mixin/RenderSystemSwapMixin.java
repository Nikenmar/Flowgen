/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.mixin;

import com.mojang.blaze3d.systems.RenderSystem;
import com.nknmr.lsfgmine.present.Presentation;
import org.lwjgl.glfw.GLFW;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * Stops OpenGL from presenting a frame that Vulkan has already put on screen.
 * <p>
 * Only the buffer swap is removed, and only on frames the mod actually presented.
 * Everything else the frame boundary does — polling events, replaying deferred render
 * calls, clearing the tesselator — still happens, and cancelling the whole method to be rid
 * of one call would take those with it.
 * <p>
 * Asking whether this frame was presented, rather than whether the mod is enabled, is what
 * keeps a skipped or failed frame from turning into a black window: if nothing was
 * presented, the swap goes ahead exactly as it always did.
 */
@Mixin(RenderSystem.class)
public abstract class RenderSystemSwapMixin {
    @Redirect(
            method = "flipFrame",
            at = @At(value = "INVOKE", target = "Lorg/lwjgl/glfw/GLFW;glfwSwapBuffers(J)V"),
            require = 0
    )
    private static void lsfgmine$skipOpenGlSwap(long window) {
        if (!Presentation.consumeFramePresented()) {
            GLFW.glfwSwapBuffers(window);
        }
    }
}
