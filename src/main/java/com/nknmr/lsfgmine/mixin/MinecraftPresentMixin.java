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

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.nknmr.lsfgmine.present.Presentation;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * Sends the finished frame to the Vulkan swapchain instead of the default framebuffer.
 * <p>
 * The blit to screen is exactly the moment Minecraft considers a frame complete: the render
 * target has just been unbound and nothing further will draw into it. Taking over here
 * rather than at the buffer swap keeps the frame in the form both the copy and, later, the
 * interpolation need — a texture rather than a presented surface.
 * <p>
 * Everything upstream of this point is untouched, which is the whole compatibility story:
 * how the world got into that render target, and which mods put it there, does not matter.
 * <p>
 * When the mod is not presenting, the original blit is performed instead, so this redirect
 * is transparent rather than merely inert.
 */
@Mixin(Minecraft.class)
public abstract class MinecraftPresentMixin {
    @Redirect(
            method = "runTick",
            at = @At(value = "INVOKE", target = "Lcom/mojang/blaze3d/pipeline/RenderTarget;blitToScreen(II)V"),
            require = 0
    )
    private void lsfgmine$presentThroughVulkan(RenderTarget target, int width, int height) {
        Presentation.ensureStarted();
        Presentation.presentOrBlit(target, width, height);
    }
}
