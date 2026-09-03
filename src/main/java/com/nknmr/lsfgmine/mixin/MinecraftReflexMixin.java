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

import com.nknmr.lsfgmine.present.Presentation;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Opens and closes a rendered frame for NVIDIA Reflex.
 * <p>
 * Reflex works by holding this thread back at the top of the frame until the GPU is
 * actually ready for it. That is the whole mechanism and it is why the wait belongs
 * <em>here</em>, at the head of {@code runTick}, before the game samples input: the input
 * that reaches the world is then read after the wait rather than before it, and is that
 * much fresher by the time it is drawn. Sleeping anywhere later would cost the same time
 * and buy nothing.
 * <p>
 * The frame's id is taken here too and carried unchanged all the way to its present, so the
 * markers and the present describe one frame rather than an average of several.
 * <p>
 * Silent when Reflex is off, unavailable, or the driver is not NVIDIA. Nothing else in the
 * frame depends on any of this happening.
 */
@Mixin(Minecraft.class)
public abstract class MinecraftReflexMixin {
    @Inject(method = "runTick", at = @At("HEAD"), require = 0)
    private void lsfgmine$reflexFrameStart(boolean renderLevel, CallbackInfo ci) {
        Presentation.reflexFrameStart();
    }

    /**
     * The end of simulation and the start of submitting its rendering.
     * <p>
     * Minecraft has no seam between the two - it stops updating and starts drawing - so the
     * pair is raised together at the point the tick loop hands over to rendering.
     */
    @Inject(
            method = "runTick",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/renderer/GameRenderer;render(Lnet/minecraft/client/DeltaTracker;Z)V"
            ),
            require = 0
    )
    private void lsfgmine$reflexSimulationEnd(boolean renderLevel, CallbackInfo ci) {
        Presentation.reflexRenderStart();
    }

    /**
     * Closes the frame, whatever became of it.
     * <p>
     * The driver builds its latency model out of paired markers and holds the render thread
     * against a frame it believes is still submitting. Closing the pair where the capture is
     * handed to Vulkan only closes it for the frames that went that way - and this mod
     * returns frames to OpenGL routinely, when the worker is busy, when nothing is being
     * generated, when a screen is open. Every one of those left the pair open.
     * <p>
     * Here it closes for all of them, because the tick ends whichever path the frame took.
     */
    @Inject(method = "runTick", at = @At("RETURN"), require = 0)
    private void lsfgmine$reflexFrameEnd(boolean renderLevel, CallbackInfo ci) {
        Presentation.reflexFrameEnd();
    }
}
