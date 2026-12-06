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
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Captures the world before the interface is drawn over it, then brackets GUI drawing so
 * {@code mainRenderTarget}'s alpha channel records exact Porter-Duff HUD coverage in-place.
 * <p>
 * This is the single reason the mod exists rather than running Lossless Scaling against the
 * window. Interpolating a frame that already has a crosshair and a hotbar on it drags them
 * along with the scenery behind them, and from outside the game there is no moment at which
 * the world exists without them. Inside, there is exactly one: the render target is bound
 * once between the world and the interface.
 * <p>
 * That bind is also the only anchor in this method that does not depend on how the world
 * was drawn, which is why every shader pack and rendering mod passes through unnoticed.
 */
@Mixin(GameRenderer.class)
public abstract class GameRendererCaptureMixin {
    /**
     * Marks frames where {@code GameRenderer.render} actually entered its render body
     * (past {@code !minecraft.noRender}, which throttling mods such as Dynamic FPS override
     * to skip rendering while keeping the 15 Hz background loop alive).
     */
    @Inject(
            method = "render(Lnet/minecraft/client/DeltaTracker;Z)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/mojang/blaze3d/systems/RenderSystem;viewport(IIII)V",
                    ordinal = 0
            ),
            require = 0
    )
    private void lsfgmine$noteFrameRendered(DeltaTracker deltaTracker, boolean renderLevel, CallbackInfo ci) {
        Presentation.noteFrameRendered();
    }

    @Inject(
            method = "render(Lnet/minecraft/client/DeltaTracker;Z)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lcom/mojang/blaze3d/pipeline/RenderTarget;bindWrite(Z)V",
                    shift = At.Shift.AFTER
            ),
            require = 0
    )
    private void lsfgmine$captureWorld(DeltaTracker deltaTracker, boolean renderLevel, CallbackInfo ci) {
        Presentation.captureWorld();
    }

    @Inject(
            method = "render(Lnet/minecraft/client/DeltaTracker;Z)V",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/client/gui/Gui;render(Lnet/minecraft/client/gui/GuiGraphics;Lnet/minecraft/client/DeltaTracker;)V"
            ),
            require = 0
    )
    private void lsfgmine$beginGuiAlpha(DeltaTracker deltaTracker, boolean renderLevel, CallbackInfo ci) {
        Presentation.beginGuiAlpha();
    }

    @Inject(
            method = "render(Lnet/minecraft/client/DeltaTracker;Z)V",
            at = @At("RETURN"),
            require = 0
    )
    private void lsfgmine$endGuiAlpha(DeltaTracker deltaTracker, boolean renderLevel, CallbackInfo ci) {
        Presentation.endGuiAlpha();
    }
}
