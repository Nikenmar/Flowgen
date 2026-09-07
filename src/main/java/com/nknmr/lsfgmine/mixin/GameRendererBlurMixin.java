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
import net.minecraft.client.renderer.GameRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Notices that the frame was blurred after the world was captured out of it.
 * <p>
 * The composite's whole premise is that the finished frame differs from the captured world
 * by the interface alone. A blur breaks that premise rather than bending it: the post-chain
 * re-filters the colour buffer in place, so every pixel of the finished frame disagrees with
 * the world that was read out of it a moment earlier, and none of the disagreement is
 * something drawn. A low-pass of the world carries the same luminance ratio as a vignette,
 * so the estimate reads it as a tint, alpha stays well short of one, and the reconstruction
 * lays the generated world's sharp moving edges back over the blur.
 * <p>
 * That case is already answered - {@code CompositePass.createOverInterface} keeps the
 * finished frame and reconstructs nothing - but it was selected by asking whether a screen
 * was open, and the blur does not begin and end with the screen. Blur+ animates it, and the
 * fade runs on for about three hundred milliseconds after the screen has gone: measured over
 * one real close of a container, fifty-three frames at two hundred a second. For every one
 * of those frames the picture is blurred and {@code Minecraft.screen} is already null, so the
 * composite goes back to reconstructing and stamps a signed motion residual over a blurred
 * picture. It is only stamped on the generated frames, never on the real one, so it
 * alternates at the presented rate and is seen as a flicker rather than as a smear.
 * <p>
 * {@code processBlurEffect} is the one method every blur path funnels through - vanilla's own
 * menu blur, Blur+ fading either way, and any mod wrapping either of them - so the frame is
 * marked here rather than inferred from anyone's state.
 * <p>
 * Injected at the head, including on the frames where the radius has fallen to zero and the
 * chain does nothing. Marking one of those costs that frame its interpolation and nothing
 * else; failing to mark a frame that really was blurred is the visible defect. The cheap
 * mistake is the one worth making.
 */
@Mixin(GameRenderer.class)
public abstract class GameRendererBlurMixin {
    @Inject(
            method = "processBlurEffect(F)V",
            at = @At("HEAD"),
            require = 0
    )
    private void lsfgmine$noteBlur(float partialTick, CallbackInfo ci) {
        Presentation.noteBlurDrawn();
    }
}
