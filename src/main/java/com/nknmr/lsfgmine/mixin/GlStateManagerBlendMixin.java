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

import com.mojang.blaze3d.platform.GlStateManager;
import com.nknmr.lsfgmine.present.Presentation;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL14;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Tracks exact Porter-Duff HUD alpha coverage in-place inside Minecraft's main
 * {@code GL_RGBA8} framebuffer during GUI rendering without changing RGB blending.
 * <p>
 * RGB stays untouched — including the vanilla inverse crosshair ({@code ONE_MINUS_DST_COLOR})
 * and multiplicative vignette ({@code ZERO, ONE_MINUS_SRC_COLOR}) — while the alpha channel,
 * cleared to {@code 0} right before {@code Gui.render}, accumulates
 * {@code a' = src.a + (1 - src.a) * dst.a} for standard HUD draws, stamps the sentinel
 * {@code 1/255} on inverse-blended crosshair draws (so {@code CompositePass} dynamically
 * computes {@code 1 - generatedWorld} on generated frames), and leaves vignette/additive
 * passes out of the HUD coverage mask ({@code ZERO, ONE}).
 */
@Mixin(GlStateManager.class)
public abstract class GlStateManagerBlendMixin {
    @Unique
    private static final float LSFGMINE_CROSSHAIR_SENTINEL = 1.0f / 255.0f;

    @Unique
    private static boolean lsfgmine$rewritingBlend;

    @Inject(method = "_blendFunc(II)V", at = @At("HEAD"), cancellable = true, require = 0)
    private static void lsfgmine$trackGuiAlphaSimple(int srcFactor, int dstFactor, CallbackInfo ci) {
        if (lsfgmine$rewritingBlend || !Presentation.isGuiAlphaActive()) {
            return;
        }
        int alphaSrc;
        int alphaDst;
        if (srcFactor == GL11.GL_ONE_MINUS_DST_COLOR && dstFactor == GL11.GL_ONE_MINUS_SRC_COLOR) {
            GL14.glBlendColor(0.0f, 0.0f, 0.0f, LSFGMINE_CROSSHAIR_SENTINEL);
            alphaSrc = GL14.GL_CONSTANT_ALPHA;
            alphaDst = GL11.GL_ONE_MINUS_SRC_ALPHA;
        } else if ((srcFactor == GL11.GL_ZERO && dstFactor == GL11.GL_ONE_MINUS_SRC_COLOR)
                || dstFactor == GL11.GL_ONE) {
            // Multiplicative vignette and additive glows preserve existing HUD coverage.
            alphaSrc = GL11.GL_ZERO;
            alphaDst = GL11.GL_ONE;
        } else if (srcFactor == GL11.GL_SRC_ALPHA && dstFactor == GL11.GL_ONE_MINUS_SRC_ALPHA) {
            alphaSrc = GL11.GL_ONE;
            alphaDst = GL11.GL_ONE_MINUS_SRC_ALPHA;
        } else {
            return;
        }
        lsfgmine$rewritingBlend = true;
        try {
            GlStateManager._blendFuncSeparate(srcFactor, dstFactor, alphaSrc, alphaDst);
        } finally {
            lsfgmine$rewritingBlend = false;
        }
        ci.cancel();
    }

    @Inject(method = "_blendFuncSeparate(IIII)V", at = @At("HEAD"), cancellable = true, require = 0)
    private static void lsfgmine$trackGuiAlphaSeparate(
            int srcRgb, int dstRgb, int srcAlpha, int dstAlpha, CallbackInfo ci
    ) {
        if (lsfgmine$rewritingBlend || !Presentation.isGuiAlphaActive()) {
            return;
        }
        int newAlphaSrc;
        int newAlphaDst;
        if (srcRgb == GL11.GL_ONE_MINUS_DST_COLOR && dstRgb == GL11.GL_ONE_MINUS_SRC_COLOR) {
            // Vanilla inverse crosshair: keep RGB untouched and tag drawn pixels with the
            // 1/255 alpha sentinel so CompositePass inverts each generated frame dynamically.
            if (srcAlpha == GL14.GL_CONSTANT_ALPHA && dstAlpha == GL11.GL_ONE_MINUS_SRC_ALPHA) {
                return;
            }
            GL14.glBlendColor(0.0f, 0.0f, 0.0f, LSFGMINE_CROSSHAIR_SENTINEL);
            newAlphaSrc = GL14.GL_CONSTANT_ALPHA;
            newAlphaDst = GL11.GL_ONE_MINUS_SRC_ALPHA;
        } else if ((srcRgb == GL11.GL_ZERO && dstRgb == GL11.GL_ONE_MINUS_SRC_COLOR)
                || dstRgb == GL11.GL_ONE) {
            // Vignette multiply and additive glint/nausea overlays must not mark the screen
            // as opaque HUD in the alpha channel.
            if (srcAlpha == GL11.GL_ZERO && dstAlpha == GL11.GL_ONE) {
                return;
            }
            newAlphaSrc = GL11.GL_ZERO;
            newAlphaDst = GL11.GL_ONE;
        } else if ((srcAlpha == GL11.GL_ONE && dstAlpha == GL11.GL_ZERO)
                || (srcRgb == GL11.GL_SRC_ALPHA && dstRgb == GL11.GL_ONE_MINUS_SRC_ALPHA
                        && srcAlpha == GL11.GL_SRC_ALPHA
                        && dstAlpha == GL11.GL_ONE_MINUS_SRC_ALPHA)) {
            // Vanilla defaultBlendFunc() passes (ONE, ZERO) for alpha; rewriting only the
            // alpha factors yields exact Porter-Duff coverage without altering RGB blending.
            newAlphaSrc = GL11.GL_ONE;
            newAlphaDst = GL11.GL_ONE_MINUS_SRC_ALPHA;
        } else {
            return;
        }
        lsfgmine$rewritingBlend = true;
        try {
            GlStateManager._blendFuncSeparate(srcRgb, dstRgb, newAlphaSrc, newAlphaDst);
        } finally {
            lsfgmine$rewritingBlend = false;
        }
        ci.cancel();
    }
}
