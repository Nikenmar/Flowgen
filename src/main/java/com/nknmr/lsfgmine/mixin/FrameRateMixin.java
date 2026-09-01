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
import org.objectweb.asm.Opcodes;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * Separates frames drawn from frames shown in the debug overlay.
 * <p>
 * Minecraft counts the frames it rendered, which stops being the number on screen as soon
 * as interpolation is on. The line is rewritten where it is assembled rather than where it
 * is displayed, so every reader of it agrees.
 */
@Mixin(Minecraft.class)
public abstract class FrameRateMixin {
    @Redirect(
            method = "runTick",
            at = @At(
                    value = "FIELD",
                    target = "Lnet/minecraft/client/Minecraft;fpsString:Ljava/lang/String;",
                    opcode = Opcodes.PUTFIELD
            ),
            require = 0
    )
    private void lsfgmine$reportPresentedFrames(Minecraft minecraft, String value) {
        minecraft.fpsString = Presentation.decorateFrameRate(value);
    }
}
