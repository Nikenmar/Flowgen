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

import com.mojang.blaze3d.platform.Window;
import com.nknmr.lsfgmine.present.Presentation;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Tears the takeover down before the window and its context go away.
 * <p>
 * Vsync deliberately has no hook here. Redirecting {@code glfwSwapInterval} would be the
 * obvious way to route the setting to the swapchain, but that call is popular — Sodium
 * Extra redirects it for adaptive sync — and two redirects on one instruction cannot
 * coexist. The swapchain reads the option directly each frame instead, which conflicts
 * with nobody.
 */
@Mixin(Window.class)
public abstract class WindowMixin {
    @Inject(method = "close", at = @At("HEAD"))
    private void lsfgmine$shutdown(CallbackInfo ci) {
        // Still on the render thread with the context current, which both the Vulkan
        // teardown and the OpenGL object deletion need.
        Presentation.shutdown();
    }
}
