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

import com.mojang.blaze3d.platform.ScreenManager;
import com.mojang.blaze3d.platform.Window;
import com.mojang.blaze3d.platform.WindowEventHandler;
import com.nknmr.lsfgmine.compat.BorderlessWindow;
import com.nknmr.lsfgmine.present.Presentation;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.ModifyArg;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.function.LongSupplier;

/**
 * Manages built-in borderless fullscreen on {@link Window} and tears presentation down
 * before the window and its OpenGL context are destroyed.
 * <p>
 * Priority 500 runs ahead of external fullscreen mods (default priority 1000) so LSFGMine's
 * native-resolution borderless mode takes precedence whenever enabled, while delegating
 * untouched when {@code borderless_fullscreen=off}.
 * <p>
 * Vsync deliberately has no hook here. Redirecting {@code glfwSwapInterval} would conflict
 * with Sodium Extra; the swapchain reads the option directly each frame instead.
 */
@Mixin(value = Window.class, priority = 500)
public abstract class WindowMixin implements BorderlessWindow.Controller {
    @Shadow @Final private WindowEventHandler eventHandler;
    @Shadow @Final private ScreenManager screenManager;
    @Shadow @Final private long window;
    @Shadow private int windowedX;
    @Shadow private int windowedY;
    @Shadow private int windowedWidth;
    @Shadow private int windowedHeight;
    @Shadow private boolean fullscreen;
    @Shadow private int x;
    @Shadow private int y;
    @Shadow private int width;
    @Shadow private int height;

    @Shadow protected abstract void setMode();
    @Shadow protected abstract void refreshFramebufferSize();

    /**
     * Prevents GLFW from creating an exclusive fullscreen window at boot when
     * {@code options.txt} starts in fullscreen; {@link #setMode()} immediately puts the
     * window into borderless fullscreen instead.
     */
    @ModifyArg(
            method = "<init>",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/neoforged/fml/loading/ImmediateWindowHandler;"
                            + "setupMinecraftWindow("
                            + "Ljava/util/function/IntSupplier;"
                            + "Ljava/util/function/IntSupplier;"
                            + "Ljava/util/function/Supplier;"
                            + "Ljava/util/function/LongSupplier;)J",
                    remap = false
            ),
            index = 3,
            require = 0
    )
    private LongSupplier lsfgmine$suppressExclusiveStartupMonitor(LongSupplier original) {
        return BorderlessWindow.isEnabled() ? () -> 0L : original;
    }

    @Inject(method = "setMode", at = @At("HEAD"), cancellable = true, require = 0)
    private void lsfgmine$applyBorderlessMode(CallbackInfo ci) {
        int[] bounds = {
                this.x, this.y, this.width, this.height,
                this.windowedX, this.windowedY, this.windowedWidth, this.windowedHeight
        };
        BorderlessWindow.Result result = BorderlessWindow.applySetMode(
                this.window, this.fullscreen, this.screenManager, (Window) (Object) this, bounds);
        this.x = bounds[0];
        this.y = bounds[1];
        this.width = bounds[2];
        this.height = bounds[3];
        this.windowedX = bounds[4];
        this.windowedY = bounds[5];
        this.windowedWidth = bounds[6];
        this.windowedHeight = bounds[7];

        if (result == BorderlessWindow.Result.NO_MONITOR) {
            this.fullscreen = false;
            ci.cancel();
        } else if (result == BorderlessWindow.Result.HANDLED) {
            ci.cancel();
        }
    }

    @Override
    public void lsfgmine$reapplyWindowMode() {
        if (!this.fullscreen && !BorderlessWindow.isActive()) {
            return;
        }
        this.setMode();
        this.refreshFramebufferSize();
        if (this.eventHandler != null) {
            this.eventHandler.resizeDisplay();
        }
    }

    @Inject(method = "close", at = @At("HEAD"), require = 0)
    private void lsfgmine$shutdown(CallbackInfo ci) {
        // Still on the render thread with the context current, which both the Vulkan
        // teardown and the OpenGL object deletion need.
        BorderlessWindow.reset();
        Presentation.shutdown();
    }
}
