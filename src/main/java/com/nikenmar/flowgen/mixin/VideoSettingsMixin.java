/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.mixin;

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.config.FlowgenOptionsScreen;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.OptionsList;
import net.minecraft.client.gui.screens.options.VideoSettingsScreen;
import net.minecraft.network.chat.Component;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Adds the mod's entry to Video Settings, where a player looks for anything that changes
 * how the game is drawn.
 * <p>
 * The list is reached through {@link OptionsSubScreenAccessor} rather than a shadow field,
 * and the whole body is guarded: a settings entry is not worth a crash, and in a large pack
 * this screen is often loaded during startup by menu-customisation mods, so a failure here
 * lands before the player ever sees a menu.
 */
@Mixin(VideoSettingsScreen.class)
public abstract class VideoSettingsMixin {
    @Inject(method = "addOptions", at = @At("TAIL"), require = 0)
    private void flowgen$addEntry(CallbackInfo ci) {
        try {
            OptionsList list = ((OptionsSubScreenAccessor) this).flowgen$optionsList();
            if (list == null) {
                return;
            }
            VideoSettingsScreen screen = (VideoSettingsScreen) (Object) this;
            Button button = Button.builder(
                    Component.translatable("flowgen.options.button"),
                    ignored -> Minecraft.getInstance()
                            .setScreen(new FlowgenOptionsScreen(screen, Minecraft.getInstance().options))
            ).width(150).build();
            list.addSmall(button, null);
        } catch (Throwable throwable) {
            Flowgen.LOGGER.warn("Could not add the Flowgen entry to Video Settings", throwable);
        }
    }
}
