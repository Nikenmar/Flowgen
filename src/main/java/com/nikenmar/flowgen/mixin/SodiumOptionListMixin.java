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

import com.nikenmar.flowgen.compat.sodium.SodiumConfigPage;
import net.caffeinemc.mods.sodium.client.config.ConfigManager;
import net.caffeinemc.mods.sodium.client.config.structure.Option;
import net.caffeinemc.mods.sodium.client.config.structure.OptionGroup;
import net.caffeinemc.mods.sodium.client.gui.options.control.AbstractOptionList;
import net.caffeinemc.mods.sodium.client.gui.widgets.OptionListWidget;
import net.caffeinemc.mods.sodium.client.util.Dim2i;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.screens.Screen;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;

/**
 * Dynamically hides Flowgen's {@code Configure path!} button in Sodium 0.8 whenever it is
 * not needed (i.e. when MCFlow is selected or when {@code Lossless.dll} is already found),
 * and rebuilds the option list in place (preserving scroll offset) the moment the player
 * toggles between backends.
 * <p>
 * Applied only when Sodium 0.8's {@link OptionListWidget} is present on the classpath; see
 * {@link FlowgenMixinPlugin}.
 */
@Mixin(value = OptionListWidget.class, remap = false)
public abstract class SodiumOptionListMixin extends AbstractOptionList {
    @Unique
    private boolean flowgen$pathVisibleKnown;

    @Unique
    private boolean flowgen$lastPathVisible;

    protected SodiumOptionListMixin(Dim2i dim) {
        super(dim);
    }

    @Shadow
    public abstract void rebuild(Screen screen);

    @Unique
    private static Option flowgen$pathOption() {
        return ConfigManager.CONFIG != null
                ? ConfigManager.CONFIG.getOption(SodiumConfigPage.CONFIGURE_LSFG_PATH_ID)
                : null;
    }

    @Unique
    private static boolean flowgen$isConfigurePathVisible() {
        Option option = flowgen$pathOption();
        return option != null && option.isEnabled();
    }

    @Redirect(
            method = "renderAllPages",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/caffeinemc/mods/sodium/client/config/structure/OptionGroup;options()Ljava/util/List;"
            ),
            require = 0
    )
    private List<Option> flowgen$hideConfigurePathWhenInactive(OptionGroup group) {
        List<Option> options = group.options();
        Option pathOption = flowgen$pathOption();
        if (pathOption == null || pathOption.isEnabled() || !options.contains(pathOption)) {
            return options;
        }
        List<Option> filtered = new ArrayList<>(options.size() - 1);
        for (Option option : options) {
            if (option != pathOption) {
                filtered.add(option);
            }
        }
        return filtered;
    }

    @Redirect(
            method = "renderFilteredOptions",
            at = @At(
                    value = "INVOKE",
                    target = "Ljava/util/List;iterator()Ljava/util/Iterator;"
            ),
            require = 0
    )
    private Iterator<Option.OptionNameSource> flowgen$hideConfigurePathInSearch(
            List<Option.OptionNameSource> filteredOptions) {
        Option pathOption = flowgen$pathOption();
        if (pathOption == null || pathOption.isEnabled()) {
            return filteredOptions.iterator();
        }
        List<Option.OptionNameSource> visible = new ArrayList<>(filteredOptions.size());
        for (Option.OptionNameSource source : filteredOptions) {
            if (source.getOption() != pathOption) {
                visible.add(source);
            }
        }
        return visible.iterator();
    }

    @Inject(method = "rebuild", at = @At("TAIL"), require = 0)
    private void flowgen$recordPathVisibility(Screen screen, CallbackInfo ci) {
        flowgen$lastPathVisible = flowgen$isConfigurePathVisible();
        flowgen$pathVisibleKnown = true;
    }

    @Inject(method = "render", at = @At("HEAD"), require = 0)
    private void flowgen$syncPathRowVisibility(
            GuiGraphics graphics, int mouseX, int mouseY, float delta, CallbackInfo ci) {
        boolean visible = flowgen$isConfigurePathVisible();
        if (!flowgen$pathVisibleKnown) {
            flowgen$lastPathVisible = visible;
            flowgen$pathVisibleKnown = true;
            return;
        }
        if (visible == flowgen$lastPathVisible) {
            return;
        }
        flowgen$lastPathVisible = visible;
        int scroll = this.scrollbar != null ? this.scrollbar.getScrollAmount() : 0;
        Screen current = Minecraft.getInstance().screen;
        if (current != null) {
            this.rebuild(current);
            if (this.scrollbar != null && scroll > 0) {
                this.scrollbar.scrollTo(scroll);
            }
        }
    }
}
