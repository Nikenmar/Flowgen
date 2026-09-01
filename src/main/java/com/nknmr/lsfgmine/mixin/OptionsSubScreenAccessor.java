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

import net.minecraft.client.gui.components.OptionsList;
import net.minecraft.client.gui.screens.options.OptionsSubScreen;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/**
 * Reaches the scrollable option list every options page owns.
 * <p>
 * The field lives on {@code OptionsSubScreen} rather than on the page being extended, and
 * a {@code @Shadow} declared against a subclass cannot see an inherited field — it fails at
 * mixin-apply time, which no {@code require} setting makes survivable. Accessing it through
 * the class that actually declares it is both correct and the only form that cannot bring
 * the game down.
 */
@Mixin(OptionsSubScreen.class)
public interface OptionsSubScreenAccessor {
    @Accessor("list")
    OptionsList lsfgmine$optionsList();
}
