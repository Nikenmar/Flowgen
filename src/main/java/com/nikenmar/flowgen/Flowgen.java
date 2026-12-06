/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen;

import com.mojang.logging.LogUtils;
import com.nikenmar.flowgen.config.FlowgenPathScreen;
import net.neoforged.api.distmarker.Dist;
import net.neoforged.fml.ModContainer;
import net.neoforged.fml.common.Mod;
import net.neoforged.neoforge.client.gui.IConfigScreenFactory;
import org.slf4j.Logger;

/**
 * Mod entry point.
 * <p>
 * Almost nothing happens here. The presentation takeover has to be in place before the
 * game window exists, which is long before mods are constructed, so it is driven from
 * mixins reading {@link com.nikenmar.flowgen.config.FlowgenConfig} directly. This class
 * registers NeoForge's Mods → Config screen factory so players can configure the optional
 * {@code Lossless.dll} path and open Flowgen settings regardless of which video-settings mod
 * is installed.
 */
@Mod(value = Flowgen.MOD_ID, dist = Dist.CLIENT)
public final class Flowgen {
    public static final String MOD_ID = "flowgen";
    public static final Logger LOGGER = LogUtils.getLogger();

    public Flowgen(ModContainer container) {
        container.registerExtensionPoint(
                IConfigScreenFactory.class,
                (modContainer, parent) -> new FlowgenPathScreen(parent, true)
        );
    }
}
