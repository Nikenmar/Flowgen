/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine;

import com.mojang.logging.LogUtils;
import net.neoforged.api.distmarker.Dist;
import net.neoforged.fml.common.Mod;
import org.slf4j.Logger;

/**
 * Mod entry point.
 * <p>
 * Almost nothing happens here. The presentation takeover has to be in place before the
 * game window exists, which is long before mods are constructed, so it is driven from
 * mixins reading {@link com.nknmr.lsfgmine.config.LsfgConfig} directly. This class only
 * exists so NeoForge has something to load and so the options screen can be registered.
 */
@Mod(value = LSFGMine.MOD_ID, dist = Dist.CLIENT)
public final class LSFGMine {
    public static final String MOD_ID = "lsfgmine";
    public static final Logger LOGGER = LogUtils.getLogger();

    public LSFGMine() {
    }
}
