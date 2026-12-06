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

import org.objectweb.asm.tree.ClassNode;
import org.spongepowered.asm.mixin.extensibility.IMixinConfigPlugin;
import org.spongepowered.asm.mixin.extensibility.IMixinInfo;

import java.util.List;
import java.util.Set;

/**
 * Guards optional mod-integration mixins so Flowgen loads cleanly without warnings on
 * modpacks without Sodium (or with older Sodium versions).
 */
public final class FlowgenMixinPlugin implements IMixinConfigPlugin {
    private static final String SODIUM_OPTION_LIST_CLASS =
            "net/caffeinemc/mods/sodium/client/gui/widgets/OptionListWidget.class";

    @Override
    public void onLoad(String mixinPackage) {
    }

    @Override
    public String getRefMapperConfig() {
        return null;
    }

    @Override
    public boolean shouldApplyMixin(String targetClassName, String mixinClassName) {
        if (mixinClassName.endsWith(".SodiumOptionListMixin")) {
            return FlowgenMixinPlugin.class.getClassLoader()
                    .getResource(SODIUM_OPTION_LIST_CLASS) != null;
        }
        return true;
    }

    @Override
    public void acceptTargets(Set<String> myTargets, Set<String> otherTargets) {
    }

    @Override
    public List<String> getMixins() {
        return null;
    }

    @Override
    public void preApply(
            String targetClassName, ClassNode targetClass, String mixinClassName, IMixinInfo mixinInfo) {
    }

    @Override
    public void postApply(
            String targetClassName, ClassNode targetClass, String mixinClassName, IMixinInfo mixinInfo) {
    }
}
