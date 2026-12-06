/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.compat.sodium;

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.backend.BackendAvailability;
import com.nknmr.lsfgmine.backend.BackendRegistry;
import com.nknmr.lsfgmine.backend.FrameGeneratorBackend;
import com.nknmr.lsfgmine.compat.BorderlessWindow;
import com.nknmr.lsfgmine.config.LsfgConfig;
import com.nknmr.lsfgmine.present.Presentation;
import net.caffeinemc.mods.sodium.api.config.ConfigEntryPoint;
import net.caffeinemc.mods.sodium.api.config.option.OptionImpact;
import net.caffeinemc.mods.sodium.api.config.option.Range;
import net.caffeinemc.mods.sodium.api.config.structure.ConfigBuilder;
import net.caffeinemc.mods.sodium.api.config.structure.OptionGroupBuilder;
import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.ResourceLocation;

/**
 * The mod's page in Sodium's video settings.
 * <p>
 * Sodium replaces the vanilla video settings screen entirely, so a mod that only adds itself
 * to the vanilla one is invisible in any pack that ships Sodium — which is most of them.
 * This registers a page in the sidebar alongside Iris, Voxy and the rest.
 * <p>
 * Sodium is strict about what an option must carry: a name, a tooltip, a binding, a default
 * value and a storage handler, plus a range and a formatter for numeric ones. A missing
 * piece is a hard failure during registration, so every option below sets all of them.
 * <p>
 * Found by Sodium through {@code sodium:config_api_user} in the mod's metadata, so nothing
 * here is loaded when Sodium is absent and no dependency on it is declared. The vanilla
 * screen entry stays in place for packs without it.
 */
public final class SodiumConfigPage implements ConfigEntryPoint {
    private static ResourceLocation id(String path) {
        return ResourceLocation.fromNamespaceAndPath(LSFGMine.MOD_ID, path);
    }

    @Override
    public void registerConfigLate(ConfigBuilder builder) {
        try {
            builder.registerOwnModOptions()
                    // Sodium's sidebar draws its own icon and knows nothing of logoFile in
                    // the mod's metadata, which is the NeoForge mod list's business and a
                    // different screen entirely. The path is a texture, so it lives under
                    // assets rather than at the root of the jar; the metadata points at the
                    // same file so there is only one of it.
                    //
                    // Non-tinted, because the tinted form is drawn as a monochrome mask in
                    // the page's theme colour and this image is the point rather than a
                    // glyph. Sodium scales it - its own is 128 square and drawn small - so
                    // 256 costs nothing.
                    .setNonTintedIcon(id("textures/gui/icon.png"))
                    .addPage(builder.createOptionPage()
                            .setName(Component.translatable("lsfgmine.options.title"))
                            .addOptionGroup(statusGroup(builder))
                            .addOptionGroup(generationGroup(builder))
                            .addOptionGroup(presentationGroup(builder)));
        } catch (Throwable throwable) {
            // Sodium turns anything thrown here into a crash report. A settings page is not
            // worth that, and this is the part of the mod most exposed to a Sodium beta
            // changing under it.
            LSFGMine.LOGGER.error("Could not register the LSFGMine page in Sodium's settings", throwable);
        }
    }

    /** Single-element enum backing read-only live status rows in Sodium's config UI. */
    private enum StatusAnchor {
        LIVE
    }

    /** Selectable frame-generation backends exposed in Sodium's config UI. */
    private enum BackendChoice {
        LSFG("lsfg"),
        MCFLOW("mcflow");

        private final String id;

        BackendChoice(String id) {
            this.id = id;
        }

        String id() {
            return id;
        }

        static BackendChoice fromId(String id) {
            for (BackendChoice choice : values()) {
                if (choice.id.equalsIgnoreCase(id)) {
                    return choice;
                }
            }
            return LSFG;
        }
    }

    private static OptionGroupBuilder statusGroup(ConfigBuilder builder) {
        return builder.createOptionGroup()
                .setName(Component.translatable("lsfgmine.options.group.status"))
                .addOption(builder.createEnumOption(id("status"), StatusAnchor.class)
                        .setName(Component.translatable("lsfgmine.options.status"))
                        .setTooltip(ignored -> liveStatusTooltip())
                        .setElementNameProvider(ignored -> liveStatusLabel())
                        .setDefaultValue(StatusAnchor.LIVE)
                        .setBinding(ignored -> {}, () -> StatusAnchor.LIVE)
                        .setStorageHandler(() -> {})
                        .setEnabled(false)
                        .setControlHiddenWhenDisabled(false));
    }

    private static Component liveStatusLabel() {
        if (Presentation.unavailableReason() != null) {
            return Component.translatable("lsfgmine.options.status.unavailable")
                    .withStyle(ChatFormatting.RED);
        }
        String environment = Presentation.environmentReason();
        if (environment != null && !Presentation.environmentIsWarning()) {
            return Component.translatable("lsfgmine.options.status.stood_down")
                    .withStyle(ChatFormatting.GOLD);
        }
        BackendAvailability availability = BackendRegistry.active().checkAvailability();
        if (!availability.available()) {
            return Component.translatable("lsfgmine.options.status.missing")
                    .withStyle(ChatFormatting.RED);
        }
        if (environment != null && Presentation.environmentIsWarning()) {
            return Component.translatable("lsfgmine.options.status.warning")
                    .withStyle(ChatFormatting.YELLOW);
        }
        if (Presentation.isGenerating()) {
            return Component.translatable("lsfgmine.options.status.generating")
                    .withStyle(ChatFormatting.GREEN);
        }
        if (LsfgConfig.enabled()) {
            return Component.translatable("lsfgmine.options.status.ready")
                    .withStyle(ChatFormatting.GREEN);
        }
        return Component.translatable("lsfgmine.options.status.off")
                .withStyle(ChatFormatting.GRAY);
    }

    private static Component liveStatusTooltip() {
        String unavailable = Presentation.unavailableReason();
        if (unavailable != null) {
            return Component.translatable("lsfgmine.options.unavailable", unavailable);
        }
        String environment = Presentation.environmentReason();
        if (environment != null) {
            return Component.translatable(
                    Presentation.environmentIsWarning()
                            ? "lsfgmine.options.unverified"
                            : "lsfgmine.options.stood_down",
                    environment);
        }
        FrameGeneratorBackend backend = BackendRegistry.active();
        BackendAvailability availability = backend.checkAvailability();
        if (!availability.available()) {
            return Component.translatable(
                    "lsfgmine.options.backend.tooltip_missing",
                    backend.displayName(),
                    availability.detail());
        }
        return Component.translatable(
                "lsfgmine.options.status.ready_detail",
                backend.displayName(),
                availability.detail());
    }

    private static Component backendChoiceTooltip(BackendChoice choice) {
        FrameGeneratorBackend backend = BackendRegistry.global().resolve(choice.id());
        BackendAvailability availability = backend.checkAvailability();
        if (!availability.available()) {
            return Component.translatable(
                    "lsfgmine.options.backend.tooltip_missing",
                    backend.displayName(),
                    availability.detail());
        }
        return Component.translatable(
                "lsfgmine.options.backend.tooltip",
                backend.displayName(),
                availability.detail());
    }

    private static Component backendChoiceLabel(BackendChoice choice) {
        FrameGeneratorBackend backend = BackendRegistry.global().resolve(choice.id());
        return Component.literal(backend.shortName());
    }

    private static OptionGroupBuilder generationGroup(ConfigBuilder builder) {
        return builder.createOptionGroup()
                .setName(Component.translatable("lsfgmine.options.group"))
                .addOption(builder.createBooleanOption(id("enabled"))
                        .setName(Component.translatable("lsfgmine.options.enabled"))
                        .setTooltip(Component.translatable("lsfgmine.options.enabled.tooltip"))
                        .setImpact(OptionImpact.VARIES)
                        .setDefaultValue(false)
                        .setBinding(
                                value -> {
                                    LsfgConfig.setEnabled(value);
                                    // Applied here rather than on the next frame, so the
                                    // swapchain exists — or is gone — before the screen
                                    // redraws behind this option.
                                    Presentation.setEnabled(value);
                                },
                                LsfgConfig::enabled
                        )
                        .setStorageHandler(LsfgConfig::save))
                .addOption(builder.createEnumOption(id("backend"), BackendChoice.class)
                        .setName(Component.translatable("lsfgmine.options.backend"))
                        .setTooltip(SodiumConfigPage::backendChoiceTooltip)
                        .setElementNameProvider(SodiumConfigPage::backendChoiceLabel)
                        .setImpact(OptionImpact.VARIES)
                        .setDefaultValue(BackendChoice.LSFG)
                        .setBinding(
                                choice -> {
                                    LsfgConfig.setBackend(choice.id());
                                    Presentation.setEnabled(LsfgConfig.enabled());
                                },
                                () -> BackendChoice.fromId(LsfgConfig.backend())
                        )
                        .setStorageHandler(LsfgConfig::save))
                .addOption(builder.createIntegerOption(id("multiplier"))
                        .setName(Component.translatable("lsfgmine.options.multiplier"))
                        .setTooltip(Component.translatable("lsfgmine.options.multiplier.tooltip"))
                        .setRange(new Range(LsfgConfig.MIN_MULTIPLIER, LsfgConfig.MAX_MULTIPLIER, 1))
                        .setValueFormatter(value -> Component.literal(value + "x"))
                        .setDefaultValue(2)
                        .setBinding(LsfgConfig::setMultiplier, LsfgConfig::multiplier)
                        .setStorageHandler(LsfgConfig::save))
                .addOption(builder.createIntegerOption(id("flow_scale"))
                        .setName(Component.translatable("lsfgmine.options.flow_scale"))
                        .setTooltip(Component.translatable("lsfgmine.options.flow_scale.tooltip"))
                        // Whole percent, because the control is integral; the stored value
                        // stays the fraction the interpolation wants.
                        .setRange(new Range(
                                percent(LsfgConfig.MIN_FLOW_SCALE),
                                percent(LsfgConfig.MAX_FLOW_SCALE),
                                5
                        ))
                        .setValueFormatter(value -> Component.literal(value + "%"))
                        .setDefaultValue(percent(LsfgConfig.DEFAULT_FLOW_SCALE))
                        .setBinding(
                                value -> LsfgConfig.setFlowScale(value / 100.0D),
                                () -> percent(LsfgConfig.flowScale())
                        )
                        .setStorageHandler(LsfgConfig::save))
                .addOption(builder.createBooleanOption(id("performance"))
                        .setName(Component.translatable("lsfgmine.options.performance"))
                        .setTooltip(Component.translatable("lsfgmine.options.performance.tooltip"))
                        .setImpact(OptionImpact.LOW)
                        .setDefaultValue(false)
                        .setBinding(LsfgConfig::setPerformance, LsfgConfig::performance)
                        .setStorageHandler(LsfgConfig::save))
                // A percentage, because it is a taste control and there is no right value.
                .addOption(builder.createIntegerOption(id("skew"))
                        .setName(Component.translatable("lsfgmine.options.skew"))
                        .setTooltip(Component.translatable("lsfgmine.options.skew.tooltip"))
                        .setRange(new Range(0, 100, 5))
                        .setValueFormatter(value -> Component.literal(value + "%"))
                        .setDefaultValue(0)
                        .setBinding(
                                value -> LsfgConfig.setInterpolationSkew(value / 100.0),
                                () -> percent(LsfgConfig.interpolationSkew())
                        )
                        .setStorageHandler(LsfgConfig::save));
    }

    private static OptionGroupBuilder presentationGroup(ConfigBuilder builder) {
        return builder.createOptionGroup()
                .setName(Component.translatable("lsfgmine.options.group.presentation"))
                .addOption(builder.createBooleanOption(id("display_sync"))
                        .setName(Component.translatable("lsfgmine.options.display_sync"))
                        .setTooltip(Component.translatable("lsfgmine.options.display_sync.tooltip"))
                        .setDefaultValue(false)
                        .setBinding(LsfgConfig::setDisplaySync, LsfgConfig::displaySync)
                        .setStorageHandler(LsfgConfig::save))
                .addOption(builder.createIntegerOption(id("low_latency"))
                        .setName(Component.translatable("lsfgmine.options.low_latency"))
                        .setTooltip(Component.translatable("lsfgmine.options.low_latency.tooltip"))
                        .setRange(new Range(0, LOW_LATENCY_MODES.length - 1, 1))
                        .setValueFormatter(value -> Component.translatable(
                                "lsfgmine.options.low_latency." + LOW_LATENCY_MODES[value]))
                        .setDefaultValue(0)
                        .setBinding(
                                value -> LsfgConfig.setLowLatency(LOW_LATENCY_MODES[value]),
                                () -> indexOfLowLatency(LsfgConfig.lowLatency())
                        )
                        .setStorageHandler(LsfgConfig::save))
                .addOption(builder.createIntegerOption(id("borderless_fullscreen"))
                        .setName(Component.translatable("lsfgmine.options.borderless"))
                        .setTooltip(Component.translatable("lsfgmine.options.borderless.tooltip"))
                        .setRange(new Range(0, BORDERLESS_MODES.length - 1, 1))
                        .setValueFormatter(value -> Component.translatable(
                                "lsfgmine.options.borderless." + BORDERLESS_MODES[value]))
                        .setDefaultValue(0)
                        .setBinding(
                                value -> {
                                    LsfgConfig.setBorderlessFullscreen(BORDERLESS_MODES[value]);
                                    BorderlessWindow.reapplyCurrentWindow();
                                },
                                () -> indexOfBorderless(LsfgConfig.borderlessFullscreen())
                        )
                        .setStorageHandler(LsfgConfig::save));
    }

    // HDR is not offered here. The sixteen-bit path exists and has never been run on a
    // display that would show it, so a toggle for it is an invitation to find out the hard
    // way. It stays readable from the properties file for whoever wants to try.

    /** In the order the slider walks them. */
    private static final String[] LOW_LATENCY_MODES = {"off", "on", "boost"};
    private static final String[] BORDERLESS_MODES = {"on", "compat", "off"};

    private static int indexOfLowLatency(String mode) {
        for (int i = 0; i < LOW_LATENCY_MODES.length; i++) {
            if (LOW_LATENCY_MODES[i].equals(mode)) {
                return i;
            }
        }
        return 0;
    }

    private static int indexOfBorderless(String mode) {
        for (int i = 0; i < BORDERLESS_MODES.length; i++) {
            if (BORDERLESS_MODES[i].equals(mode)) {
                return i;
            }
        }
        return 0;
    }

    private static int percent(double fraction) {
        return (int) Math.round(fraction * 100.0D);
    }
}
