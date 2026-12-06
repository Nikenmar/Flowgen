/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.config;

import com.nknmr.lsfgmine.backend.BackendAvailability;
import com.nknmr.lsfgmine.backend.BackendRegistry;
import com.nknmr.lsfgmine.backend.FrameGeneratorBackend;
import com.nknmr.lsfgmine.compat.BorderlessWindow;
import com.nknmr.lsfgmine.present.Presentation;
import net.minecraft.ChatFormatting;
import net.minecraft.client.OptionInstance;
import net.minecraft.client.Options;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.OptionsSubScreen;
import net.minecraft.network.chat.Component;

/**
 * The mod's settings, as a standard Minecraft options page reached from Video Settings.
 * <p>
 * Every control takes effect on the frame it is changed, the way render distance does.
 * Turning frame generation on builds the Vulkan swapchain there and then; turning it off
 * tears it down and hands presentation back. Nothing waits for the screen to close and
 * nothing waits for a restart.
 */
public final class LsfgOptionsScreen extends OptionsSubScreen {
    private static final Component TITLE = Component.translatable("lsfgmine.options.title");

    public LsfgOptionsScreen(Screen lastScreen, Options options) {
        super(lastScreen, options, TITLE);
    }

    @Override
    protected void addOptions() {
        if (this.list == null) {
            return;
        }
        this.list.addSmall(enabledOption(), backendOption());
        this.list.addSmall(multiplierOption(), flowScaleOption());
        // HDR is deliberately absent. The sixteen-bit path exists and has never run on a
        // display that would show it, so offering a switch for it is an invitation to find
        // out the hard way; it stays readable from the properties file for whoever wants to.
        this.list.addSmall(performanceOption(), skewOption());
        this.list.addSmall(lowLatencyOption(), displaySyncOption());
        this.list.addBig(borderlessOption());
    }

    private static OptionInstance<String> backendOption() {
        java.util.List<String> ids = BackendRegistry.global().all().stream()
                .map(FrameGeneratorBackend::id)
                .toList();
        return new OptionInstance<>(
                "lsfgmine.options.backend",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.backend.selector.tooltip")),
                (caption, value) -> Component.literal(BackendRegistry.global().resolve(value).shortName()),
                new OptionInstance.Enum<>(ids, com.mojang.serialization.Codec.STRING),
                BackendRegistry.active().id(),
                value -> {
                    LsfgConfig.setBackend(value);
                    LsfgConfig.save();
                    Presentation.setEnabled(LsfgConfig.enabled());
                }
        );
    }

    private static OptionInstance<Boolean> enabledOption() {
        return OptionInstance.createBoolean(
                "lsfgmine.options.enabled",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.enabled.tooltip")
                ),
                // The setting, not the outcome. Reading Presentation.engaged() here showed
                // the switch off whenever the takeover had not come up yet - during a menu
                // load, after a failure, before a world - so a player with the mod switched
                // on in the file saw it off in the screen, and switching it on again was a
                // no-op that looked like a broken toggle.
                LsfgConfig.enabled(),
                value -> {
                    LsfgConfig.setEnabled(value);
                    LsfgConfig.save();
                    Presentation.setEnabled(value);
                }
        );
    }

    /** Whether the panel is asked to follow this mod's rate rather than the reverse. */
    private static OptionInstance<Boolean> displaySyncOption() {
        return OptionInstance.createBoolean(
                "lsfgmine.options.display_sync",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.display_sync.tooltip")),
                LsfgConfig.displaySync(),
                value -> {
                    LsfgConfig.setDisplaySync(value);
                    LsfgConfig.save();
                }
        );
    }

    private static OptionInstance<Integer> multiplierOption() {
        return new OptionInstance<>(
                "lsfgmine.options.multiplier",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.multiplier.tooltip")),
                (caption, value) -> Component.literal(value + "x"),
                // Applied on release rather than per drag step, so a sweep across the
                // slider does not rebuild the pipeline once per pixel.
                new OptionInstance.IntRange(LsfgConfig.MIN_MULTIPLIER, LsfgConfig.MAX_MULTIPLIER, false),
                LsfgConfig.multiplier(),
                value -> {
                    LsfgConfig.setMultiplier(value);
                    LsfgConfig.save();
                }
        );
    }

    private static OptionInstance<Integer> flowScaleOption() {
        // Carried as whole percent because the slider works in integers; the stored value
        // stays a fraction, which is the form the interpolation wants.
        int minimum = (int) Math.round(LsfgConfig.MIN_FLOW_SCALE * 100.0D);
        int maximum = (int) Math.round(LsfgConfig.MAX_FLOW_SCALE * 100.0D);
        return new OptionInstance<>(
                "lsfgmine.options.flow_scale",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.flow_scale.tooltip")
                ),
                (caption, value) -> Component.literal(value + "%"),
                new OptionInstance.IntRange(minimum, maximum, false),
                (int) Math.round(LsfgConfig.flowScale() * 100.0D),
                percent -> {
                    LsfgConfig.setFlowScale(percent / 100.0D);
                    LsfgConfig.save();
                }
        );
    }

    private static OptionInstance<Boolean> performanceOption() {
        return OptionInstance.createBoolean(
                "lsfgmine.options.performance",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.performance.tooltip")
                ),
                LsfgConfig.performance(),
                value -> {
                    LsfgConfig.setPerformance(value);
                    LsfgConfig.save();
                }
        );
    }

    /**
     * NVIDIA Reflex, which runs only while frame generation is not.
     * <p>
     * The two pace the same thing from opposite ends and measurably fight, so the mod turns
     * this off for itself whenever it is generating. The setting is what to do the rest of
     * the time.
     */
    private static OptionInstance<String> lowLatencyOption() {
        java.util.List<String> modes = java.util.List.of("off", "on", "boost");
        return new OptionInstance<>(
                "lsfgmine.options.low_latency",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.low_latency.tooltip")),
                (caption, value) -> Component.translatable(
                        "lsfgmine.options.low_latency." + value),
                new OptionInstance.Enum<>(modes, com.mojang.serialization.Codec.STRING),
                LsfgConfig.lowLatency(),
                value -> {
                    LsfgConfig.setLowLatency(value);
                    LsfgConfig.save();
                }
        );
    }

    private static OptionInstance<String> borderlessOption() {
        java.util.List<String> modes = java.util.List.of("on", "compat", "off");
        return new OptionInstance<>(
                "lsfgmine.options.borderless",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.borderless.tooltip")),
                (caption, value) -> Component.translatable(
                        "lsfgmine.options.borderless." + value),
                new OptionInstance.Enum<>(modes, com.mojang.serialization.Codec.STRING),
                LsfgConfig.borderlessFullscreen(),
                value -> {
                    LsfgConfig.setBorderlessFullscreen(value);
                    LsfgConfig.save();
                    BorderlessWindow.reapplyCurrentWindow();
                }
        );
    }

    /**
     * How far a generated frame leans toward the newer of the two it sits between.
     * <p>
     * Zero is the true middle and the honest answer. It is also, at a high frame rate, too
     * subtle for a person to see - which is the whole reason this is a knob and not a
     * constant.
     */
    private static OptionInstance<Integer> skewOption() {
        return new OptionInstance<>(
                "lsfgmine.options.skew",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.skew.tooltip")),
                (caption, value) -> Component.literal(value + "%"),
                new OptionInstance.IntRange(0, 20).xmap(step -> step * 5, value -> value / 5),
                (int) Math.round(LsfgConfig.interpolationSkew() * 100.0D),
                value -> {
                    LsfgConfig.setInterpolationSkew(value / 100.0D);
                    LsfgConfig.save();
                }
        );
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick) {
        super.render(graphics, mouseX, mouseY, partialTick);

        int line = this.height - 46;
        String reason = Presentation.unavailableReason();
        if (reason != null) {
            // A refusal is worth more screen space than the install path: it is the only
            // thing that explains why the switch above did nothing.
            graphics.drawCenteredString(
                    this.font,
                    Component.translatable("lsfgmine.options.unavailable", reason)
                            .withStyle(ChatFormatting.RED),
                    this.width / 2,
                    line,
                    0xFFFFFF
            );
            return;
        }

        // A stand-down is not a fault, so it never reached the line above - and it is the
        // other half of the answer to "the switch is on and nothing happens". The strings
        // for it have been in the language file all along; nothing ever drew them.
        String environment = Presentation.environmentReason();
        if (environment != null) {
            boolean warning = Presentation.environmentIsWarning();
            graphics.drawCenteredString(
                    this.font,
                    Component.translatable(
                                    warning
                                            ? "lsfgmine.options.unverified"
                                            : "lsfgmine.options.stood_down",
                                    environment)
                            .withStyle(warning ? ChatFormatting.YELLOW : ChatFormatting.GOLD),
                    this.width / 2,
                    line,
                    0xFFFFFF
            );
            if (!warning) {
                return;
            }
            line += 11;
        }

        FrameGeneratorBackend backend = BackendRegistry.active();
        BackendAvailability availability = backend.checkAvailability();
        Component status = Component.literal(backend.displayName() + ": " + availability.summary())
                .withStyle(availability.available() ? ChatFormatting.GREEN : ChatFormatting.RED);
        Component detail = Component.literal(availability.detail())
                .withStyle(availability.available() ? ChatFormatting.DARK_GRAY : ChatFormatting.GRAY);

        graphics.drawCenteredString(this.font, status, this.width / 2, line, 0xFFFFFF);
        graphics.drawCenteredString(this.font, detail, this.width / 2, line + 11, 0xFFFFFF);
    }

    @Override
    public void onClose() {
        LosslessLocator.invalidate();
        super.onClose();
    }
}
