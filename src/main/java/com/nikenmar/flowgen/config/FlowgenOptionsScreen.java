/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.config;

import com.nikenmar.flowgen.backend.BackendAvailability;
import com.nikenmar.flowgen.backend.BackendRegistry;
import com.nikenmar.flowgen.backend.FrameGeneratorBackend;
import com.nikenmar.flowgen.backend.lsfg.LsfgBackend;
import com.nikenmar.flowgen.compat.BorderlessWindow;
import com.nikenmar.flowgen.present.Presentation;
import net.minecraft.ChatFormatting;
import net.minecraft.client.OptionInstance;
import net.minecraft.client.Options;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Tooltip;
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
public final class FlowgenOptionsScreen extends OptionsSubScreen {
    private static final Component TITLE = Component.translatable("flowgen.options.title");

    private Button configurePathButton;

    public FlowgenOptionsScreen(Screen lastScreen, Options options) {
        super(lastScreen, options, TITLE);
    }

    @Override
    protected void addOptions() {
        if (this.list == null) {
            return;
        }
        configurePathButton = Button.builder(
                        Component.translatable("flowgen.options.lsfg_path.button"),
                        ignored -> {
                            if (this.minecraft != null) {
                                this.minecraft.setScreen(new FlowgenPathScreen(this));
                            }
                        })
                .width(150)
                .tooltip(Tooltip.create(Component.translatable("flowgen.options.lsfg_path.button.tooltip")))
                .build();
        configurePathButton.visible = shouldShowConfigurePath(BackendRegistry.active().id());
        configurePathButton.active = configurePathButton.visible;

        this.list.addSmall(enabledOption(), backendOption());
        this.list.addSmall(multiplierOption(), flowScaleOption());
        // HDR is deliberately absent. The sixteen-bit path exists and has never run on a
        // display that would show it, so offering a switch for it is an invitation to find
        // out the hard way; it stays readable from the properties file for whoever wants to.
        this.list.addSmall(performanceOption(), skewOption());
        this.list.addSmall(lowLatencyOption(), displaySyncOption());
        this.list.addSmall(borderlessOption().createButton(this.options), configurePathButton);
    }

    private OptionInstance<String> backendOption() {
        java.util.List<String> ids = BackendRegistry.global().all().stream()
                .map(FrameGeneratorBackend::id)
                .toList();
        return new OptionInstance<>(
                "flowgen.options.backend",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.backend.selector.tooltip")),
                (caption, value) -> backendValueLabel(value),
                new OptionInstance.Enum<>(ids, com.mojang.serialization.Codec.STRING),
                BackendRegistry.active().id(),
                value -> {
                    FlowgenConfig.setBackend(value);
                    FlowgenConfig.save();
                    if (configurePathButton != null) {
                        boolean show = shouldShowConfigurePath(value);
                        configurePathButton.visible = show;
                        configurePathButton.active = show;
                    }
                    Presentation.setEnabled(FlowgenConfig.enabled());
                }
        );
    }

    private static boolean shouldShowConfigurePath(String backendId) {
        return LsfgBackend.ID.equals(backendId)
                && !BackendRegistry.global().resolve(LsfgBackend.ID).checkAvailability().available();
    }

    private static Component backendValueLabel(String backendId) {
        FrameGeneratorBackend backend = BackendRegistry.global().resolve(backendId);
        if (LsfgBackend.ID.equals(backend.id()) && !backend.checkAvailability().available()) {
            return Component.literal(backend.shortName())
                    .withStyle(ChatFormatting.STRIKETHROUGH, ChatFormatting.RED);
        }
        return Component.literal(backend.shortName());
    }

    private static OptionInstance<Boolean> enabledOption() {
        return OptionInstance.createBoolean(
                "flowgen.options.enabled",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.enabled.tooltip")
                ),
                // The setting, not the outcome. Reading Presentation.engaged() here showed
                // the switch off whenever the takeover had not come up yet - during a menu
                // load, after a failure, before a world - so a player with the mod switched
                // on in the file saw it off in the screen, and switching it on again was a
                // no-op that looked like a broken toggle.
                FlowgenConfig.enabled(),
                value -> {
                    FlowgenConfig.setEnabled(value);
                    FlowgenConfig.save();
                    Presentation.setEnabled(value);
                }
        );
    }

    /** Whether the panel is asked to follow this mod's rate rather than the reverse. */
    private static OptionInstance<Boolean> displaySyncOption() {
        return OptionInstance.createBoolean(
                "flowgen.options.display_sync",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.display_sync.tooltip")),
                FlowgenConfig.displaySync(),
                value -> {
                    FlowgenConfig.setDisplaySync(value);
                    FlowgenConfig.save();
                }
        );
    }

    private static OptionInstance<Integer> multiplierOption() {
        return new OptionInstance<>(
                "flowgen.options.multiplier",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.multiplier.tooltip")),
                (caption, value) -> Component.literal(value + "x"),
                // Applied on release rather than per drag step, so a sweep across the
                // slider does not rebuild the pipeline once per pixel.
                new OptionInstance.IntRange(FlowgenConfig.MIN_MULTIPLIER, FlowgenConfig.MAX_MULTIPLIER, false),
                FlowgenConfig.multiplier(),
                value -> {
                    FlowgenConfig.setMultiplier(value);
                    FlowgenConfig.save();
                }
        );
    }

    private static OptionInstance<Integer> flowScaleOption() {
        // Carried as whole percent because the slider works in integers; the stored value
        // stays a fraction, which is the form the interpolation wants.
        int minimum = (int) Math.round(FlowgenConfig.MIN_FLOW_SCALE * 100.0D);
        int maximum = (int) Math.round(FlowgenConfig.MAX_FLOW_SCALE * 100.0D);
        return new OptionInstance<>(
                "flowgen.options.flow_scale",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.flow_scale.tooltip")
                ),
                (caption, value) -> Component.literal(value + "%"),
                new OptionInstance.IntRange(minimum, maximum, false),
                (int) Math.round(FlowgenConfig.flowScale() * 100.0D),
                percent -> {
                    FlowgenConfig.setFlowScale(percent / 100.0D);
                    FlowgenConfig.save();
                }
        );
    }

    private static OptionInstance<Boolean> performanceOption() {
        return OptionInstance.createBoolean(
                "flowgen.options.performance",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.performance.tooltip")
                ),
                FlowgenConfig.performance(),
                value -> {
                    FlowgenConfig.setPerformance(value);
                    FlowgenConfig.save();
                }
        );
    }

    /**
     * NVIDIA Reflex: holds each render frame start until the GPU is ready, keeping input
     * sampled right before rendering both with and without frame generation active.
     */
    private static OptionInstance<String> lowLatencyOption() {
        java.util.List<String> modes = java.util.List.of("off", "on", "boost");
        return new OptionInstance<>(
                "flowgen.options.low_latency",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.low_latency.tooltip")),
                (caption, value) -> Component.translatable(
                        "flowgen.options.low_latency." + value),
                new OptionInstance.Enum<>(modes, com.mojang.serialization.Codec.STRING),
                FlowgenConfig.lowLatency(),
                value -> {
                    FlowgenConfig.setLowLatency(value);
                    FlowgenConfig.save();
                }
        );
    }

    private static OptionInstance<String> borderlessOption() {
        java.util.List<String> modes = java.util.List.of("on", "compat", "off");
        return new OptionInstance<>(
                "flowgen.options.borderless",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.borderless.tooltip")),
                (caption, value) -> Component.translatable(
                        "flowgen.options.borderless." + value),
                new OptionInstance.Enum<>(modes, com.mojang.serialization.Codec.STRING),
                FlowgenConfig.borderlessFullscreen(),
                value -> {
                    FlowgenConfig.setBorderlessFullscreen(value);
                    FlowgenConfig.save();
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
                "flowgen.options.skew",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("flowgen.options.skew.tooltip")),
                (caption, value) -> Component.literal(value + "%"),
                new OptionInstance.IntRange(0, 20).xmap(step -> step * 5, value -> value / 5),
                (int) Math.round(FlowgenConfig.interpolationSkew() * 100.0D),
                value -> {
                    FlowgenConfig.setInterpolationSkew(value / 100.0D);
                    FlowgenConfig.save();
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
                    Component.translatable("flowgen.options.unavailable", reason)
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
        Component environment = FlowgenUiText.environmentReason();
        if (environment != null) {
            boolean warning = Presentation.environmentIsWarning();
            graphics.drawCenteredString(
                    this.font,
                    Component.translatable(
                                    warning
                                            ? "flowgen.options.unverified"
                                            : "flowgen.options.stood_down",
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
        Component status = Component.translatable(
                        "flowgen.options.status.line",
                        FlowgenUiText.displayName(backend),
                        FlowgenUiText.summary(availability))
                .withStyle(availability.available() ? ChatFormatting.GREEN : ChatFormatting.RED);
        Component detail = FlowgenUiText.detail(availability).copy()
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
