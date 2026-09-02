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

import com.nknmr.lsfgmine.present.Presentation;
import net.minecraft.ChatFormatting;
import net.minecraft.client.OptionInstance;
import net.minecraft.client.Options;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.OptionsSubScreen;
import net.minecraft.network.chat.Component;

import java.nio.file.Path;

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
        this.list.addBig(enabledOption());
        this.list.addSmall(adaptiveOption(), desiredFpsOption());
        this.list.addSmall(multiplierOption(), flowScaleOption());
        this.list.addSmall(performanceOption(), hdrOption());
    }

    private static OptionInstance<Boolean> enabledOption() {
        return OptionInstance.createBoolean(
                "lsfgmine.options.enabled",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.enabled.tooltip")
                ),
                Presentation.engaged(),
                value -> {
                    LsfgConfig.setEnabled(value);
                    LsfgConfig.save();
                    Presentation.setEnabled(value);
                }
        );
    }

    private static OptionInstance<Boolean> adaptiveOption() {
        return OptionInstance.createBoolean(
                "lsfgmine.options.adaptive",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.adaptive.tooltip")
                ),
                LsfgConfig.adaptive(),
                value -> {
                    LsfgConfig.setAdaptive(value);
                    LsfgConfig.save();
                }
        );
    }

    private static OptionInstance<Integer> desiredFpsOption() {
        // Zero is the bottom of the slider and means "as many as the display can show",
        // which is what most people want and what nobody wants to have to look up.
        return new OptionInstance<>(
                "lsfgmine.options.desired_fps",
                OptionInstance.cachedConstantTooltip(
                        Component.translatable("lsfgmine.options.desired_fps.tooltip")
                ),
                (caption, value) -> value == 0
                        ? Component.translatable("lsfgmine.options.desired_fps.display")
                        : Component.literal(value + " fps"),
                new OptionInstance.IntRange(0, 480, false),
                LsfgConfig.desiredFps(),
                value -> {
                    LsfgConfig.setDesiredFps(value < 30 ? 0 : value);
                    LsfgConfig.save();
                }
        );
    }

    private static OptionInstance<Integer> multiplierOption() {
        return new OptionInstance<>(
                "lsfgmine.options.multiplier",
                OptionInstance.noTooltip(),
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

    private static OptionInstance<Boolean> hdrOption() {
        return OptionInstance.createBoolean(
                "lsfgmine.options.hdr",
                LsfgConfig.hdr(),
                value -> {
                    LsfgConfig.setHdr(value);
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

        Path dll = LosslessLocator.find();
        Component status = dll != null
                ? Component.translatable("lsfgmine.options.dll.found").withStyle(ChatFormatting.GREEN)
                : Component.translatable("lsfgmine.options.dll.missing").withStyle(ChatFormatting.RED);
        Component detail = dll != null
                ? Component.literal(dll.toString()).withStyle(ChatFormatting.DARK_GRAY)
                : Component.translatable("lsfgmine.options.dll.hint").withStyle(ChatFormatting.GRAY);

        graphics.drawCenteredString(this.font, status, this.width / 2, line, 0xFFFFFF);
        graphics.drawCenteredString(this.font, detail, this.width / 2, line + 11, 0xFFFFFF);
    }

    @Override
    public void onClose() {
        LosslessLocator.invalidate();
        super.onClose();
    }
}
