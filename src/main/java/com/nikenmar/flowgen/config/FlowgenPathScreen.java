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

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.present.Presentation;
import net.minecraft.ChatFormatting;
import net.minecraft.Util;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.EditBox;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.util.FormattedCharSequence;
import org.lwjgl.glfw.GLFW;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

/**
 * In-game screen for configuring the path to {@code Lossless.dll} (LSFG 3.1 backend)
 * without restarting Minecraft.
 * <p>
 * Reachable both from NeoForge's Mods → Flowgen → Config button and from the
 * "Configure path!" button inside Sodium and vanilla Flowgen settings.
 */
public final class FlowgenPathScreen extends Screen {
    private static final int MAX_PATH_LENGTH = 512;
    private static final int LIVE_RECHECK_TICKS = 20;

    private final Screen parent;
    private final boolean showFullSettingsButton;

    private EditBox pathBox;
    private String currentInput;
    private int inputY;
    private int contentWidth;

    private Component previewStatus = Component.empty();
    private Component previewDetail = Component.empty();
    private int tickCounter;

    public FlowgenPathScreen(Screen parent) {
        this(parent, false);
    }

    public FlowgenPathScreen(Screen parent, boolean showFullSettingsButton) {
        super(Component.translatable("flowgen.path.title"));
        this.parent = parent;
        this.showFullSettingsButton = showFullSettingsButton;
    }

    @Override
    protected void init() {
        contentWidth = Math.min(340, this.width - 40);
        int left = (this.width - contentWidth) / 2;
        int half = (contentWidth - 8) / 2;
        inputY = Math.max(82, this.height / 2 - 44);

        String initial = currentInput != null ? currentInput : FlowgenConfig.dllPath();
        currentInput = initial;

        pathBox = new EditBox(
                this.font,
                left,
                inputY,
                contentWidth,
                20,
                Component.translatable("flowgen.path.input")
        );
        pathBox.setMaxLength(MAX_PATH_LENGTH);
        pathBox.setHint(Component.translatable("flowgen.path.hint").withStyle(ChatFormatting.DARK_GRAY));
        pathBox.setValue(initial);
        pathBox.setResponder(this::onInputChanged);
        this.addRenderableWidget(pathBox);
        this.setInitialFocus(pathBox);

        int actionsY = inputY + 58;
        this.addRenderableWidget(Button.builder(
                        Component.translatable("flowgen.path.open_folder"),
                        button -> openDropFolder())
                .bounds(left, actionsY, half, 20)
                .tooltip(Tooltip.create(Component.translatable("flowgen.path.open_folder.tooltip")))
                .build());

        this.addRenderableWidget(Button.builder(
                        Component.translatable("flowgen.path.autodetect"),
                        button -> resetToAutoDetect())
                .bounds(left + half + 8, actionsY, contentWidth - half - 8, 20)
                .tooltip(Tooltip.create(Component.translatable("flowgen.path.autodetect.tooltip")))
                .build());

        int nextY = actionsY + 26;
        if (showFullSettingsButton) {
            this.addRenderableWidget(Button.builder(
                            Component.translatable("flowgen.path.all_settings"),
                            button -> openFullSettings())
                    .bounds(left, nextY, contentWidth, 20)
                    .tooltip(Tooltip.create(Component.translatable("flowgen.path.all_settings.tooltip")))
                    .build());
            nextY += 28;
        }

        int bottomY = Math.max(nextY + 8, this.height - 32);
        this.addRenderableWidget(Button.builder(
                        Component.translatable("flowgen.path.save"),
                        button -> saveAndClose())
                .bounds(left, bottomY, half, 20)
                .build());

        this.addRenderableWidget(Button.builder(
                        CommonComponents.GUI_CANCEL,
                        button -> onClose())
                .bounds(left + half + 8, bottomY, contentWidth - half - 8, 20)
                .build());

        LosslessLocator.invalidate();
        refreshPreview();
    }

    private void onInputChanged(String value) {
        currentInput = value;
        refreshPreview();
    }

    private void resetToAutoDetect() {
        currentInput = "";
        if (pathBox != null) {
            pathBox.setValue("");
        }
        LosslessLocator.invalidate();
        refreshPreview();
    }

    private void openDropFolder() {
        Path folder = LosslessLocator.defaultDropFolder();
        try {
            Files.createDirectories(folder);
            Util.getPlatform().openPath(folder);
        } catch (IOException | RuntimeException exception) {
            Flowgen.LOGGER.warn("Could not open flowgen folder {}", folder, exception);
        }
    }

    private void openFullSettings() {
        if (this.minecraft != null) {
            this.minecraft.setScreen(new FlowgenOptionsScreen(this, this.minecraft.options));
        }
    }

    private void saveAndClose() {
        String raw = pathBox != null ? pathBox.getValue() : currentInput;
        String cleaned = LosslessLocator.cleanUserInput(raw);
        FlowgenConfig.setDllPath(cleaned);
        FlowgenConfig.save();
        LosslessLocator.invalidate();
        Presentation.setEnabled(FlowgenConfig.enabled());
        if (this.minecraft != null) {
            this.minecraft.setScreen(this.parent);
        }
    }

    private void refreshPreview() {
        String cleaned = LosslessLocator.cleanUserInput(currentInput);
        Path resolved = LosslessLocator.resolveForPreview(cleaned);
        if (cleaned.isEmpty()) {
            if (resolved != null) {
                previewStatus = Component.translatable("flowgen.path.status.auto_found")
                        .withStyle(ChatFormatting.GREEN);
                previewDetail = Component.literal(ellipsizeMiddle(resolved.toString(), contentWidth))
                        .withStyle(ChatFormatting.GRAY);
            } else {
                previewStatus = Component.translatable("flowgen.path.status.auto_missing")
                        .withStyle(ChatFormatting.GOLD);
                previewDetail = Component.translatable("flowgen.path.status.auto_missing_hint")
                        .withStyle(ChatFormatting.GRAY);
            }
            return;
        }
        if (resolved != null) {
            previewStatus = Component.translatable("flowgen.path.status.found")
                    .withStyle(ChatFormatting.GREEN);
            previewDetail = Component.literal(ellipsizeMiddle(resolved.toString(), contentWidth))
                    .withStyle(ChatFormatting.GRAY);
        } else {
            previewStatus = Component.translatable("flowgen.path.status.not_found")
                    .withStyle(ChatFormatting.RED);
            previewDetail = Component.translatable("flowgen.path.status.not_found_hint")
                    .withStyle(ChatFormatting.GRAY);
        }
    }

    private String ellipsizeMiddle(String text, int maxPixelWidth) {
        if (this.font == null || maxPixelWidth <= 0 || this.font.width(text) <= maxPixelWidth) {
            return text;
        }
        String ellipsis = "...";
        int ellipsisWidth = this.font.width(ellipsis);
        int budget = Math.max(20, maxPixelWidth - ellipsisWidth);
        int headChars = Math.min(text.length(), 18);
        while (headChars > 4 && this.font.width(text.substring(0, headChars)) > budget / 3) {
            headChars--;
        }
        int remaining = Math.max(10, budget - this.font.width(text.substring(0, headChars)));
        int tailStart = Math.max(headChars, text.length() - 1);
        while (tailStart > headChars
                && this.font.width(text.substring(tailStart - 1)) <= remaining) {
            tailStart--;
        }
        return text.substring(0, headChars) + ellipsis + text.substring(tailStart);
    }

    @Override
    public void tick() {
        super.tick();
        if (++tickCounter >= LIVE_RECHECK_TICKS) {
            tickCounter = 0;
            if (LosslessLocator.cleanUserInput(currentInput).isEmpty()) {
                LosslessLocator.invalidate();
            }
            refreshPreview();
        }
    }

    @Override
    public boolean keyPressed(int keyCode, int scanCode, int modifiers) {
        if (keyCode == GLFW.GLFW_KEY_ENTER || keyCode == GLFW.GLFW_KEY_KP_ENTER) {
            saveAndClose();
            return true;
        }
        return super.keyPressed(keyCode, scanCode, modifiers);
    }

    @Override
    public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick) {
        super.render(graphics, mouseX, mouseY, partialTick);

        int centerX = this.width / 2;
        graphics.drawCenteredString(this.font, this.title, centerX, 18, 0xFFFFFF);

        List<FormattedCharSequence> lines = this.font.split(
                Component.translatable("flowgen.path.description"),
                contentWidth
        );
        int descY = 36;
        for (int i = 0; i < Math.min(lines.size(), 3); i++) {
            graphics.drawCenteredString(this.font, lines.get(i), centerX, descY + i * 10, 0xA0A0A0);
        }

        graphics.drawString(
                this.font,
                Component.translatable("flowgen.path.label"),
                (this.width - contentWidth) / 2,
                inputY - 12,
                0xE0E0E0
        );

        graphics.drawCenteredString(this.font, previewStatus, centerX, inputY + 26, 0xFFFFFF);
        graphics.drawCenteredString(this.font, previewDetail, centerX, inputY + 38, 0xFFFFFF);
    }

    @Override
    public void onClose() {
        LosslessLocator.invalidate();
        if (this.minecraft != null) {
            this.minecraft.setScreen(this.parent);
        }
    }
}
