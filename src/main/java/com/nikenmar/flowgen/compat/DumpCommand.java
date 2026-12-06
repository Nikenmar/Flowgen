/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.compat;

import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.present.Presentation;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;
import net.neoforged.api.distmarker.Dist;
import net.neoforged.bus.api.SubscribeEvent;
import net.neoforged.fml.common.EventBusSubscriber;
import net.neoforged.neoforge.client.event.RegisterClientCommandsEvent;

/**
 * Client command {@code /flowgendump [frames]} that records a bounded sequence of presented
 * frames on demand after a short delay, then announces the output folder in chat.
 */
@EventBusSubscriber(modid = Flowgen.MOD_ID, value = Dist.CLIENT)
public final class DumpCommand {
    private static final int DEFAULT_FRAMES = 8;
    private static final long DELAY_NANOS = 2_000_000_000L;

    private DumpCommand() {
    }

    @SubscribeEvent
    public static void register(RegisterClientCommandsEvent event) {
        event.getDispatcher().register(
                Commands.literal("flowgendump")
                        .executes(context -> start(context.getSource(), DEFAULT_FRAMES))
                        .then(Commands.argument("frames", IntegerArgumentType.integer(2, 16))
                                .executes(context -> start(
                                        context.getSource(),
                                        IntegerArgumentType.getInteger(context, "frames")))));
    }

    private static int start(
            net.minecraft.commands.CommandSourceStack source, int frames) {
        String refused = Presentation.requestDump(frames, DELAY_NANOS);
        if (refused != null) {
            source.sendFailure(Component.literal("Flowgen: " + refused));
            return 0;
        }
        source.sendSuccess(
                () -> Component.literal(
                        "Flowgen: recording " + frames + " frames in two seconds - keep moving."),
                false);
        return 1;
    }
}
