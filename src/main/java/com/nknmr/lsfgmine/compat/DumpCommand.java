/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.compat;

import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.present.Presentation;
import net.minecraft.commands.Commands;
import net.minecraft.network.chat.Component;
import net.neoforged.api.distmarker.Dist;
import net.neoforged.bus.api.SubscribeEvent;
import net.neoforged.fml.common.EventBusSubscriber;
import net.neoforged.neoforge.client.event.RegisterClientCommandsEvent;

/**
 * Records a few frames when the person watching says so.
 *
 * <p>The dump used to start on a timer after a world loaded, which meant it always caught
 * whatever the scene happened to be doing at that moment - and every one of them caught a
 * still or nearly still picture. A still picture is exactly where a generated frame and a
 * real one are supposed to be identical, so those dumps measured the noise floor and
 * settled nothing. Whoever is at the keyboard knows when they are moving. This lets them
 * say it, and answers in chat when the frames are on disk.
 */
@EventBusSubscriber(modid = LSFGMine.MOD_ID, value = Dist.CLIENT)
public final class DumpCommand {
    private static final int DEFAULT_FRAMES = 8;
    private static final long DELAY_NANOS = 2_000_000_000L;

    private DumpCommand() {
    }

    @SubscribeEvent
    public static void register(RegisterClientCommandsEvent event) {
        event.getDispatcher().register(
                Commands.literal("lsfgdump")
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
            source.sendFailure(Component.literal("LSFGMine: " + refused));
            return 0;
        }
        source.sendSuccess(
                () -> Component.literal(
                        "LSFGMine: recording " + frames + " frames in two seconds - keep moving."),
                false);
        return 1;
    }
}
