/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.backend;

/**
 * Snapshot of whether a frame-generation backend is usable on the current machine, suitable
 * for both runtime gating and localized settings UI status display.
 * <p>
 * Kept free of Minecraft classes so backend code and unit tests stay runnable outside the
 * game runtime; UI code converts {@link #summaryKey()} / {@link #detailKey()} into
 * translatable {@code Component} instances.
 */
public record BackendAvailability(
        boolean available,
        String summary,
        String detail,
        String summaryKey,
        String detailKey,
        Object[] detailArgs
) {
    private static final Object[] NO_ARGS = new Object[0];

    public BackendAvailability(boolean available, String summary, String detail) {
        this(available, summary, detail, null, null, NO_ARGS);
    }

    public static BackendAvailability ready(String summary, String detail) {
        return new BackendAvailability(true, summary, detail, null, null, NO_ARGS);
    }

    public static BackendAvailability unavailable(String summary, String detail) {
        return new BackendAvailability(false, summary, detail, null, null, NO_ARGS);
    }

    public static BackendAvailability readyLocalized(
            String summaryKey,
            String summaryFallback,
            String detailKey,
            String detailFallback,
            Object... detailArgs
    ) {
        return new BackendAvailability(
                true,
                summaryFallback,
                detailFallback,
                summaryKey,
                detailKey,
                detailArgs == null ? NO_ARGS : detailArgs.clone()
        );
    }

    public static BackendAvailability unavailableLocalized(
            String summaryKey,
            String summaryFallback,
            String detailKey,
            String detailFallback,
            Object... detailArgs
    ) {
        return new BackendAvailability(
                false,
                summaryFallback,
                detailFallback,
                summaryKey,
                detailKey,
                detailArgs == null ? NO_ARGS : detailArgs.clone()
        );
    }
}
