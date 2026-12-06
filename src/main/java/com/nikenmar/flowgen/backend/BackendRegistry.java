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

import com.nikenmar.flowgen.backend.lsfg.LsfgBackend;
import com.nikenmar.flowgen.backend.mcflow.McFlowBackend;
import com.nikenmar.flowgen.config.FlowgenConfig;

import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;

/**
 * Registry of available {@link FrameGeneratorBackend} implementations.
 * <p>
 * Keeps a deterministic registration order, resolves the configured backend with a safe
 * fallback to {@link #DEFAULT_ID}, and supports isolated instances for unit tests.
 */
public final class BackendRegistry {
    public static final String DEFAULT_ID = McFlowBackend.ID;

    private static final BackendRegistry GLOBAL = new BackendRegistry(
            List.of(McFlowBackend.INSTANCE, LsfgBackend.INSTANCE));

    private final Map<String, FrameGeneratorBackend> backends;
    private final FrameGeneratorBackend fallback;

    public BackendRegistry(Collection<? extends FrameGeneratorBackend> registered) {
        if (registered == null || registered.isEmpty()) {
            throw new IllegalArgumentException("BackendRegistry requires at least one backend");
        }
        Map<String, FrameGeneratorBackend> map = new LinkedHashMap<>();
        FrameGeneratorBackend first = null;
        for (FrameGeneratorBackend backend : registered) {
            if (backend == null) {
                continue;
            }
            String key = normalize(backend.id());
            if (key.isEmpty()) {
                throw new IllegalArgumentException("Backend id must not be blank");
            }
            map.put(key, backend);
            if (first == null) {
                first = backend;
            }
        }
        if (first == null) {
            throw new IllegalArgumentException("BackendRegistry requires at least one non-null backend");
        }
        this.backends = Collections.unmodifiableMap(map);
        this.fallback = map.getOrDefault(DEFAULT_ID, first);
    }

    public static BackendRegistry global() {
        return GLOBAL;
    }

    public static FrameGeneratorBackend active() {
        return GLOBAL.resolve(FlowgenConfig.backend());
    }

    public List<FrameGeneratorBackend> all() {
        return List.copyOf(backends.values());
    }

    public Optional<FrameGeneratorBackend> find(String id) {
        return Optional.ofNullable(backends.get(normalize(id)));
    }

    /** Resolves {@code requestedId}, falling back to {@link #DEFAULT_ID} (or first registered). */
    public FrameGeneratorBackend resolve(String requestedId) {
        FrameGeneratorBackend match = backends.get(normalize(requestedId));
        return match != null ? match : fallback;
    }

    private static String normalize(String id) {
        return id == null ? "" : id.trim().toLowerCase(Locale.ROOT);
    }
}
