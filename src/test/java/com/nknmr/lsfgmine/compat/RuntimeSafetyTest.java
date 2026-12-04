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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RuntimeSafetyTest {
    @AfterEach
    void clearProbes() {
        RuntimeSafety.packProbe = null;
        RuntimeSafety.windowProbe = null;
    }

    @Test
    void allowsWhenPackActiveAndWindowSafe() {
        RuntimeSafety.packProbe = () -> RuntimeSafety.Pack.ACTIVE;
        RuntimeSafety.windowProbe = () -> RuntimeSafety.WindowMode.SAFE;

        RuntimeSafety.Decision decision = RuntimeSafety.evaluate();
        assertFalse(decision.blocked());
        assertFalse(decision.warning());
        assertNull(decision.reason());
    }

    @Test
    void blocksExclusiveFullscreenAheadOfPackCheck() {
        RuntimeSafety.packProbe = () -> RuntimeSafety.Pack.INACTIVE;
        RuntimeSafety.windowProbe = () -> RuntimeSafety.WindowMode.EXCLUSIVE;

        RuntimeSafety.Decision decision = RuntimeSafety.evaluate();
        assertTrue(decision.blocked());
        assertFalse(decision.warning());
        assertEquals(RuntimeSafety.EXCLUSIVE_REASON, decision.reason());
    }

    @Test
    void blocksWhenShaderPackInactive() {
        RuntimeSafety.packProbe = () -> RuntimeSafety.Pack.INACTIVE;
        RuntimeSafety.windowProbe = () -> RuntimeSafety.WindowMode.SAFE;

        RuntimeSafety.Decision decision = RuntimeSafety.evaluate();
        assertTrue(decision.blocked());
        assertEquals(RuntimeSafety.PACK_REASON, decision.reason());
    }

    @Test
    void warnsWithoutBlockingWhenUnverifiable() {
        RuntimeSafety.packProbe = () -> RuntimeSafety.Pack.UNVERIFIABLE;
        RuntimeSafety.windowProbe = () -> RuntimeSafety.WindowMode.SAFE;

        RuntimeSafety.Decision packUnknown = RuntimeSafety.evaluate();
        assertFalse(packUnknown.blocked());
        assertTrue(packUnknown.warning());
        assertEquals(RuntimeSafety.PACK_UNVERIFIABLE, packUnknown.reason());

        RuntimeSafety.packProbe = () -> RuntimeSafety.Pack.UNVERIFIABLE;
        RuntimeSafety.windowProbe = () -> RuntimeSafety.WindowMode.UNVERIFIABLE;

        RuntimeSafety.Decision bothUnknown = RuntimeSafety.evaluate();
        assertFalse(bothUnknown.blocked());
        assertTrue(bothUnknown.warning());
        assertTrue(bothUnknown.reason().contains(RuntimeSafety.PACK_UNVERIFIABLE));
        assertTrue(bothUnknown.reason().contains(RuntimeSafety.WINDOW_UNVERIFIABLE));
    }
}
