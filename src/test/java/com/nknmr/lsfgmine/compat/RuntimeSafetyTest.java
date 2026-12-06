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
        RuntimeSafety.windowProbe = null;
    }

    @Test
    void allowsWhenWindowSafe() {
        RuntimeSafety.windowProbe = () -> RuntimeSafety.WindowMode.SAFE;

        RuntimeSafety.Decision decision = RuntimeSafety.evaluate();
        assertFalse(decision.blocked());
        assertFalse(decision.warning());
        assertNull(decision.reason());
    }

    @Test
    void blocksExclusiveFullscreen() {
        RuntimeSafety.windowProbe = () -> RuntimeSafety.WindowMode.EXCLUSIVE;

        RuntimeSafety.Decision decision = RuntimeSafety.evaluate();
        assertTrue(decision.blocked());
        assertFalse(decision.warning());
        assertEquals(RuntimeSafety.EXCLUSIVE_REASON, decision.reason());
    }

    @Test
    void warnsWithoutBlockingWhenWindowUnverifiable() {
        RuntimeSafety.windowProbe = () -> RuntimeSafety.WindowMode.UNVERIFIABLE;

        RuntimeSafety.Decision decision = RuntimeSafety.evaluate();
        assertFalse(decision.blocked());
        assertTrue(decision.warning());
        assertEquals(RuntimeSafety.WINDOW_UNVERIFIABLE, decision.reason());
    }
}
