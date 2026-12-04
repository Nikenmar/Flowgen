/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.diag;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class DiagnosticsTest {
    @Test
    void parsesIndexedAndProbeDiagnostics() {
        assertEquals(0, Diagnostics.parseIndexed("generated", "generated"));
        assertEquals(2, Diagnostics.parseIndexed("generated", "generated2"));
        assertEquals(-1, Diagnostics.parseIndexed("generated", "generatedX"));

        assertEquals(0, Diagnostics.parseIndexed("raw", "raw"));
        assertEquals(1, Diagnostics.parseIndexed("raw", "raw1"));
        assertEquals(-1, Diagnostics.parseIndexed("raw", "rawBad"));

        assertEquals(-1, Diagnostics.parseProbe("probe"));
        assertEquals(3, Diagnostics.parseProbe("probe3"));
        assertEquals(-1, Diagnostics.parseProbe("probeBad"));
    }
}
