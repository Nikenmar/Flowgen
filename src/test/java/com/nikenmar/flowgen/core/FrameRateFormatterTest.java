/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.core;

import com.nikenmar.flowgen.backend.lsfg.LsfgBackend;
import com.nikenmar.flowgen.backend.mcflow.McFlowBackend;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class FrameRateFormatterTest {
    @Test
    void formatsMcFlowDebugLineWithMcfgTag() {
        String formatted = FrameRateFormatter.format(
                "78 fps T: inf vsyncfast B: 2",
                156,
                McFlowBackend.ID,
                2
        );
        assertEquals("156 fps [2.0x MCFG | 78 raw] T: inf vsyncfast B: 2", formatted);
    }

    @Test
    void formatsLsfgDebugLineWithLsfgTag() {
        String formatted = FrameRateFormatter.format(
                "60 fps",
                180,
                LsfgBackend.ID,
                3
        );
        assertEquals("180 fps [3.0x LSFG | 60 raw]", formatted);
    }

    @Test
    void leavesUnrecognizedOrZeroPresentedLineUntouched() {
        assertEquals("78 fps T: inf", FrameRateFormatter.format("78 fps T: inf", 0, McFlowBackend.ID, 2));
        assertEquals("custom line", FrameRateFormatter.format("custom line", 156, McFlowBackend.ID, 2));
    }
}
