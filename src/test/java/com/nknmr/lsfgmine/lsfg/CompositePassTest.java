/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.lsfg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CompositePassTest {
    @Test
    void multiOutputShaderSourceHasMatchingBindingsAndBalancedBraces() {
        for (int outputs = 1; outputs <= 3; outputs++) {
            String glsl = CompositePass.buildMultiSource(outputs);
            assertTrue(glsl.contains("layout(binding = 48, rgba8) uniform readonly image2D realFrame;"), glsl);
            assertTrue(glsl.contains("layout(binding = 49, rgba8) uniform readonly image2D realWorld;"), glsl);
            assertTrue(glsl.contains("int flags;"), glsl);
            assertTrue(glsl.contains("bool hasGuiAlpha = (composite.flags & 1) != 0;"), glsl);
            assertTrue(glsl.contains("float wExact = (1.0 - hudAlpha) * vignetteGain;"), glsl);
            assertTrue(glsl.contains("w = -1.0;"), glsl);
            for (int i = 0; i < outputs; i++) {
                assertTrue(glsl.contains("layout(binding = " + (50 + i)
                        + ", rgba8) uniform readonly image2D generatedWorld" + i + ";"), glsl);
                assertTrue(glsl.contains("layout(binding = " + (50 + outputs + i)
                        + ", rgba8) uniform writeonly image2D result" + i + ";"), glsl);
                assertTrue(glsl.contains("if (composite.count > " + i + ")"), glsl);
                assertTrue(glsl.contains("imageStore(result" + i), glsl);
            }
            long opens = glsl.chars().filter(c -> c == '{').count();
            long closes = glsl.chars().filter(c -> c == '}').count();
            assertEquals(opens, closes, "Unbalanced braces for outputs=" + outputs);
        }
    }
}
