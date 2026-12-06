/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.present;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

class CameraRotationTrackerTest {
    /** Builds an OpenGL/JOML column-major 4x4 perspective matrix. */
    private static float[] perspectiveGlColMajor(float fovDeg, float aspect, float near, float far) {
        float f = (float) (1.0 / Math.tan(Math.toRadians(fovDeg) / 2.0));
        float[] m = new float[16];
        // col 0
        m[0] = f / aspect;
        // col 1
        m[5] = f;
        // col 2
        m[10] = (far + near) / (near - far);
        m[11] = -1.0f;
        // col 3
        m[14] = (2.0f * far * near) / (near - far);
        return m;
    }

    /** Builds row-major 3x3 rotation Rz * Rx * Ry matching the PyTorch reference script. */
    private static float[] rotYxzRowMajor(float yawDeg, float pitchDeg, float rollDeg) {
        double y = Math.toRadians(yawDeg);
        double p = Math.toRadians(pitchDeg);
        double r = Math.toRadians(rollDeg);
        float cy = (float) Math.cos(y), sy = (float) Math.sin(y);
        float cp = (float) Math.cos(p), sp = (float) Math.sin(p);
        float cr = (float) Math.cos(r), sr = (float) Math.sin(r);
        float[] ry = {cy, 0, sy, 0, 1, 0, -sy, 0, cy};
        float[] rx = {1, 0, 0, 0, cp, -sp, 0, sp, cp};
        float[] rz = {cr, -sr, 0, sr, cr, 0, 0, 0, 1};
        return mul(mul(rz, rx), ry);
    }

    private static float[] mul(float[] a, float[] b) {
        float[] c = new float[9];
        for (int row = 0; row < 3; row++) {
            for (int col = 0; col < 3; col++) {
                c[row * 3 + col] = a[row * 3] * b[col]
                        + a[row * 3 + 1] * b[3 + col]
                        + a[row * 3 + 2] * b[6 + col];
            }
        }
        return c;
    }

    @Test
    void matchesPyTorchBuildRotationHomographyUvExactly() {
        float aspect = 3440.0f / 1440.0f;
        float[] pa = perspectiveGlColMajor(70.0f, aspect, 0.05f, 512.0f);
        float[] pb = perspectiveGlColMajor(74.0f, aspect, 0.05f, 512.0f);
        float[] ra = rotYxzRowMajor(15.0f, -8.0f, 2.0f);
        float[] rb = rotYxzRowMajor(22.5f, -3.5f, -1.0f);

        float[] h01 = CameraRotationTracker.buildRotationHomographyUv(pa, ra, pb, rb);
        float[] h10 = CameraRotationTracker.buildRotationHomographyUv(pb, rb, pa, ra);
        assertNotNull(h01);
        assertNotNull(h10);

        float[] expectedH01 = {
                1.5960141f, 0.0330094f, -0.1731891f,
                0.4970900f, 1.3636070f, -0.3147202f,
                0.6215972f, 0.1422931f,  1.0f
        };
        float[] expectedH10 = {
                0.6520542f, -0.0266921f, 0.1045280f,
                -0.3207142f, 0.7887618f, 0.1926950f,
                -0.3596796f, -0.0956436f, 1.0f
        };
        for (int i = 0; i < 9; i++) {
            assertEquals(expectedH01[i], h01[i], 1.0e-5f, "H01[" + i + "]");
            assertEquals(expectedH10[i], h10[i], 1.0e-5f, "H10[" + i + "]");
        }
    }

    @Test
    void identicalCamerasProduceExactIdentity() {
        float[] p = perspectiveGlColMajor(70.0f, 16.0f / 9.0f, 0.05f, 512.0f);
        float[] r = rotYxzRowMajor(-42.0f, 19.0f, 0.0f);
        float[] h = CameraRotationTracker.buildRotationHomographyUv(p, r, p, r);
        assertNotNull(h);
        float[] id = CameraRotationTracker.identityHomography();
        for (int i = 0; i < 9; i++) {
            assertEquals(id[i], h[i], 1.0e-5f, "I[" + i + "]");
        }
    }
}
