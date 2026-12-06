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

import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import org.joml.Matrix3f;
import org.joml.Matrix3fc;
import org.joml.Matrix4f;
import org.joml.Matrix4fc;
import org.joml.Quaternionf;

/**
 * Tracks Minecraft's un-jittered world camera matrices and computes analytical 3x3 top-down
 * Vulkan UV homographies {@code H_{0->1}} and {@code H_{1->0}} for pure camera rotation + FOV
 * changes between consecutive captured world frames.
 * <p>
 * Exact Java/JOML twin of {@code ml/mcflow/geometry.py:build_rotation_homography_uv}.
 * Requires no depth buffer: pure rotation + FOV changes map infinitely distant static points
 * via {@code H_{a->b} = T_ndc2uv * P_inf_b * (R_b * R_a^T) * P_inf_a^-1 * T_uv2ndc}.
 * <p>
 * Render-thread only.
 */
public final class CameraRotationTracker {
    /** Jumps larger than 64 blocks in one frame signal a teleport or cut. */
    public static final double TELEPORT_DISTANCE_SQ = 64.0 * 64.0;

    private static final float[] IDENTITY_ROW_MAJOR = {
            1.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 1.0f
    };

    public static final PairHomography IDENTITY_RESET =
            new PairHomography(IDENTITY_ROW_MAJOR, IDENTITY_ROW_MAJOR, true);

    private static boolean capturedThisFrame;
    private static final float[] CURRENT_PROJECTION = new float[16];
    private static final float[] CURRENT_VIEW_ROT = new float[9];
    private static double currentPosX;
    private static double currentPosY;
    private static double currentPosZ;
    private static int currentDimensionHash;

    private static Snapshot previousCaptured;

    public record PairHomography(
            float[] homography01,
            float[] homography10,
            boolean resetHistory
    ) {
    }

    private record Snapshot(
            float[] projection,
            float[] viewRotation,
            double posX,
            double posY,
            double posZ,
            int dimensionHash
    ) {
    }

    private CameraRotationTracker() {
    }

    /** Returns an immutable row-major 3x3 identity homography. */
    public static float[] identityHomography() {
        return IDENTITY_ROW_MAJOR;
    }

    /**
     * Captures un-jittered world projection and view-rotation matrices at the start of
     * {@code LevelRenderer.renderLevel}, before first-person hand rendering mutates matrices.
     */
    public static void onRenderLevelHead(
            Camera camera,
            Matrix4fc frustumMatrix,
            Matrix4fc projectionMatrix
    ) {
        if (camera == null || projectionMatrix == null || !projectionMatrix.isFinite()) {
            return;
        }
        projectionMatrix.get(CURRENT_PROJECTION);
        if (frustumMatrix != null && frustumMatrix.isFinite()) {
            CURRENT_VIEW_ROT[0] = frustumMatrix.m00();
            CURRENT_VIEW_ROT[1] = frustumMatrix.m10();
            CURRENT_VIEW_ROT[2] = frustumMatrix.m20();
            CURRENT_VIEW_ROT[3] = frustumMatrix.m01();
            CURRENT_VIEW_ROT[4] = frustumMatrix.m11();
            CURRENT_VIEW_ROT[5] = frustumMatrix.m21();
            CURRENT_VIEW_ROT[6] = frustumMatrix.m02();
            CURRENT_VIEW_ROT[7] = frustumMatrix.m12();
            CURRENT_VIEW_ROT[8] = frustumMatrix.m22();
        } else {
            Matrix3f rot = new Matrix3f().rotate(camera.rotation().conjugate(new Quaternionf()));
            System.arraycopy(rowMajor3x3(rot), 0, CURRENT_VIEW_ROT, 0, 9);
        }
        currentPosX = camera.getPosition().x;
        currentPosY = camera.getPosition().y;
        currentPosZ = camera.getPosition().z;

        Minecraft mc = Minecraft.getInstance();
        currentDimensionHash = (mc != null && mc.level != null)
                ? mc.level.dimension().location().hashCode()
                : 0;
        capturedThisFrame = true;
    }

    /** Clears previous-frame history (e.g., on world leave, pause, or graph rebuild). */
    public static void reset() {
        capturedThisFrame = false;
        previousCaptured = null;
    }

    /**
     * Advances the pair camera tracker once per frame in {@code VulkanPresenter.endFrame()}.
     * Produces {@code H_{0->1}} (previous -> current) and {@code H_{1->0}} (current -> previous)
     * in row-major 3x3 top-down Vulkan UV coordinates.
     */
    public static PairHomography advancePair(
            boolean worldCaptured,
            boolean inWorld,
            boolean pairFresh
    ) {
        boolean hadCapture = capturedThisFrame;
        capturedThisFrame = false;

        if (!inWorld || !worldCaptured || !hadCapture) {
            previousCaptured = null;
            return IDENTITY_RESET;
        }

        Snapshot current = new Snapshot(
                CURRENT_PROJECTION.clone(),
                CURRENT_VIEW_ROT.clone(),
                currentPosX,
                currentPosY,
                currentPosZ,
                currentDimensionHash
        );
        Snapshot prev = previousCaptured;
        previousCaptured = current;

        if (!pairFresh || isDiscontinuity(prev, current)) {
            return IDENTITY_RESET;
        }

        float[] h01 = buildRotationHomographyUv(
                prev.projection, prev.viewRotation, current.projection, current.viewRotation);
        float[] h10 = buildRotationHomographyUv(
                current.projection, current.viewRotation, prev.projection, prev.viewRotation);
        if (h01 == null || h10 == null) {
            return IDENTITY_RESET;
        }
        return new PairHomography(h01, h10, false);
    }

    /**
     * Pure-Java implementation matching {@code ml/mcflow/geometry.py:build_rotation_homography_uv}.
     *
     * @param projAColMajor16 OpenGL/JOML column-major 4x4 projection matrix A
     * @param rotARowMajor9   standard row-major 3x3 world->view rotation matrix A
     * @param projBColMajor16 OpenGL/JOML column-major 4x4 projection matrix B
     * @param rotBRowMajor9   standard row-major 3x3 world->view rotation matrix B
     * @return row-major 3x3 Vulkan-UV homography {@code H_{a->b}}, or {@code null} if singular
     */
    public static float[] buildRotationHomographyUv(
            float[] projAColMajor16,
            float[] rotARowMajor9,
            float[] projBColMajor16,
            float[] rotBRowMajor9
    ) {
        if (projAColMajor16 == null || projAColMajor16.length != 16
                || projBColMajor16 == null || projBColMajor16.length != 16
                || rotARowMajor9 == null || rotARowMajor9.length != 9
                || rotBRowMajor9 == null || rotBRowMajor9.length != 9) {
            return null;
        }
        float[] pInfA = projectionInfinityRowMajor(projAColMajor16);
        float[] pInfAInv = invert3x3(pInfA);
        if (pInfAInv == null) {
            return null;
        }
        float[] pInfB = projectionInfinityRowMajor(projBColMajor16);
        // relRot = R_b * R_a^T
        float[] relRot = mul3x3(rotBRowMajor9, transpose3x3(rotARowMajor9));
        // H_{a->b} = T_ndc2uv * P_inf_b * relRot * P_inf_a^-1 * T_uv2ndc
        float[] tNdc2Uv = {
                0.5f, 0.0f, 0.5f,
                0.0f, -0.5f, 0.5f,
                0.0f, 0.0f, 1.0f
        };
        float[] tUv2Ndc = {
                2.0f, 0.0f, -1.0f,
                0.0f, -2.0f, 1.0f,
                0.0f, 0.0f, 1.0f
        };
        float[] h = mul3x3(mul3x3(mul3x3(mul3x3(tNdc2Uv, pInfB), relRot), pInfAInv), tUv2Ndc);
        float scale = h[8];
        if (!Float.isFinite(scale)) {
            return null;
        }
        float invScale = Math.abs(scale) > 1.0e-6f ? (1.0f / scale) : 1.0f;
        for (int i = 0; i < 9; i++) {
            h[i] *= invScale;
            if (!Float.isFinite(h[i])) {
                return null;
            }
        }
        return h;
    }

    /** Extracts rows (0, 1, 3) and cols (0, 1, 2) from a column-major 4x4 projection matrix. */
    private static float[] projectionInfinityRowMajor(float[] colMajor16) {
        return new float[]{
                colMajor16[0], colMajor16[4], colMajor16[8],
                colMajor16[1], colMajor16[5], colMajor16[9],
                colMajor16[3], colMajor16[7], colMajor16[11]
        };
    }

    private static float[] rowMajor3x3(Matrix3fc m) {
        return new float[]{
                m.m00(), m.m10(), m.m20(),
                m.m01(), m.m11(), m.m21(),
                m.m02(), m.m12(), m.m22()
        };
    }

    private static float[] transpose3x3(float[] a) {
        return new float[]{
                a[0], a[3], a[6],
                a[1], a[4], a[7],
                a[2], a[5], a[8]
        };
    }

    private static float[] mul3x3(float[] a, float[] b) {
        float[] c = new float[9];
        for (int r = 0; r < 3; r++) {
            for (int col = 0; col < 3; col++) {
                c[r * 3 + col] = a[r * 3] * b[col]
                        + a[r * 3 + 1] * b[3 + col]
                        + a[r * 3 + 2] * b[6 + col];
            }
        }
        return c;
    }

    private static float[] invert3x3(float[] m) {
        float c00 = m[4] * m[8] - m[5] * m[7];
        float c01 = -(m[3] * m[8] - m[5] * m[6]);
        float c02 = m[3] * m[7] - m[4] * m[6];
        float det = m[0] * c00 + m[1] * c01 + m[2] * c02;
        if (!Float.isFinite(det) || Math.abs(det) < 1.0e-8f) {
            return null;
        }
        float invDet = 1.0f / det;
        float c10 = -(m[1] * m[8] - m[2] * m[7]);
        float c11 = m[0] * m[8] - m[2] * m[6];
        float c12 = -(m[0] * m[7] - m[1] * m[6]);
        float c20 = m[1] * m[5] - m[2] * m[4];
        float c21 = -(m[0] * m[5] - m[2] * m[3]);
        float c22 = m[0] * m[4] - m[1] * m[3];
        return new float[]{
                c00 * invDet, c10 * invDet, c20 * invDet,
                c01 * invDet, c11 * invDet, c21 * invDet,
                c02 * invDet, c12 * invDet, c22 * invDet
        };
    }

    static boolean isDiscontinuity(Snapshot prev, Snapshot curr) {
        if (prev == null || curr == null) {
            return true;
        }
        if (prev.dimensionHash != curr.dimensionHash) {
            return true;
        }
        double dx = curr.posX - prev.posX;
        double dy = curr.posY - prev.posY;
        double dz = curr.posZ - prev.posZ;
        return (dx * dx + dy * dy + dz * dz) > TELEPORT_DISTANCE_SQ;
    }
}
