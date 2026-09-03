/*
 * LSFGMine - Lossless Scaling frame generation inside Minecraft.
 * Copyright (C) 2026 nknmr
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nknmr.lsfgmine.vulkan;

import org.lwjgl.system.JNI;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkDevice;

import static org.lwjgl.system.MemoryUtil.memPutAddress;
import static org.lwjgl.system.MemoryUtil.memPutInt;
import static org.lwjgl.system.MemoryUtil.memPutLong;
import static org.lwjgl.vulkan.VK10.vkGetDeviceProcAddr;

/**
 * {@code VK_NV_low_latency2}, which is what NVIDIA Reflex is on Vulkan.
 * <p>
 * Written out by hand rather than taken from LWJGL, because the bindings for this
 * extension first appear in LWJGL 3.4.1 and Minecraft 1.21.1 ships 3.3.3. Raising the
 * version for one extension would mean running the game's own windowing and OpenGL against
 * a core library it was not built with, which is a far larger risk than laying out four
 * small structures. The entry points are fetched from the device and the structures are
 * built on the stack; nothing here needs a native library of its own.
 * <p>
 * The whole extension lives in the driver the user already has. Nothing is downloaded and
 * nothing is redistributed - the same shape as this mod's relationship with
 * {@code Lossless.dll}.
 * <p>
 * What it buys: Reflex holds the render thread back until the GPU is ready for it, so the
 * queue of work waiting ahead of the frame stops growing. It does <em>not</em> shorten the
 * half a rendered period this mod deliberately holds the real frame back by - that is the
 * price of having somewhere to put a generated frame, and no low-latency mode can refund
 * it.
 */
public final class NvLowLatency {
    /** {@code VK_NV_low_latency2}. */
    public static final String EXTENSION_NAME = "VK_NV_low_latency2";
    /** {@code VK_KHR_present_id}, which the sleep needs to tell frames apart. */
    public static final String PRESENT_ID_EXTENSION_NAME = "VK_KHR_present_id";

    private static final int STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO = 1000505000;
    private static final int STRUCTURE_TYPE_LATENCY_SLEEP_INFO = 1000505001;
    private static final int STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO = 1000505002;
    /** For {@link #swapchainLatencyCreateInfo}, chained onto swapchain creation. */
    public static final int STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO = 1000505007;

    public static final int MARKER_SIMULATION_START = 0;
    public static final int MARKER_SIMULATION_END = 1;
    public static final int MARKER_RENDERSUBMIT_START = 2;
    public static final int MARKER_RENDERSUBMIT_END = 3;
    public static final int MARKER_PRESENT_START = 4;
    public static final int MARKER_PRESENT_END = 5;
    public static final int MARKER_INPUT_SAMPLE = 6;
    public static final int MARKER_OUT_OF_BAND_RENDERSUBMIT_START = 8;
    public static final int MARKER_OUT_OF_BAND_RENDERSUBMIT_END = 9;
    public static final int MARKER_OUT_OF_BAND_PRESENT_START = 10;
    public static final int MARKER_OUT_OF_BAND_PRESENT_END = 11;

    private final VkDevice device;
    private final long setLatencySleepMode;
    private final long latencySleep;
    private final long setLatencyMarker;

    private NvLowLatency(VkDevice device, long setLatencySleepMode, long latencySleep,
            long setLatencyMarker) {
        this.device = device;
        this.setLatencySleepMode = setLatencySleepMode;
        this.latencySleep = latencySleep;
        this.setLatencyMarker = setLatencyMarker;
    }

    /**
     * Resolves the three entry points, or returns null when the driver has none.
     * <p>
     * A device that advertises the extension is expected to have all three. Checking each
     * anyway costs nothing and turns a driver that half-implements it into a feature that
     * is simply unavailable rather than a crash on the first frame.
     */
    public static NvLowLatency create(VkDevice device) {
        long mode = vkGetDeviceProcAddr(device, "vkSetLatencySleepModeNV");
        long sleep = vkGetDeviceProcAddr(device, "vkLatencySleepNV");
        long marker = vkGetDeviceProcAddr(device, "vkSetLatencyMarkerNV");
        if (mode == 0L || sleep == 0L || marker == 0L) {
            return null;
        }
        return new NvLowLatency(device, mode, sleep, marker);
    }

    /**
     * Turns low latency on or off for one swapchain.
     *
     * @param boost         keep the GPU clocks up while the sleep holds the thread back,
     *                      which costs power and buys a little more consistency
     * @param minIntervalUs a floor on the frame interval in microseconds, or zero for none
     */
    public int setSleepMode(long swapchain, boolean enabled, boolean boost, int minIntervalUs) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            long info = stack.ncalloc(8, 1, 32);
            memPutInt(info, STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO);
            memPutAddress(info + 8, 0L);
            memPutInt(info + 16, enabled ? 1 : 0);
            memPutInt(info + 20, boost ? 1 : 0);
            memPutInt(info + 24, minIntervalUs);
            return JNI.callPJPI(device.address(), swapchain, info, setLatencySleepMode);
        }
    }

    /**
     * Blocks the calling thread until the driver says this frame should start.
     * <p>
     * It does not block on its own: it tells the driver to signal {@code semaphore} at
     * {@code value}, and the caller waits on that. Waiting outside any lock the present
     * path also takes matters, because this is the one call here that is meant to be slow.
     */
    public int sleep(long swapchain, long semaphore, long value) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            long info = stack.ncalloc(8, 1, 32);
            memPutInt(info, STRUCTURE_TYPE_LATENCY_SLEEP_INFO);
            memPutAddress(info + 8, 0L);
            memPutLong(info + 16, semaphore);
            memPutLong(info + 24, value);
            return JNI.callPJPI(device.address(), swapchain, info, latencySleep);
        }
    }

    /**
     * Tells the driver where in the frame this thread is, for the frame with that present
     * id. The ids have to match the ones attached to the presents, or the latency model is
     * measuring two different things and calling them one.
     */
    public void marker(long swapchain, long presentId, int marker) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            long info = stack.ncalloc(8, 1, 32);
            memPutInt(info, STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO);
            memPutAddress(info + 8, 0L);
            memPutLong(info + 16, presentId);
            memPutInt(info + 24, marker);
            JNI.callPJPV(device.address(), swapchain, info, setLatencyMarker);
        }
    }

    /**
     * The structure chained onto swapchain creation to say the swapchain may be paced.
     * Without it the sleep has nothing to attach to and every later call fails.
     *
     * @return the address of a structure allocated on {@code stack}
     */
    public static long swapchainLatencyCreateInfo(MemoryStack stack, boolean enabled) {
        long info = stack.ncalloc(8, 1, 24);
        memPutInt(info, STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO);
        memPutAddress(info + 8, 0L);
        memPutInt(info + 16, enabled ? 1 : 0);
        return info;
    }
}
