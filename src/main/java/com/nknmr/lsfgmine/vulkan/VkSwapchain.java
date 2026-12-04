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

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.config.LsfgConfig;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkExtent2D;
import org.lwjgl.vulkan.VkPresentInfoKHR;
import org.lwjgl.vulkan.VkSurfaceCapabilitiesKHR;
import org.lwjgl.vulkan.VkSurfaceFormatKHR;
import org.lwjgl.vulkan.VkSurfaceFullScreenExclusiveInfoEXT;
import org.lwjgl.vulkan.VkSwapchainCreateInfoKHR;

import java.nio.IntBuffer;
import java.nio.LongBuffer;

import static org.lwjgl.vulkan.EXTFullScreenExclusive.VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT;
import static org.lwjgl.vulkan.EXTFullScreenExclusive.VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT;
import static org.lwjgl.vulkan.EXTFullScreenExclusive.VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT;

import static org.lwjgl.vulkan.KHRSurface.VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
import static org.lwjgl.vulkan.KHRSurface.VK_PRESENT_MODE_FIFO_KHR;
import static org.lwjgl.vulkan.KHRSurface.VK_PRESENT_MODE_IMMEDIATE_KHR;
import static org.lwjgl.vulkan.KHRSurface.VK_PRESENT_MODE_MAILBOX_KHR;
import static org.lwjgl.vulkan.KHRSurface.vkGetPhysicalDeviceSurfaceCapabilitiesKHR;
import static org.lwjgl.vulkan.KHRSurface.vkGetPhysicalDeviceSurfaceFormatsKHR;
import static org.lwjgl.vulkan.KHRSurface.vkGetPhysicalDeviceSurfacePresentModesKHR;
import static org.lwjgl.vulkan.KHRSwapchain.VK_ERROR_OUT_OF_DATE_KHR;
import static org.lwjgl.vulkan.KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
import static org.lwjgl.vulkan.KHRSwapchain.VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
import static org.lwjgl.vulkan.KHRSwapchain.VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
import static org.lwjgl.vulkan.KHRSwapchain.VK_SUBOPTIMAL_KHR;
import static org.lwjgl.vulkan.KHRSwapchain.vkAcquireNextImageKHR;
import static org.lwjgl.vulkan.KHRSwapchain.vkCreateSwapchainKHR;
import static org.lwjgl.vulkan.KHRSwapchain.vkDestroySwapchainKHR;
import static org.lwjgl.vulkan.KHRSwapchain.vkGetSwapchainImagesKHR;
import static org.lwjgl.vulkan.KHRSwapchain.vkQueuePresentKHR;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_B8G8R8A8_UNORM;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_R8G8B8A8_UNORM;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_UNDEFINED;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_USAGE_TRANSFER_DST_BIT;
import static org.lwjgl.vulkan.VK10.VK_NOT_READY;
import static org.lwjgl.vulkan.VK10.VK_SHARING_MODE_EXCLUSIVE;
import static org.lwjgl.vulkan.VK10.VK_SUCCESS;
import static org.lwjgl.vulkan.VK10.VK_TIMEOUT;

/**
 * The Vulkan swapchain that replaces {@code glfwSwapBuffers} as the way frames reach the
 * screen.
 * <p>
 * Presentation is taken over wholesale rather than shared, because the point of the mod is
 * to put more images on screen than the game renders, and OpenGL's presentation offers no
 * way to do that. Everything Minecraft draws still goes through OpenGL and lands in its own
 * framebuffer; only the final hand-off to the compositor changes.
 * <p>
 * The image count is deliberately generous. Every generated frame needs an image of its
 * own in flight alongside the real one, so a chain sized for single-frame presentation
 * would stall the moment interpolation is switched on.
 */
public final class VkSwapchain implements AutoCloseable {
    /** Returned by {@link #acquire} when the chain no longer matches the surface. */
    public static final int OUT_OF_DATE = -1;

    /** Returned when a bounded acquire found no image in time, which is not a fault. */
    public static final int TIMEOUT = -2;

    /** Returned by {@link #presentStatus} when the present succeeded cleanly. */
    public static final int PRESENT_OK = 0;

    /**
     * Returned by {@link #presentStatus} when the driver accepted the frame but flagged the
     * chain suboptimal (common transiently on Windows/DWM during focus/alt-tab transitions).
     */
    public static final int PRESENT_SUBOPTIMAL = 1;

    /** Returned by {@link #presentStatus} when the chain is out of date and must be rebuilt. */
    public static final int PRESENT_OUT_OF_DATE = 2;

    private final VkContext context;
    private final long surface;
    private final long swapchain;
    private final long[] images;
    private final int format;
    private final int width;
    private final int height;
    private final boolean vsync;
    private final boolean paced;
    private final boolean displaySynced;
    /** Whether this swapchain was created with latency mode declared. */
    private final boolean latencyEnabled;
    private final int surfaceMinImageCount;

    private VkSwapchain(
            VkContext context,
            long surface,
            long swapchain,
            long[] images,
            int format,
            int width,
            int height,
            boolean vsync,
            boolean paced,
            boolean displaySynced,
            int surfaceMinImageCount,
            boolean latencyEnabled
    ) {
        this.latencyEnabled = latencyEnabled;
        this.context = context;
        this.surface = surface;
        this.swapchain = swapchain;
        this.images = images;
        this.format = format;
        this.width = width;
        this.height = height;
        this.vsync = vsync;
        this.paced = paced;
        this.displaySynced = displaySynced;
        this.surfaceMinImageCount = surfaceMinImageCount;
    }

    /**
     * Creates a swapchain sized to the surface.
     *
     * @param extraImages images to reserve beyond the driver minimum, one per generated
     *                    frame that may be in flight
     * @return the new chain, or {@code null} when the surface currently has no area, which
     *         is what a minimised window looks like
     */
    public static VkSwapchain create(
            VkContext context,
            long surface,
            boolean vsync,
            int extraImages
    ) {
        return create(context, surface, vsync, extraImages, false);
    }

    /**
     * Checks whether the surface currently reports a non-zero drawable extent.
     * <p>
     * Used before retiring an existing swapchain via {@code oldSwapchain}: per the Vulkan
     * specification, passing {@code oldSwapchain} retires it even if creation fails, so we
     * never start a rebuild while the window is minimised or zero-sized.
     */
    public static boolean hasDrawableExtent(VkContext context, long surface) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSurfaceCapabilitiesKHR capabilities = VkSurfaceCapabilitiesKHR.malloc(stack);
            int result = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
                    context.physicalDevice(), surface, capabilities);
            if (result != VK_SUCCESS) {
                return false;
            }
            VkExtent2D extent = capabilities.currentExtent();
            int width = extent.width();
            int height = extent.height();
            return width > 0 && height > 0 && width != 0xFFFFFFFF && height != 0xFFFFFFFF;
        }
    }

    /** Whether the surface's current extent still matches this swapchain's extent. */
    public boolean extentMatchesSurface() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSurfaceCapabilitiesKHR capabilities = VkSurfaceCapabilitiesKHR.malloc(stack);
            int result = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
                    context.physicalDevice(), surface, capabilities);
            if (result != VK_SUCCESS) {
                return false;
            }
            VkExtent2D extent = capabilities.currentExtent();
            return extent.width() == width && extent.height() == height;
        }
    }

    /**
     * As above, but says whether presents are being metered by the mod itself.
     * <p>
     * A paced chain requires MAILBOX when vsync is on and IMMEDIATE when it is off. If the
     * required mode is unavailable, the returned chain remains usable for one-for-one
     * presentation but {@link #paced()} reports that the pacing request was refused.
     */
    public static VkSwapchain create(
            VkContext context,
            long surface,
            boolean vsync,
            int extraImages,
            boolean paced
    ) {
        return create(context, surface, vsync, extraImages, paced, 0L);
    }

    /**
     * Creates a swapchain sized to the surface, optionally retiring {@code oldSwapchain}
     * in place so the Win32 HWND never drops to zero swapchains between rebuilds.
     * <p>
     * Returns {@code null} when the surface currently has no drawable area; in that case
     * {@code vkCreateSwapchainKHR} is never called and {@code oldSwapchain} is NOT retired.
     */
    public static VkSwapchain create(
            VkContext context,
            long surface,
            boolean vsync,
            int extraImages,
            boolean paced,
            long oldSwapchain
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSurfaceCapabilitiesKHR capabilities = VkSurfaceCapabilitiesKHR.malloc(stack);
            VkUtil.check(
                    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(context.physicalDevice(), surface, capabilities),
                    "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"
            );

            VkExtent2D extent = capabilities.currentExtent();
            int width = extent.width();
            int height = extent.height();
            if (width == 0 || height == 0 || width == 0xFFFFFFFF || height == 0xFFFFFFFF) {
                return null;
            }

            int surfaceFormat = chooseFormat(context, surface, stack);
            int presentMode = choosePresentMode(context, surface, vsync, paced, stack);
            boolean pacingAvailable = paced && presentMode == pacedPresentMode(vsync);
            // A FIFO chain still carries a whole batch; the panel spaces it rather than
            // this mod's clock. Kept apart from pacingAvailable, which answers a different
            // question: how many presents a rendered frame may have.
            boolean displaySynced = paced && !pacingAvailable
                    && presentMode == VK_PRESENT_MODE_FIFO_KHR;

            int surfaceMinImageCount = capabilities.minImageCount();
            int requestedImages = surfaceMinImageCount + 1 + Math.max(0, extraImages);
            int minImages = requestedImages;
            boolean imageCountClamped = capabilities.maxImageCount() > 0
                    && requestedImages > capabilities.maxImageCount();
            if (capabilities.maxImageCount() > 0) {
                minImages = Math.min(requestedImages, capabilities.maxImageCount());
            }

            // Reflex has to be declared at creation. Without this the swapchain has no
            // latency state for the sleep to attach to, and every later low-latency call
            // against it fails. Chained only when the device actually enabled the
            // extension, since a driver that does not know the structure type may reject
            // the whole chain.
            // Only when the player has actually asked for it. Declaring latency mode on a
            // swapchain puts the driver into a regime where it expects the application to
            // tell it, every frame, where that frame is - and this mod only does that while
            // Reflex is switched on. Declaring it regardless left the driver tracking
            // frames it was never told anything about: the rendered rate then decayed
            // steadily and came back only when the swapchain was rebuilt, with Reflex
            // switched off the whole time. It looked for five rounds like a fault in
            // Reflex; it was a swapchain created as though Reflex were always on.
            boolean wantsLatency = context.lowLatency() != null
                    && !LsfgConfig.lowLatency().equals("off");
            long pNext = wantsLatency
                    ? NvLowLatency.swapchainLatencyCreateInfo(stack, true) : 0L;
            boolean fseDisallowed = context.fullScreenExclusiveControl();
            if (fseDisallowed) {
                VkSurfaceFullScreenExclusiveInfoEXT fseInfo =
                        VkSurfaceFullScreenExclusiveInfoEXT.calloc(stack)
                                .sType(VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT)
                                .pNext(pNext)
                                .fullScreenExclusive(VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT);
                pNext = fseInfo.address();
            }
            VkSwapchainCreateInfoKHR createInfo = VkSwapchainCreateInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR)
                    .pNext(pNext)
                    .surface(surface)
                    .minImageCount(minImages)
                    .imageFormat(surfaceFormat)
                    .imageColorSpace(VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
                    .imageArrayLayers(1)
                    // The captured frame is blitted straight in; nothing renders to the
                    // swapchain image, so transfer-destination is the only usage needed.
                    .imageUsage(VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                    .imageSharingMode(VK_SHARING_MODE_EXCLUSIVE)
                    .preTransform(capabilities.currentTransform())
                    .compositeAlpha(chooseCompositeAlpha(capabilities))
                    .presentMode(presentMode)
                    .clipped(true)
                    .oldSwapchain(oldSwapchain);
            createInfo.imageExtent().width(width).height(height);

            LongBuffer pSwapchain = stack.mallocLong(1);
            VkUtil.check(
                    vkCreateSwapchainKHR(context.device(), createInfo, null, pSwapchain),
                    "vkCreateSwapchainKHR"
            );
            long swapchain = pSwapchain.get(0);

            IntBuffer count = stack.mallocInt(1);
            VkUtil.check(
                    vkGetSwapchainImagesKHR(context.device(), swapchain, count, null),
                    "vkGetSwapchainImagesKHR"
            );
            LongBuffer pImages = stack.mallocLong(count.get(0));
            VkUtil.check(
                    vkGetSwapchainImagesKHR(context.device(), swapchain, count, pImages),
                    "vkGetSwapchainImagesKHR"
            );
            long[] images = new long[count.get(0)];
            pImages.get(images);

            LSFGMine.LOGGER.info(
                    "Vulkan swapchain: {}x{}, images={}, presentMode={}, vsync={}, "
                            + "pacedRequested={}, paced={}, displaySynced={}, fseDisallowed={}, inPlace={}",
                    width, height, images.length, presentModeName(presentMode), vsync,
                    paced, pacingAvailable, displaySynced, fseDisallowed, oldSwapchain != 0L
            );
            // Not a complaint when FIFO was the point. Display sync asks for it on
            // purpose, and the chain still carries a whole batch - the panel spaces it
            // instead of this mod's clock - so warning that pacing was refused says the
            // opposite of what happened.
            if (paced && !pacingAvailable && !displaySynced) {
                LSFGMine.LOGGER.warn(
                        "Vulkan frame pacing was requested but {} is unavailable for vsync={}; "
                                + "this swapchain is unpaced with {}",
                        presentModeName(pacedPresentMode(vsync)), vsync, presentModeName(presentMode)
                );
            }
            if (imageCountClamped) {
                LSFGMine.LOGGER.warn(
                        "Vulkan swapchain image request was clamped: requested={}, maximum={}, actual={}; "
                                + "the caller must reduce the effective frame multiplier if needed",
                        requestedImages, capabilities.maxImageCount(), images.length
                );
            }
            return new VkSwapchain(
                    context,
                    surface,
                    swapchain,
                    images,
                    surfaceFormat,
                    width,
                    height,
                    vsync,
                    pacingAvailable,
                    displaySynced,
                    surfaceMinImageCount,
                    wantsLatency
            );
        }
    }

    private static int chooseFormat(VkContext context, long surface, MemoryStack stack) {
        IntBuffer count = stack.mallocInt(1);
        VkUtil.check(
                vkGetPhysicalDeviceSurfaceFormatsKHR(context.physicalDevice(), surface, count, null),
                "vkGetPhysicalDeviceSurfaceFormatsKHR"
        );
        VkSurfaceFormatKHR.Buffer formats = VkSurfaceFormatKHR.malloc(count.get(0), stack);
        VkUtil.check(
                vkGetPhysicalDeviceSurfaceFormatsKHR(context.physicalDevice(), surface, count, formats),
                "vkGetPhysicalDeviceSurfaceFormatsKHR"
        );

        // Minecraft renders and presents without an sRGB-encoding step, so a UNORM
        // swapchain reproduces the untouched image. Picking an _SRGB format here would
        // make everything visibly washed out.
        for (VkSurfaceFormatKHR candidate : formats) {
            if (candidate.colorSpace() != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                continue;
            }
            if (candidate.format() == VK_FORMAT_B8G8R8A8_UNORM
                    || candidate.format() == VK_FORMAT_R8G8B8A8_UNORM) {
                return candidate.format();
            }
        }
        if (formats.capacity() == 1 && formats.get(0).format() == VK_FORMAT_UNDEFINED) {
            return VK_FORMAT_B8G8R8A8_UNORM;
        }
        return formats.get(0).format();
    }

    private static int choosePresentMode(
            VkContext context,
            long surface,
            boolean vsync,
            boolean paced,
            MemoryStack stack
    ) {
        if (vsync && !paced) {
            // FIFO is the only mode guaranteed to exist, and it is what vsync means.
            return VK_PRESENT_MODE_FIFO_KHR;
        }

        // Let the panel follow us, when the panel can.
        //
        // A variable-refresh display holds each frame for exactly as long as the
        // application asks, which is what makes a generated frame land where it was meant
        // to. It engages on a FIFO chain: the driver then paces the panel to our rate
        // instead of pacing us to a fixed one, so the usual objection to FIFO - that a
        // present blocks until the next boundary - does not apply while we stay under the
        // panel's ceiling.
        //
        // Lossless Scaling runs this way on this machine (GsyncSupport in its settings),
        // with the same multiplier and the same flow scale as this mod, and the person
        // testing reports its result feels different at identical frame rates. This is the
        // one difference between the two that is not about the interpolation.
        //
        // Off by default because it has to be measured, not argued: if the panel is not in
        // variable-refresh mode, FIFO is exactly the blocking present the objection
        // describes.
        if (com.nknmr.lsfgmine.config.LsfgConfig.displaySync()) {
            return VK_PRESENT_MODE_FIFO_KHR;
        }

        IntBuffer count = stack.mallocInt(1);
        VkUtil.check(
                vkGetPhysicalDeviceSurfacePresentModesKHR(context.physicalDevice(), surface, count, null),
                "vkGetPhysicalDeviceSurfacePresentModesKHR"
        );
        IntBuffer modes = stack.mallocInt(count.get(0));
        VkUtil.check(
                vkGetPhysicalDeviceSurfacePresentModesKHR(context.physicalDevice(), surface, count, modes),
                "vkGetPhysicalDeviceSurfacePresentModesKHR"
        );

        boolean immediate = false;
        boolean mailbox = false;
        for (int i = 0; i < modes.capacity(); i++) {
            int mode = modes.get(i);
            immediate |= mode == VK_PRESENT_MODE_IMMEDIATE_KHR;
            mailbox |= mode == VK_PRESENT_MODE_MAILBOX_KHR;
        }
        if (paced) {
            int required = pacedPresentMode(vsync);
            if ((required == VK_PRESENT_MODE_MAILBOX_KHR && mailbox)
                    || (required == VK_PRESENT_MODE_IMMEDIATE_KHR && immediate)) {
                return required;
            }
            // The chain remains usable for one-for-one fallback, but the constructor marks
            // it unpaced so the caller cannot accidentally schedule extra presents on it.
            if (vsync) {
                return VK_PRESENT_MODE_FIFO_KHR;
            }
        }

        // Immediate is preferred over mailbox with vsync off: mailbox still paces to the
        // refresh rate, which would silently discard the extra frames this mod exists to
        // produce.
        if (immediate) {
            return VK_PRESENT_MODE_IMMEDIATE_KHR;
        }
        return mailbox ? VK_PRESENT_MODE_MAILBOX_KHR : VK_PRESENT_MODE_FIFO_KHR;
    }

    /** Whether the panel is spacing the batch because this mod asked it to. */
    public boolean displaySynced() {
        return displaySynced;
    }

    private static int pacedPresentMode(boolean vsync) {
        return vsync ? VK_PRESENT_MODE_MAILBOX_KHR : VK_PRESENT_MODE_IMMEDIATE_KHR;
    }

    private static int chooseCompositeAlpha(VkSurfaceCapabilitiesKHR capabilities) {
        int supported = capabilities.supportedCompositeAlpha();
        int opaque = org.lwjgl.vulkan.KHRSurface.VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        if ((supported & opaque) != 0) {
            return opaque;
        }
        // Fall back to the lowest set bit; the surface must support at least one.
        return Integer.lowestOneBit(supported);
    }

    private static String presentModeName(int mode) {
        return switch (mode) {
            case VK_PRESENT_MODE_FIFO_KHR -> "FIFO";
            case VK_PRESENT_MODE_IMMEDIATE_KHR -> "IMMEDIATE";
            case VK_PRESENT_MODE_MAILBOX_KHR -> "MAILBOX";
            default -> "mode " + mode;
        };
    }

    /**
     * Acquires the next image.
     *
     * @return the image index, or {@link #OUT_OF_DATE} when the chain must be rebuilt
     */
    public int acquire(long imageAvailableSemaphore) {
        return acquire(imageAvailableSemaphore, Long.MAX_VALUE);
    }

    /**
     * As above, but gives up after {@code timeoutNanos} instead of blocking indefinitely.
     * <p>
     * A thread that owns the queue cannot afford an unbounded wait here: a minimised window
     * or a chain being replaced would park it where nothing can reach it, including the
     * request to shut down.
     */
    public int acquire(long imageAvailableSemaphore, long timeoutNanos) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer pIndex = stack.mallocInt(1);
            int result = vkAcquireNextImageKHR(
                    context.device(),
                    swapchain,
                    timeoutNanos,
                    imageAvailableSemaphore,
                    0L,
                    pIndex
            );
            if (result == VK_TIMEOUT || result == VK_NOT_READY) {
                return TIMEOUT;
            }
            if (result == VK_ERROR_OUT_OF_DATE_KHR
                    || result == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) {
                return OUT_OF_DATE;
            }
            if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
                VkUtil.check(result, "vkAcquireNextImageKHR");
            }
            return pIndex.get(0);
        }
    }

    /**
     * Queues the image for display.
     *
     * @return {@code false} when the chain must be rebuilt
     */
    public boolean present(int imageIndex, long waitSemaphore) {
        return present(imageIndex, waitSemaphore, 0L);
    }

    /**
     * Presents, and tells the driver which frame this was.
     *
     * @return {@code false} when the chain is out of date or suboptimal
     */
    public boolean present(int imageIndex, long waitSemaphore, long presentId) {
        return presentStatus(imageIndex, waitSemaphore, presentId) == PRESENT_OK;
    }

    /**
     * Presents one image and separates {@link #PRESENT_SUBOPTIMAL} (image was accepted and
     * shown) from {@link #PRESENT_OUT_OF_DATE} (image was rejected and rebuild is required).
     * <p>
     * The id is what ties a present back to the markers raised for the same frame, so
     * Reflex is measuring one frame's journey rather than an average of several. Zero means
     * no id, which is what a device without the extension gets.
     */
    public int presentStatus(int imageIndex, long waitSemaphore, long presentId) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            long presentIdInfo = 0L;
            // And an id only where the driver is tracking them. A present id on a
            // swapchain with no latency mode is a structure the driver has no use for.
            if (presentId != 0L && latencyEnabled) {
                // VkPresentIdKHR: sType, pNext, swapchainCount, pad, pPresentIds.
                presentIdInfo = stack.ncalloc(8, 1, 32);
                org.lwjgl.system.MemoryUtil.memPutInt(presentIdInfo, 1000294001);
                org.lwjgl.system.MemoryUtil.memPutAddress(presentIdInfo + 8, 0L);
                org.lwjgl.system.MemoryUtil.memPutInt(presentIdInfo + 16, 1);
                org.lwjgl.system.MemoryUtil.memPutAddress(
                        presentIdInfo + 24,
                        org.lwjgl.system.MemoryUtil.memAddress(stack.longs(presentId)));
            }
            VkPresentInfoKHR presentInfo = VkPresentInfoKHR.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PRESENT_INFO_KHR)
                    .pNext(presentIdInfo)
                    // VkPresentInfoKHR is the exception: LWJGL does set its
                    // waitSemaphoreCount from the buffer. VkSubmitInfo does not, which is
                    // why every submission in PresentThread has to say the count itself.
                    .pWaitSemaphores(stack.longs(waitSemaphore))
                    .swapchainCount(1)
                    .pSwapchains(stack.longs(swapchain))
                    .pImageIndices(stack.ints(imageIndex));

            int result = vkQueuePresentKHR(context.queue(), presentInfo);
            if (result == VK_ERROR_OUT_OF_DATE_KHR
                    || result == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) {
                return PRESENT_OUT_OF_DATE;
            }
            if (result == VK_SUBOPTIMAL_KHR) {
                return PRESENT_SUBOPTIMAL;
            }
            VkUtil.check(result, "vkQueuePresentKHR");
            return PRESENT_OK;
        }
    }

    public long image(int index) {
        return images[index];
    }

    /**
     * The actual number of images supplied by the implementation.
     * <p>
     * A caller requesting multiplier {@code M} passes {@code extraImages = M - 1} and must
     * compare this value with {@code surfaceMinImageCount() + M}. If it is smaller, the
     * maximum safe effective multiplier is {@code imageCount() - surfaceMinImageCount()}.
     */
    /** The raw handle, which the low-latency extension is addressed against. */
    public long handle() {
        return swapchain;
    }

    public int imageCount() {
        return images.length;
    }

    /** The surface minimum used to derive the requested and effective multiplier. */
    public int surfaceMinImageCount() {
        return surfaceMinImageCount;
    }

    public int width() {
        return width;
    }

    public int height() {
        return height;
    }

    public int format() {
        return format;
    }

    public boolean vsync() {
        return vsync;
    }

    /** Whether this chain accepted the requested host-paced present mode. */
    public boolean paced() {
        return paced;
    }

    public long surface() {
        return surface;
    }

    /**
     * Whether latency mode was declared when this chain was created. The low-latency calls
     * are only ever made against a chain that says yes.
     */
    public boolean latencyEnabled() {
        return latencyEnabled;
    }

    @Override
    public void close() {
        vkDestroySwapchainKHR(context.device(), swapchain, null);
    }
}
