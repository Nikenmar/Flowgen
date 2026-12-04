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

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.config.LosslessLocator;
import com.nknmr.lsfgmine.compat.BlurStrength;
import com.nknmr.lsfgmine.compat.RuntimeSafety;
import com.nknmr.lsfgmine.config.LsfgConfig;
import com.nknmr.lsfgmine.lsfg.LsfgPipelines;
import com.nknmr.lsfgmine.vulkan.LargeStack;
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import net.minecraft.client.Minecraft;
import org.lwjgl.glfw.GLFWNativeWin32;
import org.lwjgl.glfw.GLFWVulkan;
import org.lwjgl.opengl.EXTMemoryObject;
import org.lwjgl.opengl.GL;
import org.lwjgl.opengl.GL11;
import org.lwjgl.opengl.GL15;
import org.lwjgl.opengl.GL21;
import org.lwjgl.opengl.GL30;
import org.lwjgl.opengl.GLCapabilities;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.windows.User32;
import org.lwjgl.vulkan.KHRSurface;
import org.lwjgl.vulkan.KHRWin32Surface;
import org.lwjgl.vulkan.VkWin32SurfaceCreateInfoKHR;
import org.lwjgl.vulkan.VkInstance;

import java.nio.ByteBuffer;
import java.nio.file.Path;
import java.nio.LongBuffer;

/**
 * Owns the presentation takeover, which can be engaged and dropped at any point in a
 * session.
 * <p>
 * Nothing is decided at startup. Minecraft keeps the window and the OpenGL context exactly
 * as it made them; the takeover consists only of replacing the final blit with a Vulkan
 * present on that same window, and suppressing the buffer swap that would have followed.
 * Both are per-frame decisions, so switching on means building a swapchain and switching
 * off means tearing one down. Nothing outlives the choice and nothing needs a restart.
 * <p>
 * The two halves are coupled through {@link #consumeFramePresented()} rather than through
 * the enabled flag. The swap must be suppressed on exactly the frames a Vulkan present
 * replaced it — not whenever the mod happens to be on — or a skipped frame, a failure, or a
 * missing injection turns into a black window.
 * <p>
 * Every method runs on the render thread with Minecraft's OpenGL context current.
 */
public final class Presentation {
    private static VkInstance instance;
    private static long surface;
    private static VkContext context;
    private static VulkanPresenter presenter;
    private static LsfgPipelines lsfg;

    private static boolean started;

    /** True between a successful present and the buffer swap it replaces. */
    private static boolean framePresented;

    /**
     * Incremented inside {@code GameRenderer.render} only when Minecraft actually rendered
     * a frame (past {@code !minecraft.noRender}). Remains 0 if the optional mixin did not
     * apply, which automatically disables background deduplication as a safe fallback.
     */
    private static long renderSerial;
    private static long lastPresentedRenderSerial = -1L;
    private static ViewState lastPresentedView;
    private static int lastPresentedWidth;
    private static int lastPresentedHeight;
    private static long lastPresentedRebuilds = -1L;

    /**
     * Set when this frame's colour buffer was blurred after the world was read out of it.
     * <p>
     * Cleared once a frame at the end of {@link #presentOrBlit}, which is the only point
     * reached on every rendered frame whatever the takeover decided - a frame the presenter
     * refused never gets as far as {@code endFrame}, and a flag left standing there would
     * cost the next frame its interpolation for no reason.
     */
    private static boolean blurDrawn;

    /**
     * How far through its fade that blur is, one when there is no fade to follow. Read at
     * the moment the chain runs, which is the only moment it certainly describes this frame.
     */
    private static float blurStrength;

    /** The window the surface was made for; a different one needs a different surface. */
    private static long surfaceWindow;
    /** When the next attempt to engage may be made, after one the driver refused. */
    private static long retryNotBeforeNanos;
    /** How long to leave the window alone after the driver said it was still busy. */
    private static final long WINDOW_BUSY_BACKOFF_NANOS = 3_000_000_000L;

    /** Set after a failure, so a setup known to be broken is not retried every frame. */
    private static boolean unavailable;
    /** How many mid-frame failures are absorbed before the mod believes them. */
    private static final int MAX_RECENT_FAILURES = 4;
    private static final long FAILURE_WINDOW_NANOS = 30_000_000_000L;
    private static int recentFailures;
    private static long firstRecentFailureNanos;
    /** A reversible reason to stand aside; never written into {@link #unavailable}. */
    private static String environmentReason;
    private static boolean environmentIsWarning;
    private static String reportedEnvironment;
    private static boolean reportedEnvironmentWasWarning;
    private static String unavailableReason;

    private Presentation() {
    }

    /**
     * Engages the takeover if configuration asks for it. Called at the top of every frame
     * and does its work once: there is no earlier point at which both a window and an
     * OpenGL context are guaranteed to exist.
     */
    public static void ensureStarted() {
        if (started) {
            return;
        }
        started = true;
        setEnabled(LsfgConfig.enabled());
    }

    /** Whether frames are currently going through Vulkan. */
    public static boolean engaged() {
        return presenter != null;
    }

    /** Why the takeover is unavailable, or {@code null} while it is fine. */
    public static String unavailableReason() {
        return unavailable ? unavailableReason : null;
    }

    /**
     * The frames shown over the last completed second, for readers outside this mod.
     * <p>
     * This is deliberately a different well from the one {@link #decorateFrameRate} drinks
     * from. That counter is drained by whoever reads it, which is correct where exactly one
     * reader resets it against Minecraft's own one-second tick, and ruinous where two
     * readers share it: each would see a share of the presents and both would report half
     * the truth. The rate keeps its own window, so an overlay reading it costs the debug
     * line nothing.
     */
    public static int shownFramesPerSecond() {
        VulkanPresenter active = presenter;
        // Zero while parked, for the reason given on decorateFrameRate: an overlay reading
        // this is asking what frame generation is doing, and the answer is nothing.
        return active == null || active.parked() ? 0 : active.shownFramesPerSecond();
    }

    /**
     * Whether the interpolation is producing frames beyond the ones the game drew, as
     * opposed to merely passing the game's own through the Vulkan swapchain.
     */
    public static boolean isGenerating() {
        VulkanPresenter active = presenter;
        return active != null && active.isGenerating();
    }

    /**
     * Rewrites Minecraft's frame rate line to separate what was drawn from what was shown.
     * <p>
     * The two stop being the same number the moment interpolation is on, and that
     * difference is the whole point of the mod, so it is worth reading directly rather
     * than inferring from a counter that no longer means what it used to. The presented
     * figure is measured, not the rendered one multiplied by the setting: if the extra
     * frames are not actually reaching the screen, the line says so.
     */
    public static String decorateFrameRate(String original) {
        VulkanPresenter active = presenter;
        // A parked presenter is the switch in its off position. It still owns the window
        // and still puts every frame on the screen, because handing the window back is
        // what cannot be undone - but none of that is this line's business. With the box
        // unticked the debug line reads exactly as it would with the mod uninstalled.
        if (active == null || active.parked() || !engaged() || lsfg == null
                || !original.contains(" fps")) {
            // Read the counter only when the line is going to use it. Draining it on a
            // frame that then returns the vanilla string loses a second of presents, and
            // the next line reports the ratio as zero.
            return original;
        }
        int presented = active.getAndResetShownFrames();
        if (presented == 0) {
            // Nothing of ours reached the screen this second - the mod is stood down, or
            // between engagements - so the counter is the game's own and is left alone.
            // Rewriting it to read zero says the opposite of what is happening.
            return original;
        }
        int space = original.indexOf(' ');
        if (space <= 0) {
            return original;
        }
        String rendered = original.substring(0, space);
        String rest = original.substring(space + " fps".length());
        // The measured ratio, not the configured multiplier. The setting says what was
        // asked for; only this says what arrived, and the whole point of splitting shown
        // from rendered was to be able to tell those apart at a glance. A line reading
        // 1.0X while the multiplier is 4 is the fault reporting itself.
        return presented + " " + ratio(presented, rendered) + "XLSFG fps (" + rendered + " fps)" + rest;
    }

    /** Formats shown against rendered to one decimal, or the multiplier when unreadable. */
    private static String ratio(int presented, String rendered) {
        try {
            int drawn = Integer.parseInt(rendered.trim());
            if (drawn > 0) {
                return String.format(java.util.Locale.ROOT, "%.1f", presented / (double) drawn);
            }
        } catch (NumberFormatException exception) {
            // Vanilla changed the shape of the line; fall through to the setting.
        }
        return String.valueOf(LsfgConfig.multiplier());
    }

    /**
     * Reports whether this frame was presented by Vulkan, and clears the flag.
     * <p>
     * Read once per frame by the buffer-swap hook. A false answer means Minecraft's own
     * presentation must go ahead, which is what makes every failure path here degrade to
     * an unmodified game rather than to a blank screen.
     */
    /**
     * Records a few frames, a moment from now, because someone asked.
     * <p>
     * The dump used to arm itself when the graph was built and start on a timer, which put
     * it wherever the scene happened to be a few seconds after a world loaded. Every dump
     * taken that way caught a still picture, and a still picture is where a generated frame
     * and a real one are meant to be identical - so it measured the noise floor and settled
     * nothing. The person watching knows when they are moving. This lets them say so.
     *
     * @return what to tell them, or null when it started
     */
    public static String requestDump(int frames, long delayNanos) {
        VulkanPresenter active = presenter;
        if (active == null) {
            return "The mod is not presenting, so there is nothing to record.";
        }
        return active.requestDump(frames, delayNanos);
    }

    /** Says in chat where the dump landed, on the thread that owns the chat. */
    static void announceDump(java.nio.file.Path where) {
        Minecraft client = Minecraft.getInstance();
        client.execute(() -> {
            if (client.gui != null) {
                client.gui.getChat().addMessage(net.minecraft.network.chat.Component.literal(
                        "LSFGMine: frames written to "
                                + (where == null ? "the debug folder" : where.toString())));
            }
        });
    }

    public static boolean consumeFramePresented() {
        boolean presented = framePresented;
        framePresented = false;
        return presented;
    }

    /**
     * Turns the takeover on or off. Safe to call at any time from the render thread,
     * including from a settings screen with the game running behind it.
     */
    /**
     * The switch. Its argument is already in the config by the time this is called, and
     * the environment check below is the one place that decides what to do about it - so
     * the switch does nothing here but ask that question a frame early.
     */
    public static void setEnabled(boolean enabled) {
        applyEnvironment();
    }

    /**
     * Two things the loader cannot check, asked again on every frame.
     * <p>
     * Iris being installed proves the jar resolved. It proves nothing about a shader pack
     * being <em>active</em>, and nothing about the window not being in exclusive fullscreen
     * (if built-in borderless was turned off) - and both of those are silent failures. Without a pack
     * the interpolation is visibly wrong on foliage; in exclusive fullscreen Windows
     * re-cuts the card's memory budget and everything slows several-fold over twenty
     * seconds while nothing fails and nothing leaks, which cost days of looking in the
     * wrong place.
     * <p>
     * Both stand the takeover down rather than refusing it. The permanent refusal next door
     * is for a setup that is known to be broken - no Vulkan, missing extensions, a lost
     * device - and neither of these is that: both are choices a person can undo in the next
     * second, and a mod that latches itself off because a shader pack was briefly unloaded
     * reads as broken. Standing down gives the window back to OpenGL and comes straight
     * back when the condition clears.
     * <p>
     * What cannot be read is reported once and then allowed: refusing on a probe that
     * failed would disable a working setup for a reason that is our fault, not the
     * player's.
     */
    static void applyEnvironment() {
        RuntimeSafety.Decision decision = RuntimeSafety.evaluate();
        String reason = decision.blocked() || decision.warning() ? decision.reason() : null;
        boolean warning = decision.warning() && !decision.blocked();
        if (!java.util.Objects.equals(reason, reportedEnvironment)
                || warning != reportedEnvironmentWasWarning) {
            reportedEnvironment = reason;
            reportedEnvironmentWasWarning = warning;
            if (reason == null) {
                LSFGMine.LOGGER.info("Presentation is clear to engage");
            } else if (warning) {
                LSFGMine.LOGGER.warn("Presentation continuing: {}", reason);
            } else {
                LSFGMine.LOGGER.warn("Presentation stood down: {}", reason);
            }
        }
        environmentReason = reason;
        environmentIsWarning = warning;
        // Nothing here tears the takeover down any more - not the switch, not a stand
        // down. The window is claimed once and kept: see VulkanPresenter.setParked for what
        // giving it back actually costs. Only a real failure, or the window closing, ends
        // it now.
        boolean wanted = LsfgConfig.enabled() && !decision.blocked();
        VulkanPresenter active = presenter;
        if (active != null) {
            active.setParked(!wanted);
            Minecraft client = Minecraft.getInstance();
            if (client != null && client.options != null) {
                active.setVsync(Boolean.TRUE.equals(client.options.enableVsync().get()));
            }
            refreshFrameGeneration(active);
            return;
        }
        if (wanted && System.nanoTime() >= retryNotBeforeNanos) {
            engage();
        }
    }

    /** Why the takeover is standing aside, or null when nothing is in its way. */
    public static String environmentReason() {
        return environmentReason;
    }

    /** Whether that reason is only something this mod could not read. */
    public static boolean environmentIsWarning() {
        return environmentIsWarning;
    }

    private static void engage() {
        if (unavailable) {
            return;
        }
        try {
            requireOpenGlSupport();
            if (!GLFWVulkan.glfwVulkanSupported()) {
                throw new VkUtil.VulkanException("GLFW reports no Vulkan loader on this system");
            }

            long window = Minecraft.getInstance().getWindow().getWindow();
            byte[] deviceUuid = openGlDeviceUuid();

            // Instance and device creation both enumerate driver extensions, which needs
            // more off-heap stack than the render thread has left. The surface stays here
            // between them because it belongs to the window, and it has to exist before a
            // device can be checked for the ability to present to it.
            // Both outlive a teardown, on purpose.
            //
            // Handing the window back and then asking for it again is what did not work:
            // the second surface on the same HWND was refused with
            // VK_ERROR_NATIVE_WINDOW_IN_USE_KHR, a minute after the first was destroyed and
            // for the rest of the session. Switching frame generation off and on again is
            // an ordinary thing to do, so the window is claimed once and kept - it costs an
            // instance and a surface, neither of which holds any of the card - and only the
            // device, the images and the worker come and go with the switch.
            if (instance == null) {
                instance = LargeStack.call("creating the Vulkan instance", VkContext::createInstance);
            }
            if (surface == 0L || surfaceWindow != window) {
                if (surface != 0L) {
                    KHRSurface.vkDestroySurfaceKHR(instance, surface, null);
                    surface = 0L;
                }
                surface = createSurface(instance, window);
                surfaceWindow = window;
            }
            // The device is kept as well, and this is the one that mattered.
            //
            // A worker restart - which happens on every resize, every out-of-date
            // swapchain, every change of multiplier - builds a new swapchain on the same
            // surface and the same device, and has never once been refused. Switching the
            // mod off and on again did exactly the same thing except that the device was
            // destroyed in between, and every swapchain after that was refused with
            // VK_ERROR_NATIVE_WINDOW_IN_USE_KHR for the rest of the session. The window
            // binding outlives the device that made it on this driver, so the device that
            // made it stays.
            //
            // It holds a command pool and nothing else; the images, the transport buffers
            // and the twenty-six passes are still freed when the switch goes off, which is
            // where all one hundred and ninety-five megabytes were.
            if (context == null) {
                VkInstance createdInstance = instance;
                long createdSurface = surface;
                context = LargeStack.call(
                        "selecting the Vulkan device",
                        () -> VkContext.create(createdInstance, createdSurface, deviceUuid)
                );
            }

            VulkanPresenter created = new VulkanPresenter(context, surface);

            // Published last: this field is what every other entry point reads, so it must
            // not become visible until everything behind it exists.
            presenter = created;
            loadFrameGeneration();
            LSFGMine.LOGGER.info(
                    "Presenting through Vulkan on {} (OpenGL context: {})",
                    context.deviceName(),
                    GL11.glGetString(GL11.GL_VERSION)
            );
        } catch (Throwable throwable) {
            // Throwable rather than RuntimeException: LWJGL reports an exhausted off-heap
            // stack as OutOfMemoryError, which is mod-local and recoverable despite the
            // type. Letting one escape turns a feature that could simply switch itself off
            // into a dead game, which is the one outcome this mod must never produce.
            unavailable = true;
            unavailableReason = String.valueOf(throwable.getMessage());
            LSFGMine.LOGGER.error("Could not take over presentation; Minecraft keeps presenting", throwable);
            teardown();
        }
    }

    /**
     * Compiles the frame generation passes, if a copy of Lossless Scaling can be found.
     * <p>
     * Failing is not fatal and never touches presentation: without these the mod simply
     * shows every frame once, which is what it does today anyway. Compiling them here
     * rather than on the first interpolated frame means a shader the driver rejects is
     * reported when the feature is switched on.
     */
    private static void loadFrameGeneration() {
        Path dll = LosslessLocator.find();
        if (dll == null) {
            LSFGMine.LOGGER.info("Lossless Scaling was not found; frames are presented one for one");
            return;
        }
        compiledPerformance = LsfgConfig.performance();
        compiledHdr = LsfgConfig.hdr();
        compileAttempted = true;
        if (compiledHdr) {
            // InteropBuffer, FrameImage and CompositePass are 8-bit RGBA8; passing hdr=true
            // would patch the generate shader to rgba16f against an RGBA8 storage image.
            LSFGMine.LOGGER.warn(
                    "hdr=true is configured, but the OpenGL capture transport is 8-bit RGBA8; "
                            + "compiling frame generation in 8-bit SDR mode");
        }
        try {
            lsfg = LsfgPipelines.create(
                    context,
                    dll,
                    compiledPerformance,
                    false
            );
            presenter.setFrameGeneration(lsfg);
        } catch (Throwable throwable) {
            lsfg = null;
            LSFGMine.LOGGER.error("Could not compile the frame generation passes", throwable);
        }
    }

    /**
     * The variant the passes were last compiled as, or asked to be when compiling failed.
     * Remembering the attempt rather than the result is what keeps a variant that will not
     * compile from being compiled again on every frame.
     */
    private static boolean compiledPerformance;
    private static boolean compiledHdr;
    private static boolean compileAttempted;

    /**
     * Compiles the passes again when the variant they were compiled as is no longer the one
     * asked for - the performance switch, or HDR.
     * <p>
     * Every other setting applies on the frame it changes, and these two did not apply at
     * all: the passes were compiled once, when the takeover engaged, and nothing asked
     * again. The presenter gives the old passes up first, with everything built on them,
     * and only then are they closed; a worker that will not stop in time leaves all of it
     * as it was, and the question is asked again on the next frame.
     */
    private static void refreshFrameGeneration(VulkanPresenter active) {
        if (!compileAttempted) {
            return;
        }
        if (LsfgConfig.performance() == compiledPerformance && LsfgConfig.hdr() == compiledHdr) {
            return;
        }
        if (!active.releaseFrameGeneration()) {
            return;
        }
        closeQuietly(lsfg, "the frame generation pipelines");
        lsfg = null;
        LSFGMine.LOGGER.info(
                "Compiling the frame generation passes again: performance={}, hdr={}",
                LsfgConfig.performance(), LsfgConfig.hdr());
        loadFrameGeneration();
    }

    /** The compiled frame generation passes, or {@code null} when there are none. */
    public static LsfgPipelines frameGeneration() {
        return lsfg;
    }

    /**
     * Called from {@code GameRenderer.render} once it has passed the {@code noRender} gate,
     * distinguishing a freshly rendered image from a skipped background loop iteration
     * (for example under Dynamic FPS's 15 Hz unfocused loop).
     */
    public static void noteFrameRendered() {
        renderSerial++;
        FrameMetrics.count("fresh_rendered_frames");
    }

    private static void resetPresentedFrameTracking() {
        lastPresentedRenderSerial = -1L;
        lastPresentedView = null;
        lastPresentedWidth = 0;
        lastPresentedHeight = 0;
        lastPresentedRebuilds = -1L;
    }

    private static boolean shouldSkipUnchangedUnfocused(
            VulkanPresenter active, ViewState view, RenderTarget target) {
        return active != null
                && view == ViewState.UNFOCUSED
                && active.windowClaimed()
                && renderSerial > 0L
                && renderSerial == lastPresentedRenderSerial
                && lastPresentedView == ViewState.UNFOCUSED
                && target.width == lastPresentedWidth
                && target.height == lastPresentedHeight
                && active.rebuildTotal() == lastPresentedRebuilds
                && !active.hasPendingMaintenance()
                && !"clear".equals(LsfgConfig.presentTest());
    }

    /**
     * Puts the frame Minecraft just finished on screen — through Vulkan when the takeover
     * is engaged and the frame can be presented, and through Minecraft's own blit
     * otherwise.
     */
    public static void presentOrBlit(RenderTarget target, int windowWidth, int windowHeight) {
        FrameMetrics.count("game_iterations");
        FrameMetrics.report();
        applyEnvironment();
        VulkanPresenter active = presenter;
        ViewState view = active == null ? null : active.observe(ViewState.read());
        if (view == ViewState.HIDDEN && active.windowClaimed()) {
            // Release any claim acquired during captureWorld() before the window became
            // hidden, because present()/endFrame() will not run on this frame.
            active.cancelPendingClaim();
            resetPresentedFrameTracking();
            // Nothing here reaches anyone. Not presented, because a swapchain has nothing
            // to show a minimised window and asking is how a worker ends up rebuilt every
            // frame; not blitted and swapped either, because once a swapchain has existed
            // on this window OpenGL's swaps into it are not shown - so the blit would be a
            // full-screen copy for nobody. The swap is suppressed the same way a Vulkan
            // present suppresses it.
            FrameMetrics.count("hidden_frames");
            framePresented = true;
        } else if (shouldSkipUnchangedUnfocused(active, view, target)) {
            // Dynamic FPS (and similar mods) keep Minecraft's loop ticking at ~15 Hz while
            // skipping GameRenderer.render. Once the latest rendered image is already on
            // the Vulkan swapchain, repeating the PBO readback and present does nothing
            // visible; keep the last swapchain image on screen and suppress the GL swap.
            active.cancelPendingClaim();
            FrameMetrics.count("unchanged_unfocused_frames");
            framePresented = true;
        } else if (present(target)) {
            if (active != null) {
                lastPresentedRenderSerial = renderSerial;
                lastPresentedView = view;
                lastPresentedWidth = target.width;
                lastPresentedHeight = target.height;
                lastPresentedRebuilds = active.rebuildTotal();
            }
        } else if (active != null && active.ownsWindowDisplay()) {
            // A live Vulkan swapchain owns this HWND (for example, mid-way through a brief
            // in-place swapchain rebuild). Never fall back to OpenGL blitToScreen +
            // glfwSwapBuffers while Vulkan is healthy: on exact-size borderless windows, a
            // stray WGL swap steals the composition source from Vulkan and leaves a frozen
            // menu frame or black screen until Alt-Tab.
            active.cancelPendingClaim();
            resetPresentedFrameTracking();
            framePresented = true;
        } else {
            resetPresentedFrameTracking();
            target.blitToScreen(windowWidth, windowHeight);
        }
        blurDrawn = false;
        blurStrength = 0.0f;
    }

    /**
     * Called from the blur post-chain: this frame's colour buffer no longer differs from the
     * captured world by the interface alone. See {@code GameRendererBlurMixin}.
     */
    public static void noteBlurDrawn() {
        blurDrawn = true;
        float strength = BlurStrength.current();
        // A fade nobody can read is a fade that has to be assumed complete. That is the
        // conservative answer - keep the whole frame as the game drew it - and it is what
        // this did before there was a coefficient to follow at all.
        blurStrength = Float.isNaN(strength) ? 1.0f : Math.max(0.0f, Math.min(1.0f, strength));
    }

    /** Whether the blur ran over this frame after the world was captured out of it. */
    static boolean blurDrawn() {
        return blurDrawn;
    }

    /** How much of this frame the composite must keep as the game drew it, zero to one. */
    static float blurStrength() {
        return blurDrawn ? blurStrength : 0.0f;
    }

    private static boolean present(RenderTarget target) {
        VulkanPresenter active = presenter;
        if (active == null) {
            return false;
        }
        try {
            active.throwIfFailed();
            if ("clear".equals(LsfgConfig.presentTest())) {
                boolean presented = active.presentSolidColour();
                framePresented = presented;
                return presented;
            }

            // Vsync is read here rather than hooked: redirecting glfwSwapInterval collides
            // with mods that manage adaptive sync, and the option is the authority anyway.
            active.setVsync(Minecraft.getInstance().options.enableVsync().get());

            int width = target.width;
            int height = target.height;

            // Everything able to decline this frame happens inside beginFrame, before any
            // OpenGL work is committed, so a refusal here costs nothing but a fallback.
            if (active.beginFrame(width, height, false) == 0) {
                // A refused frame goes back to OpenGL, and the mod does not try to be
                // clever about it.
                //
                // It was briefly dropped instead, to keep a single presenter on the window
                // - the argument being that a WGL swap takes the composition source from
                // the Vulkan chain. The argument is sound and the remedy was not: a frame
                // nobody presents is a frame nobody presents, and the two attempts at it
                // produced a still picture the first time and a black flicker the second.
                // Whatever the mod is doing, the game's own presentation is the floor it
                // must never fall through.
                return false;
            }

            long captureStarted = System.nanoTime();
            readIntoSharedBuffer(target.frameBufferId, active.finalGlBuffer(), width, height);
            FrameMetrics.time("final_capture_cpu", System.nanoTime() - captureStarted);
            FrameMetrics.count("final_captures");

            boolean accepted = active.endFrame();
            framePresented = accepted;
            return accepted;
        } catch (Throwable throwable) {
            // Throwable rather than RuntimeException: LWJGL reports an exhausted off-heap
            // stack as OutOfMemoryError, which is mod-local and recoverable despite the
            // type. Letting one escape turns a feature that could simply switch itself off
            // into a dead game, which is the one outcome this mod must never produce.
            absorbMidFrameFailure(throwable, "Presentation failed mid-frame");
            return false;
        }
    }

    /**
     * Reads the world into the buffer the interpolation works from, before the interface is
     * drawn over it.
     * <p>
     * Does nothing when the takeover is not engaged, and on frames where no world is drawn
     * it is simply never reached.
     */
    /**
     * The head of a rendered frame: take its id and let Reflex hold us until the GPU is
     * ready. Called before the game samples input, which is where the latency is won.
     */
    public static void reflexFrameStart() {
        VulkanPresenter active = presenter;
        if (active != null) {
            active.reflexFrameStart();
        }
    }

    /** The frame is over, whichever path it took. Closes the render-submit pair. */
    public static void reflexFrameEnd() {
        VulkanPresenter active = presenter;
        if (active != null) {
            active.reflexFrameEnd();
        }
    }

    /** Simulation is done and its rendering is about to be submitted. */
    public static void reflexRenderStart() {
        VulkanPresenter active = presenter;
        if (active != null) {
            active.reflexRenderStart();
        }
    }

    public static void captureWorld() {
        VulkanPresenter active = presenter;
        if (active == null) {
            return;
        }
        if (!active.wantsWorld()) {
            // Nothing will interpolate it, so reading it back is a full frame of bandwidth
            // spent on an image that is thrown away.
            return;
        }
        try {
            RenderTarget target = Minecraft.getInstance().getMainRenderTarget();
            int width = target.width;
            int height = target.height;
            int worldBuffer = active.beginFrame(width, height, true);
            if (worldBuffer == 0) {
                return;
            }
            long captureStarted = System.nanoTime();
            readIntoSharedBuffer(target.frameBufferId, worldBuffer, width, height);
            FrameMetrics.time("world_capture_cpu", System.nanoTime() - captureStarted);
            FrameMetrics.count("world_captures");
            active.markWorldCaptured();
        } catch (Throwable throwable) {
            absorbMidFrameFailure(throwable, "Could not capture the world");
        }
    }

    /**
     * Reads Minecraft's finished frame into the memory Vulkan shares.
     * <p>
     * The destination is a pixel-pack buffer whose storage belongs to Vulkan, so this is a
     * copy within the GPU rather than a readback to the host - nothing here waits on the
     * CPU. The pack state is set rather than assumed: every one of these parameters can
     * silently change the row layout, and the whole reason the frame travels as a buffer
     * is that both sides can be certain of exactly how the rows are arranged.
     * <p>
     * Written against OpenGL 3.0 entry points, because Minecraft's context is 3.2 core and
     * the direct-state-access versions of these calls are not in it. Every binding is put
     * back before returning: this runs in the middle of Minecraft's frame, and its state
     * tracker assumes nothing else touched them.
     */
    /**
     * How long the readback itself costs the render thread, reported once a second.
     * <p>
     * This is the hole in every measurement so far. The waits that were timed - for the
     * worker's submission, for a handoff slot - all read microseconds while the rendered
     * rate collapsed, and that was taken as proof the mod was not blocking the game. But a
     * driver that stalls does it inside the call, and glReadPixels is a call nothing timed.
     * If the render thread is being held anywhere in this mod, it is here.
     */
    private static long readbackNanos;
    private static int readbackCount;
    private static long readbackWorst;
    private static long readbackReportAt;

    private static void reportReadback() {
        long now = System.nanoTime();
        if (readbackReportAt == 0L) {
            readbackReportAt = now + 1_000_000_000L;
            return;
        }
        if (now < readbackReportAt) {
            return;
        }
        readbackReportAt = now + 1_000_000_000L;
        if (LsfgConfig.debugMetrics()) {
            LSFGMine.LOGGER.info(
                    "Frame readback: {} reads, {} ms total, {} ms worst",
                    readbackCount, readbackNanos / 1.0e6, readbackWorst / 1.0e6);
        }
        readbackNanos = 0L;
        readbackCount = 0;
        readbackWorst = 0L;
    }

    private static void readIntoSharedBuffer(int sourceFramebuffer, int sharedBuffer, int width, int height) {
        long startedAt = System.nanoTime();
        try {
            readIntoSharedBufferTimed(sourceFramebuffer, sharedBuffer, width, height);
        } finally {
            long took = System.nanoTime() - startedAt;
            readbackNanos += took;
            readbackWorst = Math.max(readbackWorst, took);
            readbackCount++;
            reportReadback();
        }
    }

    private static void readIntoSharedBufferTimed(int sourceFramebuffer, int sharedBuffer, int width, int height) {
        int previousRead = GL11.glGetInteger(GL30.GL_READ_FRAMEBUFFER_BINDING);
        int previousPackBuffer = GL11.glGetInteger(GL21.GL_PIXEL_PACK_BUFFER_BINDING);
        int previousAlignment = GL11.glGetInteger(GL11.GL_PACK_ALIGNMENT);
        int previousRowLength = GL11.glGetInteger(GL11.GL_PACK_ROW_LENGTH);
        int previousSkipPixels = GL11.glGetInteger(GL11.GL_PACK_SKIP_PIXELS);
        int previousSkipRows = GL11.glGetInteger(GL11.GL_PACK_SKIP_ROWS);
        try {
            if (previousRead != sourceFramebuffer) {
                GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, sourceFramebuffer);
            }
            if (previousPackBuffer != sharedBuffer) {
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, sharedBuffer);
            }
            if (previousAlignment != 4) {
                GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, 4);
            }
            if (previousRowLength != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_ROW_LENGTH, 0);
            }
            if (previousSkipPixels != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_SKIP_PIXELS, 0);
            }
            if (previousSkipRows != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_SKIP_ROWS, 0);
            }
            GL11.glReadPixels(0, 0, width, height, GL11.GL_RGBA, GL11.GL_UNSIGNED_BYTE, 0L);
        } finally {
            if (previousSkipRows != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_SKIP_ROWS, previousSkipRows);
            }
            if (previousSkipPixels != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_SKIP_PIXELS, previousSkipPixels);
            }
            if (previousRowLength != 0) {
                GL11.glPixelStorei(GL11.GL_PACK_ROW_LENGTH, previousRowLength);
            }
            if (previousAlignment != 4) {
                GL11.glPixelStorei(GL11.GL_PACK_ALIGNMENT, previousAlignment);
            }
            if (previousPackBuffer != sharedBuffer) {
                GL15.glBindBuffer(GL21.GL_PIXEL_PACK_BUFFER, previousPackBuffer);
            }
            if (previousRead != sourceFramebuffer) {
                GL30.glBindFramebuffer(GL30.GL_READ_FRAMEBUFFER, previousRead);
            }
        }
    }

    /**
     * The end of the window, and the only place the surface and the instance are released.
     * <p>
     * Everywhere else they are kept across a teardown on purpose: see engage(). Here the
     * window itself is going, so there is nothing left to hold and nothing to give back to.
     */
    public static void shutdown() {
        teardown();
        if (context != null) {
            context.close();
            context = null;
        }
        if (surface != 0L && instance != null) {
            KHRSurface.vkDestroySurfaceKHR(instance, surface, null);
        }
        surface = 0L;
        surfaceWindow = 0L;
        if (instance != null) {
            VkContext.destroyInstance(instance);
            instance = null;
        }
    }

    /** Closes one thing, and says so rather than throwing when it will not close. */
    private static void closeQuietly(AutoCloseable closeable, String what) {
        if (closeable == null) {
            return;
        }
        try {
            closeable.close();
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.error("Could not close {}; carrying on without it", what, throwable);
        }
    }

    /**
     * Counts a failure taken inside a frame, and believes it only when it keeps coming back.
     * <p>
     * Both paths that can fail mid-frame produce the same evidence: usually a race against
     * something already being rebuilt - a chain going out of date, a worker stopped because
     * a setting changed - occasionally a setup that is genuinely broken. They share this
     * counter so one of them cannot be the strict path while the other absorbs, which is
     * exactly what happened: the present path was taught to absorb this morning and the
     * world capture went on latching the mod off for the rest of the session, on a path
     * that runs every frame a world is drawn.
     * <p>
     * The latch it can still reach is never cleared - nothing anywhere assigns false to it -
     * so reaching it means the frame generation box does nothing until the game restarts.
     * That is a fair price for a setup that has failed four times in half a minute, and far
     * too high a price for one.
     * <p>
     * Below the latch nothing is torn down. Teardown closes the presenter and the worker
     * with it, and the worker owns the swapchain: once the last one on this window is gone
     * the window freezes and every later swapchain on it is refused for the rest of the
     * session. So the first three failures used to spend the window and leave the next
     * three attempts nothing to attempt. They rebuild the transport in place instead, the
     * way a resize does - see {@link VulkanPresenter#recoverFromFailure}.
     */
    private static void absorbMidFrameFailure(Throwable throwable, String what) {
        long now = System.nanoTime();
        VulkanPresenter active = presenter;
        // Not a fault of ours, and not one to spend a life on.
        //
        // The driver hands the window back on its own schedule, and until it does, every
        // swapchain on it is refused. Four of those inside a second and a half is all it
        // took to spend the whole budget and switch the mod off for the session - four
        // devices created, four graphs compiled out of Lossless.dll, and a switch that
        // then did nothing. It is a wait, so it is waited out.
        if (VkUtil.causedBy(throwable, KHRSurface.VK_ERROR_NATIVE_WINDOW_IN_USE_KHR)) {
            LSFGMine.LOGGER.warn(
                    "{}: the driver has not released the window yet, trying again in {} seconds",
                    what, WINDOW_BUSY_BACKOFF_NANOS / 1_000_000_000L);
            if (active != null) {
                active.recoverFromFailure(WINDOW_BUSY_BACKOFF_NANOS);
            } else {
                retryNotBeforeNanos = now + WINDOW_BUSY_BACKOFF_NANOS;
            }
            framePresented = false;
            return;
        }
        if (now - firstRecentFailureNanos > FAILURE_WINDOW_NANOS) {
            firstRecentFailureNanos = now;
            recentFailures = 0;
        }
        recentFailures++;
        if (recentFailures < MAX_RECENT_FAILURES && active != null) {
            LSFGMine.LOGGER.error(
                    "{}; rebuilding the frame transport and keeping the window (failure {} of {})",
                    what, recentFailures, MAX_RECENT_FAILURES, throwable);
            active.recoverFromFailure(0L);
            framePresented = false;
            return;
        }
        LSFGMine.LOGGER.error(
                "{}; handing back to OpenGL (failure {} of {})",
                what, recentFailures, MAX_RECENT_FAILURES, throwable);
        if (recentFailures >= MAX_RECENT_FAILURES) {
            unavailable = true;
            unavailableReason = String.valueOf(throwable.getMessage());
            LSFGMine.LOGGER.error(
                    "Presentation has failed {} times in {} seconds and is switching itself "
                            + "off for this session",
                    recentFailures, FAILURE_WINDOW_NANOS / 1_000_000_000L);
        }
        teardown();
    }

    private static void teardown() {
        VulkanPresenter active = presenter;
        presenter = null;
        framePresented = false;
        resetPresentedFrameTracking();
        // Each of these is closed on its own, because a failure in one must not strand the
        // rest. Teardown is where a broken session walks out, and a throw from here escapes
        // through the very handler that exists to hand the frame back to OpenGL - the blit
        // then never happens, the swap never happens, and a recoverable miss becomes a
        // frozen window and a crashed client.
        boolean released = true;
        if (active != null) {
            try {
                released = active.closeAndReport();
            } catch (Throwable throwable) {
                released = false;
                LSFGMine.LOGGER.error("Could not close the presenter; carrying on", throwable);
            }
        }
        if (!released) {
            // The worker did not stop, so the device is still in use and must not be
            // destroyed under it. Everything below is skipped and leaked: a leaked device
            // costs memory until the game exits, and destroying one out from under a thread
            // waiting on it costs the game itself.
            LSFGMine.LOGGER.error(
                    "The Vulkan device is still in use and is being left alone. Frame "
                            + "generation is off for this session; the game continues.");
            // Deliberately not latched. The takeover is gone either way, and the frames
            // are back with the game; refusing to try again for the rest of the session
            // turns one stubborn shutdown into a mod that cannot be switched on, which is
            // exactly the complaint this whole path exists to answer. A retry allocates a
            // fresh device beside the one that leaked, which is worth it for a switch that
            // works.
            lsfg = null;
            return;
        }
        closeQuietly(lsfg, "the frame generation pipelines");
        lsfg = null;
        // The device, the surface and the instance all stay: see engage(). What was
        // costing memory has already gone with the presenter above.
    }

    /**
     * Creates the presentation surface from the window handle directly.
     * <p>
     * {@code glfwCreateWindowSurface} would be the obvious call and cannot be used: LWJGL's
     * GLFW bindings are loaded in Minecraft's module, which has no visibility of the Vulkan
     * bindings this mod carries, so that method fails to resolve {@code VkInstance} at the
     * call site. Only the raw window handle crosses the boundary here, and it is a
     * primitive.
     */
    private static long createSurface(VkInstance instance, long window) {
        long hwnd = GLFWNativeWin32.glfwGetWin32Window(window);
        if (hwnd == 0L) {
            throw new VkUtil.VulkanException("The game window has no Win32 handle");
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkWin32SurfaceCreateInfoKHR createInfo = VkWin32SurfaceCreateInfoKHR.calloc(stack)
                    .sType(KHRWin32Surface.VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR)
                    .hinstance(User32.GetWindowLongPtr(hwnd, User32.GWL_HINSTANCE))
                    .hwnd(hwnd);
            LongBuffer pSurface = stack.mallocLong(1);
            VkUtil.check(
                    KHRWin32Surface.vkCreateWin32SurfaceKHR(instance, createInfo, null, pSurface),
                    "vkCreateWin32SurfaceKHR"
            );
            return pSurface.get(0);
        }
    }

    /**
     * Checks the OpenGL side of the bargain up front, so a missing piece is reported once,
     * by name, instead of as a failure somewhere inside the first frame.
     */
    private static void requireOpenGlSupport() {
        GLCapabilities capabilities = GL.getCapabilities();
        if (capabilities == null) {
            throw new VkUtil.VulkanException("No OpenGL context is current");
        }
        if (!capabilities.OpenGL30) {
            throw new VkUtil.VulkanException("OpenGL 3.0 is required for framebuffer blitting");
        }
        if (!capabilities.GL_EXT_memory_object || !capabilities.GL_EXT_memory_object_win32) {
            throw new VkUtil.VulkanException("EXT_memory_object_win32 is missing; images cannot be shared");
        }
        if (!capabilities.GL_EXT_semaphore || !capabilities.GL_EXT_semaphore_win32) {
            throw new VkUtil.VulkanException(
                    "EXT_semaphore_win32 is missing; the two APIs cannot be synchronised"
            );
        }
    }

    /**
     * The device UUID OpenGL renders on, used to pick the matching Vulkan device, or
     * {@code null} when the driver will not report one.
     */
    private static byte[] openGlDeviceUuid() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            ByteBuffer buffer = stack.malloc(16);
            EXTMemoryObject.glGetUnsignedBytei_vEXT(EXTMemoryObject.GL_DEVICE_UUID_EXT, 0, buffer);
            byte[] uuid = new byte[16];
            buffer.get(uuid);
            return uuid;
        } catch (RuntimeException exception) {
            return null;
        }
    }
}
