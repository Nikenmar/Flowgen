/*
 * Flowgen - Frame generation inside Minecraft.
 * Copyright (C) 2026 nikenmar
 *
 * This program is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 */
package com.nikenmar.flowgen.present;

import com.nikenmar.flowgen.Flowgen;
import com.nikenmar.flowgen.backend.BackendPipelines;
import com.nikenmar.flowgen.backend.BackendSession;
import com.nikenmar.flowgen.backend.FrameInputs;
import com.nikenmar.flowgen.backend.OutputSelection;
import com.nikenmar.flowgen.backend.StageTimers;
import com.nikenmar.flowgen.config.FlowgenConfig;
import com.nikenmar.flowgen.core.DisplayMonitor;
import com.nikenmar.flowgen.core.EngagementPolicy;
import com.nikenmar.flowgen.core.JitWakeScheduler;
import com.nikenmar.flowgen.core.SessionController;
import com.nikenmar.flowgen.diag.Diagnostics;
import com.nikenmar.flowgen.transport.BufferTransport;
import com.nikenmar.flowgen.transport.FrameTransport;
import com.nikenmar.flowgen.vulkan.FrameImage;
import com.nikenmar.flowgen.vulkan.VkContext;
import com.nikenmar.flowgen.vulkan.VkImage2D;
import com.nikenmar.flowgen.vulkan.VkSwapchain;
import com.nikenmar.flowgen.vulkan.VkUtil;
import net.minecraft.client.Minecraft;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkClearColorValue;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkCommandBufferBeginInfo;
import org.lwjgl.vulkan.VkImageBlit;
import org.lwjgl.vulkan.VkImageMemoryBarrier;
import org.lwjgl.vulkan.VkImageSubresourceRange;
import org.lwjgl.vulkan.VkMemoryBarrier;
import org.lwjgl.vulkan.VkSubmitInfo;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.LockSupport;

import static org.lwjgl.vulkan.KHRSwapchain.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_MEMORY_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_SHADER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_TRANSFER_READ_BIT;
import static org.lwjgl.vulkan.VK10.VK_ACCESS_TRANSFER_WRITE_BIT;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
import static org.lwjgl.vulkan.VK10.VK_FILTER_LINEAR;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_ASPECT_COLOR_BIT;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_GENERAL;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_UNDEFINED;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TRANSFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_QUEUE_FAMILY_IGNORED;
import static org.lwjgl.vulkan.VK10.VK_REMAINING_ARRAY_LAYERS;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SUBMIT_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkBeginCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkCmdBlitImage;
import static org.lwjgl.vulkan.VK10.vkCmdClearColorImage;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;
import static org.lwjgl.vulkan.VK10.vkEndCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkQueueSubmit;

/**
 * Bridges OpenGL capture to an independently paced Vulkan presentation thread.
 * All refusal points precede the OpenGL semaphore signal; an accepted frame is an
 * immutable handoff and the worker must consume that signal even if later work fails.
 */
public final class VulkanPresenter implements AutoCloseable {
    private static final long SUBMISSION_WAIT_TIMEOUT_NANOS = 4_000_000L;
    private static final long SUBMISSION_WAIT_PARK_NANOS = 1_000_000L;
    /** Below this much of the budget left, spin rather than pay a timer tick to sleep. */
    private static final long SPIN_BEFORE_PARK_NANOS = 2_000_000L;

    private final VkContext context;
    private final long surface;
    private final FrameTransport transport;
    private final FramePacer pacer = new FramePacer();
    private final EngagementPolicy policy = new EngagementPolicy();
    private final SessionController session = new SessionController();
    private final DisplayMonitor displayMonitor = new DisplayMonitor();
    private final Diagnostics diagnostics = new Diagnostics();
    private final AtomicReference<Throwable> presentFailure = new AtomicReference<>();
    private final AtomicLong shownFrames = new AtomicLong();
    private final AtomicLong shownFramesSinceRead = new AtomicLong();
    /**
     * Frames shown in the last completed one-second window, with that window's start.
     * <p>
     * This is a rate for readers, kept apart from {@link #getAndResetShownFrames} on
     * purpose: that counter is drained by its one legitimate reader, the debug line, and
     * a second reader of a draining counter would split the presents between them and
     * both report half the truth. Reading a rate costs the counter nothing.
     * <p>
     * The window closes when a present lands after its second has run out, so it is
     * marginally longer than a second and steps with the frame times rather than the
     * wall clock - the same approximation the debug line makes against Minecraft's own
     * tick. Present thread only; the reader's side of the bargain lives in
     * {@link #shownFramesPerSecond()}.
     */
    private final AtomicLong shownFramesPerSecond = new AtomicLong();
    private final AtomicLong rateWindowStartNanos = new AtomicLong(System.nanoTime());
    /** The cumulative count when the current window opened. */
    private long rateWindowStartTotal;
    /** When this mod last actually put something on the screen. */
    private final AtomicLong lastShownNanos = new AtomicLong();
    private final AtomicLong renderedFrames = new AtomicLong();
    private final AtomicLong droppedFrames = new AtomicLong();
    private final AtomicLong swapchainRebuilds = new AtomicLong();
    private final AtomicLong committedInteropJobs = new AtomicLong();
    private final AtomicLong submittedInteropJobs = new AtomicLong();

    private VkImage2D[] history;
    private VkImage2D[] realFrameSlots;
    private BackendPipelines backendPipelines;
    private BackendSession backendSession;
    private volatile FrameDump frameDump;
    /** When the requested dump should start recording. */
    private volatile long dumpArmedAt;

    private PresentThread presentThread;
    /** A worker that did not stop when asked; nothing may be built while it is here. */
    private PresentThread strandedThread;
    private PresentThread.Claim pendingClaim;
    /** A failure asked for the transport to be built again from nothing. */
    private boolean rebuildRequested;
    /** No worker is started before this, after the driver said the window was still busy. */
    private long workerStartNotBeforeNanos;
    /** When the current worker was started, which bounds how often a 0x0 window retries. */
    private long workerStartedAtNanos;
    /**
     * Whether a swapchain has ever been made on this window, which is the moment OpenGL's
     * presents into it stop being seen. Latched: nothing gives the window back.
     */
    private volatile boolean windowClaimed;
    private boolean presentThreadCaptures;
    private boolean presentThreadPaced;
    private boolean presentThreadVsync;
    private int presentThreadMultiplier;
    private boolean restartPresentThread;
    /** When the transport was last attempted, so a failure is retried but not spun on. */
    private long lastGraphAttemptNanos;
    /** Whether that attempt failed, since only a failure is worth waiting before repeating. */
    private boolean lastAttemptFailed;
    private static final long GRAPH_RETRY_NANOS = 5_000_000_000L;
    /** The display-sync setting the live swapchain was built for. */
    private boolean displaySyncWanted = FlowgenConfig.displaySync();
    private boolean worldCaptured;
    private boolean vsync = true;
    private boolean probed;
    private volatile boolean imagesInitialised;
    /** Last committed interop job whose Vulkan return was queued into OpenGL. */
    private long returnedInteropJobs;
    private int realFrames;
    /**
     * Reflex, and the id it gave this rendered frame.
     * <p>
     * Taken on the render thread where the frame begins and carried to the present thread
     * unchanged, because the markers and the present have to name the same frame.
     * <p>
     * Created by the present thread on its first swapchain and read by the render thread,
     * hence volatile.
     */
    private volatile Reflex reflex;
    /** Set once closed, so a straggling bind cannot create a second one. */
    private boolean reflexClosed;
    private long framePresentId;
    private long frameActiveStartNanos;
    private long frameReflexSleepNanos;
    private boolean renderSubmitClosed = true;
    private int resourceMultiplier;
    private long epoch;

    public VulkanPresenter(VkContext context, long surface) {
        this.context = context;
        this.surface = surface;
        this.transport = new BufferTransport(context);
        // Read the game's actual vsync setting up front so frame 1 does not build a
        // vsync=true swapchain and immediately rebuild it when vsync is off.
        Minecraft client = Minecraft.getInstance();
        if (client != null && client.options != null) {
            this.vsync = Boolean.TRUE.equals(client.options.enableVsync().get());
        }
    }

    /** Retained for source compatibility; the paced ring is sized from the swapchain. */
    public VulkanPresenter(VkContext context, long surface, int ignoredFrameRingSize) {
        this(context, surface);
    }

    /** Whether the game window is currently iconified or zero-sized. Safe from any thread. */
    boolean isWindowHidden() {
        return session.isWindowHidden();
    }

    public void setFrameGeneration(BackendPipelines pipelines) {
        backendPipelines = pipelines;
        // Allow the next frame to build the backend session immediately after a live recompile.
        lastGraphAttemptNanos = 0L;
        lastAttemptFailed = false;
    }

    /**
     * Lets go of the compiled passes so they can be closed and compiled again as another
     * variant, which is what switching the performance setting needs.
     * <p>
     * Quiesces the live worker in place so only the graph, outputs and composites are
     * destroyed — the worker, its swapchain, PBOs and interop semaphores stay untouched.
     *
     * @return whether the passes are free to close; false leaves everything as it was, to be
     *         asked again on a later frame
     */
    public boolean releaseFrameGeneration() {
        cancelPendingClaim();
        // A worker that outlived an earlier stop may still be recording against these
        // passes, and nothing it reads may be closed until it has gone.
        if (!noStrandedWorker()) {
            return false;
        }
        PresentThread worker = presentThread;
        if (worker != null && worker.alive() && worker.failure() == null) {
            if (!worker.quiesce(QUIESCE_TIMEOUT_NANOS)) {
                return false;
            }
            try {
                if (frameDump != null) {
                    frameDump.close();
                    frameDump = null;
                }
                destroyFrameGeneration();
                backendPipelines = null;
                worldCaptured = false;
                policy.suspend();
                worker.resetTimersForGraphChange();
            } finally {
                worker.resumeAccepting();
            }
            return true;
        }
        if (!stopPresentThread()) {
            return false;
        }
        destroyCapture();
        backendPipelines = null;
        rebuildRequested = true;
        return true;
    }

    /**
     * Switches generation off without giving the window back.
     * <p>
     * Handing it back is the thing that does not work. Once a swapchain has existed on
     * this window and then stopped existing, the picture stops moving until the window is
     * resized, and every later swapchain on it is refused with
     * VK_ERROR_NATIVE_WINDOW_IN_USE_KHR - for the rest of the session, whether the surface
     * is kept or remade, whether the device is kept or remade. Both were tried; neither is
     * the variable. What the window survives is a worker that stays alive with its
     * swapchain while nothing is generated, because that is what every stand-down already
     * does, several times a minute, with the game visibly fine.
     * <p>
     * So the switch parks instead of tearing down. Frames go on through the swapchain one
     * for one, and nothing is generated. For the first seconds everything stays built, so
     * a switch flicked off and on again costs nothing; after that the interpolation's images
     * are released and the swapchain, the worker and the final transport are kept - see
     * {@link #tickIdle}.
     */
    public void setParked(boolean value) {
        if (!session.setParked(value)) {
            return;
        }
        if (value) {
            stopGenerating();
        }
        Flowgen.LOGGER.info(
                value
                        ? "Frame generation off; the window stays with Vulkan so it can be "
                                + "switched on again"
                        : "Frame generation on again");
    }

    public boolean parked() {
        return session.isParked();
    }

    private void stopGenerating() {
        policy.suspend();
        worldCaptured = false;
        CameraRotationTracker.reset();
        cancelPendingClaim();
        if (reflex != null) {
            reflex.setGenerating(false);
        }
    }

    /** Captures the rendered world framebuffer into the current transport slot. */
    public void captureWorld(int sourceFramebuffer, int width, int height) {
        long captureStarted = System.nanoTime();
        transport.captureWorldFromGl(sourceFramebuffer, width, height);
        FrameMetrics.time("world_capture_cpu", System.nanoTime() - captureStarted);
        FrameMetrics.count("world_captures");
        worldCaptured = true;
    }

    /** Whether {@link #captureWorld} has captured the HUD-less world on the current frame. */
    boolean isWorldCaptured() {
        return worldCaptured;
    }

    /** Captures the finished framebuffer (world + HUD) into the current transport slot. */
    public void captureFinal(int sourceFramebuffer, int width, int height) {
        long captureStarted = System.nanoTime();
        transport.captureFinalFromGl(sourceFramebuffer, width, height);
        FrameMetrics.time("final_capture_cpu", System.nanoTime() - captureStarted);
        FrameMetrics.count("final_captures");
    }

    public void setVsync(boolean enabled) {
        if (vsync != enabled) {
            vsync = enabled;
            restartPresentThread = true;
        }
        // The present mode is decided when a chain is created and can be changed no other
        // way, so a setting that selects one has to ask for a rebuild itself.
        //
        // This is the trap that made the display-pacing option before this one a dead
        // switch: it was read at creation, nothing rebuilt on a toggle, and the chain kept
        // whatever mode it already had until an unrelated resize. Someone flipping it back
        // and forth correctly reported that both positions felt identical, and they were.
        if (displaySyncWanted != FlowgenConfig.displaySync()) {
            displaySyncWanted = FlowgenConfig.displaySync();
            restartPresentThread = true;
        }
    }

    public void throwIfFailed() {
        Throwable failure = presentFailure.get();
        if (failure != null) {
            throw new IllegalStateException("The Vulkan present thread failed", failure);
        }
    }

    /**
     * Picks the presenter up after a failure inside a frame, keeping the window.
     * <p>
     * The failure used to end the takeover: the presenter was closed, and with it the
     * worker and its swapchain, on the first failure of four. Once the last swapchain on
     * this window is gone the window cannot be claimed again for the rest of the session,
     * so an absorbed failure was not absorbed at all - the picture froze until a resize,
     * and the three retries the budget promised were refused by the driver.
     * <p>
     * What is done instead is exactly what a resize does, which is the one rebuild that has
     * been measured dozens of times a session and never refused: the worker is stopped, the
     * failure it published is forgotten, and the next frame builds the transport from
     * nothing - new buffers, new semaphores, fresh counts - on the same surface and the
     * same device. A handshake the failure left half done dies with the semaphores it was
     * made of, the same way a resize retires them.
     *
     * @param holdNanos how long to wait before a new worker may be started, which is zero
     *                  for an ordinary failure and a few seconds when the driver has said
     *                  it is still holding the window
     */
    public void recoverFromFailure(long holdNanos) {
        cancelPendingClaim();
        // A busy-window refusal with live capture resources only needs the swapchain retry,
        // not a full 195 MB transport and graph reallocation.
        if (holdNanos > 0L && transport.hasResources()
                && presentThread != null && presentThread.alive() && presentThread.failure() == null) {
            presentFailure.set(null);
            workerStartNotBeforeNanos = System.nanoTime() + holdNanos;
            return;
        }
        stopPresentThread();
        presentFailure.set(null);
        if (holdNanos <= 0L || !transport.hasResources()) {
            rebuildRequested = true;
        }
        workerStartNotBeforeNanos = System.nanoTime() + Math.max(0L, holdNanos);
    }

    /** Whether a swapchain has ever existed on this window. See {@link #windowClaimed}. */
    public boolean windowClaimed() {
        return windowClaimed;
    }

    /**
     * Whether a live, healthy Vulkan presenter currently owns this window's display surface.
     * <p>
     * Once a Vulkan swapchain owns an exact-size borderless HWND on Windows, falling back to
     * OpenGL {@code glfwSwapBuffers} on a single transiently declined frame (for example during
     * Esc/Pause/Inventory transitions or a brief in-place swapchain rebuild) lets NVIDIA WGL
     * steal the composition source and freeze or black-screen the window until Alt-Tab.
     */
    public boolean ownsWindowDisplay() {
        PresentThread worker = presentThread;
        return windowClaimed && presentFailure.get() == null
                && worker != null && worker.alive() && worker.failure() == null;
    }

    /** Whether the presenter has pending failure/rebuild work that needs {@link #beginFrame}. */
    boolean hasPendingMaintenance() {
        return presentFailure.get() != null
                || rebuildRequested
                || restartPresentThread
                || presentThread == null
                || !presentThread.alive()
                || presentThread.outOfDate();
    }

    public boolean beginFrame(int width, int height, boolean forWorldCapture) {
        if (!forWorldCapture && Minecraft.getInstance().level != null) {
            long drawnAt = System.nanoTime();
            diagnostics.noteDrawTimestamp(drawnAt);
            pacer.sample(drawnAt);
        }
        if (presentFailure.get() != null) {
            cancelPendingClaim();
            return false;
        }
        if (pendingClaim != null) {
            if (presentThread != null && pendingClaim.epoch() == epoch
                    && presentThread.alive() && presentThread.failure() == null
                    && !session.isWindowHidden()) {
                return transport.hasResources();
            }
            cancelPendingClaim();
        }
        if (width <= 0 || height <= 0) {
            return false;
        }

        int multiplier = Math.max(1, FlowgenConfig.multiplier());
        boolean graphMissing = !session.isCold() && backendPipelines != null
                && backendSession == null
                && System.nanoTime() - lastGraphAttemptNanos > GRAPH_RETRY_NANOS;
        boolean warmedBack = !session.isCold() && transport.hasResources() && history == null;
        boolean needsFullCaptureRebuild = !transport.hasResources()
                || !transport.matches(width, height) || rebuildRequested;
        String backendRebuildReason = !needsFullCaptureRebuild && !session.isCold()
                && backendPipelines != null && backendSession != null
                ? backendPipelines.sessionRebuildReason(backendSession, width, height, multiplier)
                : null;
        boolean needsGraphRebuild = !needsFullCaptureRebuild
                && (resourceMultiplier != multiplier || graphMissing || warmedBack
                        || backendRebuildReason != null);
        boolean waiting = lastAttemptFailed
                && System.nanoTime() - lastGraphAttemptNanos < GRAPH_RETRY_NANOS;
        if ((needsFullCaptureRebuild || needsGraphRebuild) && !waiting) {
            lastGraphAttemptNanos = System.nanoTime();
            if (needsFullCaptureRebuild) {
                if (presentThread != null && presentThread.hadSwapchain()) {
                    Flowgen.LOGGER.info(
                            "Rebuilding the capture at {}x{}: {} (view {})", width, height,
                            !transport.hasResources() ? "no capture"
                                    : !transport.matches(width, height) ? "size changed"
                                            : "rebuild requested",
                            session.viewState());
                }
                recreateCapture(width, height, multiplier);
            } else {
                Flowgen.LOGGER.info(
                        "Rebuilding frame generation in place at {}x{}: {} (view {}, keeping swapchain)",
                        width, height,
                        warmedBack ? "leaving cold"
                                : resourceMultiplier != multiplier ? "multiplier changed"
                                        : graphMissing ? "graph missing"
                                                : backendRebuildReason,
                        session.viewState());
                rebuildFrameGenerationInPlace(width, height, multiplier);
            }
        }
        if (!transport.hasResources() || (forWorldCapture && history == null)) {
            declineInWorld("no capture resources");
            return false;
        }
        ensurePresentThread(true, multiplier);
        if (presentThread == null) {
            return false;
        }

        diagnostics.noteFrameOffered();
        PresentThread.Claim claim = presentThread.tryClaim();
        if (claim == null && presentThread.canAcceptSoon()) {
            long waitedFrom = System.nanoTime();
            long deadline = waitedFrom + slotWaitBudgetNanos(multiplier);
            Thread self = Thread.currentThread();
            presentThread.setSlotWaiter(self);
            try {
                while (claim == null) {
                    long remaining = deadline - System.nanoTime();
                    if (remaining <= 0L || !presentThread.canAcceptSoon()
                            || presentFailure.get() != null) {
                        break;
                    }
                    claim = presentThread.tryClaim();
                    if (claim != null) {
                        break;
                    }
                    LockSupport.parkNanos(Math.min(remaining, 2_000_000L));
                    claim = presentThread.tryClaim();
                }
            } finally {
                presentThread.clearSlotWaiter(self);
            }
            diagnostics.noteSlotWait(System.nanoTime() - waitedFrom);
        }
        if (claim == null) {
            diagnostics.noteClaimRefused();
            declineInWorld("no handoff slot");
            diagnostics.reportRenderThreadWaitsIfDue();
            return false;
        }
        long committed = Math.max(0L, committedInteropJobs.get() - (transport.slots() - 1));
        if (committed > returnedInteropJobs) {
            long awaitFrom = System.nanoTime();
            boolean arrived = awaitVulkanSubmission(presentThread, committed);
            diagnostics.noteAwait(System.nanoTime() - awaitFrom);
            if (!arrived) {
                presentThread.cancel(claim);
                diagnostics.reportRenderThreadWaitsIfDue();
                return false;
            }
            transport.waitOnGl(transport.currentSlot());
            FrameMetrics.count("gl_return_waits");
            returnedInteropJobs = committed;
        }
        pendingClaim = claim;
        diagnostics.reportRenderThreadWaitsIfDue();
        return true;
    }

    public boolean presentSolidColour() {
        throwIfFailed();
        cancelPendingClaim();
        worldCaptured = false;
        ensurePresentThread(false, 1);
        if (presentThread == null) {
            return false;
        }
        PresentThread.Claim claim = presentThread.tryClaim();
        if (claim == null) {
            return false;
        }
        presentThread.commit(claim, PresentJob.solid(epoch, System.nanoTime()));
        return true;
    }

    public boolean endFrame() {
        PresentThread.Claim claim = pendingClaim;
        PresentThread thread = presentThread;
        if (claim == null || thread == null) {
            throw new IllegalStateException("endFrame called without a prepared frame");
        }
        pendingClaim = null;

        long capturedAt = System.nanoTime();
        int multiplier = Math.max(1, resourceMultiplier);
        Minecraft client = Minecraft.getInstance();
        boolean inWorld = client.level != null && !client.isPaused();
        // An inventory does not pause the game, so the world goes on being interpolated
        // while a large opaque panel sits over it - and that is where the composite has the
        // hardest time telling a panel from a tint. It uses a stricter classifier there.
        //
        // A blurred frame is the same problem in its extreme form and does not keep the
        // screen's hours. The blur re-filters the colour buffer after the world has been
        // read out of it, so the two images no longer differ by the interface alone -
        // and Blur+ goes on fading for about three hundred milliseconds after the screen
        // has gone, which is fifty-three frames at two hundred a second where the picture
        // is blurred and this test would say there is nothing to answer for. Those frames
        // are the flicker on closing a container: the reconstruction stamps a signed
        // motion residual over the blur, on the generated frames only, so the defect
        // alternates with a correct frame at the presented rate.
        boolean blurred = Presentation.blurDrawn();
        // One while a screen is open, the blur's own fraction while it fades on without
        // one, zero otherwise. A screen is not a fade and does not get a fraction: it is
        // opaque over the part of the frame that matters and the blur under it is only
        // ever on its way to or from full.
        float compositeStrength = client.screen != null
                ? 1.0f
                : (blurred ? Presentation.blurStrength() : 0.0f);
        // Post-chain blur blits overwrite mainRenderTarget.a with 1.0 across the full screen,
        // so fall back to smooth compositeStrength during menu/blur fades.
        boolean hasGuiAlpha = Presentation.guiAlphaCaptured() && !blurred && client.screen == null;
        if (blurred && client.screen == null) {
            diagnostics.noteBlurOutlivingScreen();
        }
        diagnostics.traceScreenClose(client.screen != null, compositeStrength);
        // The decision, not the deciding. The policy is asked once a frame from
        // wantsWorld(), which is the one call a stand-down cannot silence; asking it a
        // second time here would run its holds and its log line twice for one frame.
        boolean worthwhile = inWorld && policy.isGenerating();
        SessionController.PairCheck pair = session.checkPair(realFrames, capturedAt);
        if (pair.adjacent() && !pair.inTime() && worldCaptured && inWorld) {
            FrameMetrics.count("pairs_stale_in_time");
            session.resetWarmUp(warmUpPairCount());
        }
        boolean interpolate = backendSession != null && realFrames > 0 && inWorld && worldCaptured
                && worthwhile && pair.fresh();
        boolean warmingUp = interpolate && session.consumeWarmUp();
        if (warmingUp) {
            FrameMetrics.count("warm_up_pairs");
        }
        if (worldCaptured && inWorld) {
            session.recordHistory(realFrames, capturedAt);
        }
        if (!pair.fresh() && worthwhile && worldCaptured && inWorld && realFrames > 1) {
            diagnostics.noteStalePair(
                    session.historySequence(0), session.historySequence(1), realFrames);
        }
        if (!inWorld) {
            session.invalidateHistory();
        }
        if (!interpolate) {
            diagnostics.reportNotInterpolating(
                    client.level != null, client.isPaused(),
                    client.screen == null ? "none" : client.screen.getClass().getSimpleName(),
                    backendSession != null, realFrames, worldCaptured, multiplier,
                    pacer.periodNanos(), displayMonitor.refreshPeriodNanos(session.isWindowHidden()),
                    policy.graphCostNanos(), policy.isGenerating());
        }
        if (inWorld && !interpolate) {
            diagnostics.noteRefusal(backendSession == null, realFrames == 0, worldCaptured);
        }
        int sequence = inWorld ? realFrames : 0;
        int nextRealFrames = inWorld ? realFrames + 1 : 0;
        String diagnostic = FlowgenConfig.presentTest();
        int generatedDiagnostic = diagnostic.startsWith("generated")
                ? Diagnostics.parseIndexed("generated", diagnostic) : -2;
        int probeDiagnostic = diagnostic.startsWith("probe")
                ? Diagnostics.parseProbe(diagnostic) : -2;
        int rawDiagnostic = diagnostic.startsWith("raw")
                ? Diagnostics.parseIndexed("raw", diagnostic) : -2;
        // Only when a diagnostic is being looked at. The probe reads every intermediate
        // image of the chain back to the host, which at a real resolution occupies the
        // worker for six seconds - measured, at 3440x1369 - and during those six seconds
        // nothing is presented and every frame falls back to OpenGL. It also runs again
        // after any resize, so maximising the window bought a second six seconds. It is an
        // instrument for finding a stage that has stopped producing, and it belongs behind
        // the key that asks for one.
        boolean reportProbe = interpolate && !probed && nextRealFrames > 8
                && !diagnostic.isEmpty();
        // Measured whenever a world is being drawn, which includes while a screen is open
        // over it: the game goes on rendering at the same rate behind an inventory or the
        // settings, and that rate is exactly what this is estimating. Throwing the estimate
        // away there meant that changing the frame limit - which is done from a screen -
        // wiped the measurement of the very thing that had just been changed, and the first
        // seconds back in the world were spent converging from a sixty hertz guess. Only
        // leaving the world entirely makes the old rate meaningless.
        if (client.level != null) {
            if (reflex != null) {
                // Tell Reflex the cadence this thread is scheduling against, so the two
                // pacers agree on a rhythm instead of each deriving one.
                reflex.setInterval(pacer.periodNanos());
            }
        } else {
            pacer.reset();
        }
        // What the output should run at. Adaptive fills toward a wanted rate, which is
        // rarely a whole multiple of the game's; the multiplier then bounds how far it may
        // fill rather than dictating the ratio.
        long outputStep = pacer.outputStepNanos(multiplier);
        // Planned every frame, whether or not this pair will interpolate. The clock belongs
        // to time rather than to a pair, and a pair that skips it still consumes its share
        // of it - stopping the clock on those frames walks the output out of step with the
        // game, and the phase it carries is the whole mechanism.
        // A warm-up pair plans nothing to generate and its real frame for the moment the
        // batch begins, so it goes out one for one without being held back.
        FramePacer.Plan plan = warmingUp
                ? new FramePacer.Plan(0, new float[0], new long[0], 0L)
                : pacer.plan(outputStep, Math.max(1, multiplier - 1));
        int slot = transport.currentSlot();
        CameraRotationTracker.PairHomography cameraPrior =
                CameraRotationTracker.advancePair(worldCaptured, inWorld, pair.fresh());
        PresentJob job = new PresentJob(
                epoch, slot, capturedAt, sequence % 2, sequence, worldCaptured,
                interpolate,
                multiplier, outputStep, pacer.periodNanos(),
                plan.timesteps(), plan.offsets(), plan.generated(), plan.realOffset(),
                generatedDiagnostic, probeDiagnostic, rawDiagnostic,
                "real".equals(diagnostic), "mask".equals(diagnostic), compositeStrength, hasGuiAlpha, reportProbe,
                false, framePresentId,
                cameraPrior.homography01(), cameraPrior.homography10(), cameraPrior.resetHistory());

        boolean signalled = false;
        try {
            transport.signalFromGl(slot);
            signalled = true;
            // Close the render-submit marker strictly before waking PresentThread so
            // MARKER_RENDERSUBMIT_END can never race MARKER_PRESENT_START across threads.
            reflexRenderEnd();
            if (frameActiveStartNanos > 0L) {
                long cpuDrawNanos = System.nanoTime() - frameActiveStartNanos;
                long reflexSleepNanos = frameReflexSleepNanos;
                frameActiveStartNanos = 0L;
                frameReflexSleepNanos = 0L;
                thread.recordRenderFrame(cpuDrawNanos, reflexSleepNanos);
            }
            commitInteropJob(thread, claim, job);
            transport.advanceSlot();
        } catch (Throwable throwable) {
            if (signalled) {
                // The handover has begun and cannot be taken back, so the job must reach
                // the worker if it possibly can: only the worker can consume that signal.
                boolean committed = false;
                try {
                    commitInteropJob(thread, claim, job);
                    committed = true;
                } catch (Throwable commitFailure) {
                    throwable.addSuppressed(commitFailure);
                }
                publishFailure(throwable);
                // If it could not, nothing will ever present this frame, and claiming
                // otherwise would suppress the OpenGL swap and leave the window showing
                // the frame before it. Hand it back instead. The outstanding signal dies
                // with the semaphore when the failure the render thread has just been
                // told about tears the takeover down.
                return committed;
            }
            thread.cancel(claim);
            throw throwable;
        }

        realFrames = nextRealFrames;
        worldCaptured = false;
        if (reportProbe) {
            probed = true;
        }
        return true;
    }

    private void commitInteropJob(
            PresentThread thread,
            PresentThread.Claim claim,
            PresentJob job
    ) {
        thread.commit(claim, job);
        committedInteropJobs.incrementAndGet();
    }

    /**
     * Waits only for the host-side queue submission which will signal the semaphore.
     * GPU completion remains asynchronous in {@code waitOnGl}; a stalled worker therefore
     * costs at most four milliseconds here and leaves the frame with ordinary OpenGL.
     */
    private boolean awaitVulkanSubmission(PresentThread thread, long committed) {
        long startedAt = System.nanoTime();
        long deadline = startedAt + SUBMISSION_WAIT_TIMEOUT_NANOS;
        for (;;) {
            if (thread != presentThread || !thread.alive() || thread.failure() != null
                    || presentFailure.get() != null) {
                return false;
            }
            if (submittedInteropJobs.get() >= committed) {
                return true;
            }
            long remaining = deadline - System.nanoTime();
            if (remaining <= 0L) {
                return false;
            }
            // Spin first, and measure that from when the wait began rather than from how
            // much budget is left.
            //
            // What is being waited for is a vkQueueSubmit on another thread, microseconds
            // away in the ordinary case. A park on Windows cannot be shorter than a tick of
            // the system timer: a hundred microseconds asked for costs about 1.24 ms.
            // Comparing against the deadline instead of the start inverted the intent -
            // four milliseconds of budget is more than the spin threshold on the very first
            // pass, so every wait parked immediately and only span in its last two
            // milliseconds. That paid a millisecond and a quarter for something a few
            // microseconds off, on every frame the worker was a hair behind, and it is a
            // large part of why the rendered rate falls when the takeover engages.
            //
            // Only a wait that has already proven itself long gets a context switch.
            if (System.nanoTime() - startedAt < SPIN_BEFORE_PARK_NANOS) {
                Thread.onSpinWait();
            } else {
                LockSupport.parkNanos(Math.min(remaining, SUBMISSION_WAIT_PARK_NANOS));
            }
        }
    }

    private boolean pacingDesired(boolean captures, int multiplier) {
        // Keep the swapchain pacing-capable while cold (session released, pipelines still
        // compiled) so entering or leaving cold never forces a swapchain rebuild.
        boolean generationCapable = backendSession != null
                || (session.isCold() && backendPipelines != null);
        return captures && generationCapable && multiplier > 1 && context.timelineSemaphores();
    }

    private void ensurePresentThread(boolean captures, int multiplier) {
        boolean paced = pacingDesired(captures, multiplier);
        long now = System.nanoTime();
        // Only kill and replace the worker on an actual worker failure/death or a change in
        // diagnostic capture mode. Swapchain out-of-date, vsync, display_sync, Reflex mode,
        // pacing and multiplier changes all rebuild the swapchain in place via oldSwapchain.
        if (presentThread != null && (!presentThread.alive() || presentThread.failure() != null
                || presentThreadCaptures != captures)) {
            if (presentThread.hadSwapchain()) {
                Flowgen.LOGGER.info(
                        "Replacing the present thread: {} (view {})",
                        presentThread.failure() != null
                                ? "failed: " + presentThread.failure().getMessage()
                                : !presentThread.alive() ? "worker exited"
                                        : "captures " + presentThreadCaptures + " -> " + captures,
                        session.viewState());
            }
            stopPresentThread();
        }
        if (presentThread != null) {
            // Always match swapchain image count to the active multiplier — including when
            // stepping back down (e.g. 4x -> 2x) — so FIFO under display_sync does not stay
            // stuck with 6 swapchain images and extra queue latency.
            boolean needMultiplierSwapchain = presentThreadMultiplier != multiplier;
            if (restartPresentThread || presentThreadPaced != paced
                    || presentThreadVsync != vsync || needMultiplierSwapchain) {
                String reason = restartPresentThread ? "settings changed (vsync/display_sync/reflex)"
                        : presentThreadVsync != vsync ? "vsync changed"
                                : presentThreadPaced != paced
                                        ? "paced " + presentThreadPaced + " -> " + paced
                                        : "multiplier " + presentThreadMultiplier + " -> " + multiplier;
                restartPresentThread = false;
                presentThreadPaced = paced;
                presentThreadVsync = vsync;
                presentThreadMultiplier = multiplier;
                presentThread.requestSwapchainRebuild(vsync, paced, multiplier, reason);
            } else {
                presentThreadMultiplier = multiplier;
            }
            return;
        }
        if (session.isWindowHidden() || !noStrandedWorker() || now < workerStartNotBeforeNanos) {
            return;
        }
        workerStartedAtNanos = now;
        restartPresentThread = false;
        presentThreadCaptures = captures;
        presentThreadPaced = paced;
        presentThreadVsync = vsync;
        presentThreadMultiplier = multiplier;
        presentThread = new PresentThread(
                this, context, surface, epoch, vsync, paced, multiplier, captures);
        presentThread.start();
        Flowgen.LOGGER.info(
                "Present thread started: captures={}, paced={}, vsync={}, multiplier={}",
                captures, paced, vsync, multiplier);
    }

    private void recreateCapture(int width, int height, int multiplier) {
        cancelPendingClaim();
        PresentThread worker = presentThread;
        boolean keepWorkerAlive = worker != null && worker.alive() && worker.failure() == null
                && presentThreadCaptures && noStrandedWorker();
        if (keepWorkerAlive) {
            if (!worker.quiesce(QUIESCE_TIMEOUT_NANOS)) {
                lastAttemptFailed = true;
                return;
            }
        } else if (!stopPresentThread()) {
            lastAttemptFailed = true;
            return;
        }

        try {
            if (transport.hasAnyInterop()) {
                org.lwjgl.opengl.GL11.glFinish();
            }
            rebuildRequested = false;
            destroyCapture();
            renewInterop();
            epoch++;
            pacer.reset();
            worldCaptured = false;
            CameraRotationTracker.reset();
            policy.suspend();
            session.markWarm();
            realFrames = 0;
            probed = false;
            imagesInitialised = false;
            resourceMultiplier = multiplier;

            try {
                transport.allocate(width, height);
                realFrameSlots = new VkImage2D[]{
                        VkImage2D.create(context, width, height, FrameImage.FORMAT),
                        VkImage2D.create(context, width, height, FrameImage.FORMAT)
                };
                history = new VkImage2D[]{
                        VkImage2D.create(context, width, height, FrameImage.FORMAT),
                        VkImage2D.create(context, width, height, FrameImage.FORMAT)
                };
                buildFrameGeneration(width, height, multiplier);
                session.restartPairing(warmUpPairCount());
                if (keepWorkerAlive) {
                    // Worker is quiesced with queue idle, so transitioning/clearing the new
                    // images here is externally synchronised on the command pool and queue.
                    initialiseOwnedImages();
                    worker.setEpoch(epoch);
                    boolean paced = pacingDesired(true, multiplier);
                    presentThreadPaced = paced;
                    presentThreadVsync = vsync;
                    presentThreadMultiplier = multiplier;
                    restartPresentThread = false;
                    worker.requestSwapchainRebuild(vsync, paced, multiplier, "capture resized");
                }
                lastAttemptFailed = false;
            } catch (Throwable throwable) {
                lastAttemptFailed = true;
                Flowgen.LOGGER.error("Could not allocate the {}x{} frame transport", width, height, throwable);
                destroyCapture();
            }
        } finally {
            if (keepWorkerAlive) {
                worker.resumeAccepting();
            }
        }
    }

    /**
     * Rebuilds only the frame-generation images and graph (leaving cold, flow_scale,
     * multiplier, performance recompile, graph retry) while the worker is quiesced.
     * Never stops the worker, never destroys the swapchain, and never touches PBOs or
     * interop semaphores.
     */
    private void rebuildFrameGenerationInPlace(int width, int height, int multiplier) {
        cancelPendingClaim();
        PresentThread worker = presentThread;
        boolean quiescedWorker = false;
        if (worker != null && worker.alive() && worker.failure() == null) {
            if (!worker.quiesce(QUIESCE_TIMEOUT_NANOS)) {
                lastAttemptFailed = true;
                return;
            }
            quiescedWorker = true;
        } else if (!noStrandedWorker()) {
            lastAttemptFailed = true;
            return;
        }
        try {
            if (frameDump != null) {
                frameDump.close();
                frameDump = null;
            }
            destroyFrameGeneration();
            boolean allocatedHistory = false;
            if (history == null) {
                history = new VkImage2D[]{
                        VkImage2D.create(context, width, height, FrameImage.FORMAT),
                        VkImage2D.create(context, width, height, FrameImage.FORMAT)
                };
                allocatedHistory = true;
            }
            session.markWarm();
            worldCaptured = false;
            CameraRotationTracker.reset();
            policy.suspend();
            probed = false;
            resourceMultiplier = multiplier;

            buildFrameGeneration(width, height, multiplier);
            session.restartPairing(warmUpPairCount());

            List<Long> newImages = new ArrayList<>();
            if (allocatedHistory && history != null) {
                for (VkImage2D image : history) {
                    newImages.add(image.image());
                }
            }
            if (backendSession != null) {
                for (long image : backendSession.imageHandles()) {
                    newImages.add(image);
                }
            }
            if (!newImages.isEmpty()) {
                initialiseImageHandles(newImages);
            }
            if (worker != null) {
                worker.resetTimersForGraphChange();
            }
            lastAttemptFailed = false;
        } catch (Throwable throwable) {
            lastAttemptFailed = true;
            Flowgen.LOGGER.error(
                    "Could not rebuild frame generation in place at {}x{}", width, height, throwable);
            destroyFrameGeneration();
        } finally {
            if (quiescedWorker) {
                worker.resumeAccepting();
            }
        }
    }

    private void buildFrameGeneration(int width, int height, int multiplier) {
        if (backendPipelines == null) {
            return;
        }
        try {
            backendSession = backendPipelines.createSession(
                    context, history, realFrameSlots, width, height, multiplier);
        } catch (Throwable throwable) {
            Flowgen.LOGGER.error("Could not build the frame generation session", throwable);
            destroyFrameGeneration();
        }
    }

    private int warmUpPairCount() {
        return backendSession != null
                ? backendSession.warmUpPairCount()
                : SessionController.DEFAULT_WARM_UP_PAIRS;
    }

    void recordCompute(
            MemoryStack stack, VkCommandBuffer commandBuffer, PresentJob job,
            java.util.function.Consumer<VkCommandBuffer> afterCaptureCopies,
            StageTimers stageTimers) {
        if (job.epoch() != epoch) {
            throw new IllegalStateException("A stale present job reached the current capture resources");
        }
        int outputSlot = job.captureSlot() & 1;
        VkImage2D realTarget = realFrameSlots[outputSlot];
        // Close the cross-batch transfer-read -> transfer-write edge on this output slot's real
        // image using a scoped per-image barrier (avoiding global VkMemoryBarrier L2 flushes).
        generalBarrier(
                stack, commandBuffer, realTarget.image(),
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkImage2D[] slots = history;
        transport.recordCopyToVulkan(
                stack, commandBuffer, realTarget,
                slots == null ? null : slots[job.historyIndex()],
                job.worldCaptured() && slots != null, job.captureSlot());
        afterCaptureCopies.accept(commandBuffer);
        BackendSession activeSession = backendSession;
        if (!job.interpolate() || activeSession == null) {
            return;
        }
        activeSession.recordFrame(stack, commandBuffer, new FrameInputs(
                job.frameSequence(),
                job.historyIndex(),
                outputSlot,
                job.timesteps(),
                job.generatedCount(),
                job.compositeStrength(),
                job.hasGuiAlpha(),
                job.maskOnly(),
                job.rawDiagnostic(),
                job.probeDiagnostic(),
                job.homography01(),
                job.homography10(),
                job.resetCameraHistory()), stageTimers);
    }

    void recordPresentBlit(
            MemoryStack stack, VkCommandBuffer commandBuffer, VkSwapchain swapchain,
            PresentJob job, int step, int totalSteps, int imageIndex) {
        VkImage2D source = choosePresentedImage(stack, commandBuffer, job, step, totalSteps);
        // Recorded only while a dump is actually running, which is on request now.
        //
        // It used to arm itself where the graph is built - the moment a world finishes
        // loading - and start a few seconds later, so it always wrote down whatever the
        // scene happened to be doing then. Every dump so far caught a still or nearly still
        // picture, which is exactly where an interpolated frame and a real one are supposed
        // to look the same, and measured the noise floor instead of the thing in question.
        // Whoever is testing knows when they are moving; the mod does not.
        if (frameDump != null && System.nanoTime() >= dumpArmedAt) {
            boolean generated = job.interpolate() && step < totalSteps - 1;
            float timestep = generated && step < job.timesteps().length
                    ? job.timesteps()[step] : 1.0f;
            frameDump.record(
                    stack, commandBuffer, source, generated, job.frameSequence(),
                    timestep, job.periodNanos());
        }
        long swapchainImage = swapchain.image(imageIndex);
        transition(
                stack, commandBuffer, swapchainImage,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0, VK_ACCESS_TRANSFER_WRITE_BIT,
                // Transfer, not top of pipe. The submission waits for the acquire semaphore
                // at the transfer stage, and a barrier declared earlier than that is not
                // covered by the wait - so the transition of a presentable image was free to
                // run before the image had been acquired. The picture comes out right almost
                // every time, which is why this needed a validation layer to see.
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

        VkImageBlit.Buffer blit = VkImageBlit.calloc(1, stack);
        blit.get(0).srcSubresource(it -> it
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0)
                .baseArrayLayer(0).layerCount(1));
        blit.get(0).dstSubresource(it -> it
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0)
                .baseArrayLayer(0).layerCount(1));
        blit.get(0).srcOffsets(0).set(0, source.height(), 0);
        blit.get(0).srcOffsets(1).set(source.width(), 0, 1);
        // The one diagnostic that answers "is this frame on the screen at all".
        //
        // Every other test here swaps what is presented, which proves the mod chose the
        // right picture and proves nothing about whether the picture arrives. Measured
        // everything and still could not tell: a clean 2.0x, an even cadence, a dump
        // showing generated frames genuinely halfway between their neighbours - and a
        // person seeing no difference between sixty real frames and a hundred and twenty
        // with half of them generated.
        //
        // A generated frame shifted forty pixels sideways cannot be mistaken. If the
        // picture shakes, they are reaching the screen and the question is what they look
        // like. If it does not, they are not, and every counter that says otherwise is
        // counting a present that never became a photon.
        int shake = "shake".equals(FlowgenConfig.presentTest())
                && job.interpolate() && step < totalSteps - 1 ? 40 : 0;
        // Both corners stay inside the image. The first version of this put the far edge
        // at width + 40, which is outside the destination and is not a mistake a driver
        // forgives: it answered VK_ERROR_DEVICE_LOST on the present blit, the worker died,
        // and from then on every frame was handed back to OpenGL with the mod silently
        // doing nothing. A diagnostic that breaks the thing it is measuring is worse than
        // no diagnostic.
        blit.get(0).dstOffsets(0).set(shake, 0, 0);
        blit.get(0).dstOffsets(1).set(swapchain.width(), swapchain.height(), 1);
        vkCmdBlitImage(
                commandBuffer, source.image(), VK_IMAGE_LAYOUT_GENERAL,
                swapchainImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, blit, VK_FILTER_LINEAR);
        transition(
                stack, commandBuffer, swapchainImage,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }

    private VkImage2D choosePresentedImage(
            MemoryStack stack, VkCommandBuffer commandBuffer, PresentJob job,
            int step, int totalSteps) {
        int outputSlot = job.captureSlot() & 1;
        VkImage2D realTarget = realFrameSlots[outputSlot];
        BackendSession activeSession = backendSession;
        if (activeSession == null) {
            return realTarget;
        }
        return activeSession.selectOutput(stack, commandBuffer, realTarget, new OutputSelection(
                step,
                totalSteps,
                outputSlot,
                job.interpolate(),
                job.realOnly(),
                job.maskOnly(),
                job.rawDiagnostic(),
                job.generatedDiagnostic(),
                job.probeDiagnostic()));
    }

    void recordSolidColour(
            MemoryStack stack, VkCommandBuffer commandBuffer, VkSwapchain swapchain, int imageIndex) {
        long image = swapchain.image(imageIndex);
        transition(
                stack, commandBuffer, image,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                0, VK_ACCESS_TRANSFER_WRITE_BIT,
                // Transfer, not top of pipe. The submission waits for the acquire semaphore
                // at the transfer stage, and a barrier declared earlier than that is not
                // covered by the wait - so the transition of a presentable image was free to
                // run before the image had been acquired. The picture comes out right almost
                // every time, which is why this needed a validation layer to see.
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue colour = VkClearColorValue.calloc(stack);
        colour.float32(0, 0.15f).float32(1, 0.55f).float32(2, 0.85f).float32(3, 1.0f);
        VkImageSubresourceRange.Buffer range = VkImageSubresourceRange.calloc(1, stack);
        range.get(0).aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                .baseMipLevel(0).levelCount(1).baseArrayLayer(0).layerCount(1);
        vkCmdClearColorImage(
                commandBuffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, colour, range);
        transition(
                stack, commandBuffer, image,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }

    void initialiseOwnedImages() {
        if (imagesInitialised) {
            return;
        }
        List<Long> images = new ArrayList<>();
        if (history != null) {
            for (VkImage2D image : history) {
                images.add(image.image());
            }
        }
        if (realFrameSlots != null) {
            for (VkImage2D image : realFrameSlots) {
                images.add(image.image());
            }
        }
        if (backendSession != null) {
            for (long image : backendSession.imageHandles()) {
                images.add(image);
            }
        }
        imagesInitialised = true;
        initialiseImageHandles(images);
    }

    /** Transitions and clears a batch of newly created Vulkan images to GENERAL. */
    private void initialiseImageHandles(List<Long> images) {
        if (images.isEmpty()) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkCommandBufferAllocateInfo allocate = VkCommandBufferAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    .commandPool(context.commandPool())
                    .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    .commandBufferCount(1);
            PointerBuffer pointer = stack.mallocPointer(1);
            VkUtil.check(vkAllocateCommandBuffers(context.device(), allocate, pointer), "vkAllocateCommandBuffers");
            VkCommandBuffer commandBuffer = new VkCommandBuffer(pointer.get(0), context.device());
            try {
                VkCommandBufferBeginInfo begin = VkCommandBufferBeginInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                        .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
                VkUtil.check(vkBeginCommandBuffer(commandBuffer, begin), "vkBeginCommandBuffer");
                // Cleared, not merely transitioned, and that is the point of this loop
                // rather than a tidy-up.
                //
                // Two images in the chain are read before anything writes them. The
                // interpolation walks its pyramid coarse to fine and each level is seeded
                // by the level above, so the coarsest level is seeded by a stand-in - a
                // four-by-four image that exists only to be sampled as "no previous flow".
                // Nothing ever writes it. Upstream allocates the same four-by-four and
                // calls it black without making it black either; it gets away with it on
                // drivers that happen to hand out zeroed pages, which is not a guarantee
                // and does not survive a rebuild onto dirty memory.
                //
                // Uninitialised there is not harmless. The view is unsigned normalised, so
                // whatever the allocation contained reads as a flow vector somewhere in
                // zero to one, at a resolution of a sixty-fourth of the frame - and by the
                // time the pyramid has walked that down to full resolution it is tens of
                // pixels of displacement. The warp then samples outside the source, where
                // the sampler is clamp-to-border with a transparent black border, and
                // punches black into the generated frame. That is the measured signature: a
                // colour present in neither source image, on a pair whose two source images
                // are byte-identical.
                //
                // The same applies to the flow history the driver owns rather than the
                // shaders - it is read on the first interpolations after a rebuild before
                // anything has written it. Clearing every image the graph owns covers both,
                // costs one submission at build time, and is correct on paper rather than
                // by the good manners of a particular driver.
                VkClearColorValue zero = VkClearColorValue.calloc(stack);
                zero.float32(0, 0.0f).float32(1, 0.0f).float32(2, 0.0f).float32(3, 0.0f);
                VkImageSubresourceRange whole = VkImageSubresourceRange.calloc(stack)
                        .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT)
                        .baseMipLevel(0).levelCount(1)
                        .baseArrayLayer(0).layerCount(VK_REMAINING_ARRAY_LAYERS);
                // Batch all UNDEFINED -> GENERAL transitions into a single barrier (allocated
                // off-stack so large graphs never approach LWJGL's 64 KB MemoryStack limit),
                // clear every image, then finish with one global memory barrier to compute.
                VkImageMemoryBarrier.Buffer transitions =
                        VkImageMemoryBarrier.calloc(images.size());
                try {
                    for (int i = 0; i < images.size(); i++) {
                        VkImageMemoryBarrier barrier = transitions.get(i);
                        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER)
                                .srcAccessMask(0)
                                .dstAccessMask(VK_ACCESS_TRANSFER_WRITE_BIT)
                                .oldLayout(VK_IMAGE_LAYOUT_UNDEFINED)
                                .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                                .image(images.get(i));
                        barrier.subresourceRange()
                                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1)
                                .baseArrayLayer(0).layerCount(VK_REMAINING_ARRAY_LAYERS);
                    }
                    vkCmdPipelineBarrier(
                            commandBuffer,
                            VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, null, null, transitions);
                } finally {
                    transitions.free();
                }
                for (long image : images) {
                    vkCmdClearColorImage(
                            commandBuffer, image, VK_IMAGE_LAYOUT_GENERAL, zero, whole);
                }
                memoryBarrier(
                        stack, commandBuffer,
                        VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                                | VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkUtil.check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");
                VkSubmitInfo submit = VkSubmitInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                        .pCommandBuffers(stack.pointers(commandBuffer));
                VkUtil.check(vkQueueSubmit(context.queue(), submit, 0L), "vkQueueSubmit (image layouts)");
                VkUtil.check(org.lwjgl.vulkan.VK10.vkDeviceWaitIdle(context.device()), "vkDeviceWaitIdle");
            } finally {
                vkFreeCommandBuffers(context.device(), context.commandPool(), commandBuffer);
            }
        }
    }

    void reportProbe() {
        BackendSession activeSession = backendSession;
        if (activeSession != null) {
            activeSession.reportProbe();
        }
    }

    void finishFrameDumpIfReady() {
        if (frameDump == null || !frameDump.ready()) {
            return;
        }
        frameDump.finish();
        java.nio.file.Path where = frameDump.writtenTo();
        frameDump.close();
        frameDump = null;
        Presentation.announceDump(where);
    }

    /**
     * Starts recording a handful of frames a moment from now, at the request of whoever is
     * watching the screen.
     *
     * @return what to tell them, or the reason it cannot be done
     */
    String requestDump(int frames, long delayNanos) {
        if (frameDump != null) {
            return "A frame dump is already running.";
        }
        // A dump exists to look at generated frames beside real ones. With generation
        // switched off, released, or with nobody in the world, it would record real frames
        // and be read as though it had caught the interpolation.
        if (session.isParked() || session.isCold()) {
            return "Frame generation is switched off, so there are no generated frames to record.";
        }
        if (session.viewState() != ViewState.ACTIVE) {
            return "Nothing is generated while a screen is open or the window is in the background.";
        }
        if (!transport.hasResources() || backendSession == null) {
            return "Nothing to dump yet - frame generation has not started.";
        }
        try {
            frameDump = FrameDump.create(
                    context, transport.width(), transport.height(), frames);
        } catch (Throwable throwable) {
            Flowgen.LOGGER.error("Could not arm the frame dump", throwable);
            return "Could not start the dump: " + throwable.getMessage();
        }
        dumpArmedAt = System.nanoTime() + delayNanos;
        return null;
    }

    long glFinishedHandle(int slot) {
        return transport.glFinishedHandle(slot);
    }

    long vulkanFinishedHandle(int slot) {
        return transport.vulkanFinishedHandle(slot);
    }

    /** How long a release waits for the worker to finish what it holds. */
    private static final long QUIESCE_TIMEOUT_NANOS = 200_000_000L;

    void noteGraphCost(long nanos) {
        policy.noteGraphCost(nanos);
    }

    void noteInterpolationOverrun(long nanos) {
        policy.noteInterpolationOverrun(nanos);
    }

    private boolean generationWorthwhile(int multiplier) {
        long period = pacer.periodNanos();
        long target = displayMonitor.refreshPeriodNanos(session.isWindowHidden());
        boolean refreshBound = displaySyncWanted || vsync;
        EngagementPolicy.Transition transition = policy.evaluate(
                System.nanoTime(), multiplier, period, target, refreshBound);
        switch (transition) {
            case ENGAGED_AT_ONCE -> {
                if (reflex != null) {
                    reflex.setGenerating(true);
                }
                Flowgen.LOGGER.info(
                        "Frame generation engaged at once: rendered period {} ms, "
                                + "wanted period {} ms",
                        period / 1.0e6, target / 1.0e6);
            }
            case ENGAGED, STOOD_DOWN -> {
                boolean active = transition == EngagementPolicy.Transition.ENGAGED;
                if (reflex != null) {
                    reflex.setGenerating(active);
                }
                Flowgen.LOGGER.info(
                        "Frame generation {}: rendered period {} ms, wanted period {} ms, "
                                + "interpolation costs {} ms on the device (worker waited {} ms)",
                        active ? "engaged" : "stood down",
                        period / 1.0e6, target / 1.0e6,
                        policy.graphCostNanos() / 1.0e6,
                        policy.interpolationOverrunNanos() / 1.0e6);
            }
            case NONE -> {
            }
        }
        return policy.isGenerating();
    }

    ViewState observe(ViewState now) {
        SessionController.ViewTransition transition = session.observe(now);
        if (transition.changed()) {
            FrameMetrics.count("view_changes");
            if (transition.suspendGeneration()) {
                suspendGeneration();
            } else if (transition.restartPairing()) {
                restartPairing(transition.forgetCadence());
            }
            if (transition.wakeHiddenWorker()) {
                PresentThread thread = presentThread;
                if (thread != null) {
                    thread.wakeIfWaiting();
                }
            }
            if (transition.wentAway()) {
                Flowgen.LOGGER.info(
                        "Window {}; nothing is generated until it is in front again",
                        now == ViewState.HIDDEN ? "hidden" : "in the background");
            } else if (transition.returnedFromAway()) {
                Flowgen.LOGGER.info("Window in front again");
            }
        }
        tickIdle();
        return now;
    }

    /** The state the last {@link #observe} saw. */
    ViewState viewState() {
        return session.viewState();
    }

    private void suspendGeneration() {
        policy.suspend();
        worldCaptured = false;
        CameraRotationTracker.reset();
        // Release any claim reserved by captureWorld() earlier in this frame so a mid-frame
        // transition to HIDDEN cannot leave PresentThread.claimed stuck true.
        cancelPendingClaim();
        // Reflex is left believing generation runs so alt-tabbing does not trigger a
        // swapchain rebuild for nothing.
    }

    private void restartPairing(boolean forgetCadence) {
        session.restartPairing(warmUpPairCount());
        if (forgetCadence) {
            pacer.reset();
            diagnostics.resetDrawTimer();
            policy.resetRatioEvidence();
        }
    }

    private void tickIdle() {
        int action = session.tickIdle(System.nanoTime());
        if (action > 0) {
            Flowgen.LOGGER.info("Frame generation wanted again; rebuilding its images");
            return;
        }
        if (action >= 0 || !noStrandedWorker()) {
            return;
        }
        if (backendSession == null && history == null) {
            session.markCold();
            return;
        }
        cancelPendingClaim();
        PresentThread thread = presentThread;
        if (thread != null && !thread.quiesce(QUIESCE_TIMEOUT_NANOS)) {
            // Busy for longer than a frame ever is. Asked again on the next one.
            return;
        }
        try {
            long before = VkImage2D.residentBytes();
            if (frameDump != null) {
                frameDump.close();
                frameDump = null;
            }
            destroyFrameGeneration();
            if (history != null) {
                for (VkImage2D image : history) {
                    image.close();
                }
                history = null;
            }
            worldCaptured = false;
            policy.suspend();
            session.markCold();
            Flowgen.LOGGER.info(
                    "Frame generation unused for {} seconds; released {} MB of its images and "
                            + "kept the window",
                    SessionController.COLD_AFTER_NANOS / 1_000_000_000L,
                    (before - VkImage2D.residentBytes()) / (1024 * 1024));
        } finally {
            if (thread != null) {
                thread.resumeAccepting();
            }
        }
    }

    public boolean presentingNow() {
        if (!policy.isGenerating()) {
            return false;
        }
        long last = lastShownNanos.get();
        if (last == 0L) {
            return false;
        }
        long silence = System.nanoTime() - last;
        return silence < Math.max(2L * pacer.periodNanos(), 33_000_000L);
    }

    private void declineInWorld(String reason) {
        diagnostics.declineInWorld(
                Minecraft.getInstance().level != null,
                reason,
                policy.isGenerating(),
                policy.isStoodDown(),
                backendSession != null,
                transport.currentSlot(),
                worldCaptured);
    }

    public boolean wantsWorld() {
        if (session.isParked()) {
            if (policy.isGenerating()) {
                stopGenerating();
            }
            return false;
        }
        if (observe(ViewState.read()) != ViewState.ACTIVE || backendSession == null) {
            return false;
        }
        generationWorthwhile(Math.max(1, resourceMultiplier));
        return !policy.isStoodDown();
    }

    void noteVulkanSubmission() {
        submittedInteropJobs.incrementAndGet();
    }

    void noteShownFrame() {
        long total = shownFrames.incrementAndGet();
        shownFramesSinceRead.incrementAndGet();
        long now = System.nanoTime();
        lastShownNanos.set(now);
        long windowStart = rateWindowStartNanos.get();
        if (now - windowStart >= 1_000_000_000L && rateWindowStartNanos.compareAndSet(windowStart, now)) {
            shownFramesPerSecond.set(total - rateWindowStartTotal);
            rateWindowStartTotal = total;
        }
    }

    private long slotWaitBudgetNanos(int multiplier) {
        long refresh = displayMonitor.refreshPeriodNanos(session.isWindowHidden());
        long batchBudget = refresh > 0L ? (long) multiplier * refresh : 0L;
        return Math.min(
                60_000_000L,
                Math.max(25_000_000L, Math.max(pacer.periodNanos(), batchBudget) + 15_000_000L));
    }

    /**
     * Opens a rendered frame at {@code Minecraft.runTick} HEAD:
     * <ol>
     *   <li>If the present thread's 1-slot handoff cell is still occupied by the previous frame,
     *       parks cleanly until {@code PresentThread} consumes it (via direct {@code unpark}
     *       with zero CPU spin burn) <em>before</em> input is sampled for this frame.</li>
     *   <li>Runs NVIDIA Reflex {@code vkLatencySleepNV} if enabled.</li>
     *   <li>Re-polls GLFW events after any non-trivial wait so mouse movement and clicks that
     *       arrived during the wait enter <em>this</em> frame's tick and camera rather than
     *       being delayed until {@code flipFrame()} at the end of the frame.</li>
     * </ol>
     */
    void reflexFrameStart() {
        long totalPreWait = 0L;
        long preWaitStart = System.nanoTime();
        PresentThread thread = presentThread;
        if (thread != null && policy.isGenerating()
                && session.viewState() == ViewState.ACTIVE
                && thread.shouldWaitBeforeFrame(preWaitStart) && thread.canAcceptSoon()
                && presentFailure.get() == null) {
            long deadline = preWaitStart + slotWaitBudgetNanos(Math.max(1, resourceMultiplier));
            Thread self = Thread.currentThread();
            thread.setSlotWaiter(self);
            try {
                for (;;) {
                    long now = System.nanoTime();
                    long remaining = deadline - now;
                    if (remaining <= 0L || !thread.canAcceptSoon()
                            || presentFailure.get() != null) {
                        break;
                    }
                    if (thread.isCellOccupied()) {
                        LockSupport.parkNanos(Math.min(remaining, 1_500_000L));
                        continue;
                    }
                    long parkNanos = JitWakeScheduler.parkDurationFor(
                            thread.renderWakeNotBeforeNanos(), now, remaining);
                    if (parkNanos <= 0L) {
                        break;
                    }
                    LockSupport.parkNanos(parkNanos);
                }
            } finally {
                thread.clearSlotWaiter(self);
            }
            long waited = System.nanoTime() - preWaitStart;
            totalPreWait += waited;
            diagnostics.notePreFrameWait(waited);
            FrameMetrics.time("pre_frame_wait_cpu", waited);
        }

        long reflexSleep = 0L;
        if (reflex != null) {
            if (session.viewState() == ViewState.HIDDEN
                    || session.viewState() == ViewState.UNFOCUSED) {
                // Nothing is presented while hidden or deduplicated in the background, so a
                // driver asked to pace frame starts to presents has nothing to pace against and
                // would stall on its 100 ms sleep timeout.
                framePresentId = 0L;
                frameActiveStartNanos = 0L;
                frameReflexSleepNanos = 0L;
                return;
            }
            long sleepFrom = System.nanoTime();
            framePresentId = reflex.beginFrame();
            reflexSleep = System.nanoTime() - sleepFrom;
            totalPreWait += reflexSleep;
            if (reflex.consumeSwapchainRebuild()) {
                // Latency mode is declared when a swapchain is created and cannot be changed
                // afterwards, so switching it takes a new one.
                restartPresentThread = true;
            }
        }

        if (totalPreWait >= 500_000L && session.viewState() != ViewState.HIDDEN) {
            org.lwjgl.glfw.GLFW.glfwPollEvents();
            FrameMetrics.count("pre_frame_input_polls");
        }

        frameReflexSleepNanos = reflexSleep;
        frameActiveStartNanos = System.nanoTime();
        if (reflex != null && framePresentId != 0L) {
            reflex.mark(framePresentId, com.nikenmar.flowgen.vulkan.NvLowLatency.MARKER_INPUT_SAMPLE);
            reflex.mark(framePresentId, com.nikenmar.flowgen.vulkan.NvLowLatency.MARKER_SIMULATION_START);
        }
    }

    /**
     * The frame's rendering has been submitted and handed across.
     * <p>
     * This closes the pair opened by the render-submit marker, and it has to be raised or
     * the driver's latency model is fed half a frame. Leaving it out was measured as the
     * rendered period growing without bound - 13.8 ms, then 19.1, 24.9, 30.1, 35.0 - which
     * looks like the machine slowing down and is the driver holding the thread longer and
     * longer against a marker sequence that never closes.
     */
    void reflexRenderEnd() {
        if (reflex != null && framePresentId != 0L && !renderSubmitClosed) {
            renderSubmitClosed = true;
            reflex.mark(framePresentId,
                    com.nikenmar.flowgen.vulkan.NvLowLatency.MARKER_RENDERSUBMIT_END);
        }
    }

    /** Closes the frame however it ended, including the frames handed back to OpenGL. */
    void reflexFrameEnd() {
        reflexRenderEnd();
    }

    /** Simulation over, rendering about to be submitted. */
    void reflexRenderStart() {
        if (reflex == null || framePresentId == 0L) {
            return;
        }
        renderSubmitClosed = false;
        reflex.mark(framePresentId, com.nikenmar.flowgen.vulkan.NvLowLatency.MARKER_SIMULATION_END);
        reflex.mark(framePresentId, com.nikenmar.flowgen.vulkan.NvLowLatency.MARKER_RENDERSUBMIT_START);
    }

    /** Reflex, or null when the driver has none. Read by the present thread. */
    Reflex reflex() {
        return reflex;
    }

    /** Latency state belongs to a swapchain, so it is re-applied after every rebuild. */
    void bindReflex(long swapchain, boolean latencyCapable) {
        Reflex bound = reflex;
        if (bound == null) {
            synchronized (this) {
                bound = reflex;
                if (bound == null && !reflexClosed) {
                    bound = Reflex.create(context);
                    reflex = bound;
                }
            }
        }
        if (bound != null) {
            bound.bind(swapchain, latencyCapable);
        }
    }

    /**
     * The swapchain is about to be destroyed. Present thread, on every path that destroys
     * one - including a worker that fails on its own, which no render-thread stop orders.
     */
    void unbindReflex(long swapchain) {
        Reflex bound = reflex;
        if (bound != null) {
            bound.unbind(swapchain);
        }
    }

    /**
     * What the last second of generating actually delivered, shown against rendered.
     * <p>
     * The engagement rule measures whether the graph fits inside a rendered frame, and it
     * can be perfectly right about that while every generated frame is thrown away. Under
     * load from outside the game - another application on the same GPU - the rendered
     * period stops being steady, the schedule stops matching where frames land, and each
     * batch collides with the next rendered frame, which cancels its generated frame by
     * design. Measured with a second game running: 827 cancellations in thirty seconds and
     * a ratio of 1.26, ending at a flat 44 shown for 44 rendered.
     * <p>
     * That is the worst of both: the interpolation costs its GPU time and reaches nobody.
     * Better to stand aside and give the frames back whole.
     */
    void noteAchievedRatio(long shown, long rendered) {
        policy.noteAchievedRatio(shown, rendered);
    }

    /**
     * What the mod's own allocations hold, by what they are for.
     * <p>
     * The one figure logged at build time counts images only, so the transport buffers and
     * the swapchain were never in it, and it could not say which part a cold release gives
     * back. These are allocation sizes: the swapchain images belong to the driver and are
     * not here, nor are shaders and descriptors. Read from the present thread while the
     * render thread owns these fields; a report torn across a rebuild is a wrong log line
     * for one second, not a wrong frame.
     */
    String memoryGroups() {
        long world = transport.worldBytes();
        long finished = transport.finalBytes();
        VkImage2D[] slots = history;
        long histories = 0L;
        if (slots != null) {
            for (VkImage2D image : slots) {
                histories += image.memoryBytes();
            }
        }
        VkImage2D[] reals = realFrameSlots;
        long realBytes = 0L;
        if (reals != null) {
            for (VkImage2D image : reals) {
                realBytes += image == null ? 0L : image.memoryBytes();
            }
        }
        BackendSession activeSession = backendSession;
        String backendFragment = activeSession == null
                ? ", graph 0, generated 0, composed 0"
                : activeSession.memoryReportFragment();
        return String.format(
                ", memory MB: world transport %d, final transport %d, real %d, history %d%s%s",
                world >> 20, finished >> 20, realBytes >> 20,
                histories >> 20, backendFragment,
                session.isCold() ? " (cold)" : "");
    }

    void noteRenderedFrame() {
        renderedFrames.incrementAndGet();
    }

    void noteDroppedFrames(long count) {
        droppedFrames.addAndGet(count);
    }

    void noteSwapchainRebuild() {
        windowClaimed = true;
        swapchainRebuilds.incrementAndGet();
    }

    long shownTotal() {
        return shownFrames.get();
    }

    long renderedTotal() {
        return renderedFrames.get();
    }

    long droppedTotal() {
        return droppedFrames.get();
    }

    long rebuildTotal() {
        return swapchainRebuilds.get();
    }

    public int getAndResetShownFrames() {
        return Math.toIntExact(shownFramesSinceRead.getAndSet(0L));
    }

    /**
     * The frames shown in the last completed second, without draining anything.
     * <p>
     * A window still open well past its second was never closed by a present, which is
     * the mod having stopped showing frames; zero says that, where repeating the last
     * closed window's figure would keep reporting a picture nobody is receiving.
     */
    public int shownFramesPerSecond() {
        if (System.nanoTime() - rateWindowStartNanos.get() > 1_500_000_000L) {
            return 0;
        }
        return (int) shownFramesPerSecond.get();
    }

    /** Whether the interpolation is producing frames beyond the ones the game drew. */
    public boolean isGenerating() {
        return policy.isGenerating();
    }

    void publishFailure(Throwable throwable) {
        presentFailure.compareAndSet(null, throwable);
    }

    /**
     * @return whether the worker stopped, which decides whether its Vulkan objects may be
     *         destroyed
     */
    private boolean stopPresentThread() {
        PresentThread thread = presentThread;
        presentThread = null;
        presentThreadCaptures = false;
        if (thread == null || thread.closeAndReport()) {
            return true;
        }
        // Only now, and never on a stop that went normally.
        //
        // A worker that stops normally drains whatever was committed to it, and that drain
        // consumes OpenGL's signal and produces the one OpenGL is waiting for: the
        // handshake balances itself, and there is nothing to release. Signalling anyway
        // leaves a signal outstanding that no wait will ever consume, and from then on
        // every wait is satisfied by the previous frame's signal - so OpenGL walks into a
        // buffer Vulkan is still reading, which is a picture in torn blocks, and the count
        // stays one out until both sides are waiting on each other for good.
        //
        // That is what a rebuild did today: a resize releases nothing that was stuck, so
        // all it did was break the handshake. What is left here is the case the release
        // was written for - a worker inside a device wait that cannot finish because
        // OpenGL is stuck behind it - where the semaphores are already beyond saving.
        Flowgen.LOGGER.warn("The present thread would not stop; releasing OpenGL's waits and asking again");
        transport.releaseOpenGlWaits();
        if (thread.closeAndReport()) {
            return true;
        }
        // It is still running, so it still owns its swapchain, its command buffers and
        // every semaphore it waits on. It is kept here rather than forgotten: forgetting
        // it means the next frame builds a second swapchain on the same surface beside a
        // worker that is still presenting through the first one.
        strandedThread = thread;
        return false;
    }

    /**
     * @return whether no worker is stranded, which is the condition for touching Vulkan at
     *         all - a worker that outlived its stop destroys everything it owns on its own
     *         thread as it unwinds, and that is the only thread allowed to
     */
    private boolean noStrandedWorker() {
        if (strandedThread == null) {
            return true;
        }
        if (strandedThread.alive()) {
            return false;
        }
        Flowgen.LOGGER.info("The stranded present thread finished; presentation can be set up again");
        strandedThread = null;
        return true;
    }

    /**
     * Starts the handshake over: new semaphores, and the counts they are kept by back at
     * zero.
     * <p>
     * The semaphores are binary, and a rebuild almost never finds the pair level. A job in
     * flight when the resize arrives is drained by the worker on its way out, and that
     * drain signals the semaphore OpenGL was going to wait on - except OpenGL is about to
     * throw those buffers away and never waits. The signal stays. It is then the first
     * thing the next size's first wait finds, so that wait returns at once, and OpenGL
     * writes into a buffer Vulkan is still reading: the picture arrives in torn blocks,
     * one frame stale, and the count stays one out until both sides are waiting on each
     * other for good.
     * <p>
     * Carrying the old ones over saved two semaphore allocations beside six images and
     * four transport buffers. It is not a saving worth a handshake nobody can reason
     * about, so a rebuild gets a clean pair and clean counts.
     */
    private void renewInterop() {
        committedInteropJobs.set(0L);
        submittedInteropJobs.set(0L);
        returnedInteropJobs = 0L;
        transport.closeSemaphores();
    }

    void cancelPendingClaim() {
        if (pendingClaim != null && presentThread != null) {
            presentThread.cancel(pendingClaim);
            pendingClaim = null;
        }
    }

    private void destroyCapture() {
        imagesInitialised = false;
        if (frameDump != null) {
            frameDump.close();
            frameDump = null;
        }
        transport.destroyBuffers();
        if (realFrameSlots != null) {
            for (VkImage2D image : realFrameSlots) {
                if (image != null) {
                    image.close();
                }
            }
            realFrameSlots = null;
        }
        if (history != null) {
            for (VkImage2D image : history) {
                image.close();
            }
            history = null;
        }
        destroyFrameGeneration();
    }

    private void destroyFrameGeneration() {
        if (backendSession != null) {
            backendSession.close();
            backendSession = null;
        }
    }

    private static void memoryBarrier(
            MemoryStack stack, VkCommandBuffer commandBuffer,
            int srcAccess, int dstAccess, int srcStage, int dstStage) {
        VkMemoryBarrier.Buffer barrier = VkMemoryBarrier.calloc(1, stack);
        barrier.get(0)
                .sType(VK_STRUCTURE_TYPE_MEMORY_BARRIER)
                .srcAccessMask(srcAccess)
                .dstAccessMask(dstAccess);
        vkCmdPipelineBarrier(commandBuffer, srcStage, dstStage, 0, barrier, null, null);
    }

    private static void generalBarrier(
            MemoryStack stack, VkCommandBuffer commandBuffer, long image,
            int srcAccess, int dstAccess, int srcStage, int dstStage) {
        transition(
                stack, commandBuffer, image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                srcAccess, dstAccess, srcStage, dstStage);
    }

    private static void transition(
            MemoryStack stack, VkCommandBuffer commandBuffer, long image,
            int oldLayout, int newLayout, int srcAccess, int dstAccess,
            int srcStage, int dstStage) {
        VkImageMemoryBarrier.Buffer barrier = VkImageMemoryBarrier.calloc(1, stack);
        barrier.get(0).sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER)
                .srcAccessMask(srcAccess).dstAccessMask(dstAccess)
                .oldLayout(oldLayout).newLayout(newLayout)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED).image(image);
        barrier.get(0).subresourceRange()
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(1);
        vkCmdPipelineBarrier(commandBuffer, srcStage, dstStage, 0, null, null, barrier);
    }

    /**
     * @return whether everything this presenter owned was actually destroyed
     */
    public boolean closeAndReport() {
        cancelPendingClaim();
        if (!stopPresentThread()) {
            // The worker is still inside a device wait. Nothing it touches may be freed,
            // and that includes the device itself - destroying it from here is undefined,
            // and in practice the render thread never returns and the game freezes with
            // its sound still playing. That is what switching frame generation off did.
            return false;
        }
        destroyCapture();
        // After the worker has stopped, since it unbinds on its way out and may still mark
        // a present until then. A stranded worker from an earlier stop is still using it.
        if (noStrandedWorker()) {
            synchronized (this) {
                reflexClosed = true;
                if (reflex != null) {
                    reflex.close();
                    reflex = null;
                }
            }
        }
        transport.closeSemaphores();
        return true;
    }

    @Override
    public void close() {
        closeAndReport();
    }
}
