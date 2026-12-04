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

import com.nknmr.lsfgmine.LSFGMine;
import com.nknmr.lsfgmine.config.LsfgConfig;
import com.nknmr.lsfgmine.lsfg.CompositePass;
import com.nknmr.lsfgmine.lsfg.LsfgGraph;
import com.nknmr.lsfgmine.lsfg.LsfgPipeline;
import com.nknmr.lsfgmine.lsfg.LsfgPipelines;
import com.nknmr.lsfgmine.vulkan.FrameImage;
import com.nknmr.lsfgmine.vulkan.InteropBuffer;
import com.nknmr.lsfgmine.vulkan.InteropSemaphore;
import com.nknmr.lsfgmine.vulkan.VkContext;
import com.nknmr.lsfgmine.vulkan.VkImage2D;
import com.nknmr.lsfgmine.vulkan.VkSwapchain;
import com.nknmr.lsfgmine.vulkan.VkUtil;
import net.minecraft.client.Minecraft;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkBufferImageCopy;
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
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_MEMORY_BARRIER;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SUBMIT_INFO;
import static org.lwjgl.vulkan.VK10.vkAllocateCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkBeginCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkCmdBlitImage;
import static org.lwjgl.vulkan.VK10.vkCmdClearColorImage;
import static org.lwjgl.vulkan.VK10.vkCmdCopyBufferToImage;
import static org.lwjgl.vulkan.VK10.vkCmdPipelineBarrier;
import static org.lwjgl.vulkan.VK10.vkEndCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkQueueSubmit;
import static org.lwjgl.vulkan.VK10.vkQueueWaitIdle;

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
    private final FramePacer pacer = new FramePacer();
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
    /** How many capture sets rotate. See the field they belong to for why it is two. */
    private static final int SLOTS = 2;

    private final AtomicLong committedInteropJobs = new AtomicLong();
    private final AtomicLong submittedInteropJobs = new AtomicLong();

    /**
     * Two capture sets in rotation, so OpenGL can read a frame while Vulkan still holds the
     * one before it.
     * <p>
     * With one set the two APIs are in lockstep: the render thread cannot begin reading
     * frame N+1 until the worker has taken frame N, so it waits, and the game's rate is
     * bounded by the worker's. Measured with one set at 3440x1440: the render thread spent
     * 309 to 364 ms of every second blocked here, 3.4 ms of every frame, and the mod took
     * half the frames the game drew - showing ninety-eight where the game had drawn
     * ninety-eight, having thrown away forty-nine real frames and put interpolated ones in
     * their place. A frame generator that hands back exactly what it was given.
     * <p>
     * Two is the right number and three is not: a second set is enough for one frame to be
     * in flight while the next is read, which is all the overlap there is to win, and a
     * third would only let the game run further ahead of the screen, which is latency for
     * nothing.
     * <p>
     * The semaphores are per set and stay binary. A binary semaphore needs one wait for
     * every signal, which is exactly what a strict rotation gives: a set cannot be read
     * again until the worker has waited on it and signalled its return. Timeline semaphores
     * would be tidier but cannot cross into OpenGL - the cross-vendor extension carries no
     * counter value, and the one that does is NVIDIA's alone.
     */
    private final InteropBuffer[] worldCapture = new InteropBuffer[SLOTS];
    private final InteropBuffer[] finalCapture = new InteropBuffer[SLOTS];
    private final InteropSemaphore[] glFinished = new InteropSemaphore[SLOTS];
    private final InteropSemaphore[] vulkanFinished = new InteropSemaphore[SLOTS];
    /** The set the render thread is filling now. */
    private int captureSlot;
    private VkImage2D[] history;
    private VkImage2D realFrame;
    private LsfgPipelines lsfgPipelines;
    private LsfgGraph lsfgGraph;
    private final List<VkImage2D> generatedOutputs = new ArrayList<>();
    private final List<VkImage2D> composedOutputs = new ArrayList<>();
    private volatile FrameDump frameDump;
    /** When the requested dump should start recording. */
    private volatile long dumpArmedAt;
    /**
     * One composite per generated frame per history parity.
     * <p>
     * The composite finds the interface by comparing the finished frame against the world
     * that was drawn under it, and that world lands in whichever history slot this frame's
     * turn gave it. Binding one slot for good makes the comparison right on every other
     * frame and wrong on the rest, where the whole moving scene differs from the previous
     * world and is therefore taken for interface. Indexed {@code parity * generated + i}.
     */
    /** Shared composite compute pipelines, compiled once per presenter instead of per rebuild. */
    private LsfgPipeline compositePipeline;
    private LsfgPipeline maskCompositePipeline;
    private final List<CompositePass> composites = new ArrayList<>();

    /** The classifier on its own, one per history parity, built for generated frame zero. */
    private final List<CompositePass> maskComposites = new ArrayList<>();

    private PresentThread presentThread;
    /** A worker that did not stop when asked; nothing may be built while it is here. */
    private PresentThread strandedThread;
    /** Generation switched off while the takeover, and the window, are kept. */
    private boolean parked;
    /**
     * The interpolation's images have been released while nobody needed them, and are
     * built again when somebody does. See {@link #observe}.
     */
    private volatile boolean cold;
    private PresentThread.Claim pendingClaim;
    /** A failure asked for the transport to be built again from nothing. */
    private boolean rebuildRequested;
    /** No worker is started before this, after the driver said the window was still busy. */
    private long workerStartNotBeforeNanos;
    /** When the current worker was started, which bounds how often a 0x0 window retries. */
    private long workerStartedAtNanos;
    /**
     * How soon a worker that found no drawable surface may be replaced.
     * <p>
     * A window at 0x0 has no swapchain to give, and a worker that cannot make one ends up
     * out of date on its first line. Replacing it on the very next frame is what the render
     * loop used to do - a thread started, joined and started again, every frame for as long
     * as the window stayed that size. A quarter of a second is below anything a person
     * waits for after restoring a window and far above the frame rate.
     */
    private static final long EMPTY_SURFACE_RETRY_NANOS = 250_000_000L;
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
    /** Volatile mirror of {@code viewState == ViewState.HIDDEN} read by the present thread. */
    private volatile boolean windowHidden;
    /** Cached monitor refresh period so GLFW/Win32 is not queried on every frame. */
    private long cachedRefreshPeriodNanos;
    private long refreshCheckedAtNanos;
    private static final long REFRESH_CACHE_NANOS = 2_000_000_000L;
    /** When the transport was last attempted, so a failure is retried but not spun on. */
    private long lastGraphAttemptNanos;
    /** Whether that attempt failed, since only a failure is worth waiting before repeating. */
    private boolean lastAttemptFailed;
    private static final long GRAPH_RETRY_NANOS = 5_000_000_000L;
    /** The display-sync setting the live swapchain was built for. */
    private boolean displaySyncWanted = LsfgConfig.displaySync();
    private boolean worldCaptured;
    private boolean vsync = true;
    private boolean probed;
    private volatile boolean imagesInitialised;
    /** Last committed interop job whose Vulkan return was queued into OpenGL. */
    private long returnedInteropJobs;
    private int realFrames;
    /**
     * Which rendered frame's world each history slot holds, or -1 for nothing yet.
     * <p>
     * The slot a frame writes is chosen by its parity, and a frame that captured no world
     * writes nothing. Without this the pair looks fresh whatever is actually in the slots.
     */
    private final int[] historySequence = {-1, -1};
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
    private boolean renderSubmitClosed = true;
    /** How many pairs were refused this second because a slot was stale. */
    private int stalePairs;
    /**
     * Where the render thread's time goes, reported once a second.
     * <p>
     * The graph timestamp brackets the whole compute buffer between a top-of-pipe and a
     * bottom-of-pipe write, and top of pipe is not a barrier - work already queued from
     * earlier submissions falls inside it. So a rising graph= figure may be the queue
     * backing up rather than the shaders slowing down, and the logs say the rendered rate
     * falls several seconds before that figure moves. These count what the render thread
     * itself waits for, which is the half of the story nothing measures yet.
     */
    private long awaitNanos;
    private int awaitCount;
    private long awaitWorst;
    private int claimsRefused;
    /** What waiting for the handoff costs the render thread, which is the trade being made. */
    private long lastDrawnAt;
    private long drawMin = Long.MAX_VALUE;
    private long drawMax;
    private long drawTotal;
    private int drawCount;
    private long slotWaitNanos;
    private long slotWaitWorst;
    private int slotWaitCount;
    private int framesOffered;
    private long threadReportAt;
    /** Shown against rendered over the last second, and how many seconds have been seen. */
    private volatile double achievedRatio = 1.0d;
    private volatile int ratioSamples;
    /** Whether the policy has engaged once since these resources were built. */
    private boolean everEngaged;
    private long staleReportAt;
    private int resourceMultiplier;
    /** The flow scale the current graph was built with. */
    private double resourceFlowScale;
    /** When the flow scale waiting to settle was first seen, or zero. */
    private long flowScaleSeenAt;
    private double pendingFlowScale;
    /**
     * How long a new flow scale has to stay put before the graph is built for it.
     * <p>
     * The setting is a slider, and a slider being dragged sets every value it passes
     * through. Each one is a rebuild - a worker restart, the transport and the graph
     * allocated again - so following the drag would rebuild on every frame of it.
     */
    private static final long FLOW_SCALE_SETTLE_NANOS = 500_000_000L;
    private long epoch;

    public VulkanPresenter(VkContext context, long surface) {
        this.context = context;
        this.surface = surface;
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
        return windowHidden;
    }

    public void setFrameGeneration(LsfgPipelines pipelines) {
        lsfgPipelines = pipelines;
        // Allow the next frame to build the graph immediately after a live recompile.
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
                lsfgPipelines = null;
                worldCaptured = false;
                generating = false;
                everEngaged = false;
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
        lsfgPipelines = null;
        rebuildRequested = true;
        return true;
    }

    /**
     * Whether the flow scale has moved away from the graph's and stayed there long enough to
     * be worth building for. See {@link #FLOW_SCALE_SETTLE_NANOS}.
     */
    private boolean flowScaleChanged() {
        double wanted = LsfgConfig.flowScale();
        if (cold || lsfgPipelines == null || worldCapture[0] == null
                || wanted == resourceFlowScale) {
            flowScaleSeenAt = 0L;
            return false;
        }
        long now = System.nanoTime();
        if (flowScaleSeenAt == 0L || wanted != pendingFlowScale) {
            pendingFlowScale = wanted;
            flowScaleSeenAt = now;
            return false;
        }
        return now - flowScaleSeenAt >= FLOW_SCALE_SETTLE_NANOS;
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
        if (parked == value) {
            return;
        }
        parked = value;
        if (parked) {
            stopGenerating();
        }
        LSFGMine.LOGGER.info(
                parked
                        ? "Frame generation off; the window stays with Vulkan so it can be "
                                + "switched on again"
                        : "Frame generation on again");
    }

    public boolean parked() {
        return parked;
    }

    private void stopGenerating() {
        generating = false;
        everEngaged = false;
        conditionsHeldSince = 0L;
        worldCaptured = false;
        cancelPendingClaim();
        if (reflex != null) {
            reflex.setGenerating(false);
        }
    }

    public int worldGlBuffer() {
        return worldCapture[captureSlot] == null ? 0 : worldCapture[captureSlot].glBuffer();
    }

    public int finalGlBuffer() {
        return finalCapture[captureSlot] == null ? 0 : finalCapture[captureSlot].glBuffer();
    }

    public void markWorldCaptured() {
        worldCaptured = true;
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
        if (displaySyncWanted != LsfgConfig.displaySync()) {
            displaySyncWanted = LsfgConfig.displaySync();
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
        if (holdNanos > 0L && worldCapture[0] != null
                && presentThread != null && presentThread.alive() && presentThread.failure() == null) {
            presentFailure.set(null);
            workerStartNotBeforeNanos = System.nanoTime() + holdNanos;
            return;
        }
        stopPresentThread();
        presentFailure.set(null);
        if (holdNanos <= 0L || worldCapture[0] == null) {
            rebuildRequested = true;
        }
        workerStartNotBeforeNanos = System.nanoTime() + Math.max(0L, holdNanos);
    }

    /** Whether a swapchain has ever existed on this window. See {@link #windowClaimed}. */
    public boolean windowClaimed() {
        return windowClaimed;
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

    public int beginFrame(int width, int height, boolean forWorldCapture) {
        // The game's cadence, measured on every frame it draws rather than on the frames
        // this mod happened to take.
        //
        // It used to be sampled where a frame was accepted, which made the rate a statement
        // about the mod rather than about the game, and closed a loop: the worker holds its
        // handoff slot for one measured period, so a period read too long refuses frames,
        // and refusing frames is what makes the measured period too long. It settles
        // wherever it starts and calls that the frame rate. Measured: the game drawing 87
        // frames a second while the mod took 55, paced its batches across the 18 ms those
        // 55 implied, and by pacing them that slowly took 55 again.
        //
        // This is the one call every rendered frame makes before anything can decline it.
        if (!forWorldCapture && Minecraft.getInstance().level != null) {
            long drawnAt = System.nanoTime();
            // How evenly the game itself is producing frames.
            //
            // Everything else here measures how evenly the mod puts frames on the screen,
            // and that has been the number chased all night. It is only half of what a
            // person sees. Minecraft places the camera by real time, so a frame drawn late
            // depicts a later instant - and a run of frames drawn unevenly judders however
            // perfectly they are then presented. Since the render thread began waiting for
            // a handoff slot, this thread stops at moments of the mod's choosing, so the
            // mod is now in a position to make the game's own frames uneven while its
            // presentation counters read beautifully.
            if (lastDrawnAt != 0L) {
                long interval = drawnAt - lastDrawnAt;
                drawMin = Math.min(drawMin, interval);
                drawMax = Math.max(drawMax, interval);
                drawTotal += interval;
                drawCount++;
            }
            lastDrawnAt = drawnAt;
            pacer.sample(drawnAt);
        }
        if (presentFailure.get() != null) {
            cancelPendingClaim();
            return 0;
        }
        if (pendingClaim != null) {
            if (presentThread != null && pendingClaim.epoch() == epoch
                    && presentThread.alive() && presentThread.failure() == null && !windowHidden) {
                return worldGlBuffer();
            }
            cancelPendingClaim();
        }
        if (width <= 0 || height <= 0) {
            return 0;
        }

        // The resources come first, before the test below, and that order is the whole
        // point rather than a tidy-up.
        //
        // The world is only captured while a graph exists to interpolate it, and the graph
        // is built here. Testing for the capture before building meant that a presenter
        // starting fresh inside a world could never start at all: no graph, so nothing
        // captured, so this returned before the line that would have built the graph, on
        // every frame forever. The only way out was the one condition the test also asks
        // for - no level - so it came back on the title screen and nowhere else.
        //
        // That is what happened when the frame generation box was unticked and ticked
        // again in a world. The takeover was torn down and built again, the log said it was
        // presenting through Vulkan, and then nothing: not one paced frame until the world
        // was left. It also explains a resize behaving the same way.
        int multiplier = Math.max(1, LsfgConfig.multiplier());
        // A graph that failed to build is asked for again, because otherwise it is never
        // asked for again at all.
        //
        // It is built in one place, from one caller: the resource test just below, which
        // fires only when the buffers are missing, the size changed, or the multiplier
        // changed. After a failed build the buffers exist, the size matches and the
        // multiplier is unchanged, so nothing ever asks a second time - and everything
        // downstream reads as healthy. wantsWorld returns false on a null graph before it
        // reaches the policy, so the policy stops being consulted; the worker runs unpaced;
        // every counter reports a contented 1.0x. The player sees the mod load, the log say
        // it is presenting through Vulkan, and the ratio never move, with the one build
        // error scrolled far out of sight in a modpack's log.
        //
        // This is the same shape as the stand-down door found earlier today - the question
        // that could clear the state sat behind the state - one level up. A few seconds
        // between attempts, so a graph that cannot build does not try on every frame.
        //
        // Neither applies while cold: the graph and the history are missing there on
        // purpose, and rebuilding them on the next frame would undo the release it follows.
        boolean graphMissing = !cold && lsfgPipelines != null && lsfgGraph == null
                && System.nanoTime() - lastGraphAttemptNanos > GRAPH_RETRY_NANOS;
        boolean warmedBack = !cold && worldCapture[0] != null && history == null;
        boolean needsFullCaptureRebuild = worldCapture[0] == null
                || !worldCapture[0].matches(width, height) || rebuildRequested;
        boolean needsGraphRebuild = !needsFullCaptureRebuild
                && (resourceMultiplier != multiplier || graphMissing || warmedBack
                        || flowScaleChanged());
        boolean waiting = lastAttemptFailed
                && System.nanoTime() - lastGraphAttemptNanos < GRAPH_RETRY_NANOS;
        if ((needsFullCaptureRebuild || needsGraphRebuild) && !waiting) {
            lastGraphAttemptNanos = System.nanoTime();
            if (needsFullCaptureRebuild) {
                if (presentThread != null && presentThread.hadSwapchain()) {
                    LSFGMine.LOGGER.info(
                            "Rebuilding the capture at {}x{}: {} (view {})", width, height,
                            worldCapture[0] == null ? "no capture"
                                    : !worldCapture[0].matches(width, height) ? "size changed"
                                            : "rebuild requested",
                            viewState);
                }
                recreateCapture(width, height, multiplier);
            } else {
                LSFGMine.LOGGER.info(
                        "Rebuilding frame generation in place at {}x{}: {} (view {}, keeping swapchain)",
                        width, height,
                        warmedBack ? "leaving cold"
                                : resourceMultiplier != multiplier ? "multiplier changed"
                                        : graphMissing ? "graph missing"
                                                : "flow scale changed",
                        viewState);
                rebuildFrameGenerationInPlace(width, height, multiplier);
            }
        }
        // The history is needed only to put a world somewhere. A cold presenter has none and
        // goes on presenting the finished frame, which is all it is asked for.
        if (worldCapture[captureSlot] == null || finalCapture[captureSlot] == null
                || (forWorldCapture && history == null)) {
            declineInWorld("no capture resources");
            return 0;
        }
        // Once a swapchain exists on this window, every frame goes through it. There is
        // no falling back to OpenGL for a frame here and there.
        //
        // The rule used to be the opposite: while nothing was being generated the window
        // "belonged to OpenGL alone", and the frame was handed back. It was written to stop
        // two presentation engines driving one window in alternation, which was real and
        // was measured. What was never checked is whether the frames handed back arrive.
        //
        // They do not. Measured today: the switch was unticked, the render thread went on
        // looping at full speed - one decline logged per second for thirty seconds - the
        // blit and the buffer swap ran on every one of those frames, and the picture on
        // the screen did not move once. A window that has a Vulkan swapchain on it does not
        // show what OpenGL swaps into it, whatever the mod believes it has handed back.
        //
        // So the old rule did not avoid the alternation, it just made every second frame
        // invisible - which is a frozen picture when generation is off, and half the frames
        // missing when it is on. The frame goes through Vulkan; whether anything is
        // interpolated is decided in endFrame, where a plain 1:1 present is already the
        // answer for a screen being open.
        // A frame that captured no world simply carries no interpolation, and it is
        // presented anyway.
        //
        // It was refused here, on the grounds that presenting it uninterpolated was all
        // cost and no feature. True of the cost - a readback the frame will not use - and
        // wrong about the alternative, which is not a cheaper frame but no frame: once a
        // swapchain exists on this window nothing OpenGL swaps into it is shown, so every
        // refusal was a hole in the picture rather than a saving.
        //
        // Measured in All the Mods 10, 500-odd mods, on the build before this line changed:
        // ninety-two seconds out of a hundred and seventy-five carried at least one, and
        // the report is capped at one a second so the true count is higher. That is the
        // stutter, and it is why it was never reproduced in the development client - six
        // mods leave the worker free at the capture point and it almost never fires.
        //
        // Nothing downstream needs teaching. endFrame gates interpolation on worldCaptured
        // already, so the job comes out with no generated frames and the batch collapses to
        // a single present of the real frame - the same path a frame with a screen open
        // takes. The history slot is not written either, so the next frame's pairFresh test
        // refuses to interpolate across the gap, which costs one more frame and is correct.
        ensurePresentThread(true, multiplier);
        if (presentThread == null) {
            return 0;
        }

        framesOffered++;
        PresentThread.Claim claim = presentThread.tryClaim();
        if (claim == null && generating) {
            // Wait for the slot rather than abandoning the frame.
            //
            // This coupling used to exist by accident and it was the better arrangement. A
            // single interop buffer blocked the render thread until the worker released it,
            // which held the game to exactly the rate the mod could carry: measured at the
            // 1.0 beta, the game drew 70 frames a second, the mod took all 70 and showed
            // 140, and the jitter was 3.8 to 5.7 ms. Giving the game its own second capture
            // set removed the block, the game ran away to 86, and the seventeen frames a
            // second the mod could not take went out through OpenGL at arbitrary moments
            // between our own evenly paced presents - the same 138 frames on the screen,
            // with the jitter at 10.5 to 12 ms and the ratio reading 1.6 because the
            // denominator had grown.
            //
            // So the coupling is kept and the unconditional block is not. The second
            // capture set still does its work - the render thread no longer waits on the
            // interop at all, 0.02 ms a second against 309 - and this waits only for the
            // handoff, only while extra frames are actually being made, and only for as
            // long as a batch could reasonably still be running.
            long waitedFrom = System.nanoTime();
            long refresh = refreshPeriodNanos();
            long batchBudget = refresh > 0L ? (long) multiplier * refresh : 0L;
            // A batch under display_sync takes at least multiplier * refreshPeriod (e.g.
            // 11.1 ms at 2x, 16.7 ms at 3x, 22.2 ms at 4x on 180 Hz). Giving up at
            // pacer.periodNanos() (~11-12 ms) dropped 1-4 frames/s on 2x and ~35 frames/s
            // on 4x into invisible OpenGL swaps and broke history pair continuity.
            long waitBudget = Math.min(
                    50_000_000L,
                    Math.max(1_000_000L, Math.max(pacer.periodNanos(), batchBudget) + 6_000_000L));
            long deadline = waitedFrom + waitBudget;
            // Spun, not parked.
            //
            // Parking here is the obvious economy and it is the wrong one. The point of
            // waiting is to hold the game's frames on the mod's cadence, and a park hands
            // the thread to the operating system, which returns it when it pleases - a
            // scheduling delay landing in the middle of the one wait whose whole purpose is
            // to be precise. Measured: parking after 200 us kept the median jitter near
            // 2 ms but put seconds of 11 and 18 between the good ones; spinning ran 1.6 to
            // 2.4 throughout. Spinning through a whole output step and parking after was
            // still worse to watch than spinning the lot.
            //
            // The person watching the screen called the difference real twice, in both
            // directions, before any of these numbers were looked at. That settles it: an
            // idle core is worth less than an even picture, and this thread is going to
            // wait either way.
            while (claim == null && System.nanoTime() < deadline) {
                // Do not spin while the worker is dead, failed, rebuilding its swapchain, or
                // waiting out a hidden/busy window.
                if (!presentThread.canAcceptSoon() || presentFailure.get() != null) {
                    break;
                }
                Thread.onSpinWait();
                claim = presentThread.tryClaim();
            }
            long waited = System.nanoTime() - waitedFrom;
            slotWaitNanos += waited;
            slotWaitWorst = Math.max(slotWaitWorst, waited);
            slotWaitCount++;
        }
        if (claim == null) {
            claimsRefused++;
            FrameMetrics.count("claim_refusals");
            declineInWorld("no handoff slot");
            reportRenderThreadWaits();
            return 0;
        }
        // Only the set about to be written has to be free, and with two of them that is
        // the one used two frames ago rather than the one used last. So the wait is for
        // everything up to the previous job, and the previous job may still be in flight -
        // which is the entire point of the second set.
        long committed = Math.max(0L, committedInteropJobs.get() - (SLOTS - 1));
        if (committed > returnedInteropJobs) {
            long awaitFrom = System.nanoTime();
            boolean arrived = awaitVulkanSubmission(presentThread, committed);
            long waited = System.nanoTime() - awaitFrom;
            awaitNanos += waited;
            awaitWorst = Math.max(awaitWorst, waited);
            awaitCount++;
            if (!arrived) {
                presentThread.cancel(claim);
                reportRenderThreadWaits();
                return 0;
            }
            // Both buffers in one wait: the semaphore is binary, so one wait per signal.
            // The set being waited for is the one about to be written, which is the one
            // the job two frames back was read into. Naming it by the rotation rather than
            // by arithmetic on the counter keeps the two from drifting apart.
            vulkanFinished[captureSlot].waitOnGl(
                    worldCapture[captureSlot].glBuffer(), finalCapture[captureSlot].glBuffer());
            FrameMetrics.count("gl_return_waits");
            returnedInteropJobs = committed;
        }
        pendingClaim = claim;
        reportRenderThreadWaits();
        return worldGlBuffer();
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
        if (blurred && client.screen == null && !reportedBlurOutlivingScreen) {
            // Once a session, because the whole point of the change is that this frame
            // exists at all - and if it never fires, the hook did not apply and the flicker
            // on closing a container is still there to be explained.
            reportedBlurOutlivingScreen = true;
            LSFGMine.LOGGER.info(
                    "The blur outlived the screen: keeping the finished frame on frames that "
                            + "would otherwise have been reconstructed over a blurred picture");
        }
        traceScreenClose(client, compositeStrength);
        // The decision, not the deciding. The policy is asked once a frame from
        // wantsWorld(), which is the one call a stand-down cannot silence; asking it a
        // second time here would run its holds and its log line twice for one frame.
        boolean worthwhile = inWorld && generating;
        // Both halves of the pair have to be the frames the interpolation thinks they are.
        //
        // The world is copied into one of two slots chosen by the frame's parity, and only
        // on a frame that actually captured one. A frame that did not - the worker was busy
        // at the capture point, a screen was open, the mod had stood down - leaves its slot
        // holding whatever went in two frames earlier, and nothing notices: the next frame
        // captures into its own slot and the graph reads both, so it interpolates across a
        // gap of two frames or twenty while believing it is spanning one.
        //
        // Measured in a dump: a pair whose two rendered frames are byte-identical came back
        // with fifteen levels of error and the leaves of one tree smeared across the trunk
        // of another. There is nothing to interpolate between two identical frames, and a
        // fresh pair returns them untouched - so the pair was not fresh.
        int otherSlot = (realFrames + 1) % 2;
        boolean pairAdjacent = historySequence[otherSlot] == realFrames - 1;
        // And adjacent in time, not only in count. See MAX_PAIR_GAP_NANOS.
        boolean pairInTime = capturedAt - historyCapturedAt[otherSlot] < MAX_PAIR_GAP_NANOS;
        boolean pairFresh = pairAdjacent && pairInTime;
        if (pairAdjacent && !pairInTime && worldCaptured && inWorld) {
            // The graph's own flow history is from before the gap as well.
            FrameMetrics.count("pairs_stale_in_time");
            warmUpPairs = WARM_UP_PAIRS;
        }
        boolean interpolate = lsfgGraph != null && realFrames > 0 && inWorld && worldCaptured
                && worthwhile && pairFresh;
        // A pair that refreshes the graph's history without being shown. The shared stage
        // runs, which is the part that writes history; nothing is generated from it.
        boolean warmingUp = interpolate && warmUpPairs > 0;
        if (warmingUp) {
            warmUpPairs--;
            FrameMetrics.count("warm_up_pairs");
        }
        if (worldCaptured && inWorld) {
            historySequence[realFrames % 2] = realFrames;
            historyCapturedAt[realFrames % 2] = capturedAt;
        }
        if (!pairFresh && worthwhile && worldCaptured && inWorld && realFrames > 1) {
            stalePairs++;
            long now = System.nanoTime();
            if (now >= staleReportAt) {
                staleReportAt = now + 1_000_000_000L;
                // Worth a line of its own. A stale slot is not a refusal like the others -
                // it means a frame WAS interpolated across a gap it did not span, and every
                // one of those is a visibly wrong picture rather than a missing one.
                if (LsfgConfig.debugMetrics()) {
                    LSFGMine.LOGGER.info(
                            "Refused {} pair(s) whose other half was stale: slots hold frames "
                                    + "{} and {}, this frame is {}",
                            stalePairs, historySequence[0], historySequence[1], realFrames);
                }
                stalePairs = 0;
            }
        }
        if (!inWorld) {
            historySequence[0] = -1;
            historySequence[1] = -1;
        }
        if (!interpolate) {
            // Every reason looks the same from outside: no interpolation. Naming the one
            // that refused is the difference between a minute and an afternoon, and this
            // line has paid for itself four times in a day. It stays at info: it speaks
            // only when a world is being drawn and something is nonetheless refusing, and
            // being able to read that without a rebuild is worth one line a second.
            long now = System.nanoTime();
            if (now >= stateReportAt) {
                stateReportAt = now + 1_000_000_000L;
                if (LsfgConfig.debugMetrics()) {
                    LSFGMine.LOGGER.info(
                            "Not interpolating: level={}, paused={}, screen={}, graph={}, "
                                    + "realFrames={}, worldCaptured={}, multiplier={}, "
                                    + "period={} ms, refresh={} ms, graph={} ms, generating={}",
                            client.level != null, client.isPaused(),
                            client.screen == null ? "none" : client.screen.getClass().getSimpleName(),
                            lsfgGraph != null, realFrames, worldCaptured, multiplier,
                            pacer.periodNanos() / 1.0e6, refreshPeriodNanos() / 1.0e6,
                            graphCostNanos / 1.0e6, generating);
                }
            }
        }
        if (inWorld && !interpolate) {
            // Naming which condition refused is the difference between a minute and an
            // afternoon: from the outside every one of them looks like "no interpolation".
            noteRefusal(lsfgGraph == null, realFrames == 0, worldCaptured);
        }
        int sequence = inWorld ? realFrames : 0;
        int nextRealFrames = inWorld ? realFrames + 1 : 0;
        String diagnostic = LsfgConfig.presentTest();
        int generatedDiagnostic = diagnostic.startsWith("generated")
                ? parseIndexed("generated", diagnostic) : -2;
        int probeDiagnostic = diagnostic.startsWith("probe") ? parseProbe(diagnostic) : -2;
        // The interpolated world before the interface is put back on it. This is the one
        // cut that separates a bad interpolation from a bad composite, and it is worth a
        // key of its own: everything else shows the two of them already mixed.
        int rawDiagnostic = diagnostic.startsWith("raw") ? parseIndexed("raw", diagnostic) : -2;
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
        PresentJob job = new PresentJob(
                epoch, captureSlot, capturedAt, sequence % 2, sequence, worldCaptured,
                // Eligible, not "has something to generate". A fractional rate leaves some
                // pairs with nothing to generate, and skipping the graph on those breaks
                // the temporal history the pyramid and the alpha chains carry: the next
                // generated frame is then computed between two frames that are no longer
                // adjacent, which is seen as a trail. The shared part runs on every pair
                // that could interpolate; only the per-frame part follows the count.
                interpolate,
                multiplier, outputStep, pacer.periodNanos(),
                plan.timesteps(), plan.offsets(), plan.generated(), plan.realOffset(),
                generatedDiagnostic, probeDiagnostic, rawDiagnostic,
                "real".equals(diagnostic), "mask".equals(diagnostic), compositeStrength, reportProbe,
                false, framePresentId);

        boolean signalled = false;
        try {
            glFinished[captureSlot].signalFromGl(
                    worldCapture[captureSlot].glBuffer(), finalCapture[captureSlot].glBuffer());
            signalled = true;
            commitInteropJob(thread, claim, job);
            // The set is the worker's now; the next frame is read into the other one.
            captureSlot = (captureSlot + 1) % SLOTS;
            reflexRenderEnd();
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
        // Keep the swapchain pacing-capable while cold (graph released, pipelines still
        // compiled) so entering or leaving cold never forces a swapchain rebuild.
        boolean generationCapable = lsfgGraph != null || (cold && lsfgPipelines != null);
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
                LSFGMine.LOGGER.info(
                        "Replacing the present thread: {} (view {})",
                        presentThread.failure() != null
                                ? "failed: " + presentThread.failure().getMessage()
                                : !presentThread.alive() ? "worker exited"
                                        : "captures " + presentThreadCaptures + " -> " + captures,
                        viewState);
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
        if (windowHidden || !noStrandedWorker() || now < workerStartNotBeforeNanos) {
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
        LSFGMine.LOGGER.info(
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
            // Quiesce already waited the Vulkan queue idle, so every vulkanFinished signal
            // has fired; finishing OpenGL here guarantees no GL command still references
            // the old PBOs or semaphores before they are deleted.
            if (worldCapture[0] != null || glFinished[0] != null) {
                org.lwjgl.opengl.GL11.glFinish();
            }
            rebuildRequested = false;
            destroyCapture();
            renewInterop();
            epoch++;
            pacer.reset();
            worldCaptured = false;
            everEngaged = false;
            cold = false;
            idleSinceNanos = 0L;
            historySequence[0] = -1;
            historySequence[1] = -1;
            warmUpPairs = WARM_UP_PAIRS;
            realFrames = 0;
            probed = false;
            imagesInitialised = false;
            resourceMultiplier = multiplier;
            resourceFlowScale = LsfgConfig.flowScale();
            flowScaleSeenAt = 0L;

            for (int slot = 0; slot < SLOTS; slot++) {
                if (glFinished[slot] == null) {
                    glFinished[slot] = InteropSemaphore.create(context);
                    vulkanFinished[slot] = InteropSemaphore.create(context);
                }
            }
            captureSlot = 0;
            try {
                for (int slot = 0; slot < SLOTS; slot++) {
                    worldCapture[slot] = InteropBuffer.create(context, width, height);
                    finalCapture[slot] = InteropBuffer.create(context, width, height);
                }
                realFrame = VkImage2D.create(context, width, height, FrameImage.FORMAT);
                history = new VkImage2D[]{
                        VkImage2D.create(context, width, height, FrameImage.FORMAT),
                        VkImage2D.create(context, width, height, FrameImage.FORMAT)
                };
                buildFrameGeneration(width, height, multiplier);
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
                LSFGMine.LOGGER.error("Could not allocate the {}x{} frame transport", width, height, throwable);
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
            historySequence[0] = -1;
            historySequence[1] = -1;
            warmUpPairs = WARM_UP_PAIRS;
            worldCaptured = false;
            everEngaged = false;
            cold = false;
            idleSinceNanos = 0L;
            probed = false;
            resourceMultiplier = multiplier;
            resourceFlowScale = LsfgConfig.flowScale();
            flowScaleSeenAt = 0L;

            buildFrameGeneration(width, height, multiplier);

            List<Long> newImages = new ArrayList<>();
            if (allocatedHistory && history != null) {
                for (VkImage2D image : history) {
                    newImages.add(image.image());
                }
            }
            for (VkImage2D image : generatedOutputs) {
                newImages.add(image.image());
            }
            for (VkImage2D image : composedOutputs) {
                newImages.add(image.image());
            }
            if (lsfgGraph != null) {
                for (long image : lsfgGraph.imageHandles()) {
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
            LSFGMine.LOGGER.error(
                    "Could not rebuild frame generation in place at {}x{}", width, height, throwable);
            destroyFrameGeneration();
        } finally {
            if (quiescedWorker) {
                worker.resumeAccepting();
            }
        }
    }

    private void buildFrameGeneration(int width, int height, int multiplier) {
        if (lsfgPipelines == null) {
            return;
        }
        int generatedFrames = Math.max(1, multiplier - 1);
        try {
            for (int i = 0; i < generatedFrames; i++) {
                generatedOutputs.add(VkImage2D.create(context, width, height, FrameImage.FORMAT));
                composedOutputs.add(VkImage2D.create(context, width, height, FrameImage.FORMAT));
            }
            // The variant is the compiled passes', never the setting's. The setting can change
            // between compiling and building, and a graph laid out for performance passes
            // over quality pipelines binds images where the shaders do not expect them.
            lsfgGraph = new LsfgGraph(
                    context, lsfgPipelines, history[0], history[1], generatedOutputs,
                    resourceFlowScale, lsfgPipelines.performance(), lsfgPipelines.hdr());
            if (compositePipeline == null) {
                compositePipeline = CompositePass.createPipeline(context);
            }
            for (int parity = 0; parity < history.length; parity++) {
                for (int i = 0; i < generatedFrames; i++) {
                    composites.add(CompositePass.bind(
                            context, lsfgGraph.pool(), compositePipeline,
                            generatedOutputs.get(i), realFrame,
                            history[parity], composedOutputs.get(i)));
                }
            }
            // Only when asked for. The classifier's own picture is an instrument.
            if ("mask".equals(LsfgConfig.presentTest())) {
                if (maskCompositePipeline == null) {
                    maskCompositePipeline = CompositePass.createMaskPipeline(context);
                }
                for (int parity = 0; parity < history.length; parity++) {
                    maskComposites.add(CompositePass.bind(
                            context, lsfgGraph.pool(), maskCompositePipeline,
                            generatedOutputs.get(0), realFrame,
                            history[parity], composedOutputs.get(0)));
                }
            }
            LSFGMine.LOGGER.info(
                    "Frame generation ready at {}x{}: {} generated frame(s) per rendered frame",
                    width, height, generatedFrames);
        LSFGMine.LOGGER.info(
                "Video memory held by the mod: {} MB. This is device-local and it is held "
                        + "whether or not anything is being generated. A card already near "
                        + "its limit will start evicting to system memory once this is "
                        + "added, and evicted memory makes the same shaders several times "
                        + "slower without anything leaking.",
                com.nknmr.lsfgmine.vulkan.VkImage2D.residentBytes() / (1024 * 1024));
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.error("Could not build the frame generation graph", throwable);
            destroyFrameGeneration();
        }
    }

    void recordCompute(
            MemoryStack stack, VkCommandBuffer commandBuffer, PresentJob job,
            java.util.function.Consumer<VkCommandBuffer> afterCaptureCopies) {
        if (job.epoch() != epoch) {
            throw new IllegalStateException("A stale present job reached the current capture resources");
        }
        // Close the cross-batch transfer-read -> transfer-write edge on realFrame using a
        // scoped per-image barrier (avoiding global VkMemoryBarrier L2 flushes on NVIDIA).
        generalBarrier(
                stack, commandBuffer, realFrame.image(),
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        // Read once: a cold release on the render thread nulls the field, and although it
        // waits for this worker to be idle first, a job holding a world only exists while
        // the history does.
        VkImage2D[] slots = history;
        recordCaptureCopies(stack, commandBuffer,
                slots == null ? null : slots[job.historyIndex()],
                job.worldCaptured() && slots != null, job.captureSlot());
        afterCaptureCopies.accept(commandBuffer);
        if (!job.interpolate()) {
            return;
        }
        // Only needed when interpolating: close the cross-batch transfer-read -> shader-write
        // edge on composedOutputs (1-3 images on MemoryStack, zero heap allocation). Graph
        // and raw images are only read by transfer when a diagnostic is active.
        if (!composedOutputs.isEmpty()) {
            VkImageMemoryBarrier.Buffer composedBarriers =
                    VkImageMemoryBarrier.calloc(composedOutputs.size(), stack);
            for (int i = 0; i < composedOutputs.size(); i++) {
                fillGeneralBarrier(
                        composedBarriers.get(i), composedOutputs.get(i).image(),
                        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            }
            vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, null, null, composedBarriers);
        }
        if (job.rawDiagnostic() >= 0 && !generatedOutputs.isEmpty()) {
            VkImageMemoryBarrier.Buffer rawBarriers =
                    VkImageMemoryBarrier.calloc(generatedOutputs.size(), stack);
            for (int i = 0; i < generatedOutputs.size(); i++) {
                fillGeneralBarrier(
                        rawBarriers.get(i), generatedOutputs.get(i).image(),
                        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            }
            vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, null, null, rawBarriers);
        }
        if (job.probeDiagnostic() >= 0) {
            long[] graphHandles = lsfgGraph.imageHandles();
            if (graphHandles.length > 0) {
                VkImageMemoryBarrier.Buffer graphBarriers =
                        VkImageMemoryBarrier.calloc(graphHandles.length);
                try {
                    for (int i = 0; i < graphHandles.length; i++) {
                        fillGeneralBarrier(
                                graphBarriers.get(i), graphHandles[i],
                                VK_ACCESS_TRANSFER_READ_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                    }
                    vkCmdPipelineBarrier(
                            commandBuffer,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, null, null, graphBarriers);
                } finally {
                    graphBarriers.free();
                }
            }
        }
        // Graph slots are sized for the multiplier; this pair may generate fewer, and the
        // warp wants t in [0, 1] for that count, not for the maximum. Safe: the previous
        // interpolation has already finished on the GPU.
        float[] timesteps = job.timesteps();
        int wanted = Math.min(job.generatedCount(), generatedOutputs.size());
        for (int i = 0; i < wanted && i < timesteps.length; i++) {
            lsfgGraph.setTimestep(i, timesteps[i]);
        }
        FrameMetrics.count("shared_stages");
        lsfgGraph.recordShared(commandBuffer, job.frameSequence());
        // The composite has to read the world this frame actually drew, which is the slot
        // the capture just went into, not a fixed one.
        int parity = job.historyIndex();
        if (job.maskOnly() && !maskComposites.isEmpty()) {
            // Only the classifier, into output zero, and nothing else: the picture is not
            // what is being looked at.
            FrameMetrics.count("generated_stages");
            lsfgGraph.recordGenerated(commandBuffer, job.frameSequence(), 0);
            maskComposites.get(parity).record(commandBuffer, job.compositeStrength());
            generalBarrier(
                    stack, commandBuffer, composedOutputs.get(0).image(),
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            return;
        }
        for (int i = 0; i < wanted; i++) {
            FrameMetrics.count("generated_stages");
            lsfgGraph.recordGenerated(commandBuffer, job.frameSequence(), i);
            composites.get(parity * generatedOutputs.size() + i)
                    .record(commandBuffer, job.compositeStrength());
        }
        if (wanted > 0) {
            VkImageMemoryBarrier.Buffer outputBarriers =
                    VkImageMemoryBarrier.calloc(wanted, stack);
            for (int i = 0; i < wanted; i++) {
                fillGeneralBarrier(
                        outputBarriers.get(i), composedOutputs.get(i).image(),
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            }
            vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, null, null, outputBarriers);
        }
    }

    private void recordCaptureCopies(
            MemoryStack stack, VkCommandBuffer commandBuffer, VkImage2D world,
            boolean copyWorld, int slot) {
        VkBufferImageCopy.Buffer copy = VkBufferImageCopy.calloc(1, stack);
        copy.get(0).bufferOffset(0L).bufferRowLength(0).bufferImageHeight(0);
        copy.get(0).imageSubresource(it -> it
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).mipLevel(0)
                .baseArrayLayer(0).layerCount(1));
        copy.get(0).imageOffset().set(0, 0, 0);
        // Sized from the real frame, which every set of resources has; the world slot is
        // absent while cold.
        copy.get(0).imageExtent().set(realFrame.width(), realFrame.height(), 1);
        boolean hasWorld = copyWorld && world != null;
        if (hasWorld) {
            vkCmdCopyBufferToImage(
                    commandBuffer, worldCapture[slot].buffer(), world.image(),
                    VK_IMAGE_LAYOUT_GENERAL, copy);
        }
        vkCmdCopyBufferToImage(
                commandBuffer, finalCapture[slot].buffer(), realFrame.image(),
                VK_IMAGE_LAYOUT_GENERAL, copy);
        VkImageMemoryBarrier.Buffer copyBarriers =
                VkImageMemoryBarrier.calloc(hasWorld ? 2 : 1, stack);
        fillGeneralBarrier(
                copyBarriers.get(0), realFrame.image(),
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        if (hasWorld) {
            fillGeneralBarrier(
                    copyBarriers.get(1), world.image(),
                    VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        }
        vkCmdPipelineBarrier(
                commandBuffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, null, null, copyBarriers);
    }

    private static void fillGeneralBarrier(
            VkImageMemoryBarrier barrier, long image, int srcAccess, int dstAccess) {
        barrier.sType(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER)
                .srcAccessMask(srcAccess)
                .dstAccessMask(dstAccess)
                .oldLayout(VK_IMAGE_LAYOUT_GENERAL)
                .newLayout(VK_IMAGE_LAYOUT_GENERAL)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .image(image);
        barrier.subresourceRange()
                .aspectMask(VK_IMAGE_ASPECT_COLOR_BIT).baseMipLevel(0).levelCount(1)
                .baseArrayLayer(0).layerCount(1);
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
        int shake = "shake".equals(LsfgConfig.presentTest())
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
        // Diagnostics apply to every present in the batch, not only the first. Under
        // pacing the first present is already the generated frame and the last is the real
        // one, so a diagnostic that only touched the first would show exactly what an
        // undiagnosed run shows, and could not separate them. Applied to all of them,
        // `generated` shows nothing but interpolated frames and `real` nothing but real
        // ones - which is what tells a bad interpolation from a bad alternation.
        if (job.realOnly()) {
            return realFrame;
        }
        if (job.maskOnly()) {
            return job.interpolate() ? composedOutputs.get(0) : realFrame;
        }
        if (job.interpolate()) {
            if (job.rawDiagnostic() >= 0 && job.rawDiagnostic() < generatedOutputs.size()) {
                VkImage2D raw = generatedOutputs.get(job.rawDiagnostic());
                generalBarrier(
                        stack, commandBuffer, raw.image(),
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                return raw;
            }
            if (job.rawDiagnostic() != -2) {
                return realFrame;
            }
            if (job.generatedDiagnostic() >= 0
                    && job.generatedDiagnostic() < composedOutputs.size()) {
                return composedOutputs.get(job.generatedDiagnostic());
            }
            if (job.generatedDiagnostic() != -2) {
                return realFrame;
            }
            if (job.probeDiagnostic() >= 0) {
                VkImage2D probe = lsfgGraph.probe(job.probeDiagnostic());
                if (probe != null) {
                    generalBarrier(
                            stack, commandBuffer, probe.image(),
                            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    return probe;
                }
            }
            if (job.probeDiagnostic() != -2) {
                return realFrame;
            }
        }
        if (job.interpolate() && step < totalSteps - 1 && step < composedOutputs.size()) {
            return composedOutputs.get(step);
        }
        return realFrame;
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
        for (VkImage2D image : generatedOutputs) {
            images.add(image.image());
        }
        for (VkImage2D image : composedOutputs) {
            images.add(image.image());
        }
        images.add(realFrame.image());
        if (lsfgGraph != null) {
            for (long image : lsfgGraph.imageHandles()) {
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
                        .baseArrayLayer(0).layerCount(1);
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
                                .baseArrayLayer(0).layerCount(1);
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
        if (lsfgGraph != null && !generatedOutputs.isEmpty()) {
            ChainProbe.report(context, lsfgGraph, generatedOutputs.get(0));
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
        if (parked || cold) {
            return "Frame generation is switched off, so there are no generated frames to record.";
        }
        if (viewState != ViewState.ACTIVE) {
            return "Nothing is generated while a screen is open or the window is in the background.";
        }
        if (worldCapture[0] == null || lsfgGraph == null) {
            return "Nothing to dump yet - frame generation has not started.";
        }
        try {
            frameDump = FrameDump.create(
                    context, worldCapture[0].width(), worldCapture[0].height(), frames);
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.error("Could not arm the frame dump", throwable);
            return "Could not start the dump: " + throwable.getMessage();
        }
        dumpArmedAt = System.nanoTime() + delayNanos;
        return null;
    }

    long glFinishedHandle(int slot) {
        return glFinished[slot].handle();
    }

    long vulkanFinishedHandle(int slot) {
        return vulkanFinished[slot].handle();
    }

    private boolean refusalReported;
    private long stateReportAt;

    /**
     * Says once why a world frame was not interpolated.
     * <p>
     * From outside, every reason looks the same - no interpolation - and the two that are
     * faults were each an afternoon to find. The first frame after entering a world has no
     * pair to interpolate and is not worth reporting.
     */
    private void noteRefusal(boolean noGraph, boolean firstFrame, boolean worldWasCaptured) {
        if (firstFrame || refusalReported) {
            return;
        }
        refusalReported = true;
        LSFGMine.LOGGER.info(
                "Interpolation refused in a world: noGraph={}, worldNotCaptured={}",
                noGraph, !worldWasCaptured);
    }

    /**
     * Whether interpolating is worth doing at the rate the game is currently running.
     * <p>
     * Two things decide it, and neither is a guess. A frame shown above the display's
     * refresh rate is never scanned out, so when the game already draws faster than the
     * screen can show, a generated frame cannot reach anyone's eye however well it is
     * paced. And the graph costs the GPU real time, so if one interpolation does not fit
     * inside a rendered frame with room for the presents, the extras are recorded and then
     * dropped - and the only thing achieved is holding the game down to the rate its own
     * interpolation can sustain.
     * <p>
     * Dropped frames are the symptom of the second of those, not the sensor for it. Reading
     * the symptom meant reacting two seconds late and reacting to load spikes as well; the
     * cost and the period say the same thing immediately.
     */
    private volatile long interpolationOverrunNanos;
    private volatile int overrunSamples;
    /** The device time one interpolation costs, which is what decides whether it fits. */
    private volatile long graphCostNanos;
    private volatile int graphCostSamples;
    private long conditionsHeldSince;
    /** Volatile because the public status answers from threads this class does not own. */
    private volatile boolean generating;
    /** Said once a session, the first time a blurred frame outlived the screen over it. */
    private boolean reportedBlurOutlivingScreen;

    /**
     * One character a frame after a screen closes, behind {@code debug_present_test=blurtrace}.
     * <p>
     * The question it answers is where the composite stops keeping the finished frame and
     * goes back to reconstructing, measured against how far the blur's own animation had
     * got. By eye those two are one event; they are not, and which of them moves when
     * {@code fadeOutTimeMillis} is changed says which one is being seen.
     */
    private final char[] closeTrace = new char[300];
    private int closeTraceLength;
    private boolean closeTraceArmed;
    private boolean screenWasOpen;

    /**
     * Records, for the frames after a screen closes, whether the blur was still running over
     * them. Behind {@code debug_present_test=blurtrace} and silent otherwise.
     */
    private void traceScreenClose(Minecraft client, float strength) {
        if (!"blurtrace".equals(LsfgConfig.presentTest())) {
            return;
        }
        if (client.screen != null) {
            screenWasOpen = true;
            closeTraceArmed = false;
            closeTraceLength = 0;
            return;
        }
        if (screenWasOpen) {
            screenWasOpen = false;
            closeTraceArmed = true;
            closeTraceLength = 0;
        }
        if (!closeTraceArmed) {
            return;
        }
        // A digit is the strength this frame was composited at, in tenths: 9 is very
        // nearly the whole frame kept as the game drew it, 0 is a frame the blur ran over
        // but has all but finished. A dot is strength zero, so a frame reconstructed in
        // full. Reading the strength rather than the option's truncated radius is the
        // point: the radius is an int and reaches zero halfway through a fade that is
        // still visibly going.
        closeTrace[closeTraceLength++] = strength > 0.0f
                ? (char) ('0' + Math.min(9, (int) (strength * 10.0f)))
                : '.';
        // Stopped once the picture has been left alone for sixteen frames running. The
        // question is where the marking ends, not what happens for the rest of the session.
        boolean settled = closeTraceLength >= 16
                && closeTrace[closeTraceLength - 1] == '.'
                && closeTrace[closeTraceLength - 16] == '.';
        if (settled || closeTraceLength == closeTrace.length) {
            closeTraceArmed = false;
            LSFGMine.LOGGER.info(
                    "After the screen closed, one character a frame - digit = composite "
                            + "strength in tenths, dot = zero, so the frame was reconstructed "
                            + "in full: {}",
                    new String(closeTrace, 0, closeTraceLength));
        }
    }

    /** Set once the policy has decided against generating, which also stops the capture. */
    private boolean stoodDown;
    /** When that happened, so the cost measurement that refused can be allowed to expire. */
    private long stoodDownAt;
    /** Consecutive refusals, which lengthen the wait before the next attempt. */
    private int refusalsInARow;
    /**
     * How long a refusal stands before the mod tries once more, and how far that backs off.
     * <p>
     * A fixed five seconds turns a condition that is not going away into a cycle: engage,
     * fail, stand down, wait, engage again. Seen in a log as the multiplier flipping
     * between one and two every few seconds, which is worse to look at than either state.
     * Each refusal in a row doubles the wait, up to a minute, and one good spell clears it.
     */
    private static final long RETRY_AFTER_NANOS = 5_000_000_000L;
    private static final long RETRY_CEILING_NANOS = 60_000_000_000L;

    /**
     * What the interpolation actually cost the device, read from a timestamp bracket around
     * the compute buffer.
     * <p>
     * This is the number the engagement policy gates on. It used to gate on how long the
     * present worker blocked waiting for the previous submission, on the reasoning that a
     * wait of zero proves the graph finished before the game drew its next frame. The
     * reasoning holds only if waiting is the only thing that thread does between
     * submissions, and it is not - it also paces, and a pacing sleep is charged to the wait
     * that follows it. Measured within the same second: the wait read 19.2 ms against a
     * rendered period of 20.9, and 18.7 against 22.8, and 20.5 against 21.6. It was
     * reporting the frame period, which no threshold expressed as a fraction of the frame
     * period can ever pass. The GPU said 0.75 ms.
     * <p>
     * So generation engaged, gathered its eight samples of "one period", stood down, waited
     * for the evidence to expire, engaged, and stood down again, every few seconds, for as
     * long as the mod was running. Nothing was wrong with the interpolation.
     */
    void noteGraphCost(long nanos) {
        long previous = graphCostNanos;
        graphCostNanos = graphCostSamples == 0 ? nanos : previous + (nanos - previous) / 5L;
        graphCostSamples = Math.min(graphCostSamples + 1, 16);
    }

    void noteInterpolationOverrun(long nanos) {
        if (nanos < 0L || nanos > 500_000_000L) {
            return;
        }
        // Slow to rise and quick to fall would understate a scene getting heavier, so it
        // moves a fifth of the way each time in both directions.
        long previous = interpolationOverrunNanos;
        interpolationOverrunNanos = previous + (nanos - previous) / 5L;
        overrunSamples = Math.min(overrunSamples + 1, 16);
    }

    /**
     * Decides whether to interpolate this frame, with the decision held for a moment so a
     * scene that wanders across the line does not switch back and forth.
     */
    private boolean generationWorthwhile(int multiplier) {
        long period = pacer.periodNanos();
        long refresh = refreshPeriodNanos();
        long overrun = interpolationOverrunNanos;
        // Above refresh, nothing generated can be shown. Below it, one interpolation has to
        // leave room for the presents of its own batch. An unmeasured cost fails closed:
        // in an empty world it would be measured against a period too short to fit it
        // anyway, and a loaded world produces a sample within a frame.
        // It fits when the graph had finished before the game drew the next frame - that
        // is, when the worker did not have to wait for it. A tenth of a period of slack
        // allows for the measurement's own jitter without letting a real overrun pass.
        //
        // The measurement only advances while something is interpolating, so once the cost
        // has refused it is the last thing ever measured and refuses forever. It is allowed
        // to expire: a few seconds after standing down the evidence is dropped and the mod
        // tries once more, which is how it notices that the heavy scene was left behind. A
        // retry that overruns is measured again within a handful of frames and stands down
        // again, so the worst this costs is one interpolated frame every several seconds.
        long now = System.nanoTime();
        long retryAfter = Math.min(RETRY_CEILING_NANOS,
                RETRY_AFTER_NANOS << Math.min(4, Math.max(0, refusalsInARow - 1)));
        if (stoodDown && graphCostSamples > 0 && now - stoodDownAt > retryAfter) {
            graphCostSamples = 0;
            graphCostNanos = 0L;
            overrunSamples = 0;
            interpolationOverrunNanos = 0L;
            overrun = 0L;
        }
        if (stoodDown && now - stoodDownAt > retryAfter) {
            // The same expiry for the delivery evidence: whatever was stealing the GPU may
            // be gone, and the only way to find out is to try again.
            ratioSamples = 0;
            achievedRatio = 1.0d;
        }
        // The interpolation has to be finished by the time the frame it produces is due,
        // and that frame is due one output step after the pair began - a rendered period
        // divided by the multiplier. Anything inside that is in time; anything beyond it
        // cannot be shown where it belongs however cheap it looks.
        //
        // The old threshold was a tenth of a period, which was never a considered figure:
        // it was chosen against a measurement that always read one whole period, so it
        // rejected everything and no value of it would have behaved differently. Measured
        // with a shader pack at 3440x1440, the graph costs 3.3 to 5.1 ms against a 22 ms
        // period - comfortably inside an 11 ms step, and three times outside a 2.2 ms tenth.
        // At 2x, computeBudget = period / 2 (one step). At 3x/4x, the single compute
        // submission produces N-1 generated frames, so scaling the budget to
        // period * (multiplier - 1) / multiplier still leaves one full output step of
        // headroom inside the rendered period without falsely tripping 3x/4x.
        long computeBudget = multiplier <= 1
                ? period
                : (period * (multiplier - 1L)) / multiplier;
        boolean fits = graphCostSamples < 8 || graphCostNanos < computeBudget;
        // And whether any of it is reaching the screen. Fitting inside a rendered frame is
        // not the same as being shown: under contention from outside the game the schedule
        // stops matching where rendered frames land and the generated ones are cancelled as
        // fast as they are made. A few seconds of that is a scene changing; a persistent
        // ratio near one means the work is pure waste.
        boolean reaching = !generating || ratioSamples < 4
                || achievedRatio > 1.0d + (multiplier - 1) * 0.25d;
        // When display_sync or VSync ties output to the monitor's refresh rate, generating
        // frames once rendered FPS is already within 5% of refresh cannot put extra frames
        // on screen. When running uncapped (display_sync=false and vsync=false -> IMMEDIATE),
        // allow generation above refresh as long as the GPU graph fits inside the frame
        // budget (keeping a 500 FPS rendered ceiling so blank menus do not spin).
        long target = refreshPeriodNanos();
        boolean refreshBound = displaySyncWanted || vsync;
        boolean roomToShow = refreshBound
                ? (target == 0L || period > target * 21L / 20L)
                : period > 2_000_000L;
        // An unmeasured cost is a reason to try, not a reason to refuse: the only way to
        // learn it is to interpolate once. The refresh test has already excluded the case
        // where trying is pointless, so the trial can only happen where it might pay.
        boolean wanted = multiplier > 1 && roomToShow && fits && reaching;
        if (wanted == generating) {
            conditionsHeldSince = 0L;
            return generating;
        }
        if (conditionsHeldSince == 0L) {
            conditionsHeldSince = now;
            // The very first engagement after the resources were built does not wait.
            //
            // The hold exists so a scene wandering across the line does not switch back and
            // forth, and that is worth half a second when the mod is deciding for itself.
            // It is not worth anything when the frame generation box has just been ticked:
            // the request is the evidence, and making someone watch an unchanged picture
            // for half a second after asking for it reads as the button not working. This
            // path is reached once per set of resources, so it cannot flap.
            if (wanted && !everEngaged) {
                everEngaged = true;
                conditionsHeldSince = 0L;
                generating = true;
                stoodDown = false;
                if (reflex != null) {
                    reflex.setGenerating(true);
                }
                LSFGMine.LOGGER.info(
                        "Frame generation engaged at once: rendered period {} ms, "
                                + "wanted period {} ms",
                        period / 1.0e6, target / 1.0e6);
                return true;
            }
            return generating;
        }
        // Half a second to start, a full second to stop: quicker to give up than to commit.
        long hold = wanted ? 500_000_000L : 1_000_000_000L;
        if (now - conditionsHeldSince < hold) {
            return generating;
        }
        conditionsHeldSince = 0L;
        generating = wanted;
        stoodDown = !wanted;
        stoodDownAt = now;
        refusalsInARow = wanted ? 0 : refusalsInARow + 1;
        if (reflex != null) {
            reflex.setGenerating(wanted);
        }
        LSFGMine.LOGGER.info(
                "Frame generation {}: rendered period {} ms, wanted period {} ms, "
                        + "interpolation costs {} ms on the device (worker waited {} ms)",
                wanted ? "engaged" : "stood down",
                period / 1.0e6, target / 1.0e6, graphCostNanos / 1.0e6, overrun / 1.0e6);
        return generating;
    }

    /** What the last frame said about who is looking. See {@link ViewState}. */
    private ViewState viewState = ViewState.MENU;
    /** When the presenter last became parked or hidden, or zero while it is neither. */
    private long idleSinceNanos;
    /**
     * Pairs still to be interpolated without being shown, after the history went stale.
     * <p>
     * The graph carries history of its own besides the two source slots: a ring of flow
     * estimates per pyramid level, three deep at the finest level and two at the rest,
     * written one slot per pair in rotation. Refusing to interpolate across a gap protects
     * the source slots and nothing else - the first generated frame after the gap is
     * searched against flow from before it, which is a smear of a picture a minute old.
     * Running the shared stage over three fresh pairs rewrites every slot of every ring,
     * because a ring of three written in rotation is replaced by any three in a row; the
     * frames of those pairs are presented one for one.
     */
    private int warmUpPairs = WARM_UP_PAIRS;
    private static final int WARM_UP_PAIRS = 3;
    /** When each history slot's world was captured, so a pair can be too far apart in time. */
    private final long[] historyCapturedAt = new long[2];
    /**
     * The longest two captures may be apart and still be a pair.
     * <p>
     * Adjacent by count is not adjacent in time. A throttling mod drawing once a second, a
     * stall while a chunk loads, a pause the game never reported: each leaves two frames
     * next to each other in sequence with seconds between them, and the pairing test used
     * to pass them. The same bound the pacer uses to decide a sample is not a frame time.
     */
    private static final long MAX_PAIR_GAP_NANOS = 250_000_000L;
    /**
     * How long parked or hidden before the interpolation's images are released.
     * <p>
     * Long enough that a glance at another window or a quick toggle keeps everything warm;
     * short enough that the memory comes back while the player is still away. Chosen by
     * the person playing, on 2026-09-14.
     */
    private static final long COLD_AFTER_NANOS = 10_000_000_000L;
    /** How long a release waits for the worker to finish what it holds. */
    private static final long QUIESCE_TIMEOUT_NANOS = 200_000_000L;

    /**
     * Takes this frame's view state, and does what changing into it asks for. Render thread,
     * called from the capture and from the present, and cheap to call twice.
     * <p>
     * Leaving play stops generation without the policy's stand-down, which backs off for
     * seconds to a minute because a heavy scene is still the same scene a moment later. A
     * screen closing or a window refocused is undone at once, and must not inherit that.
     * Coming back starts the pairing over, and after a stretch of not being looked at it
     * also forgets the cadence: a throttling mod's one frame a second is not the rate the
     * game is about to draw at.
     */
    ViewState observe(ViewState now) {
        windowHidden = now == ViewState.HIDDEN;
        ViewState previous = viewState;
        if (previous != now) {
            viewState = now;
            FrameMetrics.count("view_changes");
            if (previous == ViewState.ACTIVE) {
                suspendGeneration();
            } else if (now == ViewState.ACTIVE) {
                restartPairing(previous == ViewState.HIDDEN || previous == ViewState.UNFOCUSED);
            }
            if (previous == ViewState.HIDDEN && now != ViewState.HIDDEN) {
                PresentThread thread = presentThread;
                if (thread != null) {
                    thread.wakeIfWaiting();
                }
            }
            // Screens open and close all the time and are not worth a line; the window
            // going away and coming back is, since it explains a stretch of the log.
            boolean away = now == ViewState.HIDDEN || now == ViewState.UNFOCUSED;
            boolean wasAway = previous == ViewState.HIDDEN || previous == ViewState.UNFOCUSED;
            if (away) {
                LSFGMine.LOGGER.info(
                        "Window {}; nothing is generated until it is in front again",
                        now == ViewState.HIDDEN ? "hidden" : "in the background");
            } else if (wasAway) {
                LSFGMine.LOGGER.info("Window in front again");
            }
        }
        tickIdle();
        return now;
    }

    /** The state the last {@link #observe} saw. */
    ViewState viewState() {
        return viewState;
    }

    private void suspendGeneration() {
        generating = false;
        everEngaged = false;
        conditionsHeldSince = 0L;
        worldCaptured = false;
        // Release any claim reserved by captureWorld() earlier in this frame so a mid-frame
        // transition to HIDDEN cannot leave PresentThread.claimed stuck true.
        cancelPendingClaim();
        // Reflex is left believing generation runs. Telling it otherwise switches a
        // configured sleep mode on for the length of a tab-out, and turning a sleep mode on
        // or off asks for a new swapchain - one per alt-tab, for nothing.
    }

    private void restartPairing(boolean forgetCadence) {
        historySequence[0] = -1;
        historySequence[1] = -1;
        warmUpPairs = WARM_UP_PAIRS;
        if (forgetCadence) {
            pacer.reset();
            lastDrawnAt = 0L;
            ratioSamples = 0;
            achievedRatio = 1.0d;
        }
    }

    /**
     * Releases the interpolation's images once nobody has needed them for a while.
     * <p>
     * Only the Vulkan images: the graph, its generated and composed outputs, and the two
     * history slots - about three quarters of what the mod holds at 3440x1440. The final
     * transport, the real frame, the semaphores and the swapchain stay, because those are
     * what go on putting frames on the screen, and the swapchain is the window.
     * <p>
     * The world transport buffers stay as well, although nothing reads them while cold. An
     * OpenGL semaphore wait already queued names those buffers, and freeing a buffer that a
     * pending wait refers to is something neither specification describes. Forty megabytes
     * is not worth a behaviour nobody can look up.
     * <p>
     * No worker is stopped. A hidden window cannot be given a new swapchain, so stopping the
     * worker there would leave the window without one for as long as it stays hidden - the
     * one arrangement known to lose it. The worker is quiesced instead: it takes no new job,
     * finishes the one it holds, and the queue is waited idle before anything is freed.
     */
    private void tickIdle() {
        boolean idle = parked || viewState == ViewState.HIDDEN;
        long now = System.nanoTime();
        if (!idle) {
            idleSinceNanos = 0L;
            if (cold) {
                // Built again by the next beginFrame, which finds the history missing.
                cold = false;
                LSFGMine.LOGGER.info("Frame generation wanted again; rebuilding its images");
            }
            return;
        }
        if (idleSinceNanos == 0L) {
            idleSinceNanos = now;
            return;
        }
        if (cold || now - idleSinceNanos < COLD_AFTER_NANOS || !noStrandedWorker()) {
            return;
        }
        if (lsfgGraph == null && history == null) {
            cold = true;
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
            historySequence[0] = -1;
            historySequence[1] = -1;
            worldCaptured = false;
            generating = false;
            everEngaged = false;
            cold = true;
            LSFGMine.LOGGER.info(
                    "Frame generation unused for {} seconds; released {} MB of its images and "
                            + "kept the window",
                    COLD_AFTER_NANOS / 1_000_000_000L,
                    (before - VkImage2D.residentBytes()) / (1024 * 1024));
        } finally {
            if (thread != null) {
                thread.resumeAccepting();
            }
        }
    }

    /**
     * Whether the world is worth reading back this frame.
     * <p>
     * The world capture exists only to be interpolated, and reading it costs a full frame
     * of bandwidth across the bus. While the mod is stood down nothing will interpolate it,
     * so it is not read - which is what lets standing down give the frames back in full
     * rather than merely stop generating.
     */
    /**
     * Whether this mod is actually putting frames on the screen right now.
     * <p>
     * The question the caller is really asking is whether a refused frame can be thrown
     * away without the screen going still, and "generation is switched on" does not answer
     * it. Generation being on is a decision; presenting is an outcome, and the two come
     * apart exactly when something has gone wrong - a worker that has stopped keeping up
     * refuses every frame, and if those are dropped on the strength of the decision alone
     * the picture simply stops. Measured in the session that introduced this: fifty frames
     * offered and fifty refused in one second, with the graph having slowed from 3 ms to
     * 37, and nothing reaching the screen at all.
     * <p>
     * So it asks the outcome. Two rendered periods of silence is far longer than the
     * fraction of one that separates our presents when this is working, and short enough
     * that the game takes the window back before a person could see the picture stop.
     */
    public boolean presentingNow() {
        if (!generating) {
            return false;
        }
        long last = lastShownNanos.get();
        if (last == 0L) {
            return false;
        }
        long silence = System.nanoTime() - last;
        return silence < Math.max(2L * pacer.periodNanos(), 33_000_000L);
    }

    /**
     * Says, once a second, why a frame drawn in a world was left to OpenGL.
     * <p>
     * The refusal diagnostic lived in endFrame, which only runs on a frame this method
     * accepted - so the one state worth explaining, the mod declining every frame, was the
     * one state it could not report. Measured: a session where the debug line went back to
     * vanilla the moment the world appeared and the log said nothing at all after
     * ReceivingLevelScreen.
     */
    private void declineInWorld(String reason) {
        if (Minecraft.getInstance().level == null) {
            return;
        }
        long now = System.nanoTime();
        if (now < declineReportAt) {
            return;
        }
        declineReportAt = now + 1_000_000_000L;
        FrameMetrics.count("declined_frames");
        if (LsfgConfig.debugMetrics()) {
            LSFGMine.LOGGER.info(
                    "Frame declined: {} (generating={}, stoodDown={}, graph={}, "
                            + "captureSlot={}, worldCaptured={})",
                    reason, generating, stoodDown, lsfgGraph != null, captureSlot, worldCaptured);
        }
    }

    private long declineReportAt;

    public boolean wantsWorld() {
        if (parked) {
            // Asked before the policy, and it answers for it: a parked presenter is off by
            // the player's own decision, not because the card could not keep up, and the
            // policy has no say in that.
            if (generating) {
                stopGenerating();
            }
            return false;
        }
        // Asked before the policy as well, and for the same reason: nobody is watching the
        // world, which is not the policy's question. Letting the policy go on deciding
        // while a screen is open kept generation engaged behind an inventory, which spent
        // the whole graph on frames the composite then replaced with the real one, and kept
        // the render thread waiting for a handoff slot on frames that had nothing to hand.
        if (observe(ViewState.read()) != ViewState.ACTIVE || lsfgGraph == null) {
            return false;
        }
        // The policy is asked here, and this is the only place it can be asked from.
        //
        // It used to be asked in endFrame, above every other test, with a comment saying
        // that this was deliberate so standing down could not become a one-way door. The
        // reasoning was right and the position was wrong: endFrame runs only on a frame
        // that beginFrame accepted, beginFrame refuses a frame whose world was not
        // captured, and the world is not captured while stood down. The answer set the
        // flag, the flag stopped the capture, the missing capture refused the frame, the
        // refused frame skipped endFrame, and endFrame held the only question that could
        // have cleared the flag. The door was built around its own handle.
        //
        // Measured: eight consecutive seconds of "103 frames offered, 103 refused a slot"
        // without a single line from the policy, because nothing asked it.
        //
        // This call runs before anything can decline the frame, on every frame that draws a
        // world, so there is no state the mod can reach where it stops asking.
        generationWorthwhile(Math.max(1, resourceMultiplier));
        return !stoodDown;
    }

    /** The display's refresh period (cached to avoid per-frame GLFW/Win32 queries), or zero. */
    private long refreshPeriodNanos() {
        long now = System.nanoTime();
        if (windowHidden) {
            return cachedRefreshPeriodNanos;
        }
        if (refreshCheckedAtNanos != 0L && now - refreshCheckedAtNanos < REFRESH_CACHE_NANOS) {
            return cachedRefreshPeriodNanos;
        }
        refreshCheckedAtNanos = now;
        try {
            long monitor = monitorUnderTheWindow();
            if (monitor == 0L) {
                return cachedRefreshPeriodNanos;
            }
            org.lwjgl.glfw.GLFWVidMode mode = org.lwjgl.glfw.GLFW.glfwGetVideoMode(monitor);
            if (mode == null || mode.refreshRate() <= 0) {
                return cachedRefreshPeriodNanos;
            }
            cachedRefreshPeriodNanos = 1_000_000_000L / mode.refreshRate();
            return cachedRefreshPeriodNanos;
        } catch (Throwable throwable) {
            return cachedRefreshPeriodNanos;
        }
    }

    /**
     * The monitor the window is actually on, falling back to the primary one.
     * Returns 0 when the window is minimised/iconic (e.g. Win32 -32000,-32000) so the caller
     * keeps its cached refresh rate instead of falling back to a slower primary display.
     */
    private long monitorUnderTheWindow() {
        long window = Minecraft.getInstance().getWindow().getWindow();
        long primary = org.lwjgl.glfw.GLFW.glfwGetPrimaryMonitor();
        if (window == 0L) {
            return primary;
        }
        try {
            int[] windowX = new int[1];
            int[] windowY = new int[1];
            int[] windowWidth = new int[1];
            int[] windowHeight = new int[1];
            org.lwjgl.glfw.GLFW.glfwGetWindowPos(window, windowX, windowY);
            org.lwjgl.glfw.GLFW.glfwGetWindowSize(window, windowWidth, windowHeight);
            if (windowWidth[0] <= 0 || windowHeight[0] <= 0
                    || windowX[0] <= -16000 || windowY[0] <= -16000) {
                return 0L;
            }
            int centreX = windowX[0] + windowWidth[0] / 2;
            int centreY = windowY[0] + windowHeight[0] / 2;
            org.lwjgl.PointerBuffer monitors = org.lwjgl.glfw.GLFW.glfwGetMonitors();
            if (monitors == null) {
                return primary;
            }
            for (int i = 0; i < monitors.limit(); i++) {
                long monitor = monitors.get(i);
                int[] monitorX = new int[1];
                int[] monitorY = new int[1];
                org.lwjgl.glfw.GLFW.glfwGetMonitorPos(monitor, monitorX, monitorY);
                org.lwjgl.glfw.GLFWVidMode mode = org.lwjgl.glfw.GLFW.glfwGetVideoMode(monitor);
                if (mode == null) {
                    continue;
                }
                if (centreX >= monitorX[0] && centreX < monitorX[0] + mode.width()
                        && centreY >= monitorY[0] && centreY < monitorY[0] + mode.height()) {
                    return monitor;
                }
            }
        } catch (Throwable ignored) {
            // Any of this failing means the window is somewhere GLFW will not describe.
        }
        return primary;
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

    /**
     * Opens a rendered frame: its id, then the wait Reflex asks for.
     * <p>
     * The id is taken whether or not Reflex is on, because it costs nothing and keeps the
     * job record uniform. The wait only happens when the driver is pacing us.
     */
    void reflexFrameStart() {
        if (reflex == null) {
            return;
        }
        if (viewState == ViewState.HIDDEN) {
            // Nothing is presented while hidden, so a driver asked to pace frame starts to
            // presents has nothing to pace against and answers every sleep with its timeout:
            // a tenth of a second per frame, spent on a window nobody can see. An id of zero
            // keeps every marker of this frame silent as well.
            framePresentId = 0L;
            return;
        }
        framePresentId = reflex.beginFrame();
        if (reflex.consumeSwapchainRebuild()) {
            // Latency mode is declared when a swapchain is created and cannot be changed
            // afterwards, so switching it takes a new one.
            restartPresentThread = true;
        }
        reflex.mark(framePresentId, com.nknmr.lsfgmine.vulkan.NvLowLatency.MARKER_SIMULATION_START);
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
                    com.nknmr.lsfgmine.vulkan.NvLowLatency.MARKER_RENDERSUBMIT_END);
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
        reflex.mark(framePresentId, com.nknmr.lsfgmine.vulkan.NvLowLatency.MARKER_SIMULATION_END);
        reflex.mark(framePresentId, com.nknmr.lsfgmine.vulkan.NvLowLatency.MARKER_RENDERSUBMIT_START);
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
        if (rendered <= 0L) {
            return;
        }
        achievedRatio = (double) shown / (double) rendered;
        ratioSamples = Math.min(ratioSamples + 1, 8);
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
        long world = 0L;
        long finished = 0L;
        for (int slot = 0; slot < SLOTS; slot++) {
            InteropBuffer worldBuffer = worldCapture[slot];
            InteropBuffer finalBuffer = finalCapture[slot];
            world += worldBuffer == null ? 0L : worldBuffer.size();
            finished += finalBuffer == null ? 0L : finalBuffer.size();
        }
        VkImage2D[] slots = history;
        long histories = 0L;
        if (slots != null) {
            for (VkImage2D image : slots) {
                histories += image.memoryBytes();
            }
        }
        VkImage2D real = realFrame;
        LsfgGraph graph = lsfgGraph;
        return String.format(
                ", memory MB: world transport %d, final transport %d, real %d, history %d, "
                        + "graph %d, generated %d, composed %d%s",
                world >> 20, finished >> 20, real == null ? 0L : real.memoryBytes() >> 20,
                histories >> 20, graph == null ? 0L : graph.memoryBytes() >> 20,
                sumMemory(generatedOutputs) >> 20, sumMemory(composedOutputs) >> 20,
                cold ? " (cold)" : "");
    }

    private static long sumMemory(List<VkImage2D> images) {
        long total = 0L;
        // Copied first and null-checked: the render thread may be clearing the list while
        // this reads it, and a report is not worth a lock on the frame path.
        for (VkImage2D image : images.toArray(new VkImage2D[0])) {
            total += image == null ? 0L : image.memoryBytes();
        }
        return total;
    }

    /** Once a second, and only while something is actually being offered. */
    private void reportRenderThreadWaits() {
        long now = System.nanoTime();
        if (threadReportAt == 0L) {
            threadReportAt = now + 1_000_000_000L;
            return;
        }
        if (now < threadReportAt) {
            return;
        }
        threadReportAt = now + 1_000_000_000L;
        if (LsfgConfig.debugMetrics()) {
            LSFGMine.LOGGER.info(
                    "Render thread: {} frames offered, {} refused a slot, waited {} ms total "
                            + "over {} waits, {} ms worst, held for a slot {} times, {} ms "
                            + "total ({} ms worst); the game drew every {} ms on average, "
                            + "{} shortest, {} longest",
                    framesOffered, claimsRefused, awaitNanos / 1.0e6, awaitCount,
                    awaitWorst / 1.0e6, slotWaitCount, slotWaitNanos / 1.0e6,
                    slotWaitWorst / 1.0e6,
                    drawCount == 0 ? 0.0 : drawTotal / (double) drawCount / 1.0e6,
                    drawMin == Long.MAX_VALUE ? 0.0 : drawMin / 1.0e6, drawMax / 1.0e6);
        }
        drawMin = Long.MAX_VALUE;
        drawMax = 0L;
        drawTotal = 0L;
        drawCount = 0;
        slotWaitNanos = 0L;
        slotWaitWorst = 0L;
        slotWaitCount = 0;
        framesOffered = 0;
        claimsRefused = 0;
        awaitNanos = 0L;
        awaitCount = 0;
        awaitWorst = 0L;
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
        return generating;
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
        LSFGMine.LOGGER.warn("The present thread would not stop; releasing OpenGL's waits and asking again");
        releaseOpenGlWaits();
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
        LSFGMine.LOGGER.info("The stranded present thread finished; presentation can be set up again");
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
        for (int slot = 0; slot < SLOTS; slot++) {
            if (glFinished[slot] != null) {
                glFinished[slot].close();
                glFinished[slot] = null;
            }
            if (vulkanFinished[slot] != null) {
                vulkanFinished[slot].close();
                vulkanFinished[slot] = null;
            }
        }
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
        for (int slot = 0; slot < SLOTS; slot++) {
            if (worldCapture[slot] != null) {
                worldCapture[slot].close();
                worldCapture[slot] = null;
            }
            if (finalCapture[slot] != null) {
                finalCapture[slot].close();
                finalCapture[slot] = null;
            }
        }
        if (realFrame != null) {
            realFrame.close();
            realFrame = null;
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
        if (lsfgGraph != null) {
            lsfgGraph.close();
            lsfgGraph = null;
        }
        for (CompositePass composite : maskComposites) {
            composite.close();
        }
        maskComposites.clear();
        for (CompositePass composite : composites) {
            composite.close();
        }
        composites.clear();
        for (VkImage2D image : generatedOutputs) {
            image.close();
        }
        generatedOutputs.clear();
        for (VkImage2D image : composedOutputs) {
            image.close();
        }
        composedOutputs.clear();
    }

    /** Reads the index off a {@code <name><n>} diagnostic key, or zero for a bare name. */
    private static int parseIndexed(String name, String test) {
        if (name.equals(test)) {
            return 0;
        }
        try {
            return Integer.parseInt(test.substring(name.length()));
        } catch (NumberFormatException exception) {
            return -1;
        }
    }

    private static int parseProbe(String test) {
        try {
            return Integer.parseInt(test.substring("probe".length()));
        } catch (NumberFormatException exception) {
            return -1;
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
     * Signals every semaphore OpenGL might still be waiting on, before anything is freed.
     * <p>
     * The handover puts a wait into OpenGL's own command stream: the render thread tells GL
     * to wait for Vulkan to finish with a capture set before writing the next frame into it.
     * That wait is satisfied by the worker's compute submission. Tear the takeover down
     * between the two and the wait has nobody left to satisfy it - OpenGL's queue stops,
     * the render thread never returns from its next flush, and the game freezes on the last
     * frame with its sound still playing. That is what turning frame generation off did,
     * and what pressing F11 did, and it happens after teardown has finished and reported
     * success, which is why the log ends on a cheerful line.
     * <p>
     * An empty submission that signals both is enough: it costs nothing, it cannot fail in
     * a way that matters here, and a stray signal on a semaphore about to be destroyed is
     * harmless next to a game that has stopped.
     */
    private void releaseOpenGlWaits() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            for (int slot = 0; slot < SLOTS; slot++) {
                if (vulkanFinished[slot] == null) {
                    continue;
                }
                VkSubmitInfo submit = VkSubmitInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                        .pSignalSemaphores(stack.longs(vulkanFinished[slot].handle()));
                int result = vkQueueSubmit(context.queue(), submit, 0L);
                if (result != 0) {
                    LSFGMine.LOGGER.warn(
                            "Could not release OpenGL's wait on capture set {}: {}", slot, result);
                }
            }
            vkQueueWaitIdle(context.queue());
        } catch (Throwable throwable) {
            LSFGMine.LOGGER.error("Could not release OpenGL's waits before teardown", throwable);
        }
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
        if (compositePipeline != null) {
            compositePipeline.close();
            compositePipeline = null;
        }
        if (maskCompositePipeline != null) {
            maskCompositePipeline.close();
            maskCompositePipeline = null;
        }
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
        for (int slot = 0; slot < SLOTS; slot++) {
            if (glFinished[slot] != null) {
                glFinished[slot].close();
                glFinished[slot] = null;
            }
            if (vulkanFinished[slot] != null) {
                vulkanFinished[slot].close();
                vulkanFinished[slot] = null;
            }
        }
        return true;
    }

    @Override
    public void close() {
        closeAndReport();
    }
}
