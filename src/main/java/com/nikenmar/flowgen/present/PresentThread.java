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
import com.nikenmar.flowgen.backend.StageTimers;
import com.nikenmar.flowgen.config.FlowgenConfig;
import com.nikenmar.flowgen.core.JitWakeScheduler;
import com.nikenmar.flowgen.core.PacingStats;
import com.nikenmar.flowgen.core.SoftwarePacer;
import com.nikenmar.flowgen.vulkan.NvLowLatency;
import com.nikenmar.flowgen.vulkan.TimelineSemaphore;
import com.nikenmar.flowgen.vulkan.VkContext;
import com.nikenmar.flowgen.vulkan.VkSwapchain;
import com.nikenmar.flowgen.vulkan.VkUtil;
import org.lwjgl.PointerBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkCommandBufferAllocateInfo;
import org.lwjgl.vulkan.VkCommandBufferBeginInfo;
import org.lwjgl.vulkan.VkSubmitInfo;
import org.lwjgl.vulkan.VkTimelineSemaphoreSubmitInfo;

import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.LockSupport;

import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TRANSFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_SUBMIT_INFO;
import static org.lwjgl.vulkan.VK10.VK_TIMEOUT;
import static org.lwjgl.vulkan.VK10.vkAllocateCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkBeginCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkDeviceWaitIdle;
import static org.lwjgl.vulkan.VK10.vkEndCommandBuffer;
import static org.lwjgl.vulkan.VK10.vkFreeCommandBuffers;
import static org.lwjgl.vulkan.VK10.vkQueueSubmit;
import static org.lwjgl.vulkan.VK10.vkResetCommandBuffer;
import static org.lwjgl.vulkan.VK10.VK_QUERY_TYPE_TIMESTAMP;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
import static org.lwjgl.vulkan.VK10.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
import static org.lwjgl.vulkan.VK10.VK_QUERY_RESULT_64_BIT;
import static org.lwjgl.vulkan.VK10.vkCreateQueryPool;
import static org.lwjgl.vulkan.VK10.vkDestroyQueryPool;
import static org.lwjgl.vulkan.VK10.vkCmdResetQueryPool;
import static org.lwjgl.vulkan.VK10.vkCmdWriteTimestamp;
import static org.lwjgl.vulkan.VK10.vkGetQueryPoolResults;
import static org.lwjgl.vulkan.VK10.vkResetFences;
import static org.lwjgl.vulkan.VK10.vkWaitForFences;
import static org.lwjgl.vulkan.VK12.VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;

/**
 * Owns the Vulkan queue and swapchain while OpenGL produces captures independently.
 * A capacity-one handoff deliberately applies back-pressure before OpenGL signals its
 * semaphore; after that signal the accepted job is always consumed, even during failure.
 */
final class PresentThread implements AutoCloseable {
    private static final long POLL_NANOS = 1_000_000L;
    /**
     * The longest an idle worker sleeps without being woken.
     * <p>
     * Every event that gives it something to do unparks it: a commit, a cancel, a stop. So
     * this is not a poll but a bound on a wakeup nobody sent, and it can be long. It used to
     * be the poll itself, a millisecond, which is a thousand wakeups a second on a thread
     * with nothing to do - through a whole minimised session.
     */
    private static final long IDLE_PARK_NANOS = 50_000_000L;
    private static final long SPIN_MARGIN_NANOS = 2_000_000L;
    /** Never start recording a prefetched compute job closer than this to the next present deadline. */
    private static final long PREFETCH_GUARD_NANOS = 1_200_000L;
    private static final long SHUTDOWN_TIMEOUT_MILLIS = 5_000L;
    /** How long a present may wait on the driver before the frame is written off. */
    private static final long PRESENT_GIVE_UP_NANOS = 100_000_000L;

    private final VulkanPresenter owner;
    private final VkContext context;
    private final long surface;
    private volatile long epoch;
    private volatile boolean targetVsync;
    private volatile boolean targetRequestPacing;
    private volatile int targetMultiplier;
    private boolean activeRequestPacing;
    private final boolean captures;
    private final AtomicReference<PresentJob> cell = new AtomicReference<>();
    private final AtomicBoolean claimed = new AtomicBoolean();
    private volatile Thread slotWaiter;
    private final Thread thread;

    private volatile boolean accepting;
    private volatile boolean ready;
    private volatile boolean stopping;
    private volatile boolean quiesced;
    private volatile boolean outOfDate;
    private volatile boolean swapchainRebuildRequested;
    private volatile String swapchainRebuildReason;
    private volatile long swapchainRetryAtNanos;
    private volatile Throwable failure;
    /** Whether this worker ever held a swapchain, as opposed to finding the window at 0x0. */
    private volatile boolean hadSwapchain;
    /** Set once initialise has returned, however it returned. */
    private volatile boolean initialised;
    /**
     * Raised before the worker checks {@link #quiesced} or touches Vulkan, and lowered
     * only when it is idle between jobs. Paired with {@link #quiesced} (Dekker protocol)
     * so {@link #quiesce} can safely take over the queue/pool without stopping this thread.
     */
    private volatile boolean busy;

    private static final int SUBOPTIMAL_REBUILD_THRESHOLD = 16;
    private static final long WINDOW_BUSY_RETRY_NANOS = 3_000_000_000L;

    private volatile VkSwapchain swapchain;
    private FrameRing frameRing;
    private TimelineSemaphore timeline;
    private TimelineSemaphore presentTimeline;
    private long presentTimelineValue;
    private final long[] slotLastPresentValue = new long[2];
    private volatile PresentJob prefetchedJob;
    private long prefetchedValue;
    private long prefetchedAtNanos;
    private final SoftwarePacer softwarePacer = new SoftwarePacer();
    private final JitWakeScheduler jitWake = new JitWakeScheduler();
    private final PacingStats pacingStats = new PacingStats();
    private int consecutiveSuboptimal;
    /** Frames shown and rendered strictly inside interpolated batches in the current report second. */
    private long windowGenShown;
    private long windowGenRendered;
    private boolean currentBatchGenerating;
    /**
     * Two command buffers in rotation, for the same reason there are two capture sets.
     * <p>
     * A command buffer cannot be re-recorded while the device is still executing it, so with
     * one of them every interpolation had to wait for the previous one to finish before it
     * could even be written down. That wait is what the log called the worker's wait:
     * 17 to 19 ms against a graph costing 3. It was not the interpolation being slow, it
     * was the next one having nowhere to be recorded - and it set the worker's throughput
     * at about 54 jobs a second while the game was offering 90, which is why a third of
     * every second's frames went back to OpenGL and the ratio sat near one.
     * <p>
     * With two, a recording waits on the submission two back rather than the one just made,
     * and that one finished long ago.
     */
    private static final int COMPUTE_BUFFERS = 2;
    private static final int TIMESTAMPS_PER_BUFFER = 5;
    private final VkCommandBuffer[] computeCommandBuffers = new VkCommandBuffer[COMPUTE_BUFFERS];
    /** Five device timestamps across copies, shared, generated, and composite stages. */
    private long queryPool;
    private double timestampPeriod;
    private final boolean[] queryPending = new boolean[COMPUTE_BUFFERS];
    private final boolean[] queryInterpolated = new boolean[COMPUTE_BUFFERS];
    private long graphNanosTotal;
    private int graphSamples;
    private long graphNanosWorst;
    /** Of the bracket, what went on moving captured screens rather than interpolating. */
    private long copyNanosTotal;
    /**
     * Which of the three places a generated frame can die actually killed it.
     * <p>
     * Three conditions drop frames and every one of them reports the same thing to the
     * counter that reaches the log: a number of dropped frames. An evening was spent
     * reasoning about which was firing, wrongly, twice. They are counted separately now
     * because the answer costs three integers and the guessing has cost far more.
     */
    /** Extras that ran past their moment and were shown anyway, which is the right thing. */
    private int lateShown;
    private int refusedNotReady;
    private int refusedClaimHeld;
    private int refusedRaced;
    private int dropsPresentFailed;
    /** How far past its moment the last late frame was, which says whether it was close. */
    private long lastLatenessNanos;
    private int effectiveMultiplier;
    private long timelineValue;
    private long previousRealTarget;
    private long lastPresentNanos;
    /**
     * Exponentially smoothed duration of {@code vkQueuePresentKHR}. When the OS/driver
     * itself blocks inside present (e.g. DWM throttling {@code IMMEDIATE} to the display
     * refresh), adding our CPU {@link #waitUntil} on top double-waits and causes vblank
     * misses and judder.
     */
    private static final long DRIVER_BLOCKING_PRESENT_NANOS = 1_500_000L;
    private long presentDurationEmaNanos;
    private long reportAtNanos;
    private long shownAtReport;
    private long renderedAtReport;
    private long droppedAtReport;
    private long rebuildsAtReport;
    private long jitterMin = Long.MAX_VALUE;
    private long jitterMax;
    private int lastPlannedGenerated;
    private long lastOutputStep;
    private long lastPeriod;
    private boolean lastInterpolate;
    /** The instant the last generated frame depicted, which is the one taste control. */
    private float lastTimestep;
    private boolean lastPaced;

    PresentThread(
            VulkanPresenter owner,
            VkContext context,
            long surface,
            long epoch,
            boolean vsync,
            boolean requestPacing,
            int multiplier,
            boolean captures
    ) {
        this.owner = owner;
        this.context = context;
        this.surface = surface;
        this.epoch = epoch;
        this.targetVsync = vsync;
        this.targetRequestPacing = requestPacing;
        this.targetMultiplier = Math.max(1, multiplier);
        this.activeRequestPacing = requestPacing;
        this.captures = captures;
        thread = new Thread(this::run, "flowgen-present");
        thread.setDaemon(true);
    }

    void start() {
        thread.start();
    }

    /** Reserves the only handoff slot. Null means this frame must stay with OpenGL. */
    Claim tryClaim() {
        // Which condition refused, because "a slot was not free" has three quite different
        // causes and the arithmetic does not obviously favour any of them: a batch lasts
        // half a rendered period, so the cell ought to be empty when the next frame asks.
        if (!ready || !accepting || outOfDate || failure != null) {
            refusedNotReady++;
            return null;
        }
        if (cell.get() != null) {
            // Counted once for the frame, not once for every look. The render thread now
            // waits here rather than giving up, so a poll loop was reporting eleven million
            // refusals a second and saying nothing at all.
            return null;
        }
        if (!claimed.compareAndSet(false, true)) {
            refusedClaimHeld++;
            return null;
        }
        if (!ready || !accepting || outOfDate || failure != null || cell.get() != null) {
            claimed.set(false);
            refusedRaced++;
            return null;
        }
        return new Claim(epoch);
    }

    /** Publishes a reserved job. Once called, the job cannot be withdrawn. */
    void commit(Claim claim, PresentJob job) {
        requireClaim(claim);
        if (!cell.compareAndSet(null, job)) {
            throw new IllegalStateException("Present handoff cell was occupied");
        }
        claimed.set(false);
        FrameMetrics.count("accepted_jobs");
        LockSupport.unpark(thread);
    }

    void cancel(Claim claim) {
        requireClaim(claim);
        claimed.set(false);
        LockSupport.unpark(thread);
    }

    private void requireClaim(Claim claim) {
        if (claim == null || claim.epoch() != epoch || !claimed.get()) {
            throw new IllegalStateException("Stale or unreserved present handoff");
        }
    }

    boolean outOfDate() {
        return outOfDate;
    }

    boolean hadSwapchain() {
        return hadSwapchain;
    }

    Throwable failure() {
        return failure;
    }

    boolean alive() {
        return thread.isAlive();
    }

    /** Whether the 1-slot handoff cell currently holds a job waiting for the worker. */
    boolean isCellOccupied() {
        return cell.get() != null;
    }

    /** Records the render thread's active CPU draw and Reflex sleep times for JIT wake scheduling. */
    void recordRenderFrame(long cpuDrawNanos, long reflexSleepNanos) {
        jitWake.recordRenderFrame(cpuDrawNanos, reflexSleepNanos);
    }

    /** Monotonic wake deadline set by JIT prefetch scheduling, or 0 if no hold is active. */
    long renderWakeNotBeforeNanos() {
        return jitWake.wakeNotBeforeNanos();
    }

    /** Whether the render thread should wait before polling input for its next frame. */
    boolean shouldWaitBeforeFrame(long nowNanos) {
        return cell.get() != null
                || JitWakeScheduler.parkDurationFor(jitWake.wakeNotBeforeNanos(), nowNanos, Long.MAX_VALUE) > 0L;
    }

    /** Registers the render thread to be unparked as soon as {@link #cell} is consumed. */
    void setSlotWaiter(Thread waiter) {
        slotWaiter = waiter;
    }

    void clearSlotWaiter(Thread waiter) {
        if (slotWaiter == waiter) {
            slotWaiter = null;
        }
    }

    private void wakeSlotWaiter() {
        jitWake.clearWakeHold();
        Thread waiter = slotWaiter;
        if (waiter != null) {
            LockSupport.unpark(waiter);
        }
    }

    /** Whether waiting for a handoff slot has a reasonable chance of succeeding soon. */
    boolean canAcceptSoon() {
        return thread.isAlive() && failure == null && !stopping && !quiesced
                && !swapchainRebuildRequested && swapchain != null && !owner.isWindowHidden();
    }

    /**
     * Requests an in-place swapchain rebuild on this worker (using {@code oldSwapchain})
     * without killing the thread or tearing down capture/graph resources.
     */
    void requestSwapchainRebuild(
            boolean newVsync, boolean newRequestPacing, int newMultiplier, String reason) {
        targetVsync = newVsync;
        targetRequestPacing = newRequestPacing;
        targetMultiplier = Math.max(1, newMultiplier);
        swapchainRebuildReason = reason;
        // Explicit state change (resize/F11/setting toggle) cancels any busy backoff.
        swapchainRetryAtNanos = 0L;
        swapchainRebuildRequested = true;
        accepting = false;
        wakeSlotWaiter();
        LockSupport.unpark(thread);
    }

    /** Wakes the worker when the window becomes visible again while a rebuild is pending. */
    void wakeIfWaiting() {
        if (swapchainRebuildRequested || swapchain == null) {
            LockSupport.unpark(thread);
        }
    }

    /** Updates the capture epoch while the worker is quiesced. */
    void setEpoch(long newEpoch) {
        this.epoch = newEpoch;
        resetTimersForGraphChange();
        previousRealTarget = 0L;
        lastPresentNanos = 0L;
    }

    /** Clears pending GPU timestamp queries and pacing anchor after an in-place graph rebuild. */
    void resetTimersForGraphChange() {
        java.util.Arrays.fill(queryPending, false);
        java.util.Arrays.fill(queryInterpolated, false);
        windowGenShown = 0L;
        windowGenRendered = 0L;
        softwarePacer.reset();
        jitWake.reset();
        pacingStats.reset();
    }

    private void markSwapchainOutOfDate(String reason) {
        outOfDate = true;
        swapchainRebuildReason = reason;
        swapchainRebuildRequested = true;
        accepting = false;
        wakeSlotWaiter();
    }

    private void run() {
        try (ThreadBoost ignored = ThreadBoost.enterCurrentThread()) {
            try {
                try {
                    initialise();
                } finally {
                    initialised = true;
                }
                loop();
            } catch (Throwable throwable) {
                fail(throwable);
                drainCommittedJob();
            } finally {
                accepting = false;
                ready = false;
                wakeSlotWaiter();
                waitForClaimResolution();
                drainCommittedJob();
                destroyVulkanState();
            }
        }
    }

    private void initialise() {
        if (captures) {
            // The timeline is what orders the one compute submission against the blits that
            // read it, and what keeps its command buffer from being reset while still in
            // flight. Without it there is nothing to put in its place, so refuse rather
            // than submit work with no ordering at all and call the result a picture.
            // Vulkan 1.2 requires the feature and the instance asks for 1.2, so reaching
            // this is a driver disagreeing with its own version.
            if (!context.timelineSemaphores()) {
                throw new VkUtil.VulkanException(
                        "Frame presentation needs timeline semaphores, which this Vulkan 1.2 "
                                + "device does not report");
            }
            timeline = TimelineSemaphore.create(context);
            presentTimeline = TimelineSemaphore.create(context);
            for (int i = 0; i < COMPUTE_BUFFERS; i++) {
                computeCommandBuffers[i] = allocateCommandBuffer();
            }
            createGraphTimer();
            owner.initialiseOwnedImages();
        }
        shownAtReport = owner.shownTotal();
        renderedAtReport = owner.renderedTotal();
        droppedAtReport = owner.droppedTotal();
        rebuildsAtReport = owner.rebuildTotal();
        reportAtNanos = System.nanoTime() + 1_000_000_000L;
        swapchainRebuildReason = "initial";
        swapchainRebuildRequested = true;
        tryRebuildSwapchainInPlace();
    }

    private void loop() throws Throwable {
        while (!stopping) {
            // Dekker protocol with quiesce(): worker raises busy BEFORE checking quiesced;
            // quiesce() raises quiesced BEFORE checking busy.
            busy = true;
            if (stopping) {
                busy = false;
                break;
            }
            if (quiesced) {
                prefetchedJob = null;
                prefetchedValue = 0L;
                prefetchedAtNanos = 0L;
                softwarePacer.reset();
                jitWake.reset();
                PresentJob pending = cell.getAndSet(null);
                wakeSlotWaiter();
                try {
                    if (pending != null && !pending.solidColour()) {
                        drainInterop(pending.captureSlot());
                    }
                } finally {
                    busy = false;
                }
                LockSupport.parkNanos(IDLE_PARK_NANOS);
                continue;
            }
            try {
                if (swapchainRebuildRequested || swapchain == null) {
                    prefetchedJob = null;
                    prefetchedValue = 0L;
                    prefetchedAtNanos = 0L;
                    softwarePacer.reset();
                    jitWake.reset();
                    PresentJob pending = cell.getAndSet(null);
                    wakeSlotWaiter();
                    if (pending != null && !pending.solidColour()) {
                        drainInterop(pending.captureSlot());
                    }
                    if (!tryRebuildSwapchainInPlace()) {
                        busy = false;
                        LockSupport.parkNanos(IDLE_PARK_NANOS);
                        continue;
                    }
                }
                PresentJob readyJob = prefetchedJob;
                if (readyJob != null) {
                    long readyValue = prefetchedValue;
                    long readyPrefetchedAt = prefetchedAtNanos;
                    prefetchedJob = null;
                    prefetchedValue = 0L;
                    prefetchedAtNanos = 0L;
                    consumeSubmitted(readyJob, readyValue, readyPrefetchedAt);
                    continue;
                }
                PresentJob job = cell.getAndSet(null);
                if (job == null) {
                    wakeSlotWaiter();
                    busy = false;
                    // A permit left by an unpark that raced this check returns at once, so a
                    // commit landing between the read and the park is never slept through.
                    LockSupport.parkNanos(IDLE_PARK_NANOS);
                    continue;
                }
                wakeSlotWaiter();
                consume(job);
            } finally {
                busy = false;
            }
        }
    }

    /**
     * Rebuilds the swapchain in place on this worker, passing {@code oldSwapchain} so the
     * Win32 HWND never drops to zero swapchains while visible. Refuses to destroy or retire
     * the existing chain while the window is hidden or zero-sized.
     *
     * @return whether a usable swapchain is now active and ready to accept frames
     */
    private boolean tryRebuildSwapchainInPlace() {
        if (owner.isWindowHidden()) {
            return false;
        }
        long now = System.nanoTime();
        if (now < swapchainRetryAtNanos) {
            return false;
        }
        if (!VkSwapchain.hasDrawableExtent(context, surface)) {
            return false;
        }
        VkSwapchain old = swapchain;
        boolean wantedVsync = targetVsync;
        boolean wantedPacing = targetRequestPacing;
        int wantedMultiplier = targetMultiplier;
        String reason = swapchainRebuildReason;

        if (old != null) {
            Flowgen.LOGGER.info(
                    "Rebuilding swapchain in place ({}): vsync={}, paced={}, multiplier={}",
                    reason == null ? "requested" : reason,
                    wantedVsync, wantedPacing, wantedMultiplier);
            VkUtil.check(vkDeviceWaitIdle(context.device()), "vkDeviceWaitIdle (swapchain rebuild)");
            // Unbind Reflex BEFORE vkCreateSwapchainKHR retires oldSwapchain, so the render
            // thread cannot issue a low-latency call against a retired/destroyed handle.
            owner.unbindReflex(old.handle());
        }

        long oldHandle = old == null ? 0L : old.handle();
        VkSwapchain created;
        try {
            created = VkSwapchain.create(
                    context, surface, wantedVsync, Math.max(0, wantedMultiplier - 1),
                    wantedPacing, oldHandle);
        } catch (Throwable throwable) {
            // Per the Vulkan spec, oldSwapchain is retired even when vkCreateSwapchainKHR fails.
            if (old != null) {
                old.close();
                swapchain = null;
            }
            if (frameRing != null) {
                frameRing.close();
                frameRing = null;
            }
            if (VkUtil.causedBy(
                    throwable, org.lwjgl.vulkan.KHRSurface.VK_ERROR_NATIVE_WINDOW_IN_USE_KHR)) {
                Flowgen.LOGGER.warn(
                        "Swapchain creation refused (VK_ERROR_NATIVE_WINDOW_IN_USE_KHR); "
                                + "retrying in {} s without rebuilding capture/graph",
                        WINDOW_BUSY_RETRY_NANOS / 1_000_000_000L);
                swapchainRetryAtNanos = System.nanoTime() + WINDOW_BUSY_RETRY_NANOS;
                swapchainRebuildRequested = true;
                accepting = false;
                return false;
            }
            throw throwable;
        }

        if (created == null) {
            // Surface extent collapsed to 0x0 before vkCreateSwapchainKHR ran; oldSwapchain
            // was NOT retired and stays alive until the window is visible again.
            if (old != null) {
                owner.bindReflex(old.handle(), old.latencyEnabled());
            }
            return false;
        }

        if (old != null) {
            old.close();
        }
        if (frameRing != null) {
            frameRing.close();
            frameRing = null;
        }
        swapchain = created;
        hadSwapchain = true;
        outOfDate = false;
        consecutiveSuboptimal = 0;
        swapchainRetryAtNanos = 0L;
        activeRequestPacing = wantedPacing;
        owner.bindReflex(swapchain.handle(), swapchain.latencyEnabled());
        frameRing = new FrameRing(context, Math.max(1, swapchain.imageCount()));
        effectiveMultiplier = Math.min(
                wantedMultiplier,
                Math.max(1, swapchain.imageCount() - swapchain.surfaceMinImageCount()));
        previousRealTarget = 0L;
        lastPresentNanos = 0L;
        presentDurationEmaNanos = 0L;
        slotLastPresentValue[0] = 0L;
        slotLastPresentValue[1] = 0L;
        softwarePacer.reset();
        jitWake.reset();
        pacingStats.reset();
        owner.noteSwapchainRebuild();

        boolean superseded = targetVsync != wantedVsync
                || targetRequestPacing != wantedPacing
                || targetMultiplier != wantedMultiplier
                || !java.util.Objects.equals(swapchainRebuildReason, reason);
        if (!superseded) {
            swapchainRebuildRequested = false;
            swapchainRebuildReason = null;
            ready = true;
            accepting = !quiesced && !stopping && failure == null;
            return true;
        }
        return false;
    }

    /**
     * Stops taking jobs, waits for the worker to finish the one it holds, and waits the
     * queue idle - so the caller may free what the worker's command buffers read, without
     * the worker, its swapchain or the window going anywhere. Render thread only, and the
     * caller must not hold a claim.
     * <p>
     * Only the render thread commits, so once it is the one asking, nothing new can arrive
     * while it waits. The queue wait is made from the render thread, which is sound only
     * because the worker is parked under {@link #quiesced} and so is not touching the queue
     * or command pool itself.
     *
     * @return whether the worker is idle; false leaves it accepting again
     */
    boolean quiesce(long timeoutNanos) {
        quiesced = true;
        accepting = false;
        wakeSlotWaiter();
        long giveUpAt = System.nanoTime() + timeoutNanos;
        while (thread.isAlive() && (!initialised || busy || claimed.get()
                || cell.get() != null || prefetchedJob != null)) {
            if (System.nanoTime() > giveUpAt) {
                resumeAccepting();
                return false;
            }
            LockSupport.unpark(thread);
            LockSupport.parkNanos(POLL_NANOS);
        }
        int result = org.lwjgl.vulkan.VK10.vkQueueWaitIdle(context.queue());
        if (result == 0 && context.hasDedicatedComputeQueue()) {
            result = org.lwjgl.vulkan.VK10.vkQueueWaitIdle(context.computeQueue());
        }
        if (result != 0) {
            resumeAccepting();
            Flowgen.LOGGER.warn("Could not wait the queue idle before releasing images: {}", result);
            return false;
        }
        slotLastPresentValue[0] = 0L;
        slotLastPresentValue[1] = 0L;
        softwarePacer.reset();
        jitWake.reset();
        pacingStats.reset();
        return true;
    }

    /** Takes jobs again after {@link #quiesce}, unless something since has ruled that out. */
    void resumeAccepting() {
        quiesced = false;
        if (ready && !swapchainRebuildRequested && swapchain != null && failure == null && !stopping) {
            accepting = true;
        }
        LockSupport.unpark(thread);
    }

    private void consume(PresentJob job) throws Throwable {
        if (job.solidColour()) {
            softwarePacer.reset();
            presentSolid(job);
            owner.noteRenderedFrame();
            reportIfDue(1, job.stepNanos());
            return;
        }

        boolean submitted = false;
        long value;
        try {
            value = submitCompute(job);
            submitted = true;
        } catch (Throwable throwable) {
            if (!submitted) {
                drainInterop(job.captureSlot());
            }
            throw throwable;
        }
        consumeSubmitted(job, value, 0L);
    }

    private void consumeSubmitted(PresentJob job, long value, long jobPrefetchedAtNanos) {
        lastPlannedGenerated = job.generatedCount();
        lastOutputStep = job.stepNanos();
        lastPeriod = job.periodNanos();
        lastInterpolate = job.interpolate();
        lastPaced = activeRequestPacing && (swapchain.paced() || swapchain.displaySynced());
        lastTimestep = job.timesteps().length > 0 ? job.timesteps()[0] : 1.0f;

        owner.noteRenderedFrame();
        presentOutputs(job, value, jobPrefetchedAtNanos);
        if (job.reportProbe()) {
            owner.reportProbe();
        }
        int reportMultiplier = activeRequestPacing && job.interpolate()
                && (swapchain.paced() || swapchain.displaySynced())
                ? effectiveMultiplier : 1;
        long reportStep = Math.max(
                1L, job.stepNanos() * job.multiplier() / reportMultiplier);
        reportIfDue(reportMultiplier, reportStep);
    }

    private long submitCompute(PresentJob job) {
        // Which buffer this recording goes into, and which submission last used it.
        int index = (int) (timelineValue % COMPUTE_BUFFERS);
        long reusable = timelineValue - (COMPUTE_BUFFERS - 1);
        VkCommandBuffer computeCommandBuffer = computeCommandBuffers[index];
        if (timeline != null && reusable > 0L) {
            // How long this blocks is the number the engagement rule needs. Not how long an
            // interpolation takes - that cannot be had from here, because by the time the
            // next job arrives the GPU has usually long finished - but whether it finished
            // before the game had drawn the next frame. If it did, this returns at once and
            // the graph fits inside a rendered frame. If it did not, the wait is exactly
            // the amount by which it overran.
            long waitedFrom = System.nanoTime();
            while (!stopping && !timeline.await(reusable, POLL_NANOS)) {
                // Bounded so teardown cannot strand this daemon in a driver wait.
            }
            owner.noteInterpolationOverrun(System.nanoTime() - waitedFrom);

            // The wait is bounded so a stop can interrupt it, which means reaching here
            // does not prove the previous submission finished. Recording over a command
            // buffer the GPU is still executing is undefined and loses the device, so
            // stop instead: the caller has not marked the job submitted, so it drains the
            // handover semaphore, and teardown waits the device idle before anything is
            // destroyed. Giving up a frame during shutdown costs nothing.
            if (!timeline.await(reusable, 0L)) {
                throw new VkUtil.VulkanException(
                        "Stopped while the previous interpolation was still running");
            }
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkUtil.check(vkResetCommandBuffer(computeCommandBuffer, 0), "vkResetCommandBuffer");
            VkCommandBufferBeginInfo begin = VkCommandBufferBeginInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                    .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
            VkUtil.check(vkBeginCommandBuffer(computeCommandBuffer, begin), "vkBeginCommandBuffer");
            final int base = index * TIMESTAMPS_PER_BUFFER;
            final boolean[] stageWritten = new boolean[2];
            if (queryPool != 0L) {
                readGraphTime(stack, index);
                vkCmdResetQueryPool(computeCommandBuffer, queryPool, base, TIMESTAMPS_PER_BUFFER);
                vkCmdWriteTimestamp(computeCommandBuffer,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queryPool, base);
            }
            StageTimers stageTimers = queryPool == 0L ? StageTimers.NONE : new StageTimers() {
                @Override
                public void afterShared(VkCommandBuffer buffer) {
                    vkCmdWriteTimestamp(
                            buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, base + 2);
                    stageWritten[0] = true;
                }

                @Override
                public void afterGenerated(VkCommandBuffer buffer) {
                    vkCmdWriteTimestamp(
                            buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, base + 3);
                    stageWritten[1] = true;
                }
            };
            owner.recordCompute(stack, computeCommandBuffer, job, buffer -> {
                if (queryPool != 0L) {
                    vkCmdWriteTimestamp(
                            buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, base + 1);
                }
            }, stageTimers);
            if (queryPool != 0L) {
                if (!stageWritten[0]) {
                    vkCmdWriteTimestamp(computeCommandBuffer,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, base + 2);
                }
                if (!stageWritten[1]) {
                    vkCmdWriteTimestamp(computeCommandBuffer,
                            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, base + 3);
                }
                vkCmdWriteTimestamp(computeCommandBuffer,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, base + 4);
                queryPending[index] = true;
                queryInterpolated[index] = stageWritten[0] && stageWritten[1];
            }
            VkUtil.check(vkEndCommandBuffer(computeCommandBuffer), "vkEndCommandBuffer");

            // Keep capture copy + interpolation in a single vkQueueSubmit on the secondary
            // compute queue (when available) so prefetched compute never stalls high-priority
            // presents in WDDM FIFO. Signal vulkanFinished after compute completes, and wait on
            // presentTimeline for this output slot so double-buffered real/composed slots are
            // never overwritten while the present queue is still blitting them.
            int slot = job.captureSlot() & 1;
            long waitPresentValue = presentTimeline != null ? slotLastPresentValue[slot] : 0L;
            VkSubmitInfo submit = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .pCommandBuffers(stack.pointers(computeCommandBuffer));
            long value = 0L;
            if (timeline != null) {
                value = ++timelineValue;
                VkTimelineSemaphoreSubmitInfo timelineInfo = VkTimelineSemaphoreSubmitInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
                        .pSignalSemaphoreValues(stack.longs(value, 0L));
                if (waitPresentValue > 0L) {
                    timelineInfo.pWaitSemaphoreValues(stack.longs(0L, waitPresentValue));
                    submit.waitSemaphoreCount(2)
                            .pWaitSemaphores(stack.longs(
                                    owner.glFinishedHandle(job.captureSlot()),
                                    presentTimeline.handle()))
                            .pWaitDstStageMask(stack.ints(
                                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT
                                            | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT));
                } else {
                    timelineInfo.pWaitSemaphoreValues(stack.longs(0L));
                    submit.waitSemaphoreCount(1)
                            .pWaitSemaphores(stack.longs(owner.glFinishedHandle(job.captureSlot())))
                            .pWaitDstStageMask(stack.ints(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT));
                }
                submit.pNext(timelineInfo.address())
                        .pSignalSemaphores(stack.longs(
                                timeline.handle(), owner.vulkanFinishedHandle(job.captureSlot())));
            } else {
                submit.waitSemaphoreCount(1)
                        .pWaitSemaphores(stack.longs(owner.glFinishedHandle(job.captureSlot())))
                        .pWaitDstStageMask(stack.ints(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT))
                        .pSignalSemaphores(
                                stack.longs(owner.vulkanFinishedHandle(job.captureSlot())));
            }
            VkUtil.check(
                    vkQueueSubmit(context.computeQueue(), submit, 0L),
                    "vkQueueSubmit (frame compute)");
            owner.noteVulkanSubmission();
            return value;
        }
    }

    private void presentOutputs(PresentJob job, long value, long jobPrefetchedAtNanos) {
        // Whether a rendered frame may carry a whole batch, and separately whether this
        // thread is the one spacing it. Under display sync the batch goes out back to back
        // and the panel does the spacing.
        boolean batched = activeRequestPacing && job.interpolate()
                && (swapchain.paced() || swapchain.displaySynced());
        boolean paced = batched && swapchain.paced()
                && presentDurationEmaNanos < DRIVER_BLOCKING_PRESENT_NANOS;
        int outputs = batched ? Math.max(1, Math.min(effectiveMultiplier, job.generatedCount() + 1)) : 1;
        currentBatchGenerating = batched && outputs > 1;
        if (currentBatchGenerating) {
            windowGenRendered++;
        }
        // The output interval as the clock planned it. Rescaling it by the multiplier and
        // the number of outputs is a leftover from when the ratio was a whole number: with
        // one output it doubles the interval, and it disagrees with the clock the offsets
        // were computed against.
        long stepNanos = job.stepNanos();
        // Anchored where the schedule can actually start, not at the capture. The compute
        // for this batch cannot be recorded until the previous one has finished on the GPU,
        // and at a real resolution that wait alone is longer than a step - so deadlines
        // measured from the capture are already in the past when the first one is reached,
        // and every generated frame is dropped for being late. What has to be preserved is
        // the spacing between the presents and the length of the batch, not an alignment to
        // a moment that has gone. previousRealTarget still stops two batches overlapping.
        //
        // The anchor may sit ahead of now, but not far ahead. previousRealTarget advances
        // by the pacer's estimate of the rendered period, and an estimate is only ever
        // approximately the truth: when it reads a little long - which it does under a
        // shader pack, where frame times swing by a tenth from one frame to the next - the
        // anchor gains that difference on every pair and never gives it back. After a few
        // pairs the batch is starting late enough that the next rendered frame arrives
        // before it has shown its real frame, which cancels the generated one by design.
        // Measured with a shader pack running: an even two-times ratio, but a jitter of two
        // to ten milliseconds against a seven millisecond step, and up to three frames a
        // second cancelled - which is felt as the picture not being as smooth as the
        // latency it costs.
        //
        // Capping the lead keeps what the anchor is for, which is carrying an even cadence
        // across pairs, and drops what it was doing by accident.
        //
        // A quarter of an interval, not a whole one. A whole one was still too generous:
        // the batch could start a full step late, which puts its real frame a step and a
        // half after the pair began while the next rendered frame arrives at two steps -
        // and the collision cancels the generated frame. Measured with a shader pack after
        // capping at a whole interval: jitter 1.5 to 7.8 ms against a 6.9 ms step, with one
        // to three frames a second still cancelled. Two batches cannot overlap in any case,
        // because this runs on one thread and a batch is only begun when a job is in hand;
        // the anchor is only here to stop the cadence resetting at every pair.
        long batchStartedAt = System.nanoTime();
        boolean computeFinished = false;
        if (paced && outputs > 1 && timeline != null && value > 0L) {
            // Wait for the compute submission (including OpenGL's glFinished wait and LSFG
            // passes) before anchoring software-paced deadlines. Without this, step 0 waits
            // on the GPU for several milliseconds while step 1+ are submitted on CPU deadlines
            // and flip immediately behind step 0, collapsing generated->real on-screen spacing
            // in IMMEDIATE/MAILBOX mode. Unused under display_sync (FIFO) where paced is false.
            long giveUpAt = batchStartedAt + PRESENT_GIVE_UP_NANOS;
            while (!stopping) {
                if (timeline.await(value, POLL_NANOS)) {
                    computeFinished = true;
                    break;
                }
                if (System.nanoTime() > giveUpAt) {
                    break;
                }
            }
            long finishedAt = System.nanoTime();
            long syncNanos = finishedAt - batchStartedAt;
            FrameMetrics.time("pace_gpu_sync", syncNanos);
            if (computeFinished && jobPrefetchedAtNanos > 0L) {
                jitWake.recordPrefetchCompletion(
                        finishedAt - jobPrefetchedAtNanos, syncNanos, Math.max(1L, job.periodNanos()));
                if (FlowgenConfig.debugMetrics()) {
                    pacingStats.recordJitWake(jitWake.delayNanos(), jitWake.cpuDrawGuardNanos());
                }
            }
            if (FlowgenConfig.debugMetrics()) {
                pacingStats.recordGpuSync(syncNanos);
            }
            if (stopping) {
                return;
            }
        }
        long startedAt = System.nanoTime();
        long periodNanos = Math.max(1L, job.periodNanos());
        long base;
        long pacedStep = stepNanos;
        if (paced && outputs > 1) {
            SoftwarePacer.BatchTiming timing = softwarePacer.planBatch(
                    startedAt, periodNanos, stepNanos, outputs, cell.get() != null);
            base = timing.baseNanos();
            pacedStep = timing.stepNanos();
            if (FlowgenConfig.debugMetrics()) {
                pacingStats.recordGridPhase(timing.phaseNanos());
            }
        } else {
            softwarePacer.reset();
            long lead = Math.max(1L, stepNanos / 4L);
            base = Math.max(startedAt, Math.min(previousRealTarget, startedAt + lead));
        }
        boolean allowPrefetch = paced && outputs > 1 && computeFinished && canPrefetchFrom(job);
        int last = outputs - 1;
        for (int step = 0; step < outputs; step++) {
            long offset = paced && outputs > 1
                    ? (long) step * pacedStep
                    : (step < last && step < job.offsets().length
                            ? job.offsets()[step]
                            : job.realOffset());
            long deadline = paced ? base + offset : System.nanoTime();
            waitUntil(deadline, pacedStep, job, allowPrefetch);
            long now = System.nanoTime();
            if (paced && step < last && now - deadline > pacedStep / 2L) {
                lateShown++;
                lastLatenessNanos = now - deadline;
                if (now - deadline > pacedStep * 4L) {
                    base = now - (long) (step + 1) * pacedStep;
                    softwarePacer.reset();
                }
            }
            if (!presentOne(job, step, outputs, value)) {
                dropsPresentFailed += outputs - step;
                owner.noteDroppedFrames(outputs - step);
                return;
            }
        }
        if (paced) {
            previousRealTarget = base + periodNanos;
        }
    }

    private boolean canPrefetchFrom(PresentJob current) {
        return captures
                && context.hasDedicatedComputeQueue()
                && !stopping
                && !quiesced
                && !swapchainRebuildRequested
                && current.rawDiagnostic() < 0
                && current.probeDiagnostic() < 0
                && !current.reportProbe();
    }

    /**
     * Submits the next captured frame onto the dedicated compute queue while this batch's
     * double-buffered output slot is being paced on the high-priority present queue.
     * Safe because the current batch's compute timeline has already completed (so {@code history},
     * {@code LsfgGraph} and {@code generatedOutputs} are free) and the next job uses the opposite
     * output slot ({@code captureSlot & 1}).
     */
    private void tryPrefetchNext(PresentJob current) {
        if (prefetchedJob != null || stopping || quiesced || swapchainRebuildRequested) {
            return;
        }
        PresentJob next = cell.get();
        if (next == null
                || next.epoch() != epoch
                || next.solidColour()
                || !next.interpolate()
                || (next.captureSlot() & 1) == (current.captureSlot() & 1)
                || next.rawDiagnostic() >= 0
                || next.probeDiagnostic() >= 0
                || next.reportProbe()) {
            return;
        }
        // Schedule any JIT render-thread hold strictly BEFORE emptying the cell so the render
        // thread can never observe an empty cell alongside a stale zero wake deadline.
        long prefetchAt = System.nanoTime();
        boolean jitHeld = jitWake.scheduleAfterPrefetch(prefetchAt);
        if (!cell.compareAndSet(next, null)) {
            jitWake.clearWakeHold();
            return;
        }
        if (!jitHeld) {
            wakeSlotWaiter();
        }
        boolean submitted = false;
        try {
            long nextValue = submitCompute(next);
            submitted = true;
            prefetchedJob = next;
            prefetchedValue = nextValue;
            prefetchedAtNanos = prefetchAt;
            FrameMetrics.count("prefetched_jobs");
        } catch (Throwable throwable) {
            wakeSlotWaiter();
            if (!submitted) {
                drainInterop(next.captureSlot());
            }
            throw throwable;
        }
    }

    /**
     * Waits for a display deadline, parking most of the way and spinning the last of it.
     * <p>
     * The margin has to be wider than it looks. GLFW already asks Windows for a one
     * millisecond timer period, but a park still cannot be shorter than one tick of it:
     * measured on this machine, any request of a millisecond or less takes 1.22 ms on
     * average, 1.6 ms at the ninetieth percentile and 2.5 ms at the ninety-ninth. A margin
     * of a fifth of a millisecond therefore meant that a remainder of, say, eight tenths
     * still went to a park, which woke up past the deadline - and the spin the margin
     * exists for never ran at all. At a fifty millisecond step that half-millisecond
     * overshoot is one per cent and invisible; at eight it turns the intervals into ten
     * and six by turns, which is exactly the spread that was measured.
     * <p>
     * Two milliseconds covers the ninety-fifth percentile of that overshoot and brings the
     * average miss from half a millisecond to a few microseconds. It is capped at a third
     * of the step as well, so a larger multiplier - which waits more often and for shorter
     * - spends proportionally less of a core spinning rather than more.
     */
    /**
     * Waits out a step's moment, and no longer treats a waiting job as a reason to stop.
     * <p>
     * The third place that held the same belief as the two waits below it: that work in the
     * handoff cell means this batch has fallen behind. It does not - it means the render
     * thread finished a frame, which it does constantly. Returning early here does not skip
     * a frame, it presents it immediately, so the whole batch went out back to back and
     * pacing became a no-op exactly when the pipeline was working. That was not visible
     * until the second capture set stopped the render thread blocking on the interop, after
     * which the cell is occupied nearly always. Measured then: jitter of 31 to 35 ms against
     * a 5.66 ms step.
     */
    private void waitUntil(long deadline, long stepNanos, PresentJob current, boolean allowPrefetch) {
        long enteredAt = System.nanoTime();
        boolean waitedForFuture = deadline > enteredAt;
        // Cover Windows' 1 ms timer overshoot (~1.2-2.0 ms) even at 4x (~3.6 ms steps), where
        // stepNanos / 3 (1.2 ms) let parkNanos overshoot p95 by ~0.5 ms and spike >1 ms.
        long margin = Math.min(SPIN_MARGIN_NANOS, Math.max(1L, (stepNanos * 55L) / 100L));
        for (;;) {
            long now = System.nanoTime();
            long remaining = deadline - now;
            if (remaining <= 0L || stopping) {
                if (waitedForFuture && !stopping && currentBatchGenerating && FlowgenConfig.debugMetrics()) {
                    pacingStats.recordWakeOvershoot(now - deadline);
                }
                return;
            }
            if (allowPrefetch && prefetchedJob == null && remaining > PREFETCH_GUARD_NANOS) {
                tryPrefetchNext(current);
                now = System.nanoTime();
                remaining = deadline - now;
                if (remaining <= 0L || stopping) {
                    if (waitedForFuture && !stopping && currentBatchGenerating && FlowgenConfig.debugMetrics()) {
                        pacingStats.recordWakeOvershoot(now - deadline);
                    }
                    return;
                }
            }
            if (remaining > margin) {
                LockSupport.parkNanos(Math.min(remaining - margin, POLL_NANOS));
            } else {
                Thread.onSpinWait();
            }
        }
    }

    private boolean presentOne(PresentJob job, int step, int totalSteps, long value) {
        FrameRing.FrameSync frame = frameRing.current();
        long fenceStarted = System.nanoTime();
        if (!waitForFrame(frame)) {
            return false;
        }
        long fenceTook = System.nanoTime() - fenceStarted;
        FrameMetrics.time("present_fence_cpu", fenceTook);
        long acquireStarted = System.nanoTime();
        int imageIndex = acquire(frame);
        long acquireTook = System.nanoTime() - acquireStarted;
        FrameMetrics.time("acquire_cpu", acquireTook);
        if (imageIndex < 0) {
            return false;
        }
        frameRing.next();

        try (MemoryStack stack = MemoryStack.stackPush()) {
            beginBlit(stack, frame);
            owner.recordPresentBlit(
                    stack, frame.commandBuffer(), swapchain, job, step, totalSteps, imageIndex);
            VkUtil.check(vkEndCommandBuffer(frame.commandBuffer()), "vkEndCommandBuffer");

            VkSubmitInfo submit = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .pCommandBuffers(stack.pointers(frame.commandBuffer()));
            if (timeline != null) {
                long presentValue = ++presentTimelineValue;
                VkTimelineSemaphoreSubmitInfo timelineInfo = VkTimelineSemaphoreSubmitInfo.calloc(stack)
                        .sType(VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO)
                        .pWaitSemaphoreValues(stack.longs(value, 0L))
                        .pSignalSemaphoreValues(stack.longs(0L, presentValue));
                submit.pNext(timelineInfo.address())
                        .waitSemaphoreCount(2)
                        .pWaitSemaphores(stack.longs(timeline.handle(), frame.imageAvailable()))
                        .pWaitDstStageMask(stack.ints(
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT))
                        .pSignalSemaphores(stack.longs(
                                frame.renderFinished(), presentTimeline.handle()));
                VkUtil.check(vkResetFences(context.device(), frame.fence()), "vkResetFences");
                VkUtil.check(
                        vkQueueSubmit(context.queue(), submit, frame.fence()),
                        "vkQueueSubmit (present blit)");
                slotLastPresentValue[job.captureSlot() & 1] = presentValue;
            } else {
                submit.waitSemaphoreCount(1)
                        .pWaitSemaphores(stack.longs(frame.imageAvailable()))
                        .pWaitDstStageMask(stack.ints(VK_PIPELINE_STAGE_TRANSFER_BIT))
                        .pSignalSemaphores(stack.longs(frame.renderFinished()));
                VkUtil.check(vkResetFences(context.device(), frame.fence()), "vkResetFences");
                VkUtil.check(
                        vkQueueSubmit(context.queue(), submit, frame.fence()),
                        "vkQueueSubmit (present blit)");
            }
        }
        // The real frame keeps the id the render thread gave it; each generated frame of
        // the batch takes one from the room reserved below it, since it is shown first and
        // depicts an earlier instant.
        boolean isReal = step == totalSteps - 1;
        long presentId = job.presentId() == 0L ? 0L
                : (isReal ? job.presentId() : Reflex.generatedId(job.presentId(), step));
        boolean shown = present(
                imageIndex, frame.renderFinished(), presentId, !isReal,
                step == 0, job.capturedAtNanos(), isReal, acquireTook, fenceTook);
        owner.finishFrameDumpIfReady();
        return shown;
    }

    private void presentSolid(PresentJob job) {
        currentBatchGenerating = false;
        FrameRing.FrameSync frame = frameRing.current();
        long fenceStarted = System.nanoTime();
        if (!waitForFrame(frame)) {
            return;
        }
        FrameMetrics.time("present_fence_cpu", System.nanoTime() - fenceStarted);
        long acquireStarted = System.nanoTime();
        int imageIndex = acquire(frame);
        FrameMetrics.time("acquire_cpu", System.nanoTime() - acquireStarted);
        if (imageIndex < 0) {
            return;
        }
        frameRing.next();
        try (MemoryStack stack = MemoryStack.stackPush()) {
            beginBlit(stack, frame);
            owner.recordSolidColour(stack, frame.commandBuffer(), swapchain, imageIndex);
            VkUtil.check(vkEndCommandBuffer(frame.commandBuffer()), "vkEndCommandBuffer");
            VkSubmitInfo submit = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    .waitSemaphoreCount(1)
                    .pWaitSemaphores(stack.longs(frame.imageAvailable()))
                    .pWaitDstStageMask(stack.ints(VK_PIPELINE_STAGE_TRANSFER_BIT))
                    .pCommandBuffers(stack.pointers(frame.commandBuffer()))
                    .pSignalSemaphores(stack.longs(frame.renderFinished()));
            VkUtil.check(vkResetFences(context.device(), frame.fence()), "vkResetFences");
            VkUtil.check(vkQueueSubmit(context.queue(), submit, frame.fence()), "vkQueueSubmit (solid colour)");
        }
        present(imageIndex, frame.renderFinished());
    }

    private void beginBlit(MemoryStack stack, FrameRing.FrameSync frame) {
        VkUtil.check(vkResetCommandBuffer(frame.commandBuffer(), 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin = VkCommandBufferBeginInfo.calloc(stack)
                .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
                .flags(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
        VkUtil.check(vkBeginCommandBuffer(frame.commandBuffer(), begin), "vkBeginCommandBuffer");
    }

    /**
     * Waits for this ring slot to come free, and abandons the frame only if it never does.
     * <p>
     * Both of these waits used to give up the moment a job appeared in the handoff cell, on
     * the same belief that governed the batch loop: that work arriving means the worker has
     * fallen behind and the frame in hand is no longer worth showing. It is the resting
     * state of a pipeline. The render thread commits at the end of every frame, so a job is
     * nearly always waiting by the time a present reaches the fence - and the present was
     * therefore abandoned for the ordinary reason that the game was still running.
     * <p>
     * That is where the generated frames were dying. Counted per condition rather than
     * inferred: over a minute of generation, not one frame dropped for lateness and not one
     * for a newer job, and every single one - forty-seven in a second against forty-eight
     * rendered - dropped because the present gave up here. The interpolation was computed
     * in full and thrown away at the last step before the screen.
     * <p>
     * The bound is a real deadline instead. These waits are microseconds when the swapchain
     * is healthy; a tenth of a second means something is wrong rather than busy, and giving
     * up then keeps a stalled driver from stranding the worker.
     */
    private boolean waitForFrame(FrameRing.FrameSync frame) {
        long giveUpAt = System.nanoTime() + PRESENT_GIVE_UP_NANOS;
        while (!stopping) {
            int result = vkWaitForFences(context.device(), frame.fence(), true, POLL_NANOS);
            if (result == VK_TIMEOUT) {
                if (System.nanoTime() > giveUpAt) {
                    return false;
                }
                continue;
            }
            VkUtil.check(result, "vkWaitForFences");
            return true;
        }
        return false;
    }

    private int acquire(FrameRing.FrameSync frame) {
        long giveUpAt = System.nanoTime() + PRESENT_GIVE_UP_NANOS;
        while (!stopping) {
            int imageIndex = swapchain.acquire(frame.imageAvailable(), POLL_NANOS);
            if (imageIndex == VkSwapchain.TIMEOUT) {
                if (System.nanoTime() > giveUpAt) {
                    return -1;
                }
                continue;
            }
            if (imageIndex == VkSwapchain.OUT_OF_DATE) {
                markSwapchainOutOfDate("acquire out of date");
                return -1;
            }
            return imageIndex;
        }
        return -1;
    }

    private boolean present(int imageIndex, long semaphore) {
        return present(imageIndex, semaphore, 0L, false, false, 0L, true, 0L, 0L);
    }

    /**
     * Presents one frame under its own id, with the markers that name it.
     * <p>
     * The present markers belong here rather than on the render thread, because this is
     * where the present actually happens. A generated frame is marked out of band: it is
     * not a frame the game rendered, and letting Reflex take it for one would have the
     * driver pacing the game against a cadence the game is not producing.
     */
    private boolean present(
            int imageIndex, long semaphore, long presentId, boolean generated,
            boolean firstInBatch, long capturedAtNanos, boolean isReal,
            long acquireTook, long fenceTook) {
        Reflex reflex = owner.reflex();
        if (reflex != null && presentId != 0L) {
            reflex.mark(presentId, generated
                    ? NvLowLatency.MARKER_OUT_OF_BAND_PRESENT_START
                    : NvLowLatency.MARKER_PRESENT_START);
        }
        long started = System.nanoTime();
        int status = swapchain.presentStatus(imageIndex, semaphore, presentId);
        long presentTook = System.nanoTime() - started;
        FrameMetrics.time("present_cpu", presentTook);
        presentDurationEmaNanos = presentDurationEmaNanos == 0L
                ? presentTook
                : (presentDurationEmaNanos * 7L + presentTook) / 8L;
        if (reflex != null && presentId != 0L) {
            reflex.mark(presentId, generated
                    ? NvLowLatency.MARKER_OUT_OF_BAND_PRESENT_END
                    : NvLowLatency.MARKER_PRESENT_END);
        }
        if (status == VkSwapchain.PRESENT_OUT_OF_DATE) {
            markSwapchainOutOfDate("present out of date");
            return false;
        }
        if (status == VkSwapchain.PRESENT_SUBOPTIMAL) {
            consecutiveSuboptimal++;
            // Transient VK_SUBOPTIMAL_KHR is routine on Windows/DWM during alt-tab and
            // focus transitions. The image was accepted and shown; only trigger an in-place
            // rebuild when the extent actually changed or suboptimal persists while visible.
            if (!owner.isWindowHidden()
                    && (!swapchain.extentMatchesSurface()
                            || consecutiveSuboptimal >= SUBOPTIMAL_REBUILD_THRESHOLD)) {
                markSwapchainOutOfDate("present suboptimal");
            }
        } else {
            consecutiveSuboptimal = 0;
        }
        long now = System.nanoTime();
        if (lastPresentNanos != 0L) {
            long interval = now - lastPresentNanos;
            jitterMin = Math.min(jitterMin, interval);
            jitterMax = Math.max(jitterMax, interval);
            if (currentBatchGenerating && FlowgenConfig.debugMetrics()) {
                pacingStats.recordPresentInterval(interval, firstInBatch);
            }
        }
        if (currentBatchGenerating && FlowgenConfig.debugMetrics()) {
            pacingStats.recordDriverCpu(presentTook, acquireTook, fenceTook);
            if (capturedAtNanos > 0L && (firstInBatch || isReal)) {
                pacingStats.recordLatency(now - capturedAtNanos, isReal);
            }
        }
        lastPresentNanos = now;
        FrameMetrics.count(generated ? "generated_presents" : "real_presents");
        if (currentBatchGenerating) {
            windowGenShown++;
        }
        owner.noteShownFrame();
        return true;
    }

    /**
     * Consumes a GL signal even when recording failed, preserving the binary handshake.
     * Every caller owns a non-solid job committed only after {@code signalFromGl}, so this
     * fallback cannot submit its wait before the matching signal either.
     */
    private void drainInterop(int slot) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkSubmitInfo submit = VkSubmitInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_SUBMIT_INFO)
                    // The count, again. Without it this drain waits on nothing, consumes no
                    // signal, and the binary handshake it exists to preserve is left broken
                    // by the very code written to preserve it.
                    .waitSemaphoreCount(1)
                    .pWaitSemaphores(stack.longs(owner.glFinishedHandle(slot)))
                    .pWaitDstStageMask(stack.ints(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT))
                    .pSignalSemaphores(stack.longs(owner.vulkanFinishedHandle(slot)));
            VkUtil.check(
                    vkQueueSubmit(context.computeQueue(), submit, 0L),
                    "vkQueueSubmit (interop drain)");
            owner.noteVulkanSubmission();
        }
    }

    private void drainCommittedJob() {
        PresentJob job = cell.getAndSet(null);
        if (job != null && !job.solidColour()) {
            try {
                drainInterop(job.captureSlot());
            } catch (Throwable drainFailure) {
                if (failure != null) {
                    failure.addSuppressed(drainFailure);
                } else {
                    fail(drainFailure);
                }
            }
        }
    }

    private void waitForClaimResolution() {
        while (claimed.get()) {
            LockSupport.parkNanos(POLL_NANOS);
        }
    }

    /**
     * Records why the worker stopped, and tells the owner only when it is a real fault.
     * <p>
     * Being asked to stop is not one. The compute wait is bounded so a stop can interrupt
     * it, and giving up a frame at that moment is the correct behaviour - but it arrived
     * here as an exception like any other, was published as a failure, and the render
     * thread then latched the whole mod as permanently unavailable. That latch is meant
     * for a setup known to be broken; here it fired on an ordinary restart, so toggling
     * anything that rebuilds the swapchain - display sync, vsync, a resize - switched
     * frame generation off for the rest of the session, and turning it back on did
     * nothing at all, because engage() returns immediately once the latch is set.
     */
    private void fail(Throwable throwable) {
        failure = throwable;
        accepting = false;
        wakeSlotWaiter();
        if (stopping) {
            Flowgen.LOGGER.debug("The present thread stopped mid-frame, as asked", throwable);
            return;
        }
        owner.publishFailure(throwable);
    }

    private VkCommandBuffer allocateCommandBuffer() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkCommandBufferAllocateInfo info = VkCommandBufferAllocateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO)
                    .commandPool(context.commandPool())
                    .level(VK_COMMAND_BUFFER_LEVEL_PRIMARY)
                    .commandBufferCount(1);
            PointerBuffer pointer = stack.mallocPointer(1);
            VkUtil.check(vkAllocateCommandBuffers(context.device(), info, pointer), "vkAllocateCommandBuffers");
            return new VkCommandBuffer(pointer.get(0), context.device());
        }
    }

    private void reportIfDue(int effectiveMultiplier, long stepNanos) {
        long now = System.nanoTime();
        if (now < reportAtNanos) {
            return;
        }
        long shown = owner.shownTotal();
        long rendered = owner.renderedTotal();
        long dropped = owner.droppedTotal();
        long rebuilds = owner.rebuildTotal();
        double jitterMs = jitterMin == Long.MAX_VALUE ? 0.0d : (jitterMax - jitterMin) / 1_000_000.0d;
        // Feed the engagement policy ONLY from genuinely interpolated batches in this
        // window, never from mixed menu/alt-tab seconds where 1:1 frames would drag the
        // ratio down to 1.0 and falsely stand frame generation down.
        if (windowGenRendered >= 8L) {
            owner.noteAchievedRatio(windowGenShown, windowGenRendered);
        }
        windowGenShown = 0L;
        windowGenRendered = 0L;
        // The breakdowns are drained whether or not the line is written, so switching the
        // diagnostics on reports the second that follows rather than everything since start.
        String graphTime = graphTimeReport();
        String drops = dropReport();
        String telemetry = pacingStats.formatAndReset();
        if (FlowgenConfig.debugMetrics()) {
            Flowgen.LOGGER.info(
                    "Present pacing: shown={}, rendered={}, multiplier={}, step={} ms, jitter={} ms, "
                            + "dropped={}, swapchain rebuilds={}, planned={} gen, outputStep={} ms, "
                            + "period={} ms, interpolate={}, paced={}, mode={}, extent={}x{}, t={}{}",
                    shown - shownAtReport, rendered - renderedAtReport, effectiveMultiplier,
                    stepNanos / 1_000_000.0d, jitterMs, dropped - droppedAtReport,
                    rebuilds - rebuildsAtReport, lastPlannedGenerated,
                    lastOutputStep / 1_000_000.0d, lastPeriod / 1_000_000.0d,
                    lastInterpolate, lastPaced,
                    swapchain.paced() ? "paced" : swapchain.displaySynced() ? "display-synced" : "unpaced",
                    swapchain.width(), swapchain.height(), lastTimestep,
                    graphTime + drops + context.memoryReport() + owner.memoryGroups()
            );
            if (!telemetry.isEmpty()) {
                Flowgen.LOGGER.info("Telemetry: {}", telemetry);
            }
        }
        shownAtReport = shown;
        renderedAtReport = rendered;
        droppedAtReport = dropped;
        rebuildsAtReport = rebuilds;
        jitterMin = Long.MAX_VALUE;
        jitterMax = 0L;
        reportAtNanos = now + 1_000_000_000L;
    }

    private void destroyVulkanState() {
        prefetchedJob = null;
        prefetchedValue = 0L;
        prefetchedAtNanos = 0L;
        slotLastPresentValue[0] = 0L;
        slotLastPresentValue[1] = 0L;
        softwarePacer.reset();
        jitWake.reset();
        if (swapchain == null && frameRing == null && timeline == null
                && presentTimeline == null
                && computeCommandBuffers[0] == null
                && queryPool == 0L) {
            return;
        }
        try {
            VkUtil.check(vkDeviceWaitIdle(context.device()), "vkDeviceWaitIdle");
            // After the wait, never before it. A query pool the GPU may still be writing
            // into is not a thing to free, and this one is written by every interpolation.
            if (queryPool != 0L) {
                vkDestroyQueryPool(context.device(), queryPool, null);
                queryPool = 0L;
            }
        } catch (Throwable throwable) {
            fail(throwable);
        }
        for (int i = 0; i < COMPUTE_BUFFERS; i++) {
            if (computeCommandBuffers[i] != null) {
                vkFreeCommandBuffers(
                        context.device(), context.commandPool(), computeCommandBuffers[i]);
                computeCommandBuffers[i] = null;
            }
        }
        if (timeline != null) {
            timeline.close();
            timeline = null;
        }
        if (presentTimeline != null) {
            presentTimeline.close();
            presentTimeline = null;
            presentTimelineValue = 0L;
        }
        if (frameRing != null) {
            frameRing.close();
            frameRing = null;
        }
        if (swapchain != null) {
            // Reflex first. The render thread addresses the latency calls to this handle,
            // and one that reached the driver after the destroy crashed it; the unbind
            // waits for any call already under way and stops every later one.
            owner.unbindReflex(swapchain.handle());
            swapchain.close();
            swapchain = null;
        }
    }

    /**
     * Stops the worker, and never throws while doing it.
     *
     * <p>It used to throw when the join timed out, and that throw came from inside the
     * handler that exists to hand the frame back to OpenGL: a failure that was meant to
     * degrade into an unmodified game escaped the catch instead, so the blit never
     * happened, the buffer swap never happened, and a recoverable miss became a frozen
     * window and then a crashed client. Teardown is the path a broken session walks out
     * on. It is the last place that may fail loudly.
     *
     * <p>A worker still alive after five seconds is left to its own devices. It is a
     * daemon, it will not hold the process open, and everything it owns is destroyed on
     * its own thread as it unwinds - which is the only thread that may destroy them.
     */
    /**
     * @return whether the worker actually stopped, which decides whether anything it was
     *         using may be destroyed
     */
    public boolean closeAndReport() {
        accepting = false;
        stopping = true;
        wakeSlotWaiter();
        LockSupport.unpark(thread);
        try {
            thread.join(SHUTDOWN_TIMEOUT_MILLIS);
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            Flowgen.LOGGER.warn("Interrupted while stopping the present thread");
            return false;
        }
        if (thread.isAlive()) {
            // Nothing this worker touches may be destroyed now.
            //
            // It is inside vkDeviceWaitIdle, waiting for work that has not finished, and
            // destroying the device under it is undefined - in practice the render thread
            // then waits forever and the game freezes with its sound still playing, which
            // is exactly what turning frame generation off did. Leaking a device is
            // survivable; freezing the game is not, so the caller keeps everything and
            // says so.
            Flowgen.LOGGER.error(
                    "The present thread did not stop within five seconds. Its Vulkan objects "
                            + "are being left alone rather than destroyed underneath it.");
            return false;
        }
        return true;
    }

    @Override
    public void close() {
        closeAndReport();
    }

    /** Opaque reservation token; only the presenter that acquired it may commit it. */
    record Claim(long epoch) {
    }
    /**
     * A pair of device timestamps around the interpolation.
     * <p>
     * Absent on hardware without a timestamp counter, in which case nothing is measured and
     * nothing is logged. The counter counts device ticks rather than nanoseconds, so the
     * period is needed to turn one into the other.
     */
    private void createGraphTimer() {
        timestampPeriod = context.timestampPeriodNanos();
        if (timestampPeriod <= 0.0d) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            org.lwjgl.vulkan.VkQueryPoolCreateInfo info =
                    org.lwjgl.vulkan.VkQueryPoolCreateInfo.calloc(stack)
                            .sType(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO)
                            .queryType(VK_QUERY_TYPE_TIMESTAMP)
                            .queryCount(TIMESTAMPS_PER_BUFFER * COMPUTE_BUFFERS);
            long[] pool = new long[1];
            if (vkCreateQueryPool(context.device(), info, null, pool) == 0) {
                queryPool = pool[0];
            }
        }
    }

    /** Reads the previous pair's ticks, which the timeline wait has already guaranteed. */
    private void readGraphTime(MemoryStack stack, int index) {
        if (!queryPending[index]) {
            return;
        }
        queryPending[index] = false;
        boolean interpolated = queryInterpolated[index];
        queryInterpolated[index] = false;
        java.nio.LongBuffer results = stack.mallocLong(TIMESTAMPS_PER_BUFFER);
        int status = vkGetQueryPoolResults(
                context.device(), queryPool, index * TIMESTAMPS_PER_BUFFER, TIMESTAMPS_PER_BUFFER,
                results, Long.BYTES, VK_QUERY_RESULT_64_BIT);
        if (status != 0) {
            return;
        }
        long ticks = results.get(4) - results.get(0);
        if (ticks <= 0L) {
            return;
        }
        // Timestamps: [0]=start, [1]=afterCopies, [2]=afterShared, [3]=afterGenerated, [4]=afterComposite.
        // results[4] - results[1] is BOTTOM_OF_PIPE -> BOTTOM_OF_PIPE, free of pre-submit inflation.
        long copyNanos = (long) (Math.max(0L, results.get(1) - results.get(0)) * timestampPeriod);
        long sharedNanos = (long) (Math.max(0L, results.get(2) - results.get(1)) * timestampPeriod);
        long generatedNanos = (long) (Math.max(0L, results.get(3) - results.get(2)) * timestampPeriod);
        long compositeNanos = (long) (Math.max(0L, results.get(4) - results.get(3)) * timestampPeriod);
        long graphOnlyNanos = (long) (Math.max(0L, results.get(4) - results.get(1)) * timestampPeriod);
        copyNanosTotal += copyNanos;
        long nanos = (long) (ticks * timestampPeriod);
        // The engagement policy needs this, not the wall time this thread spends waiting.
        // The two disagree by a factor of twenty-five and only this one is a measurement of
        // the interpolation.
        owner.noteGraphCost(graphOnlyNanos > 0L ? graphOnlyNanos : nanos);
        FrameMetrics.time("copies_gpu", copyNanos);
        if (interpolated) {
            jitWake.recordComputeGpuTime(nanos);
            FrameMetrics.time("shared_gpu", sharedNanos);
            FrameMetrics.time("generated_gpu", generatedNanos);
            FrameMetrics.time("composite_gpu", compositeNanos);
            if (FlowgenConfig.debugMetrics()) {
                pacingStats.recordGpuStages(copyNanos, sharedNanos, generatedNanos, compositeNanos);
            }
        }
        FrameMetrics.time("graph_only_gpu", graphOnlyNanos);
        FrameMetrics.time("compute_total_gpu", nanos);
        graphNanosTotal += nanos;
        graphSamples++;
        graphNanosWorst = Math.max(graphNanosWorst, nanos);
    }

    /** Which condition dropped the generated frames, since all three report the same total. */
    private String dropReport() {
        int refused = refusedNotReady + refusedClaimHeld + refusedRaced;
        if (lateShown == 0 && dropsPresentFailed == 0 && refused == 0) {
            return "";
        }
        String text = String.format(
                ", %d shown late (last by %.2f ms), %d lost to a failed present, "
                        + "refused: not ready %d, claim held %d, raced %d",
                lateShown, lastLatenessNanos / 1.0e6, dropsPresentFailed,
                refusedNotReady, refusedClaimHeld, refusedRaced);
        lateShown = 0;
        dropsPresentFailed = 0;
        refusedNotReady = 0;
        refusedClaimHeld = 0;
        refusedRaced = 0;
        return text;
    }

    /** What the interpolation cost the device this second, and the worst single pair. */
    private String graphTimeReport() {
        if (graphSamples == 0) {
            return "";
        }
        String text = String.format(
                ", graph=%.2f ms avg / %.2f ms worst (copies %.2f ms of it)",
                graphNanosTotal / (double) graphSamples / 1.0e6, graphNanosWorst / 1.0e6,
                copyNanosTotal / (double) graphSamples / 1.0e6);
        graphNanosTotal = 0L;
        graphSamples = 0;
        graphNanosWorst = 0L;
        copyNanosTotal = 0L;
        return text;
    }

}
