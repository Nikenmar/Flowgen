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
import com.nknmr.lsfgmine.vulkan.NvLowLatency;
import com.nknmr.lsfgmine.vulkan.TimelineSemaphore;
import com.nknmr.lsfgmine.vulkan.VkContext;

/**
 * NVIDIA Reflex over the swapchain this mod already owns.
 * <p>
 * Reflex is a pacing agreement between the game and the driver. The game says where in its
 * frame it is, the driver answers by holding the render thread back until the GPU is
 * actually ready for the next one, and the queue of work waiting ahead of any given frame
 * stops growing. What reaches the screen is unchanged; what changes is how long a button
 * press waits behind work already submitted.
 * <p>
 * It cannot shorten the half a rendered period this mod holds the real frame back by while
 * generating. That delay is what makes room for a generated frame and no low-latency mode
 * refunds it. Reflex removes the queue in front of the frame, not the frame's own place in
 * the schedule.
 * <p>
 * <b>Frame ids.</b> Every present carries one, and the markers carry the same id, or the
 * driver is measuring several frames and calling them one. Rendered frames take ids on a
 * stride so the generated frames of a batch have room immediately below the real frame they
 * close - they are shown first and depict an earlier instant, so their ids belong there
 * too. Generated presents are marked out of band, which tells Reflex they are not frames
 * the game rendered and must not be taken for the game's cadence.
 * <p>
 * <b>Threads.</b> The simulation and render-submit markers belong to Minecraft's render
 * thread, which is where the game actually simulates and submits. The present markers
 * belong to the present thread, which is where the present actually happens. That split is
 * what the extension expects; the markers name the frame, not the thread.
 */
public final class Reflex {
    /** Ids per rendered frame, leaving room beneath each for its generated frames. */
    private static final long STRIDE = 16L;

    private final VkContext context;
    private final NvLowLatency api;
    private final TimelineSemaphore sleepSignal;

    /**
     * Guards the swapchain handle and every driver call made against it.
     * <p>
     * The handle is bound and unbound by the present thread, which owns the swapchain, and
     * used by the render thread, which opens every frame. A call that read the handle before
     * an unbind and reached the driver after the destroy would hand the driver a swapchain
     * that no longer exists - and it did: an access violation inside nvoglv64.dll from
     * vkSetLatencySleepModeNV, on a handle whose swapchain had been destroyed two minutes
     * earlier while every replacement was refused. So the check and the call happen under
     * one lock, and the unbind waits for any call already inside it. The sleep's wait is
     * the one thing kept outside, because it is meant to be slow.
     */
    private final Object lock = new Object();

    private long swapchain;
    /** Whether the bound chain was created with latency mode declared. */
    private boolean latencyCapable;
    private boolean closed;
    private boolean generating;
    private boolean needsSwapchainRebuild;
    private long renderedFrames;
    private long sleepValue;
    /** The last sleep value the driver was asked to signal, and the last one seen signalled. */
    private long sleepRequested;
    private long sleepSignalled;
    private String appliedMode = "";
    /** What the sleep actually costs, which is the one number that settles where time goes. */
    private long sleepNanosTotal;
    private long sleepNanosWorst;
    private int sleepCount;
    private int sleepTimeouts;
    private long reportAt;

    private Reflex(VkContext context, NvLowLatency api, TimelineSemaphore sleepSignal) {
        this.context = context;
        this.api = api;
        this.sleepSignal = sleepSignal;
    }

    /** Null when the driver has no low-latency extension, which is an ordinary outcome. */
    public static Reflex create(VkContext context) {
        NvLowLatency api = context.lowLatency();
        if (api == null) {
            return null;
        }
        TimelineSemaphore signal = TimelineSemaphore.create(context);
        if (signal == null) {
            return null;
        }
        return new Reflex(context, api, signal);
    }

    /**
     * Binds to a swapchain and applies the configured mode. Called again after a rebuild,
     * because latency state belongs to the swapchain and does not survive one.
     */
    public void bind(long newSwapchain, boolean newLatencyCapable) {
        synchronized (lock) {
            if (closed) {
                return;
            }
            swapchain = newSwapchain;
            latencyCapable = newLatencyCapable;
            appliedMode = "";
            needsSwapchainRebuild = false;
            applyLocked();
        }
    }

    /**
     * Forgets a swapchain that is about to be destroyed. Present thread, before
     * {@code vkDestroySwapchainKHR}, on every path that destroys one.
     * <p>
     * Nothing is said to the driver: the latency state goes with the swapchain. What
     * matters is that no call made after this returns can name it, and that none still in
     * flight can outlive it - the lock sees to both.
     */
    public void unbind(long oldSwapchain) {
        synchronized (lock) {
            if (swapchain != oldSwapchain) {
                return;
            }
            swapchain = 0L;
            latencyCapable = false;
            appliedMode = "";
            needsSwapchainRebuild = false;
        }
    }

    /**
     * Says whether frame generation is running, which decides whether Reflex may pace.
     * <p>
     * The two do not belong on at once. Reflex holds the render thread back to align frame
     * starts with the GPU; the present thread lays its presents on a grid measured from the
     * rendered period. When Reflex moves where rendered frames land, that grid stops
     * matching them, batches collide with the next frame, and the collision cancels the
     * generated frame by design. Measured with both on: the jitter median went from 5.5 ms
     * to 8.0 and the seconds free of cancellations from two in three to fewer than half.
     * <p>
     * And there is little to give up. What Reflex removes is the queue of work waiting
     * ahead of a frame, which is worth a great deal when frames run free and the queue
     * grows - and worth little while generating, where the latency is dominated by the half
     * a rendered period the real frame is deliberately held back by, which no low-latency
     * mode can refund. So it runs where it works.
     */
    public void setGenerating(boolean nowGenerating) {
        synchronized (lock) {
            if (generating != nowGenerating) {
                generating = nowGenerating;
                // Not a forced re-apply. The mode this works out to is compared with the
                // one applied, and when both say off the driver is not told again - it was
                // precisely this call, on every change of generating with Reflex switched
                // off, that reached the driver with a destroyed swapchain.
                applyLocked();
            }
        }
    }

    /**
     * Was told the cadence the present thread schedules against. It must not be.
     * <p>
     * {@code minimumIntervalUs} is not "hold this rhythm", it is the shortest a frame may
     * be - a cap on the frame rate. Feeding it the measured period makes a ratchet: the
     * pacer measures, this declares that measurement a floor, the driver enforces it, and
     * the period can then never get shorter. One slow frame locks the rate down and it
     * never comes back. Measured: engaged at 16.7 ms and settled at 20, eighty rendered
     * frames a second becoming forty-nine, while the latency did improve - because what it
     * had become was a frame rate limiter, and limiting the frame rate through Reflex
     * genuinely does reduce latency. That is a real feature and it is not this one.
     * <p>
     * Kept as a no-op rather than deleted so the mistake is not made again from the same
     * reasoning. If a frame rate cap is ever wanted, it belongs to the player as a number
     * they chose, never to a measurement of what the game is already doing.
     */
    public void setInterval(long periodNanos) {
    }

    /** Re-reads the setting and tells the driver, only when it has actually changed. */
    public void apply() {
        synchronized (lock) {
            applyLocked();
        }
    }

    private void applyLocked() {
        if (swapchain == 0L || closed) {
            return;
        }
        // "always" is the setting that says: pace me even while generating. It exists so
        // the trade can be judged in the configuration someone actually plays in rather
        // than argued about - measured here, both on cost roughly four times as many
        // cancelled frames for a latency win nobody could feel, but that was one machine
        // and one scene.
        String configured = LsfgConfig.lowLatency();
        // Latency mode is declared when a swapchain is created and cannot be changed
        // afterwards, so a chain built for the other setting has to be replaced. Asked by
        // the chain's declaration against the setting, which is exactly what the next
        // creation will decide, so a replacement is never asked for twice.
        if (latencyCapable != !configured.equals("off")) {
            needsSwapchainRebuild = true;
        }
        String mode = generating && !configured.equals("always") ? "off" : configured;
        if (mode.equals(appliedMode)) {
            return;
        }
        appliedMode = mode;
        boolean enabled = !mode.equals("off");
        if (!latencyCapable) {
            // A chain created without latency mode has no latency state to switch, so
            // there is nothing to tell the driver either way: off is already true of it,
            // and on waits for the replacement asked for above.
            return;
        }
        // The interval is handed over only while generating, which is the only time this
        // mod is imposing a cadence of its own for Reflex to agree with. Free-running
        // frames want no floor at all.
        int result = api.setSleepMode(swapchain, enabled, mode.equals("boost"), 0);
        if (result != 0) {
            LSFGMine.LOGGER.warn("Reflex refused the sleep mode: {}", result);
            swapchain = 0L;
            latencyCapable = false;
            return;
        }
        LSFGMine.LOGGER.info("Reflex {}{}", enabled ? mode : "off",
                generating ? " (frame generation is running)" : "");
    }

    /**
     * Whether latency mode has been switched and the swapchain has to be rebuilt for it.
     * Cleared by the asking.
     */
    public boolean consumeSwapchainRebuild() {
        synchronized (lock) {
            boolean wanted = needsSwapchainRebuild;
            needsSwapchainRebuild = false;
            return wanted;
        }
    }

    /** Whether the driver is currently pacing us. */
    public boolean active() {
        synchronized (lock) {
            return activeLocked();
        }
    }

    private boolean activeLocked() {
        return swapchain != 0L && latencyCapable && !closed
                && !appliedMode.equals("off") && !appliedMode.isEmpty();
    }

    /**
     * Opens a rendered frame: takes its id, then sleeps until the driver says to start.
     * <p>
     * Called from Minecraft's render thread before it samples input, which is the whole
     * point - the input that reaches the game is sampled after the wait rather than before
     * it, so it is that much fresher by the time it is drawn.
     *
     * @return the present id for this rendered frame
     */
    public long beginFrame() {
        // The setting is re-read here because this is the one call that happens every
        // rendered frame. Without it a change made in the options screen reached the config
        // file and nothing else: apply() ran only when a swapchain was built or generation
        // started or stopped, so turning Reflex off left the driver in low-latency mode
        // with no way back short of a resize.
        long id;
        long value;
        synchronized (lock) {
            applyLocked();
            id = ++renderedFrames * STRIDE;
            if (!activeLocked()) {
                return id;
            }
            // The sleep does not block here: it asks the driver to signal the semaphore,
            // and the wait is ours. The request is made under the lock, since it names the
            // swapchain; the wait is not, because this is the one call in the whole path
            // that is meant to be slow, and an unbind must never queue behind it.
            value = ++sleepValue;
            if (api.sleep(swapchain, sleepSignal.handle(), value) != 0) {
                return id;
            }
            sleepRequested = value;
        }
        // Timed, because five attempts at this feature have each been a guess. If the
        // rendered rate falls when Reflex is on, either this wait is where the time goes or
        // it is not, and no amount of reasoning about markers settles which.
        long waitedFrom = System.nanoTime();
        boolean signalled = sleepSignal.await(value, 100_000_000L);
        long waited = System.nanoTime() - waitedFrom;
        sleepNanosTotal += waited;
        sleepNanosWorst = Math.max(sleepNanosWorst, waited);
        sleepCount++;
        if (signalled) {
            sleepSignalled = value;
        } else {
            sleepTimeouts++;
        }
        long now = System.nanoTime();
        if (reportAt == 0L) {
            reportAt = now + 1_000_000_000L;
        } else if (now >= reportAt) {
            reportAt = now + 1_000_000_000L;
            if (LsfgConfig.debugMetrics()) {
                LSFGMine.LOGGER.info(
                        "Reflex sleep: {} frames, {} ms average, {} ms worst, {} timed out",
                        sleepCount, sleepNanosTotal / Math.max(1, sleepCount) / 1.0e6,
                        sleepNanosWorst / 1.0e6, sleepTimeouts);
            }
            sleepNanosTotal = 0L;
            sleepNanosWorst = 0L;
            sleepCount = 0;
            sleepTimeouts = 0;
        }
        return id;
    }

    /** Marks a point in the rendered frame's life. Silent when Reflex is off. */
    public void mark(long presentId, int marker) {
        synchronized (lock) {
            if (activeLocked()) {
                api.marker(swapchain, presentId, marker);
            }
        }
    }

    /**
     * The id for one generated frame of the batch that closes at {@code realPresentId}.
     * <p>
     * Below the real frame's id, because a generated frame is shown first and depicts an
     * earlier instant. The stride leaves room for more of them than the multiplier allows.
     */
    public static long generatedId(long realPresentId, int index) {
        return realPresentId - STRIDE + 1L + index;
    }

    /**
     * Final. Render thread, once the present thread has stopped, before the device goes.
     * <p>
     * The swapchain is not told anything: the worker unbinds before it destroys one, so a
     * handle still held here belongs to a chain that is either gone or about to be, and a
     * call against it is the very fault this class was locked against.
     * <p>
     * The semaphore is only destroyed once the driver is known to be done with it. A sleep
     * that timed out may still be signalled later, and destroying a semaphore with a signal
     * outstanding is undefined; one leaked semaphore is not.
     */
    public void close() {
        long pending;
        synchronized (lock) {
            if (closed) {
                return;
            }
            closed = true;
            swapchain = 0L;
            latencyCapable = false;
            pending = sleepRequested > sleepSignalled ? sleepRequested : 0L;
        }
        if (pending != 0L && !sleepSignal.await(pending, 100_000_000L)) {
            LSFGMine.LOGGER.warn(
                    "Reflex's sleep semaphore still has a signal outstanding; leaving it rather "
                            + "than destroying it under the driver");
            return;
        }
        sleepSignal.close();
    }
}
