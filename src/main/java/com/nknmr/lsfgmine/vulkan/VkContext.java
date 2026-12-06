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
import org.lwjgl.PointerBuffer;
import org.lwjgl.vulkan.EXTDebugUtils;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.EXTGlobalPriority;
import org.lwjgl.vulkan.KHRGlobalPriority;
import org.lwjgl.vulkan.VkApplicationInfo;
import org.lwjgl.vulkan.VkCommandPoolCreateInfo;
import org.lwjgl.vulkan.VkDevice;
import org.lwjgl.vulkan.VkDeviceCreateInfo;
import org.lwjgl.vulkan.VkDeviceQueueCreateInfo;
import org.lwjgl.vulkan.VkDeviceQueueGlobalPriorityCreateInfoKHR;
import org.lwjgl.vulkan.VkExtensionProperties;
import org.lwjgl.vulkan.VkInstance;
import org.lwjgl.vulkan.VkInstanceCreateInfo;
import org.lwjgl.vulkan.VkLayerProperties;
import org.lwjgl.vulkan.VkDebugUtilsMessengerCallbackDataEXT;
import org.lwjgl.vulkan.VkDebugUtilsMessengerCreateInfoEXT;
import org.lwjgl.vulkan.VkPhysicalDevice;
import org.lwjgl.vulkan.VkPhysicalDeviceIDProperties;
import org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties;
import org.lwjgl.vulkan.VkPhysicalDeviceFeatures2;
import org.lwjgl.vulkan.VkPhysicalDeviceProperties2;
import org.lwjgl.vulkan.VkPhysicalDeviceVulkan11Features;
import org.lwjgl.vulkan.VkPhysicalDeviceVulkan12Features;
import org.lwjgl.vulkan.VkPipelineCacheCreateInfo;
import org.lwjgl.vulkan.VkQueue;
import org.lwjgl.vulkan.VkQueueFamilyProperties;

import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.lwjgl.vulkan.EXTFullScreenExclusive.VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME;
import static org.lwjgl.vulkan.KHRGetSurfaceCapabilities2.VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME;
import static org.lwjgl.vulkan.KHRPresentId.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR;
import static org.lwjgl.vulkan.KHRSurface.VK_KHR_SURFACE_EXTENSION_NAME;
import static org.lwjgl.vulkan.KHRWin32Surface.VK_KHR_WIN32_SURFACE_EXTENSION_NAME;
import static org.lwjgl.vulkan.KHRExternalMemoryWin32.VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
import static org.lwjgl.vulkan.KHRExternalSemaphoreWin32.VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
import static org.lwjgl.vulkan.KHRSurface.vkGetPhysicalDeviceSurfaceSupportKHR;
import static org.lwjgl.vulkan.KHRSwapchain.VK_KHR_SWAPCHAIN_EXTENSION_NAME;
import static org.lwjgl.vulkan.VK10.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
import static org.lwjgl.vulkan.VK10.VK_QUEUE_GRAPHICS_BIT;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_APPLICATION_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
import static org.lwjgl.vulkan.VK10.VK_TRUE;
import static org.lwjgl.vulkan.VK10.vkCreateCommandPool;
import static org.lwjgl.vulkan.VK10.vkCreateDevice;
import static org.lwjgl.vulkan.VK10.vkCreateInstance;
import static org.lwjgl.vulkan.VK10.vkCreatePipelineCache;
import static org.lwjgl.vulkan.VK10.vkDestroyCommandPool;
import static org.lwjgl.vulkan.VK10.vkDestroyDevice;
import static org.lwjgl.vulkan.VK10.vkDestroyInstance;
import static org.lwjgl.vulkan.VK10.vkDestroyPipelineCache;
import static org.lwjgl.vulkan.VK10.vkEnumerateDeviceExtensionProperties;
import static org.lwjgl.vulkan.VK10.vkEnumerateInstanceExtensionProperties;
import static org.lwjgl.vulkan.VK10.vkEnumerateInstanceLayerProperties;
import static org.lwjgl.vulkan.VK10.vkEnumeratePhysicalDevices;
import static org.lwjgl.vulkan.VK10.vkGetDeviceQueue;
import static org.lwjgl.vulkan.VK10.vkGetPipelineCacheData;
import static org.lwjgl.vulkan.VK10.vkGetPhysicalDeviceMemoryProperties;
import static org.lwjgl.vulkan.VK10.vkGetPhysicalDeviceProperties;
import static org.lwjgl.vulkan.VK10.vkGetPhysicalDeviceQueueFamilyProperties;
import static org.lwjgl.vulkan.VK11.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
import static org.lwjgl.vulkan.VK11.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
import static org.lwjgl.vulkan.VK11.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
import static org.lwjgl.vulkan.VK12.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
import static org.lwjgl.vulkan.VK11.vkGetPhysicalDeviceFeatures2;
import static org.lwjgl.vulkan.VK11.vkGetPhysicalDeviceProperties2;
import static org.lwjgl.vulkan.VK12.VK_API_VERSION_1_2;
import static org.lwjgl.vulkan.VK12.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

/**
 * The Vulkan instance, device and queue the presentation path runs on.
 * <p>
 * The device is not chosen by score but by identity: it must be the same physical GPU
 * OpenGL is rendering on, or the shared image memory the capture path depends on cannot be
 * imported. Vulkan reports a {@code deviceUUID} and so does {@code GL_EXT_memory_object},
 * and the two are directly comparable — see {@link #create(long, byte[])}.
 */
public final class VkContext implements AutoCloseable {
    private static final int API_VERSION = VK_API_VERSION_1_2;
    private static final String MEMORY_BUDGET_EXTENSION = "VK_EXT_memory_budget";

    /**
     * What the driver says the card's local memory is doing, or an empty string.
     * <p>
     * Reported rather than acted on. When the budget is exceeded the operating system moves
     * pages to system memory and everything that reads them slows down without anything
     * failing, which from inside this process is indistinguishable from a scheduling fault -
     * and several hours have gone into scheduling faults that were not there.
     */
    public String memoryReport() {
        long[] heap = memoryUsage();
        if (heap == null) {
            return "";
        }
        return String.format(", card memory %d/%d MB%s",
                heap[0] / (1024L * 1024L), heap[1] / (1024L * 1024L),
                heap[0] > heap[1] ? " OVER BUDGET" : "");
    }

    /** Device-local usage and budget in bytes, or null when the driver will not say. */
    private long[] memoryUsage() {
        if (!memoryBudgetAvailable) {
            return null;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            org.lwjgl.vulkan.VkPhysicalDeviceMemoryBudgetPropertiesEXT budget =
                    org.lwjgl.vulkan.VkPhysicalDeviceMemoryBudgetPropertiesEXT.calloc(stack)
                            .sType(org.lwjgl.vulkan.EXTMemoryBudget
                                    .VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
            org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties2 properties =
                    org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties2.calloc(stack)
                            .sType(org.lwjgl.vulkan.VK11
                                    .VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2)
                            .pNext(budget.address());
            org.lwjgl.vulkan.VK11.vkGetPhysicalDeviceMemoryProperties2(physicalDevice, properties);
            org.lwjgl.vulkan.VkPhysicalDeviceMemoryProperties memory = properties.memoryProperties();
            long usedMb = 0L;
            long budgetMb = 0L;
            for (int heap = 0; heap < memory.memoryHeapCount(); heap++) {
                boolean deviceLocal = (memory.memoryHeaps(heap).flags()
                        & org.lwjgl.vulkan.VK10.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
                if (!deviceLocal) {
                    continue;
                }
                usedMb += budget.heapUsage(heap);
                budgetMb += budget.heapBudget(heap);
            }
            if (budgetMb == 0L) {
                return null;
            }
            return new long[]{usedMb, budgetMb};
        } catch (Throwable ignored) {
            return null;
        }
    }
    private static final String VALIDATION_LAYER = "VK_LAYER_KHRONOS_validation";
    private static final Path PIPELINE_CACHE_FILE = Paths.get("config", "lsfgmine-pipeline.cache");
    private static final long MAX_PIPELINE_CACHE_BYTES = 16L * 1024L * 1024L;

    private final VkInstance instance;
    private final VkPhysicalDevice physicalDevice;
    private final VkDevice device;
    private final VkQueue queue;
    private final VkQueue computeQueue;
    private final int queueFamilyIndex;
    private final long commandPool;
    private final long pipelineCache;
    private final VkPhysicalDeviceMemoryProperties memoryProperties;
    private final String deviceName;
    private final boolean float16;
    private final boolean timelineSemaphores;
    private final boolean memoryBudgetAvailable;
    /** Whether {@code VK_EXT_full_screen_exclusive} is enabled on this device. */
    private final boolean fullScreenExclusiveControl;
    /** Reflex, or null when the driver has no low-latency extension. */
    private final NvLowLatency lowLatency;

    private VkContext(
            VkInstance instance,
            VkPhysicalDevice physicalDevice,
            VkDevice device,
            VkQueue queue,
            VkQueue computeQueue,
            int queueFamilyIndex,
            long commandPool,
            long pipelineCache,
            VkPhysicalDeviceMemoryProperties memoryProperties,
            String deviceName,
            boolean float16,
            boolean timelineSemaphores,
            boolean memoryBudgetAvailable,
            boolean fullScreenExclusiveControl,
            NvLowLatency lowLatency
    ) {
        this.instance = instance;
        this.physicalDevice = physicalDevice;
        this.device = device;
        this.queue = queue;
        this.computeQueue = computeQueue;
        this.queueFamilyIndex = queueFamilyIndex;
        this.commandPool = commandPool;
        this.pipelineCache = pipelineCache;
        this.memoryProperties = memoryProperties;
        this.deviceName = deviceName;
        this.float16 = float16;
        this.timelineSemaphores = timelineSemaphores;
        this.memoryBudgetAvailable = memoryBudgetAvailable;
        this.fullScreenExclusiveControl = fullScreenExclusiveControl;
        this.lowLatency = lowLatency;
    }

    /**
     * Reflex on this device, or null when the driver does not offer it.
     * <p>
     * Absence is ordinary: an AMD or Intel card, or an older NVIDIA driver, simply presents
     * as it always did. Nothing else in the presentation path depends on this being
     * non-null.
     */
    public NvLowLatency lowLatency() {
        return lowLatency;
    }

    /**
     * Builds a device able to present to {@code surface}.
     * <p>
     * The instance is not owned by the returned context: the surface was created from it
     * and has to be destroyed first, so the caller keeps both and tears them down in order.
     *
     * @param surface      surface used to verify the queue family can present
     * @param glDeviceUuid the 16-byte {@code GL_DEVICE_UUID_EXT} of the OpenGL renderer,
     *                     or {@code null} when OpenGL could not report one
     */
    public static VkContext create(VkInstance instance, long surface, byte[] glDeviceUuid) {
        VkPhysicalDevice physicalDevice = selectPhysicalDevice(instance, surface, glDeviceUuid);
        return createDevice(instance, physicalDevice, surface);
    }

    /** Creates the instance the window surface and the device are both built from. */
    public static VkInstance createInstance() {
        Set<String> availableInstance = availableInstanceExtensions();
        try (MemoryStack stack = MemoryStack.stackPush()) {
            // Named directly rather than asked of GLFW. LWJGL's GLFW bindings live in
            // Minecraft's own module, which cannot see the Vulkan bindings this mod brings
            // with it, so anything in GLFW that mentions a Vulkan type is unusable here.
            // These two are what a Win32 surface needs, and this mod is Windows-only.
            List<String> extensions = new ArrayList<>();
            extensions.add(VK_KHR_SURFACE_EXTENSION_NAME);
            extensions.add(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
            // Required by VK_EXT_full_screen_exclusive so swapchains can explicitly opt out
            // of automatic exclusive fullscreen promotion on native-resolution borderless
            // windows.
            if (availableInstance.contains(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)) {
                extensions.add(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
            }

            VkApplicationInfo applicationInfo = VkApplicationInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_APPLICATION_INFO)
                    .pApplicationName(stack.UTF8("LSFGMine"))
                    .applicationVersion(1)
                    .pEngineName(stack.UTF8("LSFGMine"))
                    .engineVersion(1)
                    .apiVersion(API_VERSION);

            boolean validate = LsfgConfig.validation() && hasValidationLayer(stack);
            if (LsfgConfig.validation() && !validate) {
                LSFGMine.LOGGER.warn(
                        "Vulkan validation was asked for but the layer is not installed; "
                                + "install the Vulkan SDK to get it"
                );
            }
            if (validate) {
                extensions.add(EXTDebugUtils.VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            }

            PointerBuffer enabledExtensions = stack.mallocPointer(extensions.size());
            for (String extension : extensions) {
                enabledExtensions.put(stack.UTF8(extension));
            }
            enabledExtensions.flip();

            VkInstanceCreateInfo createInfo = VkInstanceCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO)
                    .pApplicationInfo(applicationInfo)
                    .ppEnabledExtensionNames(enabledExtensions);
            if (validate) {
                createInfo.ppEnabledLayerNames(stack.pointers(stack.UTF8(VALIDATION_LAYER)));
                LSFGMine.LOGGER.info("Vulkan validation layer enabled");
            }

            PointerBuffer pInstance = stack.mallocPointer(1);
            VkUtil.check(vkCreateInstance(createInfo, null, pInstance), "vkCreateInstance");
            VkInstance instance = new VkInstance(pInstance.get(0), createInfo);
            if (validate) {
                attachMessenger(instance);
            }
            return instance;
        }
    }

    private static Set<String> availableInstanceExtensions() {
        int count;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer pCount = stack.mallocInt(1);
            if (vkEnumerateInstanceExtensionProperties((ByteBuffer) null, pCount, null) != 0) {
                return Set.of();
            }
            count = pCount.get(0);
        }
        if (count <= 0) {
            return Set.of();
        }
        VkExtensionProperties.Buffer properties = VkExtensionProperties.malloc(count);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer pCount = stack.ints(count);
            if (vkEnumerateInstanceExtensionProperties((ByteBuffer) null, pCount, properties) != 0) {
                return Set.of();
            }
            Set<String> names = new HashSet<>();
            for (VkExtensionProperties property : properties) {
                names.add(property.extensionNameString());
            }
            return names;
        } finally {
            properties.free();
        }
    }

    private static boolean hasValidationLayer(MemoryStack stack) {
        IntBuffer count = stack.mallocInt(1);
        if (vkEnumerateInstanceLayerProperties(count, null) != 0) {
            return false;
        }
        VkLayerProperties.Buffer layers = VkLayerProperties.malloc(count.get(0), stack);
        if (vkEnumerateInstanceLayerProperties(count, layers) != 0) {
            return false;
        }
        for (VkLayerProperties layer : layers) {
            if (VALIDATION_LAYER.equals(layer.layerNameString())) {
                return true;
            }
        }
        return false;
    }

    /**
     * Routes validation messages into the game log.
     * <p>
     * The messenger is deliberately never destroyed: it lives as long as the instance, and
     * the callback has to outlive every Vulkan call that might complain.
     */
    private static void attachMessenger(VkInstance instance) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDebugUtilsMessengerCreateInfoEXT createInfo = VkDebugUtilsMessengerCreateInfoEXT.calloc(stack)
                    .sType(EXTDebugUtils.VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT)
                    .messageSeverity(
                            EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT
                                    | EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
                    .messageType(
                            EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT
                                    | EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
                                    | EXTDebugUtils.VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT)
                    .pfnUserCallback((severity, types, data, user) -> {
                        VkDebugUtilsMessengerCallbackDataEXT callbackData =
                                VkDebugUtilsMessengerCallbackDataEXT.create(data);
                        LSFGMine.LOGGER.warn("Vulkan validation: {}", callbackData.pMessageString());
                        return 0;
                    });
            LongBuffer pMessenger = stack.mallocLong(1);
            EXTDebugUtils.vkCreateDebugUtilsMessengerEXT(instance, createInfo, null, pMessenger);
        }
    }

    private static VkPhysicalDevice selectPhysicalDevice(
            VkInstance instance,
            long surface,
            byte[] glDeviceUuid
    ) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer count = stack.mallocInt(1);
            VkUtil.check(vkEnumeratePhysicalDevices(instance, count, null), "vkEnumeratePhysicalDevices");
            if (count.get(0) == 0) {
                throw new VkUtil.VulkanException("No Vulkan physical devices are available");
            }
            PointerBuffer handles = stack.mallocPointer(count.get(0));
            VkUtil.check(vkEnumeratePhysicalDevices(instance, count, handles), "vkEnumeratePhysicalDevices");

            VkPhysicalDevice fallback = null;
            for (int i = 0; i < handles.capacity(); i++) {
                VkPhysicalDevice candidate = new VkPhysicalDevice(handles.get(i), instance);
                if (!supportsRequiredExtensions(candidate) || findQueueFamily(candidate, surface) < 0) {
                    continue;
                }
                if (fallback == null) {
                    fallback = candidate;
                }
                if (glDeviceUuid != null && matchesUuid(candidate, glDeviceUuid)) {
                    LSFGMine.LOGGER.info("Vulkan device matched to the OpenGL renderer by UUID: {}",
                            nameOf(candidate));
                    return candidate;
                }
            }

            if (fallback == null) {
                throw new VkUtil.VulkanException(
                        "No Vulkan device supports presentation plus external memory/semaphore sharing"
                );
            }
            // Falling through means either OpenGL would not report a UUID or no Vulkan
            // device claimed it. On a single-GPU machine that is harmless; on a hybrid one
            // the import below will fail loudly rather than render garbage.
            LSFGMine.LOGGER.warn(
                    "Could not match a Vulkan device to the OpenGL renderer by UUID; using {}",
                    nameOf(fallback)
            );
            return fallback;
        }
    }

    private static boolean matchesUuid(VkPhysicalDevice physicalDevice, byte[] glDeviceUuid) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPhysicalDeviceIDProperties idProperties = VkPhysicalDeviceIDProperties.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES);
            VkPhysicalDeviceProperties2 properties = VkPhysicalDeviceProperties2.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2)
                    .pNext(idProperties);
            vkGetPhysicalDeviceProperties2(physicalDevice, properties);

            ByteBuffer uuid = idProperties.deviceUUID();
            if (uuid.remaining() != glDeviceUuid.length) {
                return false;
            }
            for (int i = 0; i < glDeviceUuid.length; i++) {
                if (uuid.get(i) != glDeviceUuid[i]) {
                    return false;
                }
            }
            return true;
        }
    }

    private static boolean supportsRequiredExtensions(VkPhysicalDevice physicalDevice) {
        return availableExtensions(physicalDevice).containsAll(requiredDeviceExtensions());
    }

    private static List<String> requiredDeviceExtensions() {
        List<String> extensions = new ArrayList<>();
        extensions.add(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        extensions.add(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
        extensions.add(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
        return extensions;
    }

    private static Set<String> availableExtensions(VkPhysicalDevice physicalDevice) {
        int count;
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer pCount = stack.mallocInt(1);
            VkUtil.check(
                    vkEnumerateDeviceExtensionProperties(physicalDevice, (ByteBuffer) null, pCount, null),
                    "vkEnumerateDeviceExtensionProperties"
            );
            count = pCount.get(0);
        }

        // Deliberately off the stack. A current driver reports enough extensions that this
        // array alone rivals LWJGL's entire 64 KB per-thread stack, and a heap allocation
        // costs one free() rather than a hard limit.
        VkExtensionProperties.Buffer properties = VkExtensionProperties.malloc(count);
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer pCount = stack.ints(count);
            VkUtil.check(
                    vkEnumerateDeviceExtensionProperties(physicalDevice, (ByteBuffer) null, pCount, properties),
                    "vkEnumerateDeviceExtensionProperties"
            );
            Set<String> names = new HashSet<>();
            for (VkExtensionProperties property : properties) {
                names.add(property.extensionNameString());
            }
            return names;
        } finally {
            properties.free();
        }
    }

    private static int findQueueFamily(VkPhysicalDevice physicalDevice, long surface) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer count = stack.mallocInt(1);
            vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, count, null);
            VkQueueFamilyProperties.Buffer families =
                    VkQueueFamilyProperties.malloc(count.get(0), stack);
            vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, count, families);

            IntBuffer supported = stack.mallocInt(1);
            for (int i = 0; i < families.capacity(); i++) {
                if ((families.get(i).queueFlags() & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    continue;
                }
                VkUtil.check(
                        vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, i, surface, supported),
                        "vkGetPhysicalDeviceSurfaceSupportKHR"
                );
                if (supported.get(0) == VK_TRUE) {
                    return i;
                }
            }
            return -1;
        }
    }

    private static int queueFamilyQueueCount(VkPhysicalDevice physicalDevice, int familyIndex) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            IntBuffer count = stack.mallocInt(1);
            vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, count, null);
            VkQueueFamilyProperties.Buffer families =
                    VkQueueFamilyProperties.malloc(count.get(0), stack);
            vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, count, families);
            return familyIndex >= 0 && familyIndex < families.capacity()
                    ? families.get(familyIndex).queueCount()
                    : 1;
        }
    }

    private static VkContext createDevice(
            VkInstance instance,
            VkPhysicalDevice physicalDevice,
            long surface
    ) {
        int queueFamilyIndex = findQueueFamily(physicalDevice, surface);
        if (queueFamilyIndex < 0) {
            throw new VkUtil.VulkanException("Selected Vulkan device cannot present to the window surface");
        }
        // Request a second queue in the same family when available so compute (frame-gen graph +
        // OpenGL semaphore waits) runs on its own submission stream without blocking present
        // blits on queue 0, while avoiding cross-family CONCURRENT image sharing overhead.
        //
        // Both queues MUST share priority 1.0f: NVIDIA GPUs report discreteQueuePriorities = 2,
        // so passing 0.5f drops computeQueue into the LOW hardware priority bucket where a 100%-GPU
        // OpenGL shader pack (Iris + Distant Horizons) starves compute dispatches by 10-13x.
        // When VK_KHR_global_priority / VK_EXT_global_priority is available, also ask for global
        // HIGH priority with automatic fallback if the OS refuses HIGH without elevated privileges.
        boolean dedicatedComputeQueue = queueFamilyQueueCount(physicalDevice, queueFamilyIndex) >= 2;

        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkDeviceQueueCreateInfo.Buffer queueCreateInfo = VkDeviceQueueCreateInfo.calloc(1, stack);
            queueCreateInfo.get(0)
                    .sType(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO)
                    .queueFamilyIndex(queueFamilyIndex)
                    .pQueuePriorities(dedicatedComputeQueue
                            ? stack.floats(1.0f, 1.0f)
                            : stack.floats(1.0f));

            List<String> required = new ArrayList<>(requiredDeviceExtensions());
            // Reflex, and the present ids it needs to tell one frame from another. Both are
            // wanted rather than required: a device without them presents exactly as it did
            // before and simply has no low-latency mode. Asking for an extension the driver
            // does not advertise fails device creation outright, so they are added only
            // when they are there.
            Set<String> present = availableExtensions(physicalDevice);
            boolean lowLatency = present.contains(NvLowLatency.EXTENSION_NAME)
                    && present.contains(NvLowLatency.PRESENT_ID_EXTENSION_NAME);
            if (lowLatency) {
                required.add(NvLowLatency.EXTENSION_NAME);
                required.add(NvLowLatency.PRESENT_ID_EXTENSION_NAME);
            }
            // What the driver thinks of the card's memory, which is the one thing this mod
            // has never been able to see. A shader pack fills most of a twelve gigabyte
            // card on its own, and when the total goes over, Windows starts moving pages to
            // system memory: nothing fails, nothing leaks, and every shader that touches an
            // evicted page runs several times slower. That is indistinguishable from the
            // inside - which is why a plain buffer-to-image copy measured 0.73 ms healthy
            // and 8.52 ms during a collapse, a figure no scheduling fault can produce.
            // Optional, like the rest: a driver without it simply reports nothing.
            boolean budget = present.contains(MEMORY_BUDGET_EXTENSION);
            if (budget) {
                required.add(MEMORY_BUDGET_EXTENSION);
            }
            // Lets swapchains request VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT so a borderless
            // window sized to the exact monitor extent stays in Independent Flip / DWM instead
            // of being silently promoted into Exclusive Fullscreen (which cuts VRAM budget on
            // Windows and breaks Alt-Tab / PiP overlays).
            boolean fullScreenExclusiveControl =
                    instance.getCapabilities().VK_KHR_get_surface_capabilities2
                            && present.contains(VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME);
            if (fullScreenExclusiveControl) {
                required.add(VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME);
            }
            String globalPriorityExt = null;
            if (present.contains(KHRGlobalPriority.VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME)) {
                globalPriorityExt = KHRGlobalPriority.VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
            } else if (present.contains(EXTGlobalPriority.VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME)) {
                globalPriorityExt = EXTGlobalPriority.VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
            }
            if (globalPriorityExt != null) {
                required.add(globalPriorityExt);
            }
            PointerBuffer extensionNames = stack.mallocPointer(required.size());
            for (String extension : required) {
                extensionNames.put(stack.UTF8(extension));
            }
            extensionNames.flip();

            // Half precision is asked for because the frame generation passes ship in two
            // builds and the fp16 one is the faster path. It is requested only where the
            // device offers it; the full-precision passes are the fallback, not an error.
            VkPhysicalDeviceVulkan12Features features12 = VkPhysicalDeviceVulkan12Features.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
            VkPhysicalDeviceVulkan11Features features11 = VkPhysicalDeviceVulkan11Features.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES)
                    .pNext(features12.address());
            // VkPhysicalDevicePresentIdFeaturesKHR. Laid out by hand for the same reason
            // the extension itself is: sType, pNext, then one VkBool32. Chained only when
            // the extension is there, because a driver that does not know the structure
            // type is entitled to reject the whole chain.
            long presentIdFeatures = 0L;
            if (lowLatency) {
                presentIdFeatures = stack.ncalloc(8, 1, 24);
                MemoryUtil.memPutInt(presentIdFeatures, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR);
                MemoryUtil.memPutAddress(presentIdFeatures + 8, features11.address());
                MemoryUtil.memPutInt(presentIdFeatures + 16, 1);
            }
            VkPhysicalDeviceFeatures2 features = VkPhysicalDeviceFeatures2.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
                    .pNext(presentIdFeatures != 0L ? presentIdFeatures : features11.address());
            vkGetPhysicalDeviceFeatures2(physicalDevice, features);

            // Half-precision arithmetic is useless without somewhere to keep the values,
            // so both halves are required before the fp16 passes are considered available.
            boolean float16 = features12.shaderFloat16()
                    && features11.storageBuffer16BitAccess()
                    && features11.uniformAndStorageBuffer16BitAccess();
            features12.shaderFloat16(float16);
            features11.storageBuffer16BitAccess(float16);
            features11.uniformAndStorageBuffer16BitAccess(float16);

            // The query chain is reused as the device-create chain, which accidentally
            // enables every reported feature today. State this dependency explicitly so
            // narrowing feature enablement later cannot silently remove frame pacing.
            boolean timelineSemaphores = features12.timelineSemaphore();
            features12.timelineSemaphore(timelineSemaphores);
            if (!timelineSemaphores) {
                LSFGMine.LOGGER.warn(
                        "Vulkan device {} does not report timeline semaphore support; "
                                + "frame pacing will be unavailable",
                        nameOf(physicalDevice)
                );
            }

            VkDeviceQueueGlobalPriorityCreateInfoKHR globalPriorityInfo = null;
            if (globalPriorityExt != null) {
                globalPriorityInfo = VkDeviceQueueGlobalPriorityCreateInfoKHR.calloc(stack)
                        .sType(KHRGlobalPriority.VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR)
                        .globalPriority(EXTGlobalPriority.VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR);
                queueCreateInfo.get(0).pNext(globalPriorityInfo.address());
            }

            VkDeviceCreateInfo createInfo = VkDeviceCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO)
                    .pNext(features.address())
                    .pQueueCreateInfos(queueCreateInfo)
                    .ppEnabledExtensionNames(extensionNames);

            PointerBuffer pDevice = stack.mallocPointer(1);
            String globalPriorityLabel = globalPriorityInfo != null ? "HIGH" : "default";
            int createResult = vkCreateDevice(physicalDevice, createInfo, null, pDevice);
            if (createResult != 0 && globalPriorityInfo != null
                    && (createResult == KHRGlobalPriority.VK_ERROR_NOT_PERMITTED_KHR
                            || createResult == org.lwjgl.vulkan.VK10.VK_ERROR_INITIALIZATION_FAILED)) {
                queueCreateInfo.get(0).pNext(0L);
                globalPriorityLabel = "default (HIGH denied: " + createResult + ")";
                createResult = vkCreateDevice(physicalDevice, createInfo, null, pDevice);
            }
            VkUtil.check(createResult, "vkCreateDevice");
            LSFGMine.LOGGER.info(
                    "Vulkan queues ready: family={}, dedicatedCompute={}, priority=1.0, globalPriority={}",
                    queueFamilyIndex, dedicatedComputeQueue, globalPriorityLabel);
            VkDevice device = new VkDevice(pDevice.get(0), physicalDevice, createInfo, API_VERSION);

            PointerBuffer pQueue = stack.mallocPointer(1);
            vkGetDeviceQueue(device, queueFamilyIndex, 0, pQueue);
            VkQueue queue = new VkQueue(pQueue.get(0), device);
            VkQueue computeQueue = queue;
            if (dedicatedComputeQueue) {
                vkGetDeviceQueue(device, queueFamilyIndex, 1, pQueue);
                computeQueue = new VkQueue(pQueue.get(0), device);
            }

            VkCommandPoolCreateInfo poolCreateInfo = VkCommandPoolCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO)
                    .flags(VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT)
                    .queueFamilyIndex(queueFamilyIndex);
            LongBuffer pPool = stack.mallocLong(1);
            VkUtil.check(vkCreateCommandPool(device, poolCreateInfo, null, pPool), "vkCreateCommandPool");

            long pipelineCache = createPipelineCache(device, stack);

            // Memory properties are queried once and kept: they are immutable for the
            // lifetime of the physical device and every image allocation needs them.
            VkPhysicalDeviceMemoryProperties memoryProperties =
                    VkPhysicalDeviceMemoryProperties.calloc();
            vkGetPhysicalDeviceMemoryProperties(physicalDevice, memoryProperties);

            return new VkContext(
                    instance,
                    physicalDevice,
                    device,
                    queue,
                    computeQueue,
                    queueFamilyIndex,
                    pPool.get(0),
                    pipelineCache,
                    memoryProperties,
                    nameOf(physicalDevice),
                    float16,
                    timelineSemaphores,
                    budget,
                    fullScreenExclusiveControl,
                    lowLatency ? NvLowLatency.create(device) : null
            );
        }
    }

    private static long createPipelineCache(VkDevice device, MemoryStack stack) {
        ByteBuffer initialData = null;
        try {
            if (Files.isRegularFile(PIPELINE_CACHE_FILE)) {
                long size = Files.size(PIPELINE_CACHE_FILE);
                if (size > 0L && size <= MAX_PIPELINE_CACHE_BYTES) {
                    byte[] bytes = Files.readAllBytes(PIPELINE_CACHE_FILE);
                    initialData = MemoryUtil.memAlloc(bytes.length);
                    initialData.put(bytes).flip();
                }
            }
        } catch (Throwable ignored) {
            if (initialData != null) {
                MemoryUtil.memFree(initialData);
                initialData = null;
            }
        }
        try {
            VkPipelineCacheCreateInfo cacheInfo = VkPipelineCacheCreateInfo.calloc(stack)
                    .sType(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
            if (initialData != null) {
                cacheInfo.pInitialData(initialData);
            }
            LongBuffer pCache = stack.mallocLong(1);
            int result = vkCreatePipelineCache(device, cacheInfo, null, pCache);
            if (result != 0) {
                LSFGMine.LOGGER.warn("Could not create Vulkan pipeline cache ({}); continuing without cache", result);
                return 0L;
            }
            return pCache.get(0);
        } finally {
            if (initialData != null) {
                MemoryUtil.memFree(initialData);
            }
        }
    }

    private void savePipelineCache() {
        if (pipelineCache == 0L) {
            return;
        }
        try (MemoryStack stack = MemoryStack.stackPush()) {
            PointerBuffer pSize = stack.mallocPointer(1);
            if (vkGetPipelineCacheData(device, pipelineCache, pSize, null) != 0) {
                return;
            }
            long size = pSize.get(0);
            if (size <= 0L || size > MAX_PIPELINE_CACHE_BYTES) {
                return;
            }
            ByteBuffer data = MemoryUtil.memAlloc((int) size);
            try {
                if (vkGetPipelineCacheData(device, pipelineCache, pSize, data) != 0) {
                    return;
                }
                int written = (int) Math.min(size, pSize.get(0));
                byte[] bytes = new byte[written];
                data.limit(written);
                data.get(bytes);
                Path parent = PIPELINE_CACHE_FILE.getParent();
                if (parent != null) {
                    Files.createDirectories(parent);
                }
                Files.write(PIPELINE_CACHE_FILE, bytes);
            } finally {
                MemoryUtil.memFree(data);
            }
        } catch (Throwable ignored) {
            // Failing to persist the cache only costs a few milliseconds on the next launch.
        }
    }

    private static String nameOf(VkPhysicalDevice physicalDevice) {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPhysicalDeviceProperties properties = VkPhysicalDeviceProperties.malloc(stack);
            vkGetPhysicalDeviceProperties(physicalDevice, properties);
            return properties.deviceNameString();
        }
    }

    /**
     * Nanoseconds per tick of the device's timestamp counter, or zero if it has none.
     * <p>
     * A timestamp query counts device ticks, and the tick is not a nanosecond on any real
     * hardware. Without this the numbers are a ratio and not a duration.
     */
    public double timestampPeriodNanos() {
        try (MemoryStack stack = MemoryStack.stackPush()) {
            VkPhysicalDeviceProperties properties = VkPhysicalDeviceProperties.malloc(stack);
            vkGetPhysicalDeviceProperties(physicalDevice, properties);
            return properties.limits().timestampComputeAndGraphics()
                    ? properties.limits().timestampPeriod() : 0.0d;
        }
    }

    public VkInstance instance() {
        return instance;
    }

    public VkPhysicalDevice physicalDevice() {
        return physicalDevice;
    }

    public VkDevice device() {
        return device;
    }

    public VkQueue queue() {
        return queue;
    }

    /**
     * Secondary queue in the same family for compute/interop work, or {@link #queue()} when the
     * family only exposes one queue. Lets compute overlap with present blits on {@link #queue()}.
     */
    public VkQueue computeQueue() {
        return computeQueue;
    }

    /** Whether {@link #computeQueue()} is an independent queue from {@link #queue()}. */
    public boolean hasDedicatedComputeQueue() {
        return computeQueue != queue;
    }

    public int queueFamilyIndex() {
        return queueFamilyIndex;
    }

    public long commandPool() {
        return commandPool;
    }

    /** Device pipeline cache (or 0 when unavailable), shared across all compute pipelines. */
    public long pipelineCache() {
        return pipelineCache;
    }

    public VkPhysicalDeviceMemoryProperties memoryProperties() {
        return memoryProperties;
    }

    public String deviceName() {
        return deviceName;
    }

    /** Whether half-precision shader arithmetic and 16-bit storage were enabled. */
    public boolean float16() {
        return float16;
    }

    /** Whether timeline semaphores were reported and enabled for this device. */
    public boolean timelineSemaphores() {
        return timelineSemaphores;
    }

    /** Whether {@code VK_EXT_full_screen_exclusive} was enabled for swapchain FSE control. */
    public boolean fullScreenExclusiveControl() {
        return fullScreenExclusiveControl;
    }

    /** Destroys the device; the instance belongs to the caller. */
    @Override
    public void close() {
        savePipelineCache();
        if (pipelineCache != 0L) {
            vkDestroyPipelineCache(device, pipelineCache, null);
        }
        vkDestroyCommandPool(device, commandPool, null);
        vkDestroyDevice(device, null);
        memoryProperties.free();
    }

    /** Destroys an instance created by {@link #createInstance()}. */
    public static void destroyInstance(VkInstance instance) {
        vkDestroyInstance(instance, null);
    }
}
