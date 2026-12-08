Flowgen adds Vulkan-based frame generation to Minecraft on Windows. In-between frames are generated on the GPU from the world before the HUD is drawn, and the hotbar, text, and crosshair are placed back on top of every frame.

It comes with a built-in AI optical-flow model (MCFlow 1.1) and can also use LSFG 3.1. It is client-side only and requires Windows 10 or 11 (x64) with a Vulkan 1.2 GPU (NVIDIA, AMD, or Intel). Linux and macOS are not supported yet.

Frame generation is on by default (2x, MCFlow 1.1). You can toggle it or adjust settings live without restarting in Video Settings. Both genereted and base frame rates show up in F3. Flowgen pauses automatically in menus or when the game is unfocused, turns F11 into borderless fullscreen, and enables NVIDIA Reflex by default.

## Performance and latency

Flowgen multiplies displayed FPS by 2x, 3x, or 4x. Because the GPU computes the extra frames and holds each rendered frame briefly to space them evenly, there is a small trade-off:

- At 2x, base FPS drops roughly 0 to 5% when CPU-bound (vanilla or heavy modpacks without shaders), or 10 to 25% when GPU-bound (heavy shaders near full GPU load). 
- At 2x, added input delay is roughly half a rendered frame plus ~0.5 ms (around 9 ms at 60 base FPS, or 17 ms at 30 base FPS; around 11 to 13 ms at 3x or 4x from 60 FPS). Built-in NVIDIA Reflex removes queued GPU frames to offset part of that delay.

It feels cleanest starting from 45 to 60+ base FPS.

## Models

MCFlow 1.1 (built-in) is the default backend (107,938 parameters). It was trained from scratch on 336 HUD-less Minecraft clips covering biomes, vanilla, shaders, LOD terrain, fast camera turns, and first-person hand motion. It runs as Vulkan 1.2 FP16 compute shaders using live camera rotation and projection matrices plus flow history from the previous frame pair.

Lossless Scaling / LSFG 3.1 (optional) can be selected in settings if you own Lossless Scaling. Flowgen reads the shader resources from your local `Lossless.dll` on disk without loading it as executable code or bundling any Lossless Scaling files. It checks the path set in Flowgen's Config (either the .dll or the Lossless Scaling folder), then `.minecraft/flowgen/Lossless.dll` or the instance root, and finally your Steam libraries.

## Compatibility

Works with Sodium (including Sodium Extra), Iris and shader packs, Distant Horizons, Voxy, most HUD mods, Blur+, and Dynamic FPS.

Not compatible with VulkanMod or OptiFine.

## Issues

Report bugs on the [GitHub issue tracker](https://github.com/Nikenmar/Flowgen/issues) with your Minecraft and NeoForge versions, GPU and driver version, selected backend, mod list, and `logs/latest.log`.
