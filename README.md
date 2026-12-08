<p align="center">
  <img src="src/main/resources/assets/flowgen/textures/gui/icon.png" alt="Flowgen" width="128" />
</p>

<h1 align="center">Flowgen</h1>

<p align="center">
  <img src="https://img.shields.io/static/v1?label=Minecraft&message=1.21.1&color=2466f5&labelColor=11224a&style=flat-square" alt="Minecraft 1.21.1" />
  <img src="https://img.shields.io/static/v1?label=NeoForge&message=21.1%2B&color=2466f5&labelColor=11224a&style=flat-square" alt="NeoForge 21.1+" />
  <img src="https://img.shields.io/static/v1?label=Windows&message=10%20%7C%2011%20x64&color=2466f5&labelColor=11224a&style=flat-square" alt="Windows 10 | 11 x64" />
  <a href="LICENSE"><img src="https://img.shields.io/static/v1?label=license&message=GPL-3.0&color=2466f5&labelColor=11224a&style=flat-square" alt="License GPL-3.0" /></a>
</p>

Flowgen is an in-engine frame generation mod for Minecraft 1.21.1 on NeoForge (Vulkan). It generates intermediate frames directly from the game's HUD-less world framebuffer and composites the real HUD on top.

The mod works out of the box with its built-in neural model, MCFlow 1.1, and also supports Lossless Scaling (LSFG 3.1) if you already own it.

## How it works

Minecraft keeps rendering normally in OpenGL. When frame generation is enabled, Flowgen captures the world right before the HUD is drawn, records an exact mask of the UI (including the inverted vanilla crosshair), and hands both directly to Vulkan on the GPU without copying frames through system RAM.

A dedicated background thread runs the Vulkan interpolation shaders, puts the real HUD cleanly back over every generated frame, and presents evenly paced frames straight to Minecraft's window.

Generation pauses automatically when a menu is open, the game is paused, or the window is minimized or unfocused, and frees its interpolation buffers after 10 seconds of idle time. Flowgen also includes native borderless fullscreen on F11 (keeping full VRAM budget, Alt-Tab, and G-Sync working) and NVIDIA Reflex enabled by default to cut input lag.

In exchange for roughly 0 to 5% base FPS when CPU-bound (10 to 25% with heavy shaders) and 6 to 17 ms of input lag (around 9 ms at 60 FPS, offset by built-in NVIDIA Reflex), you get 2x the frame rate on screen (up to 4x). Works best from 45 to 60+ base FPS.

## Models

Flowgen ships with two selectable backends. You can switch between `mcflow` and `lsfg` live in settings without restarting the game.

### MCFlow 1.1 (built-in)

MCFlow 1.1 is the default backend. It is a compact AI optical-flow frame-interpolation model (`107,938` parameters, `221 KiB` FP16 `.mcfw` weights bundled in the JAR) written and trained from scratch for Minecraft and native Vulkan 1.2 compute shaders. It uses live camera rotation and projection matrices from the engine plus temporal flow history from the previous frame pair, and runs without external DLLs or separate ML runtimes.

### Lossless Scaling / LSFG 3.1 (optional)

Flowgen can also run LSFG 3.1 using your own legitimately owned copy of Lossless Scaling. 

Flowgen does not load `Lossless.dll` into the JVM process or capture the Minecraft window from outside. It parses the PE32+ `RT_RCDATA` resource table directly from `Lossless.dll` on disk. The 49 LSFG passes (across standard and performance variants in FP16 and FP32) are already stored there as SPIR-V bytecode, so Flowgen passes them directly to Vulkan with no shader translation. It then wires the 7-level mip pyramid and compute graph (ported from the GPL-3.0 release of `lsfg-vk`), runs interpolation on the HUD-less world frames, and composites Minecraft's HUD on top in Flowgen's own final pass.

When the LSFG backend is selected, Flowgen looks for `Lossless.dll` in this order:

1. The path set in `Mods > Flowgen > Config` (or `lossless_dll_path` in `config/flowgen.properties`). Both the `.dll` file path and the `Lossless Scaling` folder path work, with or without quotes.
2. `.minecraft/flowgen/Lossless.dll` or `Lossless.dll` in the instance root.
3. `C:\Program Files (x86)\Steam\steamapps\common\Lossless Scaling\Lossless.dll`, `*:\SteamLibrary\steamapps\common\Lossless Scaling\Lossless.dll`, and every Steam library listed in `libraryfolders.vdf`.

## MCFlow 1.1 in detail

### Architecture

The network has `107,938` parameters stored in a `221 KiB` FP16 `.mcfw` file (`mcflow_base_v1.mcfw`), with no ONNX, TensorRT, or PyTorch dependency at runtime. Every feature channel width is aligned to 4 (`RGBA16F`), and the full graph runs in 26 specialized GLSL 460 compute passes compiled to SPIR-V at startup via bundled Shaderc. Neural feature convolutions run in native `f16vec4` arithmetic with 2x1 horizontal coarsening and register-resident accumulators, while UV coordinates, homographies, L2 norms, and optical flows stay in FP32.

1. `SharedEncoder`: builds a 5-level feature pyramid (1/2 to 1/32 of the flow resolution) cached in a 2-slot parity ring, so each real frame is encoded once and reused on the next frame pair.
2. `PairFlowDecoder`: computes coarse-to-fine bidirectional local cost volumes (`0->1` and `1->0`) dispatched in lockstep waves from level 5 down to level 1. The search starts from an analytical camera-rotation homography prior built from Minecraft's live projection and camera rotation matrices, combined with temporal residual flow history from the previous pair.
3. `PerTimeRefiner`: for each intermediate timestep `t` in `(0, 1)`, runs atomic-free single-step flow reversal, estimates forward-backward occlusion consistency, and applies a small ResConv refinement block that outputs bidirectional flows, an occlusion mask, and a color residual RGB. All generated frames execute in 6 lockstep waves regardless of the multiplier.
4. `FullResSynthesizer`: runs no convolutions at native resolution. It bilinearly upsamples the flow, occlusion mask, and RGB, warps both full-resolution world frames, and composites the real HUD alpha in a single pass.

### Training and dataset

MCFlow 1.1 was trained from random initialization on a custom 336-clip HUD-less Minecraft dataset (266 training clips, 70 validation clips, roughly 429,000 triplets) captured directly from the engine together with exact per-frame camera rotation and projection matrices. The clips cover varied biomes, vanilla rendering, shader packs, LOD chunks views, fast camera flicks, and first-person hand motion.

Training ran in two stages: 40,000 base steps using Charbonnier, multi-scale Laplacian pyramid, Sobel edge, and edge-aware flow smoothness losses (with prior and history dropout so the network handles sudden camera cuts), followed by 10,000 v1.1 fine-tuning steps weighted toward fast camera flicks up to 45 degrees, LOD chunks terrain, and first-person hand crops. Across the full validation set, it reaches 32.63 dB PSNR and 0.8780 SSIM, with 31.09 dB PSNR in the first-person hand region.

## Requirements

- Windows 10 or 11 (x64)
- NVIDIA, AMD, or Intel GPU with Vulkan 1.2 (including timeline semaphores) 
- Minecraft 1.21.1 with NeoForge 21.1+
- Optional (for the LSFG 3.1 backend): a legitimately owned copy of Lossless Scaling

## Building

```bash
./gradlew test jar       # builds build/libs/flowgen-neoforge-1.21.1-1.0.0-rc.1.jar
./gradlew runClient      # launches the dev client
```

Everything builds on Java 21 with LWJGL Vulkan bindings.

## License and credits

Flowgen and MCFlow 1.1 (architecture, Vulkan FP16 compute shaders, training pipeline, dataset, and bundled weights `mcflow_base_v1.mcfw`) are licensed under the GNU General Public License v3.0 or later. See [LICENSE](LICENSE).

MCFlow 1.1 is original work by nikenmar, implemented and trained from scratch without third-party code or pretrained checkpoints. Its design combines ideas from FastFlowNet (CDDC local cost volume and shared pyramid), PWC-Net (coarse-to-fine feature warping), IFRNet (residual RGB synthesis), and RIFE (bidirectional occlusion blending and Laplacian pyramid loss) with a Minecraft camera-rotation homography prior and temporal residual flow history.

The optional LSFG 3.1 shader extraction layout, descriptor tables, and Vulkan compute graph wiring are ported from the GPL-3.0 release of `lsfg-vk` by PancakeTAS.

Bundled third-party runtime libraries (full texts in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt)):

- LWJGL 3 (`lwjgl-vulkan`, `lwjgl-shaderc`): BSD-3-Clause
- Google Shaderc (`shaderc.dll`): Apache-2.0

Lossless Scaling is proprietary third-party software. Flowgen is not affiliated with or endorsed by its developer and does not bundle or redistribute any Lossless Scaling files.