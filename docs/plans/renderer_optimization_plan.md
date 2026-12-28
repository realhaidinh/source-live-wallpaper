# Renderer & GPU Performance Optimization Plan

File paths and measurements below refer to each optimization's original baseline.
The renderer, Vulkan RHI, and simulation now span multiple translation units; see
the [project structure guide](../project_structure.md#source-ownership) to locate
the current implementation.

**Target Hardware Baseline:** AMD Radeon 780M iGPU (RDNA3, shared DDR5/LPDDR5 bandwidth), Windows 11, Vulkan 1.3  
**Baseline Release Measurements (`--bench 60`, 1920×1080 High, 4x MSAA):**
- `background01`: **2.469 ms GPU** (`p1_opq=1.466`, `p1_sky=0.710`, `p3_tone=0.279`), **0.199 ms CPU**, 697 draws (~405 FPS ceiling)
- `background05`: **2.636 ms GPU** (`p1_opq=1.867`, `p1_sky=0.464`, `p3_tone=0.285`), **0.114 ms CPU**, 332 draws (~380 FPS ceiling)
- `background02`: **3.749 ms GPU** (`refl=0.280`, `p1_opq=1.582`, `p1_sky=0.592`, `p2_water_trans=0.970`, `p3_tone=0.309`), **0.305 ms CPU**, 602 draws (~265 FPS ceiling)
- `background02` (1440p SSAA + 4x MSAA → 1080p): **5.116 ms GPU**, **0.287 ms CPU** (~195 FPS ceiling)

**Goal:** Reduce `1080p High` GPU frame time by **30–45%** (`background02`: 3.75 ms → **2.2–2.5 ms**, `background01`: 2.47 ms → **1.5–1.8 ms**) with **zero visual regression**, and optionally unlock a **1.0–1.5 ms (~650–1,000 FPS ceiling)** near-High tier via lightweight post-process AA.

**Hard Verification Gate (Every Phase):**
1. Both `win-msvc-debug` and `win-msvc-release` build warning-free (`/W4`) and pass `ctest` 100%.
2. `VK_LAYER_VALIDATE_SYNC=1` produces **0 `[ERR]`** messages on `background01`, `background02` (`--test-graphics-switch`), and `--preview-model`.
3. Visual screenshot diff against baseline confirms parity (no geometry cracks, UV drift, shading shifts, or water artifacts).
4. Release `--bench 60` recorded before and after every phase on `background01`, `background02`, and `background05` — **keep only changes that show a measurable win**.

---

## Phase 1: Water Batch Merging & Pass B Scissor Bounds *(Highest ROI, Lowest Risk)*

**Problem:** On `background02`, BSP face splitting produces **82 separate static water draws** for one continuous river plane, and Pass B1/B2/B3 renders across the entire 1920×1080 4x MSAA color/depth targets (`0.970 ms`, 26% of frame) even when water only covers the bottom half of the viewport.

**Files:**
- `libs/renderer/src/world_renderer.cpp`

**Changes:**
1. **Merge static coplanar water batches at GPU upload time** (zero `SLWC` disk-cache changes):
   - In `WorldRenderer::upload_scene()`, group static water batches by `(material_index, is_3d_skybox, env_cubemap_bindless, quantized water_plane_z)` and coalesce their index ranges into a single contiguous index buffer run with unioned `bounds_min`/`bounds_max` and `cluster = -1` (or bitset/multi-cluster).
   - Collapses 82 water draws on `background02` down to **1–3 draws**.
2. **Tight screen-space `renderArea` / scissor rect for Pass B1/B2/B3:**
   - Project the 8 corners of each visible water + post-water translucent/sprite AABB into screen pixels to compute a conservative clamped `VkRect2D pass_b_area` (aligned to 16×16 tiles).
   - Use `pass_b_area` as `VkRenderingInfo::renderArea` and `vkCmdSetScissor` for Pass B1, B2, and B3 (fallback to full `(rw, rh)` when any AABB crosses `z_near` or covers >85% of screen).
   - Allows RDNA3 DCC/HiZ to skip untouched upper-half sky/building tiles during Pass B.
3. **Eliminate redundant `hdr_msaa` resolve when `WaterDetail == ReflectWorld/ReflectAll` at 2x/4x:**
   - Benchmark whether scissoring alone achieves target savings vs. a `Pass B` single-resolve path (resolving Pass A once to `hdr_resolve`, copying to `hdr_refract`, and rendering water at 1x on `hdr_resolve`—only adopt if visual comparison on shoreline reeds/cattails passes).

**Expected Gain:** `-0.25 to -0.45 ms` GPU on `background02` (`p2_water_trans`: 0.97 ms → ~0.55–0.70 ms).

---

## Phase 2: Per-Frame Ring Buffers + Multi-Draw Indirect (`vkCmdDrawIndexedIndirect`)

**Problem:** Every frame currently issues **600–700 individual `vkCmdPushConstants` (128 B each, ~74–89 KiB/frame) + `vkCmdDrawIndexed` calls**, plus synchronous `vkCmdUpdateBuffer` calls with cross-frame WAR barriers on single-buffered `FrameGlobals`, `Lights`, `WaterMaterials`, and `BoneMatrices` buffers.

**Files:**
- `libs/rhi/interface/include/slw/rhi/types.hpp`
- `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`
- `libs/rhi/vulkan/src/vk_device.cpp`
- `shaders/common/types.hlsli`, `shaders/world.hlsl`, `shaders/prop.hlsl`
- `libs/renderer/src/world_renderer.cpp`

**Changes:**
1. **Enable Vulkan Indirect Draw features in `VkDeviceContext::initialize()`:**
   - Query & enable `VkPhysicalDeviceFeatures::multiDrawIndirect`, `drawIndirectFirstInstance`, and `VkPhysicalDeviceVulkan11Features::shaderDrawParameters` when supported; expose `supports_multi_draw_indirect() const noexcept` with clean fallback to the existing direct-draw loop.
2. **Double-buffered (`k_frames_in_flight = 2`) host-visible persistently mapped per-frame buffers:**
   - Replace `vkCmdUpdateBuffer` + cross-frame WAR barriers for `FrameGlobals`, `GpuLightData`, `WaterMaterialData`, and `BoneMatrices` with per-frame-slot persistently mapped `HOST_VISIBLE | HOST_COHERENT` buffers (or ReBAR `DEVICE_LOCAL | HOST_VISIBLE` when available on Radeon 780M!), eliminating transfer-stage pipeline bubbles between frames.
3. **Per-draw SSBO + `vkCmdDrawIndexedIndirect` for World & Static/Dynamic Props:**
   - Store per-draw payloads (`WorldDrawData` / `PropDrawData` — material indices, flags, tint, scroll, light entry, model pos/quat, bone offset) in a per-frame mapped SSBO, indexed in VS/PS via `SV_InstanceID` (populated from `VkDrawIndexedIndirectCommand::firstInstance`).
   - Push constants shrink to just `float4x4 viewProj` (64 bytes, pushed once per pass/skybox instead of 600 times!).
   - Sort visible draws by pipeline variant, write `VkDrawIndexedIndirectCommand[]`, and emit **1 `vkCmdDrawIndexedIndirect` call per pipeline** (~8–14 total draw calls per frame instead of 600–700).

**Expected Gain:** `-0.20 to -0.50 ms` GPU on `p1_opq`, **3–4× lower CPU record time** (`0.30 ms` → `~0.08 ms`), and elimination of inline `vkCmdUpdateBuffer` transfer barriers.

---

## Phase 3: GPU Vertex Compression at Upload Time

**Problem:** `WorldVertex` (64 B), `PropVertex` (44 B), and `SkinnedVertex` (64 B) store uncompressed fp32 normals, tangents, UVs, and weights, doubling vertex fetch bandwidth during `p1_opq`, `p1_sky`, and `refl`. Moreover, `world.hlsl` never reads `WorldVertex::tangent` (only `water.hlsl` does).

**Files:**
- `libs/rhi/interface/include/slw/rhi/types.hpp` (add `Snorm16x2`, `Float16x2`, `Unorm16x2`, `Unorm8x4`, `Uint8x4` vertex formats)
- `libs/rhi/vulkan/src/vk_device.cpp` (`to_vk_vertex_format`)
- `shaders/world.hlsl`, `shaders/prop.hlsl`, `shaders/water.hlsl`
- `libs/renderer/src/world_renderer.cpp`

**Changes (all packed during `upload_scene()` — `WorldScene` & `SLWC` disk cache untouched):**
1. **`GpuWorldVertex` (64 B → 32 B, -50% bandwidth):**
   - `float3 position` (12 B)
   - `int16_t oct_normal[2]` (`R16G16_SNORM`, 4 B — `< 0.002°` angular error)
   - `float2 base_uv` (8 B — kept fp32 so large tiled brush UVs never lose precision)
   - `uint16_t lightmap_uv[2]` (`R16G16_UNORM`, 4 B — exact sub-texel precision for 2048×1024 atlases)
   - `uint16_t blend_alpha` (`R16_UNORM`, 2 B) + `uint16_t bump_lm_stride_u` (`R16_SFLOAT`, 2 B)
   - Static/dynamic water vertices upload to a dedicated compact `water_vertex_buffer` (36 B: includes packed octahedral `int16_t oct_tangent[2]` + sign) so non-water world geometry never pays for tangent storage.
2. **`GpuPropVertex` (44 B → 24 B, -45% bandwidth):**
   - `float3 position` (12 B) + `int16_t oct_normal[2]` (4 B) + `uint16_t uv[2]` (`R16G16_SFLOAT`, 4 B) + `uint32_t rgb9e5_vertex_color` (4 B — HDR-preserving `.vhv` lighting).
3. **`GpuSkinnedVertex` (64 B → 28 B or 32 B, -50% bandwidth):**
   - `float3 position` (12 B) + `int16_t oct_normal[2]` (4 B) + `uint16_t uv[2]` (4 B) + `uint8_t bone_weights[4]` (`R8G8B8A8_UNORM`, 4 B) + `uint8_t bone_indices[4]` (`R8G8B8A8_UINT`, 4 B — HL2 MDL caps bones at 128).

**Expected Gain:** `-0.15 to -0.25 ms` GPU on `p1_opq` + `refl`, and ~48% less GPU geometry VRAM.

---

## Phase 4: Tonemap, Supersampling, and Startup Polish

**Files:**
- `shaders/tonemap.hlsl`, `libs/renderer/src/world_renderer.cpp`, `apps/daemon/src/main.cpp`

**Changes:**
1. **Per-axis supersampling filter gating in `tonemap.hlsl`:**
   - Set `inv_src_size.x = (rw > target.width) ? (1.0f / rw) : 0.0f` and `inv_src_size.y = (rh > target.height) ? (1.0f / rh) : 0.0f` so asymmetric resolutions (e.g., `2560×1440` on `2560×1080`) stay razor sharp along the 1:1 axis.
2. **Pass initial `GraphicsConfig` into `WorldRenderer::initialize()`:**
   - Eliminates redundant startup 4x MSAA pipeline creation + immediate teardown when `slw.toml` specifies `None` or `2x MSAA`.
3. **Cadenced Auto-Exposure (`exposure_cs`):**
   - Run `exposure_cs` every 2nd or 3rd frame (with `dt` accumulated) since HL2 eye adaptation is smooth (~1–2 s time constant), saving a compute barrier + dispatch on intermediate frames.
4. **Optional Direct-to-Swapchain 1x Path (`p3_tone` elimination for Low / 1x Native):**
   - When `active_samples == Count1`, `rw == target.width`, `rh == target.height`, and `!use_auto_exposure`, evaluate whether an inline tonemap output (skipping `hdr_resolve` write + read = 16.6 MB saved) is worth maintaining a separate sRGB pipeline set (benchmark first; skip if complexity outweighs ~0.20 ms gain).

**Expected Gain:** Faster cold startup when AA != 4x, sharper asymmetric SSAA, `-0.05 to -0.25 ms` GPU.

---

## Phase 5: Lightweight Post-Process AA (`CMAA2` or `SMAA 1x`) *(Unlocks 650–1,000 FPS Tier)*

**Problem:** 4x MSAA accounts for **~1.5–2.0 ms** of total frame time at 1080p on an integrated GPU due to 4× color + depth memory traffic, whereas `None (1x)` leaves aliased wire/railing/foliage edges.

**Files:**
- `libs/core/include/slw/core/config.hpp`, `libs/core/src/config.cpp`, `libs/ipc/src/protocol.cpp`
- `shaders/cmaa2_*.hlsl` (or `shaders/smaa_*.hlsl`), `shaders/CMakeLists.txt`
- `libs/renderer/src/world_renderer.cpp`, `apps/ui/src/main.cpp`

**Changes:**
1. Add `AntiAliasingMode::Cmaa2` (or `Smaa1x`) exposed in `slw-ui` alongside `None`, `2x MSAA`, `4x MSAA`.
2. Render the world at **1x (`Count1`)** — skipping 4x MSAA framebuffer allocation and resolve passes entirely — and run a single compute/fragment edge-AA pass (~0.15–0.25 ms at 1080p on RDNA3) after tonemapping.
3. Combine with `Medium` or `High` lighting/water for near-4x-MSAA visual smoothness at ~2–3× the framerate.

**Expected Gain:** Cuts `background02` 1080p High from ~2.3 ms (post Phases 1–4) down to **~1.2–1.5 ms (~650–830 FPS ceiling)**, and `background01` down to **~1.0–1.2 ms (~830–1,000 FPS ceiling)**.

---

## Phase 6: CPU Hot-Path SIMD (High-NPC & Stress-Entity Scaling)

*(Per `AGENTS.md` Section 5 — apply when scaling to 15–20+ active NPCs or `--stress-entities 1000+`)*

**Files:**
- `libs/scene/src/skeleton_pose.cpp`
- `libs/renderer/src/world_renderer.cpp` (culling)
- `tests/test_ani.cpp`, `tests/test_scene.cpp`

**Changes:**
1. **AVX2/SSE4.2 SoA bone TRS blending & `compute_skin_matrices()`** in `skeleton_pose.cpp` (with clean scalar fallback + `< 1e-4` numerical parity tests).
2. **4-wide / 8-wide SoA Frustum AABB culling** over cached contiguous `min_x/y/z`, `max_x/y/z` arrays in `WorldRenderer` (eliminating per-entity EnTT sparse-set pointer chasing in `record_frame()`).

---

## Recommended Execution Order & Target Milestones

| Phase | Effort | `background02` 1080p High Target | `background01` 1080p High Target |
| :--- | :--- | :--- | :--- |
| **Baseline (Today)** | — | 3.75 ms (~265 FPS) | 2.47 ms (~405 FPS) |
| **Phase 1** (Water merge + Pass B scissor) | Small (1–2h) | ~3.30 ms (~300 FPS) | 2.47 ms (~405 FPS) |
| **Phase 2** (Ring buffers + Multi-Draw Indirect) | Medium (3–5h) | ~2.75 ms (~365 FPS) | ~1.95 ms (~510 FPS) |
| **Phase 3** (GPU vertex compression) | Medium (2–3h) | ~2.45 ms (~410 FPS) | ~1.70 ms (~590 FPS) |
| **Phase 4** (Tonemap/startup polish) | Small (1h) | ~2.35 ms (~425 FPS) | ~1.65 ms (~605 FPS) |
| **Phase 5** (1x + CMAA2/SMAA post-AA mode) | Medium (3–4h) | ~1.35 ms (~740 FPS) | ~1.10 ms (~910 FPS) |
| **Phase 6** (CPU SIMD skinning + SoA culling) | Medium (2–3h) | CPU rec `< 0.06 ms` (scales to 20+ NPCs) | CPU rec `< 0.05 ms` |

## Measured follow-up on Radeon 780M

Run the Release viewer separately for timing and hardware statistics. The optional Vulkan pipeline queries can affect timing. Each counter line describes the final frame, including alpha-tested draws in the world and prop groups. A disabled reflection pass returns zero counts.

```powershell
$viewer = '.\build\win-clang-release\tools\viewer\slw-viewer.exe'
& $viewer --map background02 --width 1920 --height 1080 --bench 320
& $viewer --map background02 --width 1920 --height 1080 --bench 30 --gpu-counters
```

The driver (AMD 26.11.2) exposed Vulkan pipeline statistics but lacked `VK_KHR_performance_query`. The counters measure submitted primitives and shader invocations. They do not measure cache misses, occupancy or memory traffic.

The comparison below uses the baked-world specialization in both builds. The candidate adds a reflection scissor and a static opaque prop shader for materials without Phong or rim lighting when there are no sun cascades, local shadows or projected textures. Values are medians of four alternating runs per build at 1920×1080 with 4× MSAA. Times are in milliseconds.

| Map | GPU before → after | Opaque before → after | Synchronous wall time before → after |
| --- | --- | --- | --- |
| background01 | 2.942 → 2.856 | 1.825 → 1.794 | 3.398 → 3.463 |
| background02 | 3.653 → 3.535 | 1.456 → 1.440 | 4.300 → 4.169 |
| background05 | 2.696 → 2.671 | 1.996 → 1.979 | 3.149 → 3.134 |

On `background02`, reflection fragment invocations fell from 3,135,886 to 2,141,733 with 62,873 primitives and 83,676 vertex invocations in both runs. Reflection time fell from 0.666 to 0.594 ms. The smaller opaque differences are within run-to-run variation. The scissor depends on the water shader's plane tolerance, wave amplitude and filter radius. Recheck its bounds when changing those values. Active rotor wash falls back to the full target.

## Radeon GPU Profiler follow-up

Radeon Developer Panel CLI 3.5.1 captured frame 30 of the interactive viewer on the Radeon 780M. The window swapchain was 1920×1055. Start the capture process before the viewer in separate terminals with the AMD suite on PATH.

```powershell
RadeonDeveloperPanelCLI.exe -p slw-viewer -a frame:30 --rgp-counter-collection --rgp-instruction-tracing -o "$PWD\build\world.rgp"
.\build\win-clang-release\tools\viewer\slw-viewer.exe --map background02 --width 1920 --height 1080 --frames 130
```

On this RDNA 3 APU, captures with and without instruction tracing both reported `spm.enabled=false` in TraceConfig. The installed RDP release notes limit APU cache counter collection to RDNA 3.5. Neither cache miss rates nor measured memory bandwidth were available.

In the baseline capture, event 325 drew 11,904 indices for a bumped terrain material with two base textures. Its fragment shader launched 19,811 wave64 wavefronts with 54 active threads per wave on average. RGP reported a theoretical limit of 10 of 16 waves per SIMD from VGPR pressure. It used 46 vector registers (48 allocated). The retained terrain shader used 36 (40 allocated) and no scratch memory. A narrower 27-register variant changed two channel values by one level and was discarded. For the locally lit variant, specializing the directional loop reduced VGPR usage from 94 in the first prototype to 51 in the final trace. These register counts describe resource requirements, not measured average occupancy.

Offscreen Release medians below use four 500-frame runs per build, alternating order, at 1920×1080 with 4× MSAA. Both builds include the previous reflection and prop changes. Timings exclude profiler capture overhead.

| Map | Opaque GPU ms before → after | Total GPU ms before → after | Synchronous wall ms before → after |
| --- | --- | --- | --- |
| background01 | 1.863 → 1.760 | 2.952 → 2.848 | 3.614 → 3.474 |
| background02 | 1.545 → 1.463 | 3.783 → 3.636 | 4.468 → 4.314 |
| background05 | 2.133 → 1.920 | 2.845 → 2.608 | 3.320 → 3.055 |

The opaque pass was faster in each paired run. Other pass timings also varied, so the total differences include system variability. The terrain shader added four pipeline binds on background02. All 12 Release screenshot pairs matched byte for byte across six maps, including additional water, camera, light, shadow and preset cases on background02.

## Index bandwidth and canal water

The renderer now uses 16-bit indices when the whole buffer fits or when each prop batch can be addressed with a signed base vertex. Wide batches and incompatible ranges retain 32-bit indices. All six tested background maps halved their index upload size. On `background02` the total fell from 955,812 to 477,906 bytes. This measures index payload only. The 12 before/after screenshot pairs matched exactly for index packing alone.

Both full and selective prop depth prepasses reduced fragment invocations but failed to consistently improve GPU time, so neither was retained. The water appearance was then tuned against the supplied canal screenshot. A single bilinear reflection sample replaces the five-tap cross filter. The vertical distortion limit is 0.038 UV, with two extra texels of scissor margin. The sharper, darker reflections are an intentional visual change.

Four alternating 400-frame runs on `background02` at 1920×1080 and 4× MSAA produced the same median GPU frame time of 4.004 ms before and after the combined changes. The water and translucent pass measured 0.926 ms before and 0.934 ms after. There was no demonstrated overall GPU speedup in this comparison.
