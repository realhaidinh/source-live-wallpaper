# DDGI (Dynamic Diffuse Global Illumination) Design

**Date:** 2026-12-29  
**Status:** Draft (pending user approval)  
**Scope:** Project (RHI, Renderer, Shaders, Config, UI, Viewer, Tests)

---

## 1. Intent & Why

Add hardware ray-traced **Dynamic Diffuse Global Illumination (DDGI)** to the Source Live Wallpaper Engine using a **Preserve & Enhance** strategy:

- **Dynamic props and NPCs** currently fall back to a coarse, static 6-face BSP `ambientCube`. Replacing that with spatially varying, real-time DDGI irradiance gives moving characters and physics props grounded bounce lighting and color bleed from surrounding walls, floors, sky, and dynamic lights.
- **World brushwork and static VHV props** keep Half-Life 2's hand-authored VRAD lightmaps and `.rad` emissive area lighting intact, while layering real-time **dynamic bounce lighting** (from non-baked dynamic lights and emissives) on top without double-brightening baked static rooms.
- **Desktop wallpaper fit:** DDGI requires no TAA or motion vectors, produces zero per-pixel RT noise, and runs in a fixed, predictable GPU budget suited to 30 FPS desktop wallpapers.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Replace the static `ambientCube` on dynamic props and NPCs with real-time DDGI irradiance (smoothly fading back to `ambientCube` outside the probe volume or when nearby probes are inactive).
- Add real-time dynamic bounce lighting (from non-baked dynamic lights and emissives/self-illum) onto world brushes and static VHV props on top of baked VRAD lightmaps/VHV.
- Prevent light leaking through thin HL2 walls and ceilings using Chebyshev visibility filtering, probe relocation, and probe classification.
- Support any HL2 map size and `slw-viewer` free-fly movement via a camera-centered toroidal rolling probe volume.
- Expose DDGI as an opt-in `GraphicsConfig` setting (`Off` / `Low` / `High`) in `slw.toml`, `slw-ui`, and `slw-viewer`, with zero overhead and automatic fallback when disabled or when Vulkan ray tracing is unavailable.
- Pass Vulkan Validation + Synchronization Validation (`VK_LAYER_VALIDATE_SYNC=1`) with 0 errors and stay within ~1–1.5 ms GPU overhead at 1080p on mid-range RT GPUs.

### Non-Goals (v1)
- Replacing HL2's baked VRAD lightmaps or adding real-time shadows for baked-only (`SLW_LIGHT_FLAG_BAKED_LM`) lights.
- Applying DDGI to the 3D skybox (`SLW_MAT_SKY3D`), water surfaces, or translucent/alpha-blended surfaces.
- Multi-cascade clipmap volumes (near + far nested grids).
- Screen-space temporal denoising (TAA/SVGF) or motion-vector generation.

### Anti-Goals
- Double-brightening already-baked static rooms on world brushwork.
- Light bleeding through indoor walls/floors or black/crushed lighting on NPCs standing near geometry.
- Per-frame heap allocations, `vkDeviceWaitIdle()` on camera movement/scroll, or regressions on GPUs without Vulkan RT.

---

## 3. Constraints

- **Language & Build:** C++23, no exceptions in runtime targets (`slw_no_exceptions`), `slw::Result<T>` / `slw::VoidResult`, STL `snake_case` naming, warning-free under `/W4` and `-Wall -Wextra -Wpedantic`.
- **Vulkan 1.3 RHI:** Single graphics queue with explicit Synchronization2 barriers (`VkImageMemoryBarrier2` / `VkBufferMemoryBarrier2`). Push constants `<= 128` bytes; `static_assert(sizeof(...))` on every GPU struct against `shaders/common/types.hlsli`.
- **Coordinate System:** Source right-handed Z-up (`1` unit ≈ `0.75` inches; player eye height ~64 units, typical room height ~128–256 units).
- **Assets:** Read strictly from the user's local HL2 installation via `slw::vfs`; never commit Valve assets.

---

## 4. Approaches Considered

### Approach A: Single Camera-Centered Rolling Volume + Dual Full/Dynamic Split *(Selected)*
- One 3D toroidal probe grid centered around the camera (`16×16×8` Low / `20×20×10` High).
- A single `RayGenDdgi` pass traces rays against the existing `RtScene` TLAS and outputs **both** full scene radiance (baked + dynamic + emissive + sky) and dynamic-only radiance (non-baked dynamic lights + emissives) from the same ray hit into two octahedral irradiance atlases plus one Chebyshev visibility atlas.
- Dynamic props/NPCs sample the full atlas; world brushes and static VHV props add the dynamic-only atlas on top of baked lightmaps.
- **Why selected:** Fixed, lean ~1–1.5 ms GPU budget; adapts seamlessly to both tight indoor rooms and huge outdoor HL2 maps; solves Preserve & Enhance double-brightening with zero extra ray traces; reuses `RtScene` and `RtPipeline` cleanly.

### Approach B: Two-Cascade Clipmap DDGI (Near + Far Volumes)
- Two nested rolling probe grids (tight near spacing + wide far spacing) cross-faded in `world.hlsl` and `prop.hlsl`.
- **Trade-offs:** Sharper near-field indoor detail and wider outdoor reach, at ~2× probe memory, ray/compute cost, and shader complexity—heavier than needed for a 30 FPS wallpaper where the camera typically frames one focal area.

### Approach C: Static Map-Fitted Volume (Fixed AABB)
- Single fixed probe grid stretched to the map's playable/PVS bounds on scene load, with no toroidal scrolling.
- **Trade-offs:** Simplest indexing, but breaks down on large HL2 maps (10,000+ unit canals/coasts stretch probe spacing to 500+ units, causing severe light leaking) and does not follow free-fly cameras in `slw-viewer`.

---

## 5. Technical Design

### 5.1 Configuration, Presets, and UI *(Proposed Defaults)*

Add `DdgiQuality` to `libs/core/include/slw/core/config.hpp`:

```cpp
enum class DdgiQuality : uint8_t {
    Off = 0,
    Low = 1,
    High = 2,
};
```

- `GraphicsConfig::ddgi_quality = DdgiQuality::Off;` (opt-in, consistent with `rt_material_reflections` and `ShadowQuality::RtContact`).
- TOML serialization in `libs/core/src/config.cpp` and `config/slw.example.toml`: `graphics.ddgi_quality = "off" | "low" | "high"`.
- Quality tier parameters:

| Tier | Grid Dims `(X × Y × Z)` | Total Probes | Probe Spacing (Source units) | Volume Extent (Source units) | Rays / Probe / Frame |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low** | `16 × 16 × 8` | 2,048 | `144.0` | `2304 × 2304 × 1152` | `64` |
| **High** | `20 × 20 × 10` | 4,000 | `128.0` | `2560 × 2560 × 1280` | `128` |

- `apps/ui` & `libs/ipc` *(design call)*: Add a **Global Illumination (DDGI)** dropdown (`Off` / `Low` / `High`) in the Graphics tab, always selectable—matching `rt_material_reflections`, `WaterDetail::RayTraced`, and `ShadowQuality::RtContact` (since `apps/ui` is a standalone D3D11 app without a Vulkan context)—with a tooltip noting that a Vulkan ray-tracing GPU is required and non-RT GPUs fall back automatically at runtime. Add `ddgi_quality` to `libs/ipc` `ConfigData` / `SetGraphics` serialization and bump `k_protocol_version`.
- `tools/viewer`: Add `--ddgi off|low|high` CLI option.

### 5.2 Probe Grid & Toroidal Scrolling

- Maintain a dedicated `DdgiVolume` helper class in `libs/renderer/src/ddgi_volume.hpp/.cpp` owned by `WorldRenderer::Impl`.
- Each frame, compute the desired snapped grid origin from `camera.origin` biased forward along the horizontal camera forward vector (e.g. `+0.25 * extent_xy`, snapped to integer multiples of `probe_spacing`) so more probes cover the visible frustum ahead of the camera.
- Track `ivec3 scroll_offset` in probe-cell units:
  - Mapping from world-aligned grid cell `grid_coord` to storage texel probe coordinate:  
    `storage_coord = ((grid_coord + scroll_offset) % dims + dims) % dims`.
  - When `scroll_offset` advances by `delta` (with `|delta| < dims`), mark only the newly exposed slices for reset (clear history / hysteresis = 0, zero relocation offset, state = Active).
  - On map load, quality change, or camera teleport (`|delta| >= dims / 2`), perform a full volume reset and run a **convergence warmup** (e.g. 16 frames with lower initial hysteresis ramping smoothly from `0.25` to `0.96`).
- **Offscreen screenshot convergence (`slw-viewer --screenshot`):** When recording a cold/reset volume for single-frame capture (or on the first frame after reset in non-interactive capture), allow running a short multi-step warmup (e.g. 12–16 DDGI trace+update iterations before Pass A) or exposing a warmup step count so `--screenshot` captures converged GI instead of a 1-frame transient.

### 5.3 GPU Resources & Descriptor Bindings

- Expand Set 0 binding `21` (`g_rwTex2D`) from `8` slots to `16` slots in `libs/rhi/vulkan/src/vk_device.cpp`, `vk_resources.cpp`, and `shaders/common/types.hlsli`.
  - Existing slots `0..5` (bloom), `6` (RT opaque reflect), `7` (RT water reflect) remain untouched.
  - DDGI uses dedicated slots `8..13` so there is zero aliasing with bloom or reflections.
- All DDGI textures are created lazily when `ddgi_quality != Off` and `rhi->supports_ray_tracing()` is true, and destroyed on `unload_scene()` / `shutdown()` / quality change:

| Resource | Format | Dimensions | RW Slot | Bindless `g_textures[]` | Purpose |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Ray-Hit Buffer A** | `RGBA16F` | `raysPerProbe × totalProbes` | `8` | Yes | `.rgb` = full radiance, `.a` = signed hitT (`<0` back-face) |
| **Ray-Hit Buffer B** | `RGBA16F` | `raysPerProbe × totalProbes` | `9` | Yes | `.rgb` = dynamic-only radiance, `.a` = unused |
| **Full Irradiance Atlas** | `RGBA16F` | `(dimX * dimZ * 10) × (dimY * 10)` | `10` | Yes | `8×8` octahedral + 1px border per probe (for props/NPCs) |
| **Dynamic Irradiance Atlas** | `RGBA16F` | `(dimX * dimZ * 10) × (dimY * 10)` | `11` | Yes | `8×8` octahedral + 1px border per probe (for world/VHV) |
| **Visibility Atlas** | `RG16F` | `(dimX * dimZ * 18) × (dimY * 18)` | `12` | Yes | `16×16` octahedral + 1px border (`meanDist, meanDist²`) |
| **Probe Data** | `RGBA16F` | `(dimX * dimZ) × dimY` | `13` | Yes | `.xyz` = relocation offset, `.w` = state (`0`=Active, `1`=Inactive) |

- Note on atlas dimensions:
  - Low (`16×16×8`): Irradiance `1280 × 1600`, Visibility `2304 × 2880`, Ray-Hit `64 × 2048`.
  - High (`20×20×10`): Irradiance `2000 × 2000`, Visibility `3600 × 3600`, Ray-Hit `128 × 4000`.
  - Total VRAM is ~35 MB (Low) to ~85 MB (High)—well within modern GPU budgets.
- Expose DDGI volume parameters (origin, spacing, dims, scroll offset, bindless texture indices, enable/strength flags) in `FrameGlobalsData` (or a compact GPU struct embedded in `FrameGlobalsData`—exact packing left to builder).

### 5.4 Ray Tracing Pass (`RayGenDdgi` in `rt_pipeline.hlsl` & `RtPipeline`)

- Extend `RtPipeline` from 3 to 4 RayGen shaders:
  - Index `3`: `RayGenDdgi` (dispatched with `(raysPerProbe, totalProbes, 1)`).
- Add dedicated DDGI Miss (`MissDdgi`) and ClosestHit shaders (`ClosestHitDdgiWorld`, `ClosestHitDdgiRigidProp`, `ClosestHitDdgiSkinnedProp`) sharing the existing vertex/material/lightmap/dynamic-light helper functions in `rt_pipeline.hlsl` (and reusing the existing `AnyHit*` alpha-test logic via DDGI hit groups). Using a dedicated `DdgiPayload` avoids bloating `ReflectPayload` for reflection rays:
  ```hlsl
  struct DdgiPayload {
      float3 fullRadiance;
      float3 dynamicRadiance;
      float  hitT;       // < 0 on back-face hit, >= 0 on front-face hit
      uint   hit;        // 0 = miss, 1 = front hit, 2 = back hit
  };
  ```
- **Ray directions:** Spherical Fibonacci sequence rotated each frame by a uniform random 3×3 matrix (from golden-ratio / Halton sequence) so all hemispheres are evenly sampled over time.
- **Inactive probes:** If `probeData.w > 0.5` (classified Inactive), skip tracing and write sentinel values (wake up automatically on scroll reset or periodically every N frames if dynamic geometry moves).
- **Hit shading:**
  - **Back-face hit** (`HitKind() == HIT_KIND_TRIANGLE_BACK_FACE`): set `hit = 2`, `hitT = -RayTCurrent()`, zero radiance.
  - **Front-face hit:**
    - `fullRadiance`: albedo × (baked lightmap or VHV or ambientCube + non-baked dynamic lights) + all self-illum/emissive/unlit contributions (so dynamic props & NPCs pick up full realistic bounce from glowing static panels, signs, and dynamic lights alike).
    - `dynamicRadiance` *(design call)*: albedo × (non-baked dynamic lights on **all** hits, static and dynamic, so dynamic lights bounce off static walls) + self-illum/emissive contributions **only on dynamic instances** (`(inst.flags & k_rt_inst_flag_dynamic) != 0` / dynamic props & brushes), excluding static `SLW_MAT_UNLIT` / `SLW_MAT_SELF_ILLUM` fixtures that VRAD already baked into BSP lightmaps. This guarantees zero double-brightening of baked static rooms without requiring new `.rad` tagging in `scene_builder`.
    - **Multi-bounce feedback (zero extra rays):** Optionally add `albedo * SampleDdgiDynamic(hitPos, worldN)` from the previous frame's Dynamic Irradiance Atlas into both `fullRadiance` and `dynamicRadiance` (capped for energy stability) so dynamic lights bounce multiple times without double-counting static baked bounces.
  - **Miss (`MissDdgi`):** Trace optional 3D skybox TLAS (`g_tlas[3]`) then fall back to `Sample2DSkyboxRt(rayDir)` for `fullRadiance`; set `dynamicRadiance = 0` (static sky is already in VRAD lightmaps).

### 5.5 Compute Update Passes

Three compute shaders (compiled in `shaders/CMakeLists.txt`), run immediately after `RayGenDdgi`:

1. **`ddgi_update_irradiance.hlsl`** (updates both Full and Dynamic Irradiance Atlases):
   - One `10×10` threadgroup per probe (or `8×8` + border copy): interior `8×8` threads integrate cosine-weighted radiance across `raysPerProbe`, reject back-face hits (if back-face ratio exceeds threshold, suppress update), blend temporally with hysteresis (`0.96` steady-state, `0.0` on freshly scrolled/reset probes) using perceptual gamma-space blending (`pow(..., 1/5)`) to suppress fireflies, write to groupshared memory, and copy the 1px octahedral border texels.
   - Performs in-place load-modify-store on `g_rwTex2D[10]` and `g_rwTex2D[11]` so no double-buffered atlas copies are required.
2. **`ddgi_update_visibility.hlsl`** (updates Visibility Atlas):
   - Integrates `cos^N`-weighted hit distances (clamped to `1.5 * probe_spacing`) into `(meanDist, meanDist²)` across `16×16` interior texels, blends temporally, and updates the 1px octahedral border texels in `g_rwTex2D[12]`.
3. **`ddgi_relocate_classify.hlsl`** (1 thread per probe):
   - Inspects the probe's ray hits in Ray-Hit Buffer A:
     - **Relocation:** Nudges `probeData.xyz` away from the closest back-face hit (or too-close front-face hit within `0.25 * spacing`), clamped to `0.45 * spacing` so probes stay inside their grid cell.
     - **Classification:** Marks probes with >25% back-face hits (or completely outside geometry reach) as Inactive (`probeData.w = 1.0`), excluding them from sampling and ray tracing.

### 5.6 Surface Sampling Integration (`shaders/common/ddgi.hlsli`, `world.hlsl`, `prop.hlsl`)

Create `shaders/common/ddgi.hlsli` implementing standard DDGI trilinear probe sampling:
- Compute biased sample position `biasPos = worldPos + geomNormal * normalBias + viewDir * viewBias` (scaled to `probe_spacing`).
- Loop over the 8 surrounding grid probes:
  - Skip probes where `probeData.w > 0.5` (Inactive).
  - Apply smooth back-face wrapping weight `pow(max(0.0001, (dot(dirToProbe, shadingNormal) + 1.0) * 0.5), 2.0) + 0.2`.
  - Evaluate Chebyshev visibility weight from the Visibility Atlas (`mean`, `mean²`, variance) to prevent light leaking through walls.
  - Apply standard DDGI crush threshold and trilinear weight.
- Compute smooth `edgeFade` over the outer `1.5` cells of the volume so transitions at the volume boundary are invisible.

Integration points:
- **`prop.hlsl` (non-VHV dynamic props & NPCs; `!SLW_PLANAR_CLIP`, `!SLW_MAT_SKY3D`):**
  - Sample Full Irradiance Atlas → `ddgiFull`.
  - Blend `irradiance = lerp(ambientCubeIrr, ddgiFull, ddgiWeight * edgeFade)`.
  - Keep clustered direct lighting, Half-Lambert wrap, and `$phong`/`$rimlight` on top.
- **`world.hlsl` & `prop.hlsl` (VHV static props; `!SLW_PLANAR_CLIP`, `!SLW_MAT_SKY3D`, `!monitor`):**
  - Sample Dynamic Irradiance Atlas → `ddgiDyn`.
  - Add `lm += ddgiDyn * (ddgiWeight * edgeFade * ddgiDynamicBounceStrength)`.
  - Ensure `world.hlsl` baked/local pipeline selection still evaluates DDGI when enabled.

### 5.7 Frame Scheduling & Synchronization2 Barriers

In `WorldRenderer::Impl`:
1. Ensure `RtScene` is initialized and `RtScene::record_frame_update()` runs whenever **any** RT feature is active (`rt_contact || rt_materials || rt_water || ddgi_active`).
2. Right after `RtScene::record_frame_update()` (TLAS build → `RAY_TRACING_SHADER_BIT_KHR` barrier) and **before** Pass A:
   - Dispatch `RtPipeline::cmd_trace_ddgi(...)` (`RayGenDdgi`).
   - Barrier: `RAY_TRACING_SHADER_BIT_KHR` (`SHADER_STORAGE_WRITE`) → `COMPUTE_SHADER_BIT` (`SHADER_SAMPLED_READ | SHADER_STORAGE_READ`) on Ray-Hit Buffers A & B.
   - Dispatch `ddgi_update_irradiance`, `ddgi_update_visibility`, and `ddgi_relocate_classify` (all three read Ray-Hit Buffers and write disjoint atlases/probe-data, so they can execute without inter-pass barriers between them).
   - Barrier: `COMPUTE_SHADER_BIT` (`SHADER_STORAGE_WRITE`) → `FRAGMENT_SHADER_BIT | RAY_TRACING_SHADER_BIT_KHR` (`SHADER_SAMPLED_READ`) on Full Irradiance, Dynamic Irradiance, Visibility, and Probe Data textures (transitioned to `SHADER_READ_ONLY_OPTIMAL` for Pass A, and transitioned back to `GENERAL` before the next frame's DDGI update).

---

## 6. Verification & Testing Plan

- **Unit Tests (`tests/`):**
  - `DdgiQuality` TOML parse/serialize/validation, `is_valid_graphics_config()`, and `libs/ipc` `SetGraphics`/`ConfigData` round-trip serialization.
  - Toroidal scroll coordinate math, slice-reset detection, and teleport full-reset detection.
  - Octahedral UV encode/decode and GPU struct `static_assert(sizeof(...))` alignment checks.
- **Validation (`VK_LAYER_VALIDATE_SYNC=1`):**
  - Run `slw-viewer.exe --map background01`, `background02`, `background05` with `--ddgi low` and `--ddgi high`: must produce **0 `[ERR]`** Vulkan validation or synchronization errors.
  - Verify graceful fallback when `--ddgi off` or RT is unavailable.
- **Visual & Performance Verification:**
  - Side-by-side `--screenshot` comparisons (`--ddgi off` vs `--ddgi high`) verifying:
    - Dynamic props/NPCs receive realistic color bounce and grounding.
    - World brushwork shows dynamic bounce near non-baked lights/emissives without double-brightening baked static rooms.
    - No light leaking through thin walls or dark probe artifacts.
  - Release 1080p benchmark (`slw-viewer.exe --map background01 --width 1920 --height 1080 --bench 60 --ddgi off|low|high`) targeting ~1–1.5 ms GPU overhead.

---

## 7. Left to the Builder

- Exact `FrameGlobalsData` field layout vs. dedicated DDGI uniform buffer (maintaining 16-byte alignment and `static_assert`).
- Whether octahedral 1px border copies happen inside the same compute dispatch via groupshared memory or in a small follow-up border-copy dispatch.
- Exact tuning defaults for `normalBias`, `viewBias`, `ddgiDynamicBounceStrength`, Chebyshev crush threshold, and warmup frame count/hysteresis ramp.
- Optional probe debug visualization in `slw-viewer` if helpful during bring-up.
