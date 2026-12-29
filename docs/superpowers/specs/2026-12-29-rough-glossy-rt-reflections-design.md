# Rough / Glossy Ray-Traced Reflections Design

## 1. Intent & Why

Today, `slw`'s opaque hardware ray-traced reflections (`RayGenOpaqueReflect` in `shaders/rt_pipeline.hlsl`) trace a single deterministic mirror ray (`reflect(V, N)`) per pixel with no temporal or spatial denoiser. While reflections are geometrically accurate, every reflective surface in Half-Life 2 and Black Mesa—wet concrete, brushed Combine metal, painted pipes, varnished wood—looks like a razor-sharp chrome mirror, and high-frequency bumped surfaces suffer from specular sparkle/fireflies.

This design introduces **automatically derived mipmapped PBR roughness maps** (synthesized from existing Source Engine 1 material data with Toksvig normal-map anti-aliasing) driving **stochastic GGX VNDF glossy rays**, cleaned up by a **reflection-tuned spatiotemporal RT denoiser**. The result is physically plausible, contact-hardening glossy reflections that work out of the box on vanilla HL2 and Black Mesa maps with zero external asset packs.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Automatic PBR roughness maps:** Synthesize mipmapped `R8Unorm` roughness textures at scene load from existing Source material data (`$surfaceprop`, `$phongexponent`, `$phongexponenttexture`, `$envmapmask`, `$normalmapalphaenvmapmask`, `$basealphaenvmapmask`, `$envmapcontrast`, `$envmaptint`, and normal/bump maps), cached in `SLWC`.
- **Toksvig specular anti-aliasing:** Fold normal-map variance into roughness mip levels so distant bumped metal and wet brick soften naturally instead of sparkling.
- **Glossy GGX RT tracing:** Replace deterministic mirror rays with 1 spp GGX VNDF importance-sampled rays (with a crisp mirror fast-path at very low roughness and smooth cubemap fallback at very high roughness), recording hit distance (`hitT`) for contact hardening and virtual reprojection.
- **Reflection-tuned RT denoiser:** Add a multi-pass compute spatiotemporal denoiser (dual surface + virtual hit-point reprojection, YCoCg neighborhood clamping, and variance/roughness/hitT-guided À-Trous spatial filtering) for opaque reflections.
- **Seamless integration:** Work with both full-resolution and half-resolution RT reflection modes (`water_reflection_quality == High / Medium`), single-queue Vulkan 1.3 Synchronization2, and `VK_LAYER_VALIDATE_SYNC=1` with zero validation errors.

### Non-Goals
- **External PBR texture packs:** No loading of external/community PBR roughness overrides in this iteration.
- **Expanding reflections to non-reflective surfaces:** Stay limited to opaque/alpha-test surfaces that already declare reflectivity in Source (`$envmap`). Non-reflective matte brushes and `$phong`-only props without `$envmap` remain untouched to preserve HL2's art direction and keep ray occupancy tight.
- **Denoising water reflections or RT contact shadows:** Water reflections (`RayGenWaterReflect`) trace deterministic rays off animated wave normals (temporal accumulation would smear waves), and RT contact shadows (`RayGenContactShadow`) trace a single deterministic sun ray with no stochastic noise. Both stay untouched.
- **Per-pixel dynamic/skinned motion vectors:** No velocity G-buffer or previous-frame bone matrix tracking; anti-ghosting on moving NPCs/props is handled via YCoCg neighborhood variance clamping.

### Anti-Goals (Failure Modes to Avoid)
- **Chrome-mirror or Vaseline look:** Rough surfaces must not look like sharp mirrors, and smooth glass/polished surfaces must not be blurred by the denoiser.
- **Stationary wallpaper shimmer:** On a static or slowly drifting wallpaper camera (30–60 FPS), glossy reflections must converge cleanly with no crawling noise or firefly flashes.
- **Smearing/ghosting trails:** Moving NPCs or dynamic props passing in front of or reflected in glossy surfaces must not leave long dark/bright trails.
- **Validation or regression errors:** Zero Vulkan validation/sync errors, zero exceptions in runtime code, and clean fallback when RT is disabled or unsupported.

---

## 3. Constraints

- **No bundled Valve assets:** All material data is read exclusively from the user's local Steam installation via `slw::vfs`.
- **Single graphics queue, Vulkan 1.3 Synchronization2:** All prepass, ray tracing, and compute denoiser passes run on the single graphics queue with explicit `VkImageMemoryBarrier2` / `VkBufferMemoryBarrier2` transitions.
- **No exceptions in runtime:** Follow `slw_no_exceptions` (`slw::Result<T>` / `slw::VoidResult`).
- **Scene cache versioning:** Adding roughness fields/textures to `WorldScene` / `SceneMaterial` requires bumping `k_scene_cache_version` in `libs/scene/include/slw/scene/scene_cache.hpp` from `23u` to `24u`.
- **Descriptor & struct lockstep:** Set 0 bindings in `shaders/common/types.hlsli`, `libs/rhi/vulkan/src/vk_device.cpp`, and `libs/rhi/vulkan/src/vk_resources.cpp` must stay synchronized; all GPU structs must be `static_assert(sizeof(...))`-checked; push constants must remain `<= 128` bytes.
- **Portable core libraries:** `libs/scene` roughness synthesis must remain free of Win32/Vulkan headers and run safely on `ThreadPool` workers (workers must never call `wait()`).

---

## 4. Approaches Considered

### Option 1 — Shader-Derived Roughness + Lightweight SVGF-Lite
Compute a scalar base roughness per material at scene load and modulate it per-pixel in `rt_prepass.hlsl` using existing bound masks/`$phongexponenttexture`, paired with basic camera reprojection and a 3-pass À-Trous filter.
- *Tradeoffs:* Zero extra VRAM or cold-load time and fastest GPU cost (~0.4–0.8 ms), but cannot bake Toksvig normal-map variance into roughness mipmaps (leaving distant bumped surfaces prone to specular aliasing) and produces no actual roughness texture asset.

### Option 2 — Baked Toksvig Roughness Maps + Reflection-Tuned Denoiser *(Chosen)*
Synthesize mipmapped `R8Unorm` PBR roughness textures for reflective materials during `scene_builder_materials.cpp` (cached in `SLWC` v24) using Source material data + Toksvig normal-map variance, trace 1 spp GGX VNDF rays with hit distance, and denoise with dual surface/virtual-hit reprojection + YCoCg neighborhood clamping + roughness/hitT-guided À-Trous filtering.
- *Tradeoffs:* Directly solves HL2's worst RT artifact (high-frequency bumped-surface sparkle), keeps reflections locked during camera drift via virtual hit-point reprojection, and establishes true PBR roughness maps in the scene pipeline. Costs a few MB of VRAM for `R8` roughness textures, minor cold-load CPU work (amortized by `SLWC` cache), and ~0.6–1.1 ms GPU for denoising.

### Option 3 — Option 2 + Full Per-Pixel Motion Vectors
Add an `RG16F` velocity target to `rt_prepass.hlsl` and track previous-frame model transforms and previous-frame skinning bone matrices for all dynamic/skinned meshes.
- *Tradeoffs:* Eliminates all temporal lag on fast-moving reflective props/NPCs, but adds substantial complexity (doubled bone buffer history, extra MRT, per-instance previous-transform tracking) for minimal gain in HL2 wallpaper scenes where reflective surfaces are overwhelmingly static architecture and props.

**Decision:** Option 2 was chosen for delivering real mipmapped PBR roughness maps with Toksvig anti-aliasing and a reflection-specific denoiser without the architectural overhead of skinned motion vectors.

---

## 5. System Architecture & Key Decisions

### 5.1 Material Roughness Synthesis (`libs/scene` + `SLWC` v24)
During `scene_builder_materials.cpp` (after VTF textures are decoded in parallel):
- **Target materials:** Opaque and alpha-test materials with reflectivity (`wants_nearest_cubemap || !env_map.empty()`).
- **Base roughness derivation:**
  - Map `$surfaceprop` to a physical base roughness (e.g., `glass`/`ice` low, `tile`/`metal`/`combine_metal` medium-low, `plastic` medium, `concrete`/`brick`/`wood` high).
  - When `$phong` is enabled, derive roughness from `$phongexponent` via `sqrt(2 / (exp + 2))` (clamped to `[0.04, 0.95]`).
  - Factor in `$envmapcontrast` and `$envmaptint` luminance so darker/low-contrast reflections read as rougher and high-contrast/bright reflections read as glossier.
- **Per-pixel synthesis & Toksvig mipmaps:**
  - Synthesize a mipmapped `R8Unorm` texture (`roughness_texture_idx` on `SceneMaterial`, plus a scalar `base_roughness` fallback when a material has no varying mask/exponent/bump texture).
  - Combine per-pixel variation from `$phongexponenttexture.r` (when present on props) and `$envmapmask` / `$normalmapalphaenvmapmask` / `$basealphaenvmapmask` (brighter mask → smoother, darker mask → rougher).
  - When a normal/bump map is present, downsample the decoded tangent-space normals alongside the roughness mips and fold the shortened average normal length `|N_avg|` into each mip level via Toksvig's variance formula (`r_mip = sqrt(clamp(r^2 + (1 - |N_avg|) / max(|N_avg|, 1e-4), 0, 1))`).
- **Serialization:** Add `roughness_texture_idx` and `base_roughness` to `SceneMaterial`, store synthesized `R8Unorm` textures in `WorldScene::textures`, and bump `k_scene_cache_version` from `23u` to `24u` in `libs/scene/include/slw/scene/scene_cache.hpp`.

### 5.2 RT Prepass G-Buffer (`shaders/rt_prepass.hlsl`)
- Keep the single `RGBA16F` color attachment (`rt_normal_mask_tex`) and `D32Float` depth attachment (`rt_opaque_depth_tex`) to avoid extra MRT bandwidth:
  - `RG`: Octahedral-encoded world shading normal (`EncodeOctSnorm(N)`).
  - `B`: Perceptual linear roughness `r` in `[0.0, 1.0]` (sampled from `roughnessTexIndex` or `baseRoughness`).
  - `A`: `reflectMask` (`0.0` for non-reflective pixels, `saturate(mask)` for reflective pixels above the existing `$envmap` threshold).
- Update `RayGenContactShadow`, `RayGenOpaqueReflect`, and `SampleRtReflection` to decode the octahedral normal from `rt_normal_mask_tex.rg`.
- Pass `roughnessTexIndex` (or `0xFFFFFFFFu` when using scalar fallback) and `baseRoughness` in `WorldDrawData` and `PropDrawData` (keeping 16-byte alignment and `static_assert`s in sync).

### 5.3 Glossy Ray Generation (`shaders/rt_pipeline.hlsl` — `RayGenOpaqueReflect`)
- Read `rt_normal_mask_tex` (oct-normal, roughness `r`, `reflectMask`) and `rt_opaque_depth_tex`.
- **Three roughness regimes:**
  1. **Mirror fast-path (`r < 0.04`):** Trace deterministic `reflect(V, N)` with zero jitter so glass and chrome stay razor-sharp.
  2. **Glossy GGX VNDF path (`0.04 <= r <= 0.75`):** Build an orthonormal tangent frame around `N`, draw a spatiotemporal 2D random sample `(u1, u2)` (blue-noise/R2/IGN hash seeded by pixel + `frameIndex`), sample a GGX visible microfacet normal `H` (Heitz 2018 VNDF, trimming extreme grazing tail on `u2` to prevent below-surface/horizon fireflies), and trace `R = reflect(V, H)`. If `dot(R, geomN) <= 0` or `dot(R, N) <= 0`, fall back safely or reflect back above the hemisphere.
  3. **High-roughness fallback (`r > 0.75`):** Skip tracing and output `alpha = 0` so `world.hlsl` / `prop.hlsl` smoothly use parallax-corrected cubemaps.
- **Outputs:**
  - `rt_reflect_tex` (`RGBA16F`): `rgb = linear HDR radiance` (with soft firefly compression), `a = confidence` (including concave-mirror caustic suppression, attenuated as roughness increases).
  - `rt_reflect_hit_dist_tex` (`R16Float`): linear ray hit distance `hitT` (or `maxReflectDist` on sky miss, `0.0` on invalid/skipped pixels).
- Add `frameIndex` (and `resetRtHistory` bit) to `RtTracePushConstants` / `FrameGlobalsData`.

### 5.4 Spatiotemporal Reflection Denoiser (`shaders/rt_denoise_*.hlsl`)
Runs as compute passes on the single graphics queue between `RayGenOpaqueReflect` and Pass A, at `rt_refl_w x rt_refl_h`:

1. **Temporal Reprojection & Accumulation (`rt_denoise_temporal.hlsl`)**
   - Reconstruct current `worldPos` and `N`, read raw radiance/confidence and `hitT`.
   - **Dual reprojection** via `g_frame.prevViewProj`:
     - Surface UV: project `worldPos`.
     - Virtual hit-point UV: project `worldPos + reflect(V, N) * hitT`.
     - Blend/select virtual hit-point reprojection on smoother, low-curvature reflectors so reflections stay locked without parallax lag during camera motion, falling back to surface reprojection on rough/high-curvature surfaces.
   - **History validation:** Validate reprojected UV against previous-frame depth (`rt_prev_depth_tex`), oct-normal, and roughness (`rt_prev_normal_rough_tex`). Force history reset when disoccluded, out-of-bounds, or when `resetRtHistory` is set (scene load, resize, camera teleport).
   - **Anti-ghosting (no motion vectors):** Compute 3×3 neighborhood mean and standard deviation in YCoCg space from the current noisy input and clamp the reprojected history to `[mean - k * sigma, mean + k * sigma]` (tighter clamping on moving/high-contrast changes, gentler on stationary low-variance frames).
   - **Moments & history length:** Accumulate luminance moments `(E[L], E[L^2])` and `historyLen` (capped around 16–24 frames) into a `RGBA16F` moments/history buffer (`E[L], E[L^2], historyLen, filteredHitT`) to feed per-pixel variance into the spatial filter.

2. **Variance-, Roughness-, & HitT-Guided À-Trous Filter (`rt_denoise_atrous.hlsl`)**
   - Run 3–4 ping-pong compute passes with step sizes `1, 2, 4` (and `8`).
   - Bypass blur on mirror fast-path (`r < 0.04`).
   - **Contact hardening:** Scale effective filter step/weight by roughness `r` and `hitT` so close contact reflections remain sharp while distant reflections soften naturally.
   - **Edge-stopping weights:** Depth (`phi_z`), normal (`phi_n`), roughness (`phi_r`), and luminance variance (`phi_l`).
   - Copy/swap current history targets for the next frame (ping-pong buffers so no extra full-screen copies are needed when structured with double-buffered history).

3. **Shading Composite (`shaders/common/materials.hlsli`, `world.hlsl`, `prop.hlsl`)**
   - `SampleRtReflection` reads the final denoised reflection texture (direct load at full-res, or depth/normal/roughness-aware bilateral 4-tap upsample at half-res).
   - Smoothly fade RT reflection weight into the parallax-corrected cubemap across `[0.65, 0.75]` roughness so there is no hard cutoff at the high-roughness skip threshold.

### 5.5 RHI & Resource Updates (`libs/rhi`, `libs/renderer`)
- Add `rhi::TextureFormat::R8Unorm` (`VK_FORMAT_R8_UNORM`) to `libs/rhi/interface` and `libs/rhi/vulkan`.
- Expand Set 0 storage image arrays (`g_rwTex2D` binding 21 from 8 to 16 slots, `g_rwTex2DFloat` binding 23 from 4 to 8 slots) in `vk_device.cpp`, `vk_resources.cpp`, and `shaders/common/types.hlsli` to accommodate the denoiser's ping-pong radiance, history, moments, and hit-distance storage textures without colliding with bloom (`0..5`) or water (`7`).
- Allocate denoiser textures lazily inside `WorldRenderer::Impl::ensure_rt_resources()` only when `rt_material_reflections` is active, and destroy them cleanly in `destroy_rt_resources()`.
- Trigger `resetRtHistory` on scene upload, target resize, RT toggle, or large camera jump.

---

## 6. What's Left to the Builder

- **Roughness calibration:** Exact `$surfaceprop` → base roughness table values, mask-to-roughness curve, and Toksvig strength tuning verified visually across HL2 (`background01`–`background07`) and Black Mesa maps.
- **Denoiser tuning:** Exact À-Trous pass count (3 vs 4), YCoCg variance clamp factor `k`, history length cap, and edge-stopping constants (`phi_z`, `phi_n`, `phi_r`, `phi_l`) balanced against 1080p `--bench 60` frame time.
- **Struct packing:** Exact field layout for `roughnessTexIndex` / `baseRoughness` in `WorldDrawData` and `PropDrawData` (reusing padding or extending cleanly with updated `static_assert`s).
- **Sampling sequence:** Choice of spatiotemporal noise generator (interleaved gradient noise + R2 sequence, Owen-scrambled Sobol, or small tileable blue-noise LUT) for GGX VNDF sampling.
- **Verification & tests:** Unit tests for `$surfaceprop`/VMT roughness derivation, Toksvig mip roughness monotonicity, and `SLWC` v24 cache round-trip; `VK_LAYER_VALIDATE_SYNC=1` screenshot verification (0 `[ERR]` messages) and `--bench 60` performance comparison.
