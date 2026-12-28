# Ray Tracing Pipeline: Reflections & Contact Shadows Design

**Date:** 2026-12-28  
**Status:** Approved  
**Scope:** Migrate hardware ray tracing in Source Live Wallpaper Engine from inline `VK_KHR_ray_query` to a full `VK_KHR_ray_tracing_pipeline` (with Shader Binding Table and dedicated RayGen / AnyHit / ClosestHit / Miss stages), implementing crisp, normal-perturbed ray-traced reflections for water and shiny `$envmap` materials while migrating existing `ShadowQuality::RtContact` shadows onto the same RT pipeline.

---

## 1. Intent & Why

Today, reflections in the engine come from two approximations:
- **Water:** A single dominant horizontal plane rendered in a separate planar reflection pass (`WaterReflectionQuality::Medium` / `High`), falling back to cubemaps outside the plane or near screen edges.
- **Reflective materials (`$envmap`):** Static parallax-corrected `env_cubemap` probes blended across up to two probes, which cannot reflect dynamic props, moving brushes, animated NPCs, or accurate off-axis parallax.

Meanwhile, `ShadowQuality::RtContact` already builds static world, rigid prop, dynamic brush, and compute-skinned character BLASes into a 3-slot TLAS (`RtScene`), but traces shadows inline via `VK_KHR_ray_query` inside `world.hlsl` and `prop.hlsl`, requiring duplicated `*_rt_contact_ps` shader permutations.

Migrating both reflections and contact shadows onto a unified **`VK_KHR_ray_tracing_pipeline`** gives the engine:
1. Accurate, crisp, normal-perturbed reflections on both water (including multi-height/curved water, without a planar reflection render pass) and shiny `$envmap` world/prop materials.
2. Clean separation of ray generation, alpha-test any-hit, per-geometry-class closest-hit shading, and miss handling via the Shader Binding Table (SBT), eliminating inline ray-query permutations from raster shaders.
3. A single extensible RT pipeline foundation for future RT effects if desired.

---

## 2. Goals, Non-Goals, & Anti-Goals

### Goals
- **Full `VK_KHR_ray_tracing_pipeline` migration:** Add `VK_KHR_ray_tracing_pipeline` + SBT support to `VkDeviceContext` and migrate `ShadowQuality::RtContact` shadows off inline `VK_KHR_ray_query` onto the RT pipeline.
- **Crisp, normal-perturbed RT reflections on water and shiny `$envmap` materials:**
  - Water uses its animated dual-layer wave normals (`waveN`), replacing the planar reflection render pass when RT water reflections are active.
  - Shiny world brushes and props (`$envmap`) use their bump/normal maps, `$envmapmask`, `$envmaptint`, and `$envmapfresnel`, while faint/matte `$envmap` surfaces stay on parallax-corrected cubemaps so rough stone or painted walls do not look like mirrors.
- **Full-fidelity single-bounce hit shading:** Reflected hits accurately render:
  - Static and dynamic world brushes (albedo, displacement blend, `$detail`, baked BSP lightmaps, tint, fog).
  - Static and dynamic rigid props (albedo, VHV vertex lighting or ambient cube, fog).
  - Animated GPU-skinned characters/NPCs (already skinned into `RtScene`, with UV/material/ambient-cube shading).
  - Alpha-tested geometry (fences, grates, foliage) via AnyHit alpha testing.
  - Directional sun + non-baked dynamic lights (`g_lights`) on hit points.
  - 3D skybox geometry (via `sky_camera` transform on main-world miss) and 6-face 2D skybox (on 3D skybox miss).
- **Zero noise & zero temporal ghosting:** Deterministic 1 ray per pixel with no temporal denoiser, motion vectors, or history buffers.
- **Graceful fallback & opt-in config:** Expose RT reflections in `GraphicsConfig` / TOML / `slw-ui`. On GPUs without `VK_KHR_ray_tracing_pipeline`, fall back cleanly to planar water + cubemap reflections and screen-space `Contact` shadows.

### Non-Goals
- Soft, roughness-blurred glossy reflections, multi-sample stochastic ray tracing, or spatial/temporal denoising (SVGF/NRD).
- Multi-bounce reflections (single bounce; reflective surfaces hit by a reflection ray fall back to their cubemap/diffuse shading).
- Ray-traced GI, ambient occlusion, or full-scene ray-traced primary visibility (raster forward MSAA remains the primary renderer).
- Bundling or copying any Valve game assets.

### Anti-Goals (Failure Conditions)
- **Validation/sync errors:** Any Vulkan Validation or `VK_LAYER_VALIDATE_SYNC=1` error or warning.
- **Ghosting or shimmering artifacts:** Temporal smearing or noisy sparkling on reflective surfaces.
- **Mirror-fied matte surfaces:** Rough concrete, brick, or dull painted walls with a subtle `$envmap` turning into sharp chrome mirrors.
- **Broken non-RT GPUs:** Regression or crash on GPUs that lack `VK_KHR_ray_tracing_pipeline`.
- **Excessive wallpaper overhead when disabled:** When RT shadows, `WaterDetail::RayTraced`, and `rt_material_reflections` are all disabled, zero per-frame RT work (no RT prepasses, no TLAS updates, no `vkCmdTraceRaysKHR`) and no screen-sized RT render targets allocated. *(Design call: static BLASes continue to follow existing `RtScene` eager-on-load behavior on RT-capable GPUs to avoid retaining CPU-side `RtStaticSceneInput` geometry and to prevent a BLAS-build hitch when toggling RT on in `slw-ui`; screen-sized RT targets and RT pipelines are lazily allocated on first enable and freed when disabled.)*

---

## 3. Constraints

- **C++23, no exceptions in runtime** (`slw_no_exceptions`, `slw::Result<T>` / `slw::VoidResult`), warning-free under `/W4` and `-Wall -Wextra -Wpedantic`.
- **Vulkan 1.3 single graphics queue** with explicit Synchronization2 barriers (`VkMemoryBarrier2` / `VkImageMemoryBarrier2`); no async compute queue.
- **Bindless Set 0 lockstep:** All descriptor bindings must stay synchronized between `shaders/common/types.hlsli` and `libs/rhi/vulkan/src/vk_device.cpp`.
- **Push constants `<= 128` bytes** and `static_assert(sizeof(...))` on every CPU/GPU shared struct.
- **Portable core libraries:** `libs/core`, `libs/ecs`, `libs/scene`, `libs/sim`, `libs/ipc` remain free of Vulkan/Win32 headers.
- **Source right-handed Z-up coordinates** and Vulkan negative-height viewport Y-flip.

---

## 4. Approaches Considered

| Approach | Summary | Trade-Offs |
|---|---|---|
| **1. Inline `VK_KHR_ray_query` in Forward Shaders** | Keep `VK_KHR_ray_query`; trace reflections inline in `water.hlsl`, `world.hlsl`, `prop.hlsl` via a shared HLSL hit-shading library. | Minimal RHI churn, native MSAA/glass support, no prepass. Higher VGPR pressure in raster shaders; keeps ray-query permutations. |
| **2. Dedicated Compute Pass (`rt_reflect_cs`) + G-Buffer** | Keep `VK_KHR_ray_query`; write normals/masks in a prepass and trace in a compute shader. | Leaner raster shaders and easy half-res option, but adds G-buffer/prepass complexity without gaining SBT shader modularity. |
| **3. Full `VK_KHR_ray_tracing_pipeline` + SBT *(Selected)*** | Enable `VK_KHR_ray_tracing_pipeline`, add SBT management and `lib_6_6` RT shaders (RayGen, AnyHit, ClosestHit, Miss), and migrate both reflections and `RtContact` shadows onto `vkCmdTraceRaysKHR`. | Highest RHI & pass-integration effort (needs prepass inputs + SBT plumbing), but cleanly separates hit shaders per geometry class, removes all `SLW_RT_CONTACT` raster permutations, and establishes a full Vulkan RT pipeline. |

**Decision:** The user selected **Approach 3** and explicitly requested migrating `ShadowQuality::RtContact` shadows onto the full `VK_KHR_ray_tracing_pipeline` alongside RT reflections.

---

## 5. Architecture & Detailed Design

### 5.1 Vulkan RHI (`libs/rhi/vulkan`)

1. **Device Extensions & Features (`vk_device.cpp`):**
   - Require `VK_KHR_acceleration_structure`, `VK_KHR_deferred_host_operations`, and `VK_KHR_ray_tracing_pipeline` (plus `bufferDeviceAddress`, already core in Vulkan 1.2).
   - Query and enable `VkPhysicalDeviceRayTracingPipelineFeaturesKHR::rayTracingPipeline` and `VkPhysicalDeviceAccelerationStructureFeaturesKHR::accelerationStructure`.
   - Query `VkPhysicalDeviceRayTracingPipelinePropertiesKHR` (`shaderGroupHandleSize`, `shaderGroupHandleAlignment`, `shaderGroupBaseAlignment`, `maxRayRecursionDepth`).
   - Replace `supports_ray_query()` with `supports_ray_tracing()` (or expose `supports_ray_tracing_pipeline()` — *builder's call*, ensuring `VK_KHR_ray_query` is no longer required for runtime features).
   - Add `k_buffer_usage_shader_binding_table` mapping to `VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`.

2. **RT Pipeline & SBT API (`vk_device.hpp` / `vk_device.cpp`):**
   - Add `RayTracingPipelineDesc` (SPIR-V library bytes or per-stage SPIR-V, entry-point stage list, shader group definitions for General/RayGen/Miss and TrianglesHitGroup, `max_pipeline_ray_recursion_depth = 2` to allow Main-World Miss -> 3D Skybox trace, or `1` if RayGen traces 3D skybox iteratively — **Design Call:** use `max_pipeline_ray_recursion_depth = 1` and trace the 3D skybox sequentially from RayGen on main-world miss! This avoids nested RT stack memory, works on every RT GPU with depth >= 1, and keeps payload size tiny).
   - Add `create_ray_tracing_pipeline(const RayTracingPipelineDesc&)` returning `PipelineHandle`, plus `get_ray_tracing_shader_group_handles(...)` (wrapping `vkGetRayTracingShaderGroupHandlesKHR`) and SBT properties accessors (`rt_pipeline_properties()`).
   - Descriptor set layout (`Set 0`): update stage flags on existing Set 0 bindings so `VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR` can read textures, cubemaps, frame globals, draw data, lights, prop lights, and TLAS.

3. **Shader Compilation (`cmake/ShaderCompile.cmake` & `shaders/CMakeLists.txt`):**
   - Support compiling HLSL RT libraries with DXC `-T lib_6_6 -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout` (no `-E` flag) into `.spv` modules exporting `[shader("raygeneration")]`, `[shader("closesthit")]`, `[shader("anyhit")]`, and `[shader("miss")]` entry points.

### 5.2 `RtScene` Extensions (`libs/renderer/src/rt_scene.hpp`/`.cpp`)

1. **Alpha-Tested Geometries:**
   - Include `RenderPassKind::AlphaTest` world brushes and props in BLAS builds.
   - Omit `VK_GEOMETRY_OPAQUE_BIT_KHR` on alpha-tested geometries so the RT pipeline invokes the AnyHit shader; keep `VK_GEOMETRY_OPAQUE_BIT_KHR` on opaque geometries so AnyHit is skipped at hardware speed.

2. **3D Skybox BLAS & TLAS:**
   - Build a static 3D-skybox BLAS/TLAS (single static slot, since 3D skybox geometry in HL2 is static world/props; if dynamic 3D skybox props exist, include them in the 3D skybox TLAS) containing `is_3d_skybox` opaque + alpha-tested world and prop batches.
   - Bind as a separate TLAS descriptor (or slot 3 of `g_tlas[4]`, where slots `0..2` are the 3-slot main world TLAS ring and slot `3` is the static 3D skybox TLAS).
   - In RayGen, if the main-world reflection ray misses and the map has a 3D skybox (`skyScale > 0`), RayGen transforms the ray into 3D skybox space (`origin = (rayOrigin / skyScale) + skyCamOffset`, same `dir`) and traces against the 3D skybox TLAS. If that also misses, the Miss shader samples the 6-face 2D skybox!

3. **GPU Hit-Shading Metadata Buffers (Set 0):**
   - Every TLAS instance sets:
     - `instanceCustomIndex` (24-bit): index into `g_rtInstances[]` (`RtInstanceMeta`), which stores geometry class (`World`, `RigidProp`, `SkinnedProp`, `Sky3DWorld`, `Sky3DProp`), base index into `g_rtGeometries[]`, and per-instance dynamic transform / `lightEntryIndex` / `boneOffset` if needed.
     - `instanceShaderBindingTableRecordOffset`: selects the hit group (`0 = World`, `1 = RigidProp`, `2 = SkinnedProp`).
   - Each BLAS geometry (`GeometryIndex()`) maps via `g_rtInstances[InstanceID()].geomBase + GeometryIndex()` into `g_rtGeometries[]` (`RtGeometryMeta`), storing:
     - `firstIndex`, `vertexOffset`, `drawDataIndex` (index into existing `g_worldDraws` or `g_propDraws`—reusing all existing material texture indices, flags, tints, lightmap indices, and alpha-test refs without duplicating them!), and `indexFormat` (16-bit vs 32-bit).
   - Bind the existing scene vertex & index buffers (`world_vb`, `world_ib`, `prop_vb`, `prop_ib`, `skinned_vb`, `skinned_rt_ib`, plus the 3-slot `skinned_rt_pos_buffers`) as read-only `ByteAddressBuffer`s in Set 0 (adding `k_buffer_usage_storage` to those buffers when RT is supported).
   - Add 2D skybox metadata (6 face bindless texture indices, `vScale`, `hdrMode`) to `FrameGlobalsData` (or a small uniform/SSBO block) so the Miss shader evaluates the exact same 6-face skybox math as `skybox.hlsl`.

### 5.3 RT Pipeline & Shader Binding Table (`shaders/rt_pipeline.hlsl`)

- **RayGen Entry Points (3 entries in RayGen SBT region, selected by offset per `vkCmdTraceRaysKHR` call):**
  1. `RayGenContactShadow`: Reconstructs world position from 1x depth + `invViewProj`, reads world normal from the RT normal buffer, traces a shadow ray toward `g_frame.sunDirAndIntensity.xyz` (matching existing `RtContactVisibility` parameters: `tMax = 56.0`, view-depth fade `1024..2560`, normal facing fade `0..0.25`, shadow strength `0.45`), and writes `R8_UNORM` visibility to `g_rtContactVisRW`.
  2. `RayGenOpaqueReflect`: Reads 1x depth, RT normal, and reflectivity mask/envmap-strength from the opaque RT G-buffer. Skips pixels with `mask == 0` (early return). Traces `reflect(V, N)` against main TLAS; on miss, optionally traces 3D skybox TLAS; writes linear HDR RGB + hit validity to `g_rtReflectRW` (`RGBA16F`).
  3. `RayGenWaterReflect`: Reads 1x water depth and animated wave normal (`waveN`) from the water normal buffer. Skips non-water pixels. Traces `reflect(V, waveN)` against main TLAS (+ 3D skybox TLAS on miss) and writes linear HDR RGB to `g_rtWaterReflectRW` (`RGBA16F`).

- **Hit Groups (6 groups: 3 reflection hit groups + 3 shadow hit groups, or 3 hit groups with ray-type offset):**
  - *Reflection Hit Groups (World, RigidProp, SkinnedProp):*
    - **AnyHit (alpha-tested geometries only):** Fetches 3 vertex UVs using `PrimitiveIndex()` + `BuiltInTriangleIntersectionAttributes` barycentrics, samples `baseTexIndex` via `SampleLevel(..., 0)` (or coarse mip), and calls `IgnoreHit()` if `alpha < alphaTestRef`.
    - **ClosestHit:** Reconstructs interpolated world position, geometric normal, base UV, lightmap UV (World) or RGB9E5 VHV color (RigidProp), and samples albedo + displacement blend + `$detail`. Evaluates:
      - Baked BSP lightmap (World) or VHV / `PropLightingEntry` ambient cube (Props/Skinned).
      - Directional sun + non-baked dynamic lights from `g_lights` (bounded loop over non-baked point/spot lights with sphere/spot culling, since reflection rays can point outside the primary camera's cluster frustum).
      - Self-illum (`$selfillum`), unlit (`$unlit`), and Source world/3D-skybox fog (`EvalFog`).
      - Returns shaded linear HDR RGB in the ray payload (single bounce; no recursive reflection trace).
  - *Shadow Hit Group (for `RtContact`):**
    - Uses `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` (with AnyHit alpha-test for grates/foliage so fences cast accurate contact shadows, and `RAY_FLAG_SKIP_CLOSEST_HIT_SHADER` or minimal ClosestHit returning `RayTCurrent()`).

- **Miss Shaders (2 entries):**
  1. `MissReflect`: Marks `hit = false` (so RayGen can chain to 3D skybox TLAS, or on 3D skybox miss evaluates the 6-face 2D skybox texture with `vScale` and `hdrMode`).
  2. `MissShadow`: Sets `hitT = -1.0` (unoccluded).

### 5.4 Frame Graph & Forward MSAA Integration (`world_renderer.cpp`)

To integrate `vkCmdTraceRaysKHR` cleanly with the existing 4x MSAA forward renderer without rewriting forward lighting into a deferred renderer:

1. **RT Active Gate & Resolution:**
   - `rt_shadows_active = (shadow_quality == ShadowQuality::RtContact) && rhi->supports_ray_tracing()`
   - `rt_water_active = (water_detail == WaterDetail::RayTraced) && rhi->supports_ray_tracing() && scene_has_water`
   - `rt_materials_active = rt_material_reflections && rhi->supports_ray_tracing()`
   - `rt_half_res = (water_reflection_quality == WaterReflectionQuality::Medium)` — controls RT reflection target resolution (`width/2 x height/2` for `Medium`, full `1x` internal resolution for `High`). `RtContact` shadows always trace at full `1x` internal resolution to preserve crisp small-scale contact occlusion.
   - When all three RT flags are false: skip TLAS update, skip RT prepasses, skip `vkCmdTraceRaysKHR` completely, and release any lazily allocated screen-sized RT render targets.

2. **Pass Order When RT Is Active:**
   - **Step A — `RtScene::record_frame_update`:** Compute skinning (`rt_skin_cs`) + dynamic skinned BLAS refits + TLAS build + Sync2 barrier (`ACCELERATION_STRUCTURE_BUILD` -> `RAY_TRACING_SHADER`).
   - **Step B — Opaque RT Prepass (only when `rt_shadows_active || rt_materials_active`):**
     - Lightweight 1x depth + `RT_NormalMask` (`RGBA16F`: `xyz` = shading/geometric world normal, `w` = reflectivity eligibility mask `[0..1]`, `0` for matte/non-envmap surfaces) pass over visible opaque world, rigid props, and skinned props.
     - *Design Call (Matte Threshold):* A world/prop pixel writes `w > 0` only when `SLW_MAT_HAS_ENVMAP` is set AND effective reflectivity `mask * max(envTint.r, envTint.g, envTint.b) >= k_rt_envmap_threshold` (default `0.15`, tunable). Below threshold, `w = 0` so RayGen skips it and forward shading uses the parallax-corrected cubemap.
     - *Design Call (MSAA Interaction):* The RT prepass runs at 1x internal resolution and does not replace the 4x MSAA forward depth buffer; forward opaque shading samples `g_rtContactVis` and `g_rtReflect` at `int2(input.position.xy)` (or via depth/normal-aware bilateral upsampling when `rt_half_res` is active). This avoids MSAA resolve cost and keeps forward 4x MSAA silhouettes crisp.
   - **Step C — `vkCmdTraceRaysKHR` (Contact Shadows & Opaque Reflections):**
     - Sync2 barrier (`COLOR_ATTACHMENT_OUTPUT` / `LATE_FRAGMENT_TESTS` -> `RAY_TRACING_SHADER`).
     - Dispatch `RayGenContactShadow` at 1x resolution (if `rt_shadows_active`) -> writes `g_rtContactVis`.
     - Dispatch `RayGenOpaqueReflect` at 1x (`High`) or half-res (`Medium`) (if `rt_materials_active`) -> writes `g_rtReflect` (`RGBA16F`, `.a` = hit validity).
     - Sync2 barrier (`RAY_TRACING_SHADER` -> `FRAGMENT_SHADER`).
   - **Step D — Forward Opaque Shading (`world.hlsl`, `prop.hlsl`):**
     - `ShadowBakedDiffuse` / `SampleSunVisibility` simply samples `g_rtContactVis` when `SLW_FRAME_META_RT_CONTACT` is set (removing all `SLW_RT_CONTACT` inline ray-query shader permutations!).
     - `$envmap` evaluation in `world.hlsl` and `prop.hlsl` samples `g_rtReflect` when `SLW_FRAME_META_RT_REFLECT` is set and the surface passes the reflectivity threshold (using depth/normal-aware 4-tap upsampling when `rt_half_res` is true to prevent silhouette halos), blending smoothly with `SampleCubemapBlended` near the threshold or on invalid pixels.
   - **Step E — Water RT Reflections & Water Shading (when `rt_water_active`):**
     - **Skip the planar reflection render pass** completely (saving a full extra scene render pass).
     - Run a lightweight water-normal prepass at 1x (`High`) or half-res (`Medium`) for visible above-water surfaces (writing water depth + animated `waveN` into `RT_WaterNormal`).
     - Sync2 barrier -> `vkCmdTraceRaysKHR` (`RayGenWaterReflect` at matching 1x or half-res) -> writes `g_rtWaterReflect`.
     - Sync2 barrier -> `water.hlsl` samples `g_rtWaterReflect` (with depth-aware shoreline clamping when `rt_half_res` is true to prevent shoreline halos) in place of the planar reflection texture, applying `reflectTint` and physical Schlick Fresnel with cubemap fallback on invalid taps.
   - **Step F — Translucent Reflective Surfaces (Glass, etc.):**
     - *Design Call:* Translucent `$envmap` surfaces (e.g., alpha-blended windows) drawn after opaque geometry continue to use parallax-corrected `SampleCubemapBlended` in v1 (since they cannot share the single-layer opaque RT G-buffer without a multi-layer prepass).

### 5.5 Configuration, UI, & Fallback (`libs/core`, `apps/ui`, `libs/ipc`)

- Extend `WaterDetail` (`libs/core/include/slw/core/config.hpp`) with a new enumerator:
  - `Simple = 0`, `ReflectWorld = 1`, `ReflectAll = 2`, **`RayTraced = 3`** (serialized as `"ray_traced"`).
- Add `bool rt_material_reflections = false;` to `GraphicsConfig` (serialized as `rt_material_reflections = false | true`) to toggle RT reflections on shiny `$envmap` world & prop materials independently of water.
- `WaterReflectionQuality` (`Medium` = half-res, `High` = full-res) controls both planar water reflection resolution (when `WaterDetail` is `ReflectWorld`/`ReflectAll`) and RT reflection resolution (when `WaterDetail::RayTraced` or `rt_material_reflections` is active).
- Preset defaults *(Design Call)*: Keep `WaterDetail::RayTraced` and `rt_material_reflections` off on Low/Medium/High presets so existing users do not get an unexpected GPU load jump; selectable in Custom/UI.
- Expose `Ray Traced` in the `slw-ui` Water Detail dropdown and a `Ray-Traced Material Reflections` checkbox in the settings panel (both disabled with a tooltip when the GPU lacks `VK_KHR_ray_tracing_pipeline`), and pass both through TOML config and IPC updates.
- Graceful fallback: on a GPU without `VK_KHR_ray_tracing_pipeline`:
  - `WaterDetail::RayTraced` logs a one-time warning and falls back to `WaterDetail::ReflectAll` (planar + cubemap).
  - `rt_material_reflections = true` logs a one-time warning and falls back to parallax-corrected cubemaps.
  - `ShadowQuality::RtContact` logs a one-time warning and falls back to screen-space `Contact` shadows.

---

## 6. Verification & Definition of Done

1. **Build & Unit Tests:** Both `win-clang-debug` / `win-clang-release` (and/or `win-msvc-*`) build warning-free and pass `ctest` 100%, including new unit tests for:
   - SBT alignment & region stride calculations.
   - `RtScene` instance/geometry metadata packing and alpha-test geometry flags.
   - `WaterDetail::RayTraced` and `rt_material_reflections` TOML config parsing/serialization and preset detection.
2. **Vulkan Validation + Synchronization2 Validation:** Run `slw-viewer` with `VK_LAYER_VALIDATE_SYNC=1` across:
   - `background01`, `background02`, `background05` (water + reflective materials + animated characters + 3D skybox) with `RtContact` + `WaterDetail::RayTraced` + `rt_material_reflections` at both `Medium` (half-res) and `High` (full-res), and with RT off.
   - Must produce **0 `[ERR]`** validation or sync messages.
3. **Visual Inspection:** Capture and visually inspect screenshots comparing planar + cubemap vs `WaterDetail::RayTraced` + `rt_material_reflections` (`Medium` and `High`), checking wave-perturbed water reflections, shoreline/silhouette upsampling cleanly, shiny metal/wet surfaces, alpha-tested grates, animated NPCs, 3D skybox, 2D skybox, matte-surface non-mirroring, and `RtContact` shadow parity.
4. **Performance Benchmark:** Run `slw-viewer --bench 60` at 1080p in Release for `Off`, `Medium` (half-res RT), and `High` (full-res RT) to verify acceptable wallpaper frame times and confirm zero overhead when RT is disabled.

---

## 7. What's Left to the Builder

- Exact Set 0 binding slot indices for the new RT metadata / VB / IB / output textures (keeping `types.hlsli` and `vk_device.cpp` in lockstep).
- Whether to combine `RayGenContactShadow` and `RayGenOpaqueReflect` into a single `vkCmdTraceRaysKHR` dispatch when both are active, or keep them as separate RayGen dispatches.
- Exact mip-level heuristic for texture sampling inside ClosestHit/AnyHit (e.g., `SampleLevel(..., 0)` vs ray-distance LOD bias).
- Whether `RtContact` shadow rays also alpha-test non-opaque geometries or keep `RAY_FLAG_FORCE_OPAQUE` for strict parity with the previous ray-query implementation.
- Exact `k_rt_envmap_threshold` tuning value after visual inspection on HL2 background maps.
