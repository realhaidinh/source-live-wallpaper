# Vulkan Inline Ray-Query Contact Shadows Design

**Date:** 2026-12-28
**Status:** Draft (pending builder check & user approval)

## 1. Intent & Why

Add hardware-accelerated Vulkan ray tracing (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`) to the Source Live Wallpaper Engine, starting with **inline ray-query sun contact shadows** exposed as a dedicated `ShadowQuality::RtContact` graphics setting, and benchmark it against the existing shadow modes (`Off`, screen-space `Contact`, `Dynamic`, and `High`).

Today, `ShadowQuality::Contact` renders a full-resolution camera-space depth prepass into `g_shadowAtlas` and evaluates a 12-step screen-space depth raymarch (`ContactVisibility` in `shaders/common/clustered.hlsli`). Screen-space contact shadows suffer from missing off-screen/occluded casters, thickness heuristics, and the cost of a second full-scene geometry pass. Hardware inline ray queries replace that depth prepass and screen-space raymarch with exact geometric ray-triangle intersection against a TLAS/BLAS built from static world geometry, rigid props, and animated skinned characters, while working natively with 4x MSAA.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Optional Vulkan RT capability in `VkDeviceContext`:** Probe and enable `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_deferred_host_operations`, and Vulkan 1.2 `bufferDeviceAddress` when supported by the GPU/driver; non-RT GPUs continue to run with zero regressions.
- **Dedicated graphics setting:** Add `ShadowQuality::RtContact` (`"rt_contact"` in `slw.toml`, `"RT Contact (Ray Query)"` in `slw-ui`, `--shadows rt_contact` in `slw-viewer`), keeping `ShadowQuality::Contact` intact for A/B benchmarking and automatic fallback on GPUs without ray query support.
- **Full scene caster coverage:** Include static opaque world geometry, static/rigid dynamic props and brush entities, and **animated GPU-skinned characters** (via a compute skinning pass + per-frame BLAS refit).
- **Zero depth prepass:** Evaluate inline `RayQuery` directly inside Pass A fragment shaders (`world.hlsl`, `prop.hlsl`) via `SampleSunVisibility()`, preserving native 4x MSAA quality.
- **Validation & benchmark verification:** Zero Vulkan Validation + Synchronization2 Validation errors (`VK_LAYER_VALIDATE_SYNC=1`), 100% `ctest` pass in Debug and Release, visual screenshot inspection, and 1080p Release benchmarks comparing `Off`, `Contact`, `RtContact`, `Dynamic`, and `High`.

### Non-Goals
- Full ray-tracing pipelines (`VK_KHR_ray_tracing_pipeline`, shader binding tables, miss/closest-hit shaders).
- RT reflections, RT global illumination, RT ambient occlusion, or local-light RT shadows (these will build on the RHI/TLAS foundation in later phases).
- Per-triangle alpha-test evaluation inside ray traversal (`RAY_FLAG_NONE` + candidate-hit texture sampling). Translucent, water, and 3D skybox batches are excluded from the BLAS; opaque geometry uses `VK_GEOMETRY_OPAQUE_BIT_KHR` + `RAY_FLAG_FORCE_OPAQUE`.

### Anti-Goals
- Requiring `VK_KHR_ray_query` at device creation or breaking GPUs without RT hardware.
- Adding per-frame GPU or CPU overhead when `ShadowQuality != RtContact` (no compute skinning, BLAS refit, or TLAS build when `RtContact` is inactive).
- Breaking existing TOML configs or IPC wire compatibility with older enum values.

## 3. Constraints

- **Single graphics queue + Synchronization2:** All compute skinning, BLAS refit, TLAS build, and Pass A fragment ray queries run on the single graphics queue with explicit `VkMemoryBarrier2` / `VkBufferMemoryBarrier2` barriers (zero `VK_LAYER_VALIDATE_SYNC` hazards).
- **In-flight frame safety (`k_draw_ring_slots = 3`):** `WorldRenderer::record_frame()` cycles a 3-slot ring (`k_draw_ring_slots = 3`) across frames in flight without exposing `frame_slot`. All per-frame updated RT resources (skinned deformed vertex output, dynamic skinned BLASes, TLAS instance buffer, TLAS storage, scratch buffer) are 3-slot ring-buffered so frame `N` never mutates an AS or vertex buffer still being traced by frame `N-1`.
- **Shader & descriptor compatibility:** Shaders already compile via DXC with SM 6.6 (`*_6_6`) and `-fspv-target-env=vulkan1.3`. Non-RT shader variants must **not** declare `RaytracingAccelerationStructure` or emit `SPV_KHR_ray_query`, so non-RT pipelines remain valid on non-RT GPUs.
- **Bindless Set 0 lockstep:** `shaders/common/types.hlsli` and `libs/rhi/vulkan/src/vk_device.cpp` must stay in lockstep; Set 0 binding `24` is added as a 3-element array (`descriptorCount = 3`) of `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` only when `supports_ray_query()` is true, avoiding per-frame `vkUpdateDescriptorSets` hazards against frame `N-1` on the single shared Set 0 descriptor set.
- **No exceptions & strict warnings:** All runtime targets compile with `slw_no_exceptions`, `/W4` / `-Wall -Wextra -Wpedantic`, push constants `<= 128` bytes, and `static_assert(sizeof(...))` on GPU structs.

## 4. Approaches Considered

### Approach A — Inline Fragment-Shader `RayQuery` in Pass A *(Selected)*
- Compile RT variants (`SLW_RT_CONTACT=1`) of the Pass A opaque/alpha-test world and prop fragment shaders.
- Inside `SampleSunVisibility()`, trace a single short-range `RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES>` toward the sun against `g_tlas`.
- **Tradeoffs:** Eliminates the full-resolution camera depth prepass entirely and works natively at 4x MSAA with exact per-fragment world position and normal. Adds RT shader variants for the main opaque pipelines and traces on any overdrawn fragments (mitigated by PVS and front-to-back draw sorting).

### Approach B — Depth Prepass + 1x Compute `RayQuery` Visibility Mask *(Rejected)*
- Keep a 1x depth (or depth + normal) prepass, dispatch a compute shader that reconstructs world position and traces the inline `RayQuery` into a full-res `R8_UNORM` mask, and sample that mask in Pass A.
- **Tradeoffs:** Avoids RT variants in fragment shaders and guarantees 1 ray per visible pixel, but keeps the full-scene depth prepass cost, requires normal reconstruction or an extra normal prepass target, and introduces 1x-to-4x MSAA silhouette mismatch.

**Why Approach A was chosen:** HL2 maps are PVS-culled with modest overdraw, the engine defaults to 4x MSAA, and eliminating the depth prepass gives a cleaner, lower-overhead path for short-range contact shadows on RDNA 3 while directly exercising inline ray queries in the forward pass.

## 5. Architecture & Detailed Design

### 5.1 Configuration, IPC, UI, and CLI
- **`libs/core/include/slw/core/config.hpp`:** Append `RtContact = 4` to `enum class ShadowQuality : uint8_t` (preserving `Off = 0`, `Contact = 1`, `Dynamic = 2`, `High = 3` for wire/config compatibility).
- **`libs/core/src/config.cpp`:**
  - `parse_shadow_quality`: accept `"rt_contact"` (case-insensitive).
  - `to_toml_string`: return `"rt_contact"`.
  - `is_valid_graphics_config`: bump upper bound to `ShadowQuality::RtContact`.
- **`libs/ipc/src/protocol.cpp`:** No wire-format change required (`shadow_quality` is already serialized as `uint8_t` and validated via `is_valid_graphics_config`).
- **`apps/ui/src/main.cpp`:** Add `"RT Contact (Ray Query)"` as the 5th option in the Shadow detail combo box.
- **`tools/viewer/src/main.cpp`:** Accept `--shadows rt_contact` (and `"rt"` alias if convenient) and add an `RtContact` preset/case in `--bench` / CLI parsing.
- **Fallback behavior:** If `ShadowQuality::RtContact` is selected on a GPU where `rhi.supports_ray_query() == false`, `WorldRenderer` logs a warning once and transparently falls back to screen-space `ShadowQuality::Contact` behavior.

### 5.2 RHI Layer (`libs/rhi/interface` & `libs/rhi/vulkan`)
- **`libs/rhi/interface/include/slw/rhi/handles.hpp`:** Add `AccelerationStructureTag` and `using AccelerationStructureHandle = Handle<AccelerationStructureTag>;`.
- **`libs/rhi/interface/include/slw/rhi/types.hpp`:** Extend `BufferUsageFlags`:
  - `k_buffer_usage_device_address = 1u << 7u`
  - `k_buffer_usage_accel_input = 1u << 8u` (`VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR`)
  - `k_buffer_usage_accel_storage = 1u << 9u` (`VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR`)
- **`libs/rhi/vulkan/src/vk_device.cpp` & `vk_device.hpp`:**
  - During `initialize()`:
    - Enumerate device extensions and check for `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, and `VK_KHR_deferred_host_operations`.
    - Query `VkPhysicalDeviceVulkan12Features::bufferDeviceAddress`, `VkPhysicalDeviceAccelerationStructureFeaturesKHR::accelerationStructure`, and `VkPhysicalDeviceRayQueryFeaturesKHR::rayQuery`, plus `VkPhysicalDeviceAccelerationStructurePropertiesKHR` (`minAccelerationStructureScratchOffsetAlignment`).
    - Enable them only when all are supported; expose `supports_ray_query() const noexcept` and `min_as_scratch_alignment() const noexcept`.
    - Pass `VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT` to VMA when `bufferDeviceAddress` is enabled.
  - Descriptor Set 0:
    - When `supports_ray_query()` is true, include binding `24` (`VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`, `descriptorCount = 3`, `stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT`, `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT`) and add `{ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 3 }` to the descriptor pool.
    - When `supports_ray_query()` is false, keep the exact 24-binding (`0..23`) layout.
  - Buffer & AS helpers:
    - `get_buffer_device_address(BufferHandle) const noexcept`
    - `create_acceleration_structure(VkAccelerationStructureTypeKHR type, uint64_t size_bytes, std::string_view debug_name)` (backed by a VMA buffer with `k_buffer_usage_accel_storage | k_buffer_usage_device_address`)
    - `destroy_acceleration_structure(AccelerationStructureHandle)`
    - `get_vk_acceleration_structure(AccelerationStructureHandle) const noexcept`
    - `get_as_device_address(AccelerationStructureHandle) const noexcept`
    - `bind_global_tlas(uint32_t slot, AccelerationStructureHandle)` (updates Set 0 binding 24 array element `slot` in `[0..2]` via `VkWriteDescriptorSetAccelerationStructureKHR`, called only on TLAS creation/reallocation while GPU is idle — zero per-frame descriptor updates).

### 5.3 Acceleration Structure & Compute Skinning Pipeline (`libs/renderer`)
- **Zero-copy static vertex/index buffers:** When `rhi.supports_ray_query()` is true, `upload_scene()` adds `k_buffer_usage_device_address | k_buffer_usage_accel_input` to `vertex_buffer`, `index_buffer`, `prop_vertex_buffer`, `prop_index_buffer`, and `skinned_index_buffer`, and adds `k_buffer_usage_storage` to `skinned_vertex_buffer` (so `rt_skin_cs` can read `GpuSkinnedVertex` directly).
- **Static BLASes (built once via `submit_one_shot` in `upload_scene()` or lazily on first `RtContact` frame):**
  - **Static World BLAS:** One BLAS containing all static opaque world batches (`!is_sky3d`, `!is_translucent`, `!is_water`, `!is_alpha_test`, `dynamic_entity_id == k_invalid_index`), with `VK_GEOMETRY_OPAQUE_BIT_KHR` and `VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR`.
  - **Dynamic Brush Entity BLASes:** One local-space BLAS per dynamic brush entity (`dynamic_entity_id != k_invalid_index`), placed in the TLAS each frame with its current `model_matrix`.
  - **Static & Rigid Prop BLASes:** One local-space BLAS per unique rigid prop mesh/range (opaque batches only), placed in the TLAS each frame (or cached for static props) with each instance's world transform (`model_pos`, `model_quat`).
- **Animated Skinned Characters (per-frame compute skinning + BLAS refit):**
  - New compute shader `shaders/rt_skin.hlsl` (`rt_skin_cs`, `[numthreads(64, 1, 1)]`):
    - Reads rest-pose `GpuSkinnedVertex` (position + 4 bone weights + 4 bone indices) and `g_boneMatrices` (Set 0 binding 12) using push constants (`srcVertexOffset`, `dstVertexOffset`, `vertexCount`, `boneOffset` — plus raw buffer device address or a bound SSBO).
    - Writes deformed local-space `float3` positions (`12` bytes per vertex) into the current ring slot's deformed vertex buffer (`skinned_rt_pos_buffer[ring_slot]`, with `k_buffer_usage_storage | k_buffer_usage_device_address | k_buffer_usage_accel_input`).
  - Each active skinned character entity gets a 3-slot ring-buffered dynamic BLAS (`blas[k_draw_ring_slots]`) built with `VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR`.
    - First time a ring slot's BLAS is built: `VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR`.
    - Subsequent frames on that slot (while vertex/index topology and body group are unchanged): `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` (in-place refit). If body group changes, rebuild with `BUILD`.
- **Per-Frame TLAS (`tlas[k_draw_ring_slots]`):**
  - 3-slot ring-buffered host-visible `VkAccelerationStructureInstanceKHR[]` buffer (`tlas_instances_buffer[ring_slot]`), 3-slot TLAS (`tlas[ring_slot]`), and 3-slot scratch buffer (`rt_scratch_buffer[ring_slot]`). All 3 TLAS handles are bound once to Set 0 binding 24 slots `[0..2]` at creation/resize time (while GPU is idle).
  - Each frame when `RtContact` is active:
    1. Dispatch `rt_skin_cs` for all visible/active skinned characters.
    2. Sync2 barrier: `COMPUTE_SHADER (SHADER_WRITE)` -> `ACCELERATION_STRUCTURE_BUILD (ACCELERATION_STRUCTURE_READ)`.
    3. Record `vkCmdBuildAccelerationStructuresKHR` for skinned character BLAS builds/refits.
    4. Sync2 barrier: `ACCELERATION_STRUCTURE_BUILD (ACCELERATION_STRUCTURE_WRITE)` -> `ACCELERATION_STRUCTURE_BUILD (ACCELERATION_STRUCTURE_READ)`.
    5. Populate `tlas_instances_buffer[ring_slot]` (static world + static props + visible dynamic rigid props/brushes + visible skinned characters) and record `vkCmdBuildAccelerationStructuresKHR` for `tlas[ring_slot]`.
    6. Sync2 barrier: `ACCELERATION_STRUCTURE_BUILD (ACCELERATION_STRUCTURE_WRITE)` -> `FRAGMENT_SHADER (ACCELERATION_STRUCTURE_READ)`.
    7. Pack the dynamically uniform `ring_slot` (`0..2`) into `FrameGlobalsData::shadowAndVolMeta.w` (e.g., bits `[8..9]`) so Pass A shaders trace against `g_tlas[tlasSlot]` with zero per-frame descriptor updates.
- **Idle-mode zero overhead:** When `gfx.shadow_quality != ShadowQuality::RtContact`, skip all per-frame skinning dispatches, BLAS refits, and TLAS builds.

### 5.4 Shader Integration (`shaders/`)
- **`shaders/common/types.hlsli`:**
  - Add `static const uint SLW_FRAME_META_RT_CONTACT = 1u << 2u;` and `static const uint SLW_FRAME_META_TLAS_SLOT_SHIFT = 8u;` (2-bit dynamically uniform ring slot index `0..2`).
  - Under `#ifdef SLW_RT_CONTACT`:
    `[[vk::binding(24, 0)]] RaytracingAccelerationStructure g_tlas[3];`
- **`shaders/common/clustered.hlsli`:**
  - Implement `RtContactVisibility(float3 worldPos, float3 N, float viewDepth)`:
    - Early-out if `facing = dot(N, sunDir) <= 0.0f` or `viewDepth >= 2560.0f`.
    - Trace a single ray from `origin = worldPos + N * normalOffset` along `dir = normalize(sunDir)` with `tMin = max(0.5f, viewDepth * 0.001f)` and `tMax = 56.0f` using `RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES>`.
    - If `q.CommittedStatus() == COMMITTED_TRIANGLE_HIT`:
      - Compute `tNorm = saturate(q.CommittedRayT() / 56.0f)`.
      - Compute `fade = (1.0f - smoothstep(1024.0f, 2560.0f, viewDepth)) * smoothstep(0.0f, 0.25f, facing)`.
      - Return `1.0f - 0.45f * fade * (1.0f - tNorm) * (1.0f - tNorm)` (matching the visual strength and falloff curve of screen-space `ContactVisibility`).
    - Otherwise return `1.0f`.
  - In `SampleSunVisibility()`:
    - Under `#if defined(SLW_RT_CONTACT) && !defined(SLW_MONITOR_CAMERA) && !defined(SLW_PLANAR_CLIP)`, call `RtContactVisibility(worldPos, N, viewDepth)`.
- **`shaders/CMakeLists.txt`:**
  - Add `rt_skin_cs` (`shaders/rt_skin.hlsl`, `cs_6_6`).
  - Add `SLW_RT_CONTACT=1` fragment shader variants for the main Pass A world and prop shaders (`world_rt_ps`, `world_baked_rt_ps`, `world_local_rt_ps`, `world_terrain_rt_ps`, `world_local_terrain_rt_ps`, `world_simple_rt_ps`, `world_simple_baked_rt_ps`, `world_simple_local_rt_ps`, `world_alphatest_rt_ps`, `prop_rt_ps`, `prop_simple_rt_ps`, `prop_alphatest_rt_ps`, `prop_simple_alphatest_rt_ps`, `prop_coverage_rt_ps`, `prop_simple_coverage_rt_ps`).
  - `WorldRenderer` only loads these `.spv` files and creates RT pipelines when `rhi.supports_ray_query()` is true, selecting them in Pass A when `rt_contact_active` is true.

### 5.5 Profiling & Benchmarking
- Record the RT prep phase (compute skinning + BLAS refits + TLAS build) inside the existing `FrameGpuQuery` shadow timestamp bracket (`[1]` -> `[2]`, `after_shadow_depth`), which is otherwise idle in `RtContact` mode because no shadow map or depth prepass is rendered.
- Benchmark on `background01`, `background02`, and `background05` (1920x1080 Release, `--bench 60`) comparing:
  1. `Off`
  2. `Contact` (screen-space depth prepass + 12-step raymarch)
  3. `RtContact` (inline ray query + compute skinning + BLAS/TLAS)
  4. `Dynamic` (2-cascade CSM)
  5. `High` (3-cascade CSM 4K)
- Verify with `VK_LAYER_VALIDATE_SYNC=1` screenshot captures on `background01` and `background02` (0 validation/sync errors) and visual comparison against `Contact`.

## 6. Left to the Builder

- Exact scratch buffer allocation/growth strategy (single shared per-frame scratch buffer sized to `max(max_blas_update_scratch, tlas_build_scratch)` with `minAccelerationStructureScratchOffsetAlignment` alignment).
- How `rt_skin_cs` binds `skinned_vertex_buffer` and `skinned_rt_pos_buffer` (either via `k_buffer_usage_device_address` / `vk::BufferPointer` or dedicated Set 0 bindings / descriptor set — whichever is cleanest with DXC SM 6.6 + `VK_LAYER_VALIDATE_SYNC`).
- Exact `normalOffset` and `tMin` constants to eliminate self-intersection acne on grazing BSP/prop triangles.
- Whether static world-space props are merged into a single static BLAS or instanced per prop mesh in the TLAS.
- Unit tests for `ShadowQuality::RtContact` TOML/IPC round-trip and RHI/renderer RT smoke tests.
