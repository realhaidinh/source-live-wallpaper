# Vulkan Inline Ray-Query Contact Shadows Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement optional Vulkan hardware ray tracing (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`) for inline fragment-shader sun contact shadows — covering static world geometry, rigid props/brushes, and compute-skinned animated characters — exposed as a separate `ShadowQuality::RtContact` graphics option, then validate and benchmark it at 1080p.

**Architecture:** `VkDeviceContext` optionally enables `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_deferred_host_operations`, and `bufferDeviceAddress`, extending bindless Set 0 with 3-slot ring-buffered TLAS descriptors (`binding 24`) and skinned-RT buffers (`bindings 25..26`) plus `COMPUTE_BIT` on `g_boneMatrices` (`binding 12`). A dedicated `libs/renderer/src/rt_scene.{hpp,cpp}` builds static BLASes once on `upload_scene()` and per-frame dispatches `rt_skin_cs` + dynamic skinned BLAS refits + TLAS build inside the 3-slot ring with Synchronization2 barriers. Pass A selects `SLW_RT_CONTACT=1` world/prop fragment shaders that trace a single short-range `RayQuery` in `SampleSunVisibility()`, dropping the full-res depth prepass.

**Tech Stack:** C++23 (`slw_no_exceptions`), Vulkan 1.3 (Volk + VMA + Sync2 + Dynamic Rendering), HLSL SM 6.6 -> SPIR-V via DXC (`-fspv-target-env=vulkan1.3`), doctest, Dear ImGui (`slw-ui`), `slw-viewer`.

**Spec:** [2026-12-28-vulkan-rt-contact-shadows-design.md](file:///e:/dev/source-live-wallpaper/docs/superpowers/specs/2026-12-28-vulkan-rt-contact-shadows-design.md)

## Global Constraints

- C++23, STL-style `snake_case` naming (`PascalCase` types/scoped enums, `m_snake_case` private members, `k_snake_case` constants), `.clang-format` formatting, zero exceptions in non-test targets (`slw_no_exceptions`), `/W4` and `-Wall -Wextra -Wpedantic` warning-free.
- Single graphics queue with explicit Synchronization2 barriers (`VkMemoryBarrier2` / `VkBufferMemoryBarrier2`); zero `VK_LAYER_VALIDATE_SYNC=1` errors.
- 3-slot ring buffering (`k_draw_ring_slots = 3`) for all per-frame updated RT resources (`tlas[3]`, `tlas_instances_buffer[3]`, `skinned_rt_pos_buffer[3]`, `skinned_blas[3]`, `rt_scratch_buffer[3]`); zero per-frame `vkUpdateDescriptorSets` calls.
- Bindless Set 0 lockstep between `shaders/common/types.hlsli` and `libs/rhi/vulkan/src/vk_device.cpp`; non-RT shaders must not declare `RaytracingAccelerationStructure` or require `SPV_KHR_ray_query`.
- Preserve TOML/IPC backward compatibility: `ShadowQuality::RtContact = 4` appended after `High = 3`.
- Push constants `<= 128` bytes; `static_assert(sizeof(...))` on every GPU struct.
- Zero per-frame RT work when `ShadowQuality != RtContact`; graceful fallback to screen-space `Contact` if `RtContact` is selected on a GPU with `supports_ray_query() == false`.
- Build with VS `vcvars64.bat` initialized; verify both Debug and Release (`win-clang-debug` / `win-clang-release` or `win-msvc-*`) and 100% `ctest` pass.

## Review Focus

1. **Zero-geometry or empty-scene TLAS build (e.g., `upload_scene()` with 0 opaque batches or 0 skinned props):** `RtScene` must never issue a zero-instance or null-buffer `vkCmdBuildAccelerationStructuresKHR` or leave `g_tlas` unbound when tracing; either skip RT contact cleanly (`rt_contact_active = false`) or fall back to unshadowed visibility. (Pinned in Task 4.)
2. **Skinned character body-group switch or entity visibility toggle mid-session:** Switching a skinned entity's `body_group` changes its active triangle/vertex topology, which is illegal for `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR`; `RtScene` must detect topology changes per ring slot and force `MODE_BUILD_KHR`, and exclude invisible entities (`!visible`) from the TLAS. (Pinned in Task 4.)
3. **Runtime graphics config switching (`Off` <-> `Contact` <-> `RtContact` <-> `High`) and `unload_scene()` / map reload:** Switching into `RtContact` after loading a scene in `Off` mode must still have valid BLAS/TLAS (or lazily build them), and switching out or unloading must destroy all AS/buffers cleanly without leaking VMA allocations or hitting `VUID-vkDestroyBuffer-buffer-00922`. (Pinned in Task 5.)
4. **Non-RT GPU fallback:** When `supports_ray_query() == false` and `ShadowQuality::RtContact` is requested, `WorldRenderer` must log a warning once and route to screen-space `Contact` (including allocating the camera depth target) without attempting to load RT shaders or bind TLAS. (Pinned in Task 5.)
5. **16-bit vs 32-bit packed index buffers and signed `base_vertex`:** `WorldRenderer` packs world/prop/skinned index buffers to `VK_INDEX_TYPE_UINT16` with per-batch `base_vertex` when possible; `VkAccelerationStructureGeometryTrianglesDataKHR::indexType` and `VkAccelerationStructureBuildRangeInfoKHR::firstVertex` + `primitiveOffset` must match the exact uploaded index type and byte offset, otherwise BLAS triangles corrupt or crash the GPU. (Pinned in Task 4.)

---

## File Structure

- **Modify:** `libs/core/include/slw/core/config.hpp`, `libs/core/src/config.cpp` — add `ShadowQuality::RtContact = 4`, TOML parse/serialize (`"rt_contact"`), validation bound.
- **Modify:** `apps/ui/src/main.cpp` — add `"RT Contact (Ray Query)"` to the Shadow detail combo box.
- **Modify:** `tools/viewer/src/main.cpp` — accept `--shadows rt_contact` (and `rt`) and add an `RtContact` stage in the graphics stress/matrix test.
- **Modify:** `tests/test_core.cpp`, `tests/test_ipc.cpp` — unit tests for `ShadowQuality::RtContact` TOML and IPC round-trip.
- **Modify:** `libs/rhi/interface/include/slw/rhi/handles.hpp`, `libs/rhi/interface/include/slw/rhi/types.hpp` — add `AccelerationStructureHandle` and RT `BufferUsageFlags`.
- **Modify:** `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`, `libs/rhi/vulkan/src/vk_device.cpp`, `libs/rhi/vulkan/src/vk_device_stub.cpp` — optional RT extensions/features, Set 0 bindings 24..26, `g_boneMatrices` `COMPUTE_BIT`, BDA + AS create/destroy/bind helpers.
- **Create:** `shaders/rt_skin.hlsl` — compute shader deforming `GpuSkinnedVertex` into local-space `float3` positions per ring slot.
- **Modify:** `shaders/common/types.hlsli`, `shaders/common/clustered.hlsli`, `shaders/CMakeLists.txt` — `SLW_FRAME_META_RT_CONTACT`, `SLW_FRAME_META_TLAS_SLOT_SHIFT`, `g_tlas[3]`, `RtContactVisibility()`, and `SLW_RT_CONTACT=1` shader variants.
- **Create:** `libs/renderer/src/rt_scene.hpp`, `libs/renderer/src/rt_scene.cpp` — owns static BLASes, 3-slot dynamic skinned BLASes, 3-slot TLAS + scratch + instance buffers, `rt_skin_cs` dispatch, and Sync2 barriers.
- **Modify:** `libs/renderer/CMakeLists.txt`, `libs/renderer/src/world_renderer.cpp` — wire `RtScene`, add RT buffer usage flags on `upload_scene()`, load/select RT Pass A pipelines, record RT prep in GPU query `[1]..[2]`, handle non-RT fallback.
- **Test:** `tests/test_rhi.cpp` (or existing renderer/RHI test target) — RHI RT capability + AS lifecycle smoke test and `RtScene` edge-case tests.

---

### Task 1: Add `ShadowQuality::RtContact` to Config, IPC, UI, and Viewer

**Files:**
- Modify: `libs/core/include/slw/core/config.hpp:63-68`
- Modify: `libs/core/src/config.cpp:159-178,330-336`
- Modify: `apps/ui/src/main.cpp:950-975`
- Modify: `tools/viewer/src/main.cpp:400-416,1150-1170`
- Test: `tests/test_core.cpp:605-655`, `tests/test_ipc.cpp:140-170,370-395`

**Interfaces:**
- Produces:
  - `slw::ShadowQuality::RtContact = 4`
  - TOML string `"rt_contact"` in `parse_shadow_quality` / `to_toml_string`
  - `is_valid_graphics_config` accepting `ShadowQuality::RtContact`
  - `slw-viewer --shadows rt_contact`

- [ ] **Step 1: Write failing unit tests in `tests/test_core.cpp` and `tests/test_ipc.cpp`**

In `tests/test_core.cpp`, add assertions next to the existing `ShadowQuality::Contact` / `Dynamic` tests:
```cpp
auto rt_contact = slw::parse_config("[graphics]\nshadow_quality = \"rt_contact\"\n");
REQUIRE(rt_contact.has_value());
CHECK(rt_contact->graphics.shadow_quality == slw::ShadowQuality::RtContact);
CHECK(slw::is_valid_graphics_config(rt_contact->graphics));
auto serialized = slw::serialize_config(*rt_contact);
CHECK(serialized.find("shadow_quality = \"rt_contact\"") != std::string::npos);
```
In `tests/test_ipc.cpp`, add a round-trip test for `SetGraphicsPayload` with `graphics.shadow_quality = slw::ShadowQuality::RtContact`.

- [ ] **Step 2: Run `ctest` on `test_core` and `test_ipc` to confirm failure**

Run (with `vcvars64.bat` initialized):
`cmake --build --preset win-clang-debug --target test_core test_ipc`
Expected: FAIL to compile (`ShadowQuality::RtContact` not declared).

- [ ] **Step 3: Implement `ShadowQuality::RtContact` across config, UI, and viewer**

- In `libs/core/include/slw/core/config.hpp`: append `RtContact = 4,` to `enum class ShadowQuality : uint8_t`.
- In `libs/core/src/config.cpp`: handle `"rt_contact"` in `parse_shadow_quality`, return `"rt_contact"` in `to_toml_string`, and update `is_valid_graphics_config` upper bound to `ShadowQuality::RtContact`.
- In `apps/ui/src/main.cpp`: add `"RT Contact (Ray Query)"` to `k_shadow_labels[]` and update the combo loop bound from `4` to `5`.
- In `tools/viewer/src/main.cpp`: accept `"rt_contact"` and `"rt"` in `--shadows`, and include an `RtContact` stage in the viewer's graphics-config matrix test.

- [ ] **Step 4: Build and run `test_core` and `test_ipc`**

Run: `cmake --build --preset win-clang-debug --target test_core test_ipc slw-ui slw-viewer && ctest --preset win-clang-debug -R "core|ipc" --output-on-failure`
Expected: Build succeeds with 0 warnings; all core & IPC tests PASS.

- [ ] **Step 5: Commit**

```bash
git add libs/core/include/slw/core/config.hpp libs/core/src/config.cpp apps/ui/src/main.cpp tools/viewer/src/main.cpp tests/test_core.cpp tests/test_ipc.cpp
git commit -m "feat(config): add ShadowQuality::RtContact graphics setting"
```

---

### Task 2: Add Optional Vulkan Ray Query & Acceleration Structure Support to RHI

**Files:**
- Modify: `libs/rhi/interface/include/slw/rhi/handles.hpp`
- Modify: `libs/rhi/interface/include/slw/rhi/types.hpp`
- Modify: `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`
- Modify: `libs/rhi/vulkan/src/vk_device.cpp`
- Modify: `libs/rhi/vulkan/src/vk_device_stub.cpp`
- Test: `tests/test_rhi.cpp` (or add a doctest case to the existing RHI/renderer test target in `tests/CMakeLists.txt`)

**Interfaces:**
- Produces:
  - `slw::rhi::AccelerationStructureHandle`
  - `slw::rhi::k_buffer_usage_device_address` (`1u << 7u`), `k_buffer_usage_accel_input` (`1u << 8u`), `k_buffer_usage_accel_storage` (`1u << 9u`)
  - `slw::rhi::vk::k_rt_ring_slots = 3`
  - `VkDeviceContext::supports_ray_query() const noexcept -> bool`
  - `VkDeviceContext::min_as_scratch_alignment() const noexcept -> uint32_t`
  - `VkDeviceContext::get_buffer_device_address(BufferHandle) const noexcept -> VkDeviceAddress`
  - `VkDeviceContext::create_acceleration_structure(VkAccelerationStructureTypeKHR type, uint64_t size_bytes, std::string_view debug_name) -> Result<AccelerationStructureHandle>`
  - `VkDeviceContext::destroy_acceleration_structure(AccelerationStructureHandle) -> void`
  - `VkDeviceContext::get_vk_acceleration_structure(AccelerationStructureHandle) const noexcept -> VkAccelerationStructureKHR`
  - `VkDeviceContext::get_as_device_address(AccelerationStructureHandle) const noexcept -> VkDeviceAddress`
  - `VkDeviceContext::bind_global_tlas(uint32_t slot, AccelerationStructureHandle handle) -> void`
  - `VkDeviceContext::bind_global_rt_skin_buffers(BufferHandle src_skinned_vb, std::span<const BufferHandle, 3> dst_pos_buffers) -> void`

- [ ] **Step 1: Add RHI RT smoke test in `tests/`**

Check `tests/CMakeLists.txt` for existing RHI/Vulkan tests (or add a test case that initializes a headless `VkDeviceContext` or exercises `create_buffer` with `k_buffer_usage_device_address` + `create_acceleration_structure` + `destroy_acceleration_structure` when `supports_ray_query()` is true, and verifies `get_buffer_device_address != 0` and `get_as_device_address != 0`).

- [ ] **Step 2: Run build to verify the new test fails to compile before implementation**

Run: `cmake --build --preset win-clang-debug --target test_rhi` (or the owning test target)
Expected: FAIL (`AccelerationStructureHandle` / `supports_ray_query` not declared).

- [ ] **Step 3: Implement RHI types, extensions, Set 0 bindings 24..26, and AS helpers**

- `handles.hpp`: add `struct AccelerationStructureTag {};` and `using AccelerationStructureHandle = Handle<AccelerationStructureTag>;`.
- `types.hpp`: add `k_buffer_usage_device_address = 1u << 7u`, `k_buffer_usage_accel_input = 1u << 8u`, `k_buffer_usage_accel_storage = 1u << 9u`.
- `vk_device.cpp`:
  - Map the 3 new `BufferUsageFlags` in `to_vk_buffer_usage()` (`VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`, `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR`, `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR`).
  - In `initialize()`: enumerate device extensions once; check for `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_deferred_host_operations`. Chain `VkPhysicalDeviceVulkan12Features`, `VkPhysicalDeviceAccelerationStructureFeaturesKHR`, and `VkPhysicalDeviceRayQueryFeaturesKHR` into `vkGetPhysicalDeviceFeatures2`, and `VkPhysicalDeviceAccelerationStructurePropertiesKHR` into `vkGetPhysicalDeviceProperties2`.
  - When all required extensions and features (`bufferDeviceAddress`, `accelerationStructure`, `rayQuery`) are supported: enable them on `VkDeviceCreateInfo`, store `m_impl->supports_ray_query = true` and `m_impl->min_as_scratch_alignment`, pass `VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT` to VMA, and log `"Vulkan ray query: ENABLED (scratch align {} B)"`.
  - Update `bindings[12].stageFlags` (`g_boneMatrices`) to include `VK_SHADER_STAGE_COMPUTE_BIT`.
  - When `supports_ray_query` is true, extend Set 0 layout from 24 to 27 bindings:
    - `binding 24`: `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`, `descriptorCount = 3`, `stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT`, `PARTIALLY_BOUND_BIT`.
    - `binding 25`: `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`, `descriptorCount = 1`, `stageFlags = VK_SHADER_STAGE_COMPUTE_BIT`, `PARTIALLY_BOUND_BIT` (`g_rtSkinnedSrc`).
    - `binding 26`: `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`, `descriptorCount = 3`, `stageFlags = VK_SHADER_STAGE_COMPUTE_BIT`, `PARTIALLY_BOUND_BIT` (`g_rtSkinnedDst[3]`).
    - Add `{ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 3 }` to `pool_sizes` when `supports_ray_query` is true.
  - Implement `AccelerationStructureSlot` pool (generation-checked handle table mirroring `BufferSlot`), `create_acceleration_structure`, `destroy_acceleration_structure`, `get_vk_acceleration_structure`, `get_as_device_address`, `get_buffer_device_address`, `bind_global_tlas`, and `bind_global_rt_skin_buffers`. Clean up any leaked AS handles in `shutdown()`.
- `vk_device_stub.cpp`: add matching stub implementations.

- [ ] **Step 4: Build and run RHI tests + full `ctest`**

Run: `cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure`
Expected: Build succeeds with 0 warnings; all tests PASS (and on Radeon 780M, RT smoke test verifies `supports_ray_query() == true` and non-zero BDA/AS device addresses).

- [ ] **Step 5: Commit**

```bash
git add libs/rhi tests
git commit -m "feat(rhi): add optional VK_KHR_ray_query and acceleration structure support"
```

---

### Task 3: Add Compute Skinning Shader (`rt_skin.hlsl`) and Inline Ray-Query Contact Shadow Shaders

**Files:**
- Create: `shaders/rt_skin.hlsl`
- Modify: `shaders/common/types.hlsli`
- Modify: `shaders/common/clustered.hlsli`
- Modify: `shaders/CMakeLists.txt`

**Interfaces:**
- Consumes: Set 0 bindings 12 (`g_boneMatrices`), 24 (`g_tlas[3]`), 25 (`g_rtSkinnedSrc`), 26 (`g_rtSkinnedDst[3]`).
- Produces:
  - `RtSkinPushConstants` (32 bytes, `static_assert` matched on C++ side): `uint srcVertexOffset; uint dstVertexOffset; uint vertexCount; uint boneOffset; uint ringSlot; uint _pad0; uint _pad1; uint _pad2;`
  - `SLW_FRAME_META_RT_CONTACT = 1u << 2u` and `SLW_FRAME_META_TLAS_SLOT_SHIFT = 8u` in `types.hlsli`
  - `RtContactVisibility(float3 worldPos, float3 N, float viewDepth)` in `clustered.hlsli`
  - Compiled SPIR-V targets: `rt_skin_cs.spv` and `*_rt_ps.spv` variants for Pass A world & prop fragment shaders.

- [ ] **Step 1: Add `SLW_FRAME_META_RT_CONTACT`, `g_tlas[3]`, and `RtSkinPushConstants` to `shaders/common/types.hlsli`**

- Add `SLW_FRAME_META_RT_CONTACT = 1u << 2u` and `SLW_FRAME_META_TLAS_SLOT_SHIFT = 8u`.
- Under `#ifdef SLW_RT_CONTACT`, declare `[[vk::binding(24, 0)]] RaytracingAccelerationStructure g_tlas[3];`.
- Under `#ifdef SLW_RT_SKIN`, declare:
  - `[[vk::binding(25, 0)]] ByteAddressBuffer g_rtSkinnedSrc;` (32-byte `GpuSkinnedVertex`: `float3 pos` at offset 0, `uint packedWeights` UNORM8x4 at offset 24, `uint packedIndices` UINT8x4 at offset 28)
  - `[[vk::binding(26, 0)]] RWByteAddressBuffer g_rtSkinnedDst[3];` (12-byte `float3` deformed local position per vertex)
  - `struct RtSkinPushConstants { uint srcVertexOffset; uint dstVertexOffset; uint vertexCount; uint boneOffset; uint ringSlot; uint _pad0; uint _pad1; uint _pad2; };`

- [ ] **Step 2: Create `shaders/rt_skin.hlsl`**

Implement `[numthreads(64, 1, 1)] void CSMain(uint3 tid : SV_DispatchThreadID)`:
- Bounds-check `tid.x >= g_pc.vertexCount`.
- Load `pos = asfloat(g_rtSkinnedSrc.Load3(srcByteOffset))`, `wRaw = g_rtSkinnedSrc.Load(srcByteOffset + 24u)`, `iRaw = g_rtSkinnedSrc.Load(srcByteOffset + 28u)`.
- Unpack UNORM8x4 weights (`/ 255.0f`) and UINT8x4 bone indices (`(iRaw >> {0,8,16,24}) & 0xFFu`).
- Blend the 4 `3x4` bone matrices from `g_boneMatrices[(g_pc.boneOffset + idx) * 3u + {0,1,2}]` identically to `prop.hlsl` `VSMain`.
- Compute `float3 deformed = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4))` and store via `g_rtSkinnedDst[g_pc.ringSlot].Store3(dstByteOffset, asuint(deformed))`.

- [ ] **Step 3: Implement `RtContactVisibility()` in `shaders/common/clustered.hlsli`**

Under `#if defined(SLW_RT_CONTACT) && !defined(SLW_MONITOR_CAMERA) && !defined(SLW_PLANAR_CLIP)`:
- Check `facing = dot(N, g_frame.sunDirAndIntensity.xyz)`; return `1.0f` if `facing <= 0.0f || viewDepth >= 2560.0f`.
- Extract `uint tlasSlot = (g_frame.shadowAndVolMeta.w >> SLW_FRAME_META_TLAS_SLOT_SHIFT) & 3u;`.
- Build `RayDesc ray`:
  - `Origin = worldPos + N * max(0.35f, viewDepth * 0.0008f)`
  - `Direction = normalize(g_frame.sunDirAndIntensity.xyz)`
  - `TMin = max(0.25f, viewDepth * 0.0005f)`
  - `TMax = 56.0f`
- Trace `RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;` with `q.TraceRayInline(g_tlas[tlasSlot], 0u, 0xFFu, ray); q.Proceed();`.
- If `q.CommittedStatus() == COMMITTED_TRIANGLE_HIT`:
  - `float tNorm = saturate(q.CommittedRayT() / 56.0f);`
  - `float fade = (1.0f - smoothstep(1024.0f, 2560.0f, viewDepth)) * smoothstep(0.0f, 0.25f, facing);`
  - Return `1.0f - 0.45f * fade * (1.0f - tNorm) * (1.0f - tNorm);`
- Wire `RtContactVisibility()` at the top of `SampleSunVisibility()` (guarded by `SLW_FRAME_META_RT_CONTACT` bit so the shader is safe even if bound with sun disabled), and include `SLW_FRAME_META_RT_CONTACT` in `ShadowBakedDiffuse()`'s early-out check!

- [ ] **Step 4: Register `rt_skin_cs` and `SLW_RT_CONTACT=1` Pass A shader variants in `shaders/CMakeLists.txt`**

Add `rt_skin_cs` (`DEFINES SLW_RT_SKIN=1`) and `SLW_RT_CONTACT=1` variants for the Pass A opaque/alpha-test world & prop pixel shaders:
- `world_rt_ps`, `world_baked_rt_ps`, `world_local_rt_ps`, `world_terrain_rt_ps`, `world_local_terrain_rt_ps`, `world_simple_rt_ps`, `world_simple_baked_rt_ps`, `world_simple_local_rt_ps`, `world_alphatest_rt_ps`
- `prop_rt_ps`, `prop_simple_rt_ps`, `prop_alphatest_rt_ps`, `prop_simple_alphatest_rt_ps`, `prop_coverage_rt_ps`, `prop_simple_coverage_rt_ps`

- [ ] **Step 5: Build `slw_shaders` to verify DXC compiles every shader cleanly**

Run: `cmake --build --preset win-clang-debug --target slw_shaders`
Expected: All `.spv` targets compile with 0 errors and 0 warnings; non-RT `.spv` targets remain untouched.

- [ ] **Step 6: Commit**

```bash
git add shaders
git commit -m "feat(shaders): add rt_skin_cs and SLW_RT_CONTACT inline ray query shaders"
```

---

### Task 4: Implement `RtScene` (Static/Dynamic BLAS, Compute Skinning, and 3-Slot Ring TLAS)

**Files:**
- Create: `libs/renderer/src/rt_scene.hpp`
- Create: `libs/renderer/src/rt_scene.cpp`
- Modify: `libs/renderer/CMakeLists.txt`
- Test: `tests/test_rhi.cpp` (or `tests/test_renderer.cpp`) — unit/smoke tests for Review Focus #1 (empty scene), #2 (body-group change forces `BUILD` + invisible excluded), and #5 (16-bit vs 32-bit index stride & `firstVertex`).

**Interfaces:**
- Consumes: Task 2 `VkDeviceContext` AS/BDA helpers; Task 3 `rt_skin_cs.spv` and `RtSkinPushConstants`.
- Produces (`slw::renderer::RtScene`):
  - `VoidResult initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir)`
  - `void shutdown()`
  - `VoidResult build_static(const RtStaticSceneInput& input)` — builds static world opaque BLAS, dynamic brush entity BLASes, unique rigid prop mesh BLASes, and allocates 3-slot ring buffers (`skinned_rt_pos_buffer[3]`, `tlas[3]`, `tlas_instances_buffer[3]`, `rt_scratch_buffer[3]`) + binds Set 0 bindings 24..26.
  - `void unload_scene()` — destroys all scene BLASes, TLASes, and scratch/skinning buffers cleanly (caller ensures GPU idle).
  - `bool has_valid_tlas() const noexcept`
  - `bool record_frame_update(VkCommandBuffer cmd, uint32_t ring_slot, const RtFrameUpdateInput& input)` — runs `rt_skin_cs`, Sync2 barrier, skinned BLAS build/refit (forcing `BUILD` on first slot use or `body_group` topology change), Sync2 barrier, writes `VkAccelerationStructureInstanceKHR[]` (skipping invisible entities) and builds `tlas[ring_slot]`, then emits `AS_BUILD -> FRAGMENT_SHADER` Sync2 barrier. Returns `false` if there are 0 TLAS instances.

- [ ] **Step 1: Write `RtScene` unit/edge-case tests**

Add doctest cases testing:
- Empty `RtStaticSceneInput` (0 world batches, 0 props, 0 skinned entities): `build_static()` succeeds, `has_valid_tlas() == false`, `record_frame_update()` returns `false` without issuing invalid Vulkan calls.
- Pure helper `build_tlas_instance_matrix(glm::vec3 pos, glm::quat rot)` / `build_tlas_instance_matrix(glm::mat4 m)` produces exact row-major 3x4 `VkTransformMatrixKHR` matching `RotateByQuat(v, q) + pos`.
- Pure helper `compute_as_range_info(first_index, index_count, base_vertex, index_type)` computes exact `primitiveCount = index_count / 3`, `primitiveOffset = first_index * (index_type == VK_INDEX_TYPE_UINT16 ? 2 : 4)`, and `firstVertex = static_cast<uint32_t>(base_vertex)` (Review Focus #5).
- Skinned BLAS topology key check (`should_rebuild_skinned_blas(prev_key, curr_key)`) returns `true` on first frame or `body_group` change and `false` when unchanged (Review Focus #2).

- [ ] **Step 2: Run build to verify tests fail before implementation**

Run: `cmake --build --preset win-clang-debug --target test_renderer` (or owning test target)
Expected: FAIL (`rt_scene.hpp` not found).

- [ ] **Step 3: Implement `libs/renderer/src/rt_scene.hpp` and `libs/renderer/src/rt_scene.cpp`**

Key implementation details:
- Static BLAS build runs via `rhi.submit_one_shot(...)` with a temporary aligned scratch buffer (respecting `rhi.min_as_scratch_alignment()`).
- World opaque BLAS: one `VkAccelerationStructureGeometryKHR` per static opaque world batch (or grouped cleanly) using `vertex_buffer` (`GpuWorldVertex`, stride `32`, `VK_FORMAT_R32G32B32_SFLOAT`) + `index_buffer` (`world_index_type`).
- Dynamic brush entity BLASes: one local-space BLAS per dynamic brush entity ID; placed in TLAS each frame with its current `model_matrix` when `visible`.
- Rigid prop BLASes: deduplicated by `(first_index, index_count, base_vertex)` or prop mesh range from `prop_vertex_buffer` (`GpuPropVertex`, stride `28`) + `prop_index_buffer` (`prop_index_type`), instanced in the TLAS with `model_pos` + `model_quat` (static props cached once; dynamic rigid props updated per frame when `visible`).
- Skinned characters:
  - Pack all skinned character entities' active opaque sub-batches into contiguous vertex ranges inside `skinned_rt_pos_buffer[3]` (12 bytes/vertex, `k_buffer_usage_storage | k_buffer_usage_device_address | k_buffer_usage_accel_input`).
  - Each skinned entity owns `AccelerationStructureHandle blas[3]` + `uint64_t built_topology_hash[3]`.
  - Per frame: dispatch `rt_skin_cs` for every visible skinned entity, emit `COMPUTE_SHADER (SHADER_WRITE) -> ACCELERATION_STRUCTURE_BUILD (ACCELERATION_STRUCTURE_READ)` barrier, build/refit each visible skinned entity's `blas[ring_slot]` (sub-allocating aligned offsets inside `rt_scratch_buffer[ring_slot]`), emit `AS_BUILD (AS_WRITE) -> AS_BUILD (AS_READ)` barrier, write `tlas_instances_buffer[ring_slot]` and build `tlas[ring_slot]`, emit `AS_BUILD (AS_WRITE) -> FRAGMENT_SHADER (AS_READ)` barrier.
- Register `src/rt_scene.cpp` in `libs/renderer/CMakeLists.txt`.

- [ ] **Step 4: Build and run tests**

Run: `cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure`
Expected: Build succeeds with 0 warnings; all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add libs/renderer/src/rt_scene.hpp libs/renderer/src/rt_scene.cpp libs/renderer/CMakeLists.txt tests
git commit -m "feat(renderer): implement RtScene BLAS/TLAS and compute skinning pipeline"
```

---

### Task 5: Wire `RtScene` & RT Pass A Pipelines into `WorldRenderer`, Validate, and Benchmark

**Files:**
- Modify: `libs/renderer/src/world_renderer.cpp`
- Modify: `docs/plans/source_live_wallpaper_implementation_plan.md` (optional note if desired, or keep clean)

**Interfaces:**
- Consumes: Task 1 `ShadowQuality::RtContact`, Task 2 `VkDeviceContext::supports_ray_query()`, Task 3 `*_rt_ps.spv`, Task 4 `RtScene`.
- Produces: Full end-to-end `ShadowQuality::RtContact` rendering in `WorldRenderer` with automatic fallback to `ShadowQuality::Contact` on non-RT GPUs, zero `VK_LAYER_VALIDATE_SYNC=1` errors, visual screenshots, and 1080p benchmark numbers.

- [ ] **Step 1: Wire RT buffer flags, `RtScene`, and RT Pass A pipelines in `world_renderer.cpp`**

- In `initialize()`: if `rhi.supports_ray_query()`, initialize `m_impl->rt_scene`, load the `*_rt_ps.spv` shaders, and create the RT Pass A pipelines in `rebuild_msaa_pipelines()` (and destroy them cleanly in `destroy_msaa_pipelines()`).
- In `upload_scene()`:
  - When `rhi.supports_ray_query()`, add `k_buffer_usage_device_address | k_buffer_usage_accel_input` to `vertex_buffer`, `index_buffer`, `prop_vertex_buffer`, `prop_index_buffer`, `skinned_index_buffer`, and `k_buffer_usage_storage` to `skinned_vertex_buffer`.
  - Collect static opaque world batches, dynamic brush batches, rigid prop instances, and skinned entity meshes and call `m_impl->rt_scene.build_static(...)`.
- In `unload_scene()`: call `m_impl->rt_scene.unload_scene()`.
- In `apply_graphics_config()` and `ensure_shadow_atlas()` / `record_frame()`:
  - Determine `want_rt_contact = (gfx.shadow_quality == ShadowQuality::RtContact)`.
  - If `want_rt_contact && !rhi.supports_ray_query()`: log warning once and treat as `ShadowQuality::Contact` (Review Focus #4).
  - If `want_rt_contact && rhi.supports_ray_query()`: do NOT allocate the screen-space contact depth texture (`contact_depth = false`); instead set `rt_contact_active = m_impl->has_scene && has_active_sun && m_impl->rt_scene.has_valid_tlas()`.
  - When `rt_contact_active`:
    - Call `m_impl->rt_scene.record_frame_update(cmd, draw_ring_slot, ...)` inside the GPU query `[1]..[2]` (`after_shadow_depth`) bracket.
    - Pack `k_frame_meta_flag_rt_contact` and `(draw_ring_slot & 3u) << 8u` into `fg.shadow_and_vol_meta.w`.
    - In Pass A world & prop draw loops, select the `*_rt` pipeline variants when `rt_contact_active` is true (and disable the `baked_coverage` fast-path skip that bypasses `SampleSunVisibility()`, matching `!contact_depth`).
- When `gfx.shadow_quality != ShadowQuality::RtContact`, execute zero RT commands in `record_frame()`.

- [ ] **Step 2: Build Debug & Release and run full `ctest`**

Run (with `vcvars64.bat`):
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-release && ctest --preset win-clang-release --output-on-failure"
```
Expected: Both Debug and Release build cleanly with 0 warnings and 100% `ctest` pass.

- [ ] **Step 3: Run Vulkan Validation + Synchronization2 Validation & visual screenshot checks**

Run:
```powershell
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --shadows rt_contact --screenshot bg01_rt.bmp
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --shadows rt_contact --screenshot bg02_rt.bmp
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background05 --width 1280 --height 720 --shadows rt_contact --screenshot bg05_rt.bmp
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --shadows contact --screenshot bg01_ss.bmp
```
Also run `--test-graphics-matrix` (Review Focus #3 — switching across `High`, `Low`, `Contact`, `RtContact`, `High` in one session) with `VK_LAYER_VALIDATE_SYNC=1`.
Expected: **0 `[ERR]` / validation / sync messages** on every run; inspect `bg01_rt.bmp`, `bg02_rt.bmp`, `bg05_rt.bmp` vs `bg01_ss.bmp` with `read_file` to confirm clean contact shadows on static geometry and animated characters with no self-shadow acne or missing geometry.

- [ ] **Step 4: Run Release 1080p Benchmark Suite**

Run on `background01`, `background02`, and `background05` (`1920x1080`, `--bench 60`):
```powershell
foreach ($map in @("background01", "background02", "background05")) {
    foreach ($mode in @("off", "contact", "rt_contact", "dynamic", "high")) {
        .\build\win-clang-release\tools\viewer\slw-viewer.exe --map $map --width 1920 --height 1080 --shadows $mode --bench 60
    }
}
```
Record a clean comparison table (total GPU ms, RT/shadow prep ms, Pass A ms, CPU record ms, FPS) and clean up temporary `.bmp` files from the repo root.

- [ ] **Step 5: Commit**

```bash
git add libs/renderer/src/world_renderer.cpp
git commit -m "feat(renderer): wire inline ray-query RT contact shadows into Pass A"
```
