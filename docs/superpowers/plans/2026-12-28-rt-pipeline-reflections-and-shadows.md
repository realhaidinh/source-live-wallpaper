# Ray Tracing Pipeline: Reflections & Contact Shadows Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Migrate hardware ray tracing in Source Live Wallpaper Engine from inline `VK_KHR_ray_query` to a unified `VK_KHR_ray_tracing_pipeline` with an SBT, delivering crisp normal-perturbed RT reflections for water (`WaterDetail::RayTraced`) and shiny `$envmap` materials (`rt_material_reflections`) at half-res (`Medium`) or full-res (`High`) while migrating `ShadowQuality::RtContact` shadows onto the same RT pipeline.

**Architecture:** `VkDeviceContext` enables `VK_KHR_ray_tracing_pipeline` and provides RT pipeline + SBT creation helpers while DXC compiles a single HLSL `lib_6_6` RT shader library (`shaders/rt_pipeline.hlsl`). `RtScene` is extended with alpha-tested non-opaque BLAS geometries, a static 3D-skybox BLAS/TLAS, and GPU hit-shading metadata (`RtInstanceMeta[]` / `RtGeometryMeta[]` + read-only VB/IB bindings). `WorldRenderer` feeds lightweight 1x opaque and 1x/half-res water normal prepasses into `vkCmdTraceRaysKHR` (lazily allocating screen-sized RT targets and pipelines only when RT is active, skipping the planar water pass when `WaterDetail::RayTraced` is active), and forward MSAA shaders sample the resulting visibility and reflection textures directly—removing all inline `SLW_RT_CONTACT` shader permutations.

**Tech Stack:** C++23 (`slw_no_exceptions`), Vulkan 1.3 (`volk`, VMA, Dynamic Rendering, Sync2, `VK_KHR_acceleration_structure`, `VK_KHR_ray_tracing_pipeline`), HLSL SM 6.6 (`lib_6_6` via DXC), EnTT, Dear ImGui, doctest, CMake/Ninja.

**Spec:** [docs/superpowers/specs/2026-12-28-rt-pipeline-reflections-and-shadows-design.md](../specs/2026-12-28-rt-pipeline-reflections-and-shadows-design.md)

## Global Constraints

- C++23 with `slw_no_exceptions` (`slw::Result<T>` / `slw::VoidResult`); warning-free under `/W4` and `-Wall -Wextra -Wpedantic`.
- Single Vulkan graphics queue with explicit Synchronization2 barriers (`VkMemoryBarrier2` / `VkImageMemoryBarrier2`); no async compute queue.
- Bindless Set 0 bindings must stay in strict lockstep between `shaders/common/types.hlsli` and `libs/rhi/vulkan/src/vk_device.cpp`.
- Push constants `<= 128` bytes; `static_assert(sizeof(...))` every CPU/GPU shared struct against its HLSL layout.
- Portable libraries (`libs/core`, `libs/ipc`, `libs/scene`, `libs/ecs`, `libs/sim`) must contain zero Vulkan or Win32 headers.
- Never bundle or copy Valve game assets; always read from local HL2 via `slw::vfs`.
- Every RT/renderer/shader change must verify 0 `[ERR]` under `VK_LAYER_VALIDATE_SYNC=1`.

## Review Focus

1. **Non-RT GPU fallback:** Requesting `WaterDetail::RayTraced`, `rt_material_reflections = true`, or `ShadowQuality::RtContact` when `supports_ray_tracing() == false` must fall back cleanly to `ReflectAll` planar water / cubemaps / screen-space `Contact` shadows without crashing or creating null RT resources. *(Pinned in Task 1 & Task 6)*
2. **SBT stride & base alignment across GPU vendors:** Hardware `shaderGroupHandleSize`, `shaderGroupHandleAlignment`, and `shaderGroupBaseAlignment` (e.g., 32/32/64 on NVIDIA/AMD, 32/64/64 or 64/64/128 on other GPUs) must align every SBT region base address and stride cleanly, or `vkCmdTraceRaysKHR` fails validation/crashes. *(Pinned in Task 2)*
3. **Empty / degenerate RT geometry & missing 3D skybox:** Maps with zero alpha-tested batches, zero skinned NPCs, zero water, or no `sky_camera` (3D skybox) must build valid metadata/TLASes without OOB reads and fall back cleanly to the 2D skybox. *(Pinned in Task 3)*
4. **IPC backwards compatibility & invalid enum rejection:** Receiving a legacy IPC `GraphicsConfig` payload without the trailing `rt_material_reflections` byte must default `rt_material_reflections = false`, while an out-of-range `WaterDetail` (`>= 4`) must be rejected. *(Pinned in Task 1)*
5. **Odd internal viewport dimensions & half-res (`Medium`) upsampling:** Odd viewport sizes (e.g. `1281x721`) must compute `max(1u, (dim + 1u) / 2u)` half-res RT dimensions without OOB storage writes, and depth/normal-aware upsampling must reject foreground/sky taps to avoid shoreline and silhouette halos. *(Pinned in Task 4 & Task 6)*

---

## File Structure

- **Config, IPC, CLI, UI:**
  - `libs/core/include/slw/core/config.hpp` — add `WaterDetail::RayTraced = 3`, `GraphicsConfig::rt_material_reflections = false`.
  - `libs/core/src/config.cpp` — parse/serialize `"ray_traced"` and `rt_material_reflections`, update `is_valid_graphics_config` and presets.
  - `libs/ipc/src/protocol.cpp` — serialize/deserialize `rt_material_reflections` (backwards-compatible trailing byte).
  - `tools/viewer/src/main.cpp` — add `--water-detail ray_traced` and `--rt-materials` CLI flags.
  - `apps/ui/src/main.cpp` — add `"Ray Traced"` to Water Detail combo and `"Ray-Traced Material Reflections"` checkbox.
- **Vulkan RHI & Shader Compilation:**
  - `libs/rhi/interface/include/slw/rhi/types.hpp` — add `k_buffer_usage_shader_binding_table`, `RtShaderGroupType`, `RtShaderStageDesc`, `RtShaderGroupDesc`, `RayTracingPipelineDesc`, `RtPipelineProperties`.
  - `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp` — add `supports_ray_tracing()`, `rt_pipeline_properties()`, `create_ray_tracing_pipeline()`, `get_ray_tracing_shader_group_handles()`, `bind_global_rt_scene_buffers()`, `rt_detail::compute_sbt_layout()`.
  - `libs/rhi/vulkan/src/vk_device.cpp` & `vk_device_stub.cpp` — enable `VK_KHR_ray_tracing_pipeline`, add RT pipeline creation, Set 0 RT stage flags & bindings.
  - `cmake/ShaderCompile.cmake` — add `slw_add_hlsl_rt_library` (`-T lib_6_6`).
- **RT Scene, Pipeline, & Shaders:**
  - `libs/renderer/src/rt_scene.hpp` & `rt_scene.cpp` — alpha-tested geometries, 3D skybox BLAS/TLAS (slot 3), GPU `RtInstanceMeta[]` & `RtGeometryMeta[]` buffers, read-only VB/IB bindings.
  - `libs/renderer/src/rt_pipeline.hpp` & `rt_pipeline.cpp` — lazy `VK_KHR_ray_tracing_pipeline` + SBT buffer builder + `cmd_trace_*` dispatch helpers.
  - `shaders/rt_pipeline.hlsl` — unified SM 6.6 RT library (`RayGenContactShadow`, `RayGenOpaqueReflect`, `RayGenWaterReflect`, World/RigidProp/SkinnedProp ClosestHit + AnyHit, Shadow HitGroup, `MissReflect`, `MissShadow`).
  - `shaders/rt_prepass.hlsl` & `shaders/rt_water_prepass.hlsl` — lightweight 1x opaque normal+reflectivity prepass and 1x/half-res water normal prepass.
  - `shaders/common/types.hlsli`, `shaders/common/clustered.hlsli`, `shaders/world.hlsl`, `shaders/prop.hlsl`, `shaders/water.hlsl`, `shaders/CMakeLists.txt` — Set 0 RT bindings, 6-face skybox metadata in `FrameGlobalsData`, sample `g_rtContactVis` / `g_rtReflect` / `g_rtWaterReflect`, remove `SLW_RT_CONTACT` inline ray-query permutations.
  - `libs/renderer/src/world_renderer.cpp` — lazy RT render target/pipeline lifecycle, prepass + `vkCmdTraceRaysKHR` integration, planar pass skip when `WaterDetail::RayTraced`, graceful fallback when `!supports_ray_tracing()`.

---

### Task 1: Config, IPC, Viewer CLI, & `slw-ui` Controls

**Files:**
- Modify: `libs/core/include/slw/core/config.hpp:51-118`
- Modify: `libs/core/src/config.cpp:124-345`
- Modify: `libs/ipc/src/protocol.cpp:15-57`
- Modify: `tools/viewer/src/main.cpp:330-420`
- Modify: `apps/ui/src/main.cpp:910-965`
- Test: `tests/test_core.cpp`, `tests/test_ipc.cpp`

**Interfaces:**
- Produces:
  - `enum class slw::WaterDetail : uint8_t { Simple = 0, ReflectWorld = 1, ReflectAll = 2, RayTraced = 3 };`
  - `bool slw::GraphicsConfig::rt_material_reflections = false;`
  - TOML keys: `water_detail = "ray_traced"` and `rt_material_reflections = true | false`.
  - Viewer CLI flags: `--water-detail ray_traced` and `--rt-materials`.

- [ ] **Step 1: Write failing config & IPC tests**

Add to `tests/test_core.cpp`:
```cpp
TEST_CASE("GraphicsConfig WaterDetail::RayTraced and rt_material_reflections round-trip") {
    slw::Config cfg{};
    cfg.graphics.water_detail = slw::WaterDetail::RayTraced;
    cfg.graphics.water_reflection_quality = slw::WaterReflectionQuality::Medium;
    cfg.graphics.rt_material_reflections = true;
    CHECK(slw::is_valid_graphics_config(cfg.graphics));
    CHECK(slw::detect_graphics_preset(cfg.graphics) == slw::QualityPreset::Custom);

    const std::string toml = slw::serialize_config(cfg);
    auto parsed = slw::parse_config(toml);
    REQUIRE(parsed.has_value());
    CHECK(parsed->graphics.water_detail == slw::WaterDetail::RayTraced);
    CHECK(parsed->graphics.water_reflection_quality == slw::WaterReflectionQuality::Medium);
    CHECK(parsed->graphics.rt_material_reflections == true);

    // Presets keep RT reflections off by default
    for (auto p : { slw::QualityPreset::Low, slw::QualityPreset::Medium, slw::QualityPreset::High }) {
        const auto g = slw::graphics_preset_config(p);
        CHECK(g.water_detail != slw::WaterDetail::RayTraced);
        CHECK(g.rt_material_reflections == false);
    }

    // Out-of-range WaterDetail rejected (Review Focus #4)
    slw::GraphicsConfig invalid{};
    invalid.water_detail = static_cast<slw::WaterDetail>(4);
    CHECK(!slw::is_valid_graphics_config(invalid));
}
```

Add to `tests/test_ipc.cpp`:
```cpp
TEST_CASE("IPC GraphicsConfig round-trips WaterDetail::RayTraced and rt_material_reflections") {
    // Round-trip via SetGraphics / GetStatus payload helpers with RayTraced + rt_material_reflections = true
    // Also verify legacy truncated payload without trailing rt_material_reflections byte defaults to false (Review Focus #4)
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug --target slw_tests && ctest --preset win-clang-debug -R \"core|ipc\" --output-on-failure"`
Expected: FAIL (compile error: `WaterDetail::RayTraced` and `rt_material_reflections` do not exist).

- [ ] **Step 3: Implement config, IPC, viewer CLI, and `slw-ui` updates**

1. `libs/core/include/slw/core/config.hpp`: add `RayTraced = 3` to `WaterDetail`, add `bool rt_material_reflections = false;` to `GraphicsConfig`.
2. `libs/core/src/config.cpp`:
   - `parse_water_detail`: accept `"ray_traced"` -> `WaterDetail::RayTraced`.
   - `to_toml_string(WaterDetail)`: return `"ray_traced"` for `WaterDetail::RayTraced`.
   - Parse/serialize `rt_material_reflections` under `[graphics]` (default `false` if omitted).
   - `is_valid_graphics_config`: update upper bound to `WaterDetail::RayTraced`.
   - Keep `graphics_preset_config` Low/Medium/High with `rt_material_reflections = false` and planar/simple water.
3. `libs/ipc/src/protocol.cpp`: append `static_cast<uint8_t>(g.rt_material_reflections ? 1u : 0u)` in `write_graphics_config` and read it optionally in `read_graphics_config` when `!r.at_end()` (default `false` for legacy payloads).
4. `tools/viewer/src/main.cpp`: accept `"ray_traced"` in `--water-detail`, add `--rt-materials` flag setting `opt.graphics.rt_material_reflections = true`.
5. `apps/ui/src/main.cpp`: add `"Ray Traced"` as 4th item in the Water Detail combo and add a `"Ray-Traced Material Reflections"` checkbox alongside it; clarify Water Reflection Quality tooltip to note it controls both planar and RT reflection resolution (`Medium` = Half-Res, `High` = Full-Res).

- [ ] **Step 4: Build and run tests**

Run: `cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"`
Expected: PASS (100% tests pass, zero warnings).

- [ ] **Step 5: Commit**

```bash
git add libs/core/include/slw/core/config.hpp libs/core/src/config.cpp libs/ipc/src/protocol.cpp tools/viewer/src/main.cpp apps/ui/src/main.cpp tests/test_core.cpp tests/test_ipc.cpp
git commit -m "feat(config,ui): add WaterDetail::RayTraced and rt_material_reflections settings"
```

---

### Task 2: Vulkan RHI `VK_KHR_ray_tracing_pipeline`, SBT Helpers, & DXC `lib_6_6`

**Files:**
- Modify: `libs/rhi/interface/include/slw/rhi/types.hpp`
- Modify: `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`
- Modify: `libs/rhi/vulkan/src/vk_device.cpp`
- Modify: `libs/rhi/vulkan/src/vk_device_stub.cpp`
- Modify: `cmake/ShaderCompile.cmake`
- Test: `tests/test_rhi.cpp`

**Interfaces:**
- Consumes: Existing `VkDeviceContext`, `BufferDesc`, `PipelineHandle`, `AccelerationStructureHandle`.
- Produces:
  - `slw::rhi::k_buffer_usage_shader_binding_table = 1u << 10u`
  - `slw::rhi::RtShaderStageKind { RayGen, Miss, ClosestHit, AnyHit }`
  - `slw::rhi::RtShaderGroupKind { General, TrianglesHitGroup }`
  - `slw::rhi::RayTracingPipelineDesc` (library SPIR-V span, stage list `(kind, entry_name)`, group list `(kind, general_idx, closest_hit_idx, any_hit_idx)`, `max_pipeline_ray_recursion_depth = 1u`, `debug_name`)
  - `slw::rhi::RtPipelineProperties { uint32_t shader_group_handle_size; uint32_t shader_group_handle_alignment; uint32_t shader_group_base_alignment; uint32_t max_ray_recursion_depth; }`
  - `slw::rhi::SbtLayout slw::rhi::compute_sbt_layout(const RtPipelineProperties& props, uint32_t raygen_count, uint32_t miss_count, uint32_t hit_count) noexcept` (returns aligned handle stride, region byte offsets, region sizes, and total buffer size)
  - `VkDeviceContext::supports_ray_tracing() const noexcept` (replaces `supports_ray_query()` for RT pipeline capability; requires `VK_KHR_acceleration_structure`, `VK_KHR_deferred_host_operations`, `VK_KHR_ray_tracing_pipeline`, `bufferDeviceAddress`)
  - `VkDeviceContext::rt_pipeline_properties() const noexcept`
  - `VkDeviceContext::create_ray_tracing_pipeline(const RayTracingPipelineDesc& desc)`
  - `VkDeviceContext::get_ray_tracing_shader_group_handles(PipelineHandle pipe, uint32_t first_group, uint32_t group_count, std::span<std::byte> out_handles) const`
  - CMake function `slw_add_hlsl_rt_library(TARGET ... SOURCE ... OUT_NAME ... [DEFINES ...])` compiling `-T lib_6_6 -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout`.

- [ ] **Step 1: Write failing SBT layout unit tests**

Add to `tests/test_rhi.cpp`:
```cpp
TEST_CASE("SBT layout aligns strides and region bases across hardware alignments (Review Focus #2)") {
    // NVIDIA / AMD typical: handle=32, handleAlign=32, baseAlign=64
    const slw::rhi::RtPipelineProperties nv{ 32u, 32u, 64u, 31u };
    const auto l1 = slw::rhi::compute_sbt_layout(nv, 3u, 2u, 4u);
    CHECK(l1.handle_stride == 32u);
    CHECK(l1.raygen_region_offset == 0u);
    CHECK(l1.raygen_entry_stride == 64u); // Each selectable RayGen entry aligned to baseAlign for offset dispatch
    CHECK((l1.miss_region_offset % 64u) == 0u);
    CHECK((l1.hit_region_offset % 64u) == 0u);
    CHECK(l1.total_size >= l1.hit_region_offset + l1.hit_region_size);

    // Stricter alignment: handle=32, handleAlign=64, baseAlign=128
    const slw::rhi::RtPipelineProperties strict{ 32u, 64u, 128u, 1u };
    const auto l2 = slw::rhi::compute_sbt_layout(strict, 3u, 2u, 4u);
    CHECK(l2.handle_stride == 64u);
    CHECK(l2.raygen_entry_stride == 128u);
    CHECK((l2.miss_region_offset % 128u) == 0u);
    CHECK((l2.hit_region_offset % 128u) == 0u);
    CHECK(l2.miss_region_size == 128u);
    CHECK(l2.hit_region_size == 256u);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug --target slw_tests && ctest --preset win-clang-debug -R rhi --output-on-failure"`
Expected: FAIL (`RtPipelineProperties` / `compute_sbt_layout` not defined).

- [ ] **Step 3: Implement RHI RT pipeline types, `VkDeviceContext` methods, and `slw_add_hlsl_rt_library`**

1. `libs/rhi/interface/include/slw/rhi/types.hpp`: add `k_buffer_usage_shader_binding_table`, `RtShaderStageKind`, `RtShaderGroupKind`, `RtShaderStageDesc`, `RtShaderGroupDesc`, `RayTracingPipelineDesc`, `RtPipelineProperties`, `SbtLayout`, and inline `compute_sbt_layout(...)` (aligning each RayGen record stride to `shader_group_base_alignment` so `raygen_region.deviceAddress = base + idx * raygen_entry_stride` satisfies Vulkan's `shaderGroupBaseAlignment` rule for `vkCmdTraceRaysKHR`).
2. `libs/rhi/vulkan/src/vk_device.cpp`:
   - Check & enable `VK_KHR_ray_tracing_pipeline` alongside `VK_KHR_acceleration_structure` + `VK_KHR_deferred_host_operations` (and keep `VK_KHR_ray_query` optional/only if needed during migration until Task 5 removes it).
   - Query `VkPhysicalDeviceRayTracingPipelineFeaturesKHR` and `VkPhysicalDeviceRayTracingPipelinePropertiesKHR`.
   - Map `k_buffer_usage_shader_binding_table` to `VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`.
   - Update Set 0 descriptor layout stage flags so RT stages (`RAYGEN | ANY_HIT | CLOSEST_HIT | MISS`) can read bindings 0, 1, 2, 3, 4, 8, 12, 13, 14, 15, 16, 21, 22, 23, 24 (and new RT metadata/VB/IB bindings added in Task 3).
   - Implement `create_ray_tracing_pipeline` (`vkCreateRayTracingPipelinesKHR` with shared Set 0 pipeline layout + pipeline cache) and `get_ray_tracing_shader_group_handles` (`vkGetRayTracingShaderGroupHandlesKHR`).
   - Mirror stub implementations in `libs/rhi/vulkan/src/vk_device_stub.cpp`.
3. `cmake/ShaderCompile.cmake`: add `slw_add_hlsl_rt_library` invoking DXC with `-T lib_6_6 -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout`.

- [ ] **Step 4: Build and run tests**

Run: `cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add libs/rhi/ cmake/ShaderCompile.cmake tests/test_rhi.cpp
git commit -m "feat(rhi): add VK_KHR_ray_tracing_pipeline, SBT layout helper, and DXC lib_6_6"
```

---

### Task 3: `RtScene` Alpha-Test Geometries, 3D Skybox TLAS, & Hit-Shading Metadata

**Files:**
- Modify: `libs/renderer/src/rt_scene.hpp`
- Modify: `libs/renderer/src/rt_scene.cpp`
- Modify: `shaders/common/types.hlsli`
- Modify: `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`
- Modify: `libs/rhi/vulkan/src/vk_device.cpp`
- Modify: `libs/rhi/vulkan/src/vk_device_stub.cpp`
- Test: `tests/test_rt_scene.cpp`

**Interfaces:**
- Consumes: `VkDeviceContext::supports_ray_tracing()`, `RtBatchRange`, `RtStaticSceneInput`.
- Produces:
  - GPU structs (matching `types.hlsli` with `static_assert`):
    - `RtInstanceMetaGpu` (16 bytes): `uint32_t geom_base`, `uint32_t geom_class` (`0=World, 1=RigidProp, 2=SkinnedProp, 3=Sky3DWorld, 4=Sky3DProp`), `uint32_t extra_index` (skinned dst vertex offset or unused), `uint32_t flags`.
    - `RtGeometryMetaGpu` (16 bytes): `uint32_t first_index`, `uint32_t vertex_offset`, `uint32_t draw_data_index`, `uint32_t flags` (bit 0 = 16-bit index, bit 1 = alpha-test).
  - `RtBatchRange` extended with `uint32_t draw_data_index = 0u; bool alpha_test = false;`
  - `RtSkinnedSubBatch` extended with `uint32_t draw_data_index = 0u; bool alpha_test = false;`
  - `RtStaticSceneInput` extended with `sky3d_world_batches`, `sky3d_rigid_props` (separate 3D skybox geometry).
  - `RtScene::has_sky3d_tlas() const noexcept`
  - Set 0 bindings (lockstep in `vk_device.cpp` and `types.hlsli`):
    - binding 24: `RaytracingAccelerationStructure g_tlas[4]` (`0..2` = main world ring, `3` = static 3D skybox TLAS)
    - binding 27: `StructuredBuffer<RtInstanceMeta> g_rtInstances`
    - binding 28: `StructuredBuffer<RtGeometryMeta> g_rtGeometries`
    - binding 29: `ByteAddressBuffer g_rtGeoBuffers[6]` (`0=world_vb, 1=world_ib, 2=prop_vb, 3=prop_ib, 4=skinned_vb, 5=skinned_rt_ib`)
  - Pure helpers in `rt_detail`: `make_rt_geometry_flags(bool alpha_test)`, `pack_rt_geometry_meta(...)`, `make_tlas_to_rt_shader_barrier()`.

- [ ] **Step 1: Write failing `RtScene` metadata & alpha-test tests**

Add to `tests/test_rt_scene.cpp`:
```cpp
TEST_CASE("RtScene alpha-test flags, geometry metadata packing, and empty 3D skybox (Review Focus #3)") {
    CHECK((slw::renderer::rt_detail::make_rt_geometry_flags(false) & VK_GEOMETRY_OPAQUE_BIT_KHR) != 0u);
    CHECK((slw::renderer::rt_detail::make_rt_geometry_flags(true) & VK_GEOMETRY_OPAQUE_BIT_KHR) == 0u);

    const auto meta = slw::renderer::rt_detail::pack_rt_geometry_meta(120u, 40u, 7u, VK_INDEX_TYPE_UINT16, true);
    CHECK(meta.first_index == 120u);
    CHECK(meta.vertex_offset == 40u);
    CHECK(meta.draw_data_index == 7u);
    CHECK((meta.flags & slw::renderer::rt_detail::k_rt_geom_flag_index_u16) != 0u);
    CHECK((meta.flags & slw::renderer::rt_detail::k_rt_geom_flag_alpha_test) != 0u);

    // Sync2 barrier targets RAY_TRACING_SHADER_BIT_KHR
    const VkMemoryBarrier2 b = slw::renderer::rt_detail::make_tlas_to_rt_shader_barrier();
    CHECK((b.srcStageMask & VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR) != 0u);
    CHECK((b.dstStageMask & VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR) != 0u);

    // Empty scene has no 3D skybox TLAS
    slw::renderer::RtScene rt_scene;
    CHECK(!rt_scene.has_sky3d_tlas());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug --target slw_tests && ctest --preset win-clang-debug -R rt_scene --output-on-failure"`
Expected: FAIL (helpers/methods not defined).

- [ ] **Step 3: Implement `RtScene` metadata buffers, alpha-test flags, 3D skybox TLAS, and Set 0 bindings**

1. Add `RtInstanceMetaGpu`, `RtGeometryMetaGpu`, `make_rt_geometry_flags`, `pack_rt_geometry_meta`, and `make_tlas_to_rt_shader_barrier` in `rt_scene.hpp` and mirror structs in `shaders/common/types.hlsli`.
2. Update `VkDeviceContext` (`vk_device.hpp`, `vk_device.cpp`, `vk_device_stub.cpp`) to expand binding 24 (`g_tlas[4]`) and add bindings 27–29 (`bind_global_rt_scene_buffers(instances_buf, geoms_buf, geo_buffers_span)`), keeping dummy descriptors bound when buffers are empty so validation never sees an uninitialized descriptor.
3. Update `RtScene::build_static` and `RtScene::record_frame_update`:
   - Set `VK_GEOMETRY_OPAQUE_BIT_KHR` via `make_rt_geometry_flags(b.alpha_test)`.
   - Assign `instanceCustomIndex` and `instanceShaderBindingTableRecordOffset` (`0 = World`, `1 = RigidProp`, `2 = SkinnedProp`) on every `VkAccelerationStructureInstanceKHR`.
   - Build static 3D skybox BLAS + static 3D skybox TLAS (slot 3) when `sky3d_world_batches` or `sky3d_rigid_props` are non-empty; bind slot 3 to a valid fallback or guard via `has_sky3d_tlas()`.
   - Upload `g_rtInstances` (ring-buffered per frame for dynamic instances or fixed static prefix + dynamic tail) and `g_rtGeometries`, and emit `make_tlas_to_rt_shader_barrier()` at the end of `record_frame_update`.

- [ ] **Step 4: Build and run tests**

Run: `cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add libs/renderer/src/rt_scene.hpp libs/renderer/src/rt_scene.cpp libs/rhi/vulkan/ shaders/common/types.hlsli tests/test_rt_scene.cpp
git commit -m "feat(rt): add RtScene hit-shading metadata, alpha-test geometries, and 3D skybox TLAS"
```

---

### Task 4: Unified RT Pipeline Shader Library (`rt_pipeline.hlsl`) & `RtPipeline` SBT Manager

**Files:**
- Create: `shaders/rt_pipeline.hlsl`
- Create: `libs/renderer/src/rt_pipeline.hpp`
- Create: `libs/renderer/src/rt_pipeline.cpp`
- Modify: `shaders/common/types.hlsli` (add 6-face 2D skybox metadata + RT reflection target indices to `FrameGlobalsData`, add `RtTracePushConstants`)
- Modify: `shaders/CMakeLists.txt` (compile `rt_pipeline_lib.spv` via `slw_add_hlsl_rt_library`)
- Modify: `libs/renderer/CMakeLists.txt` (add `src/rt_pipeline.cpp`)
- Test: `tests/test_rt_scene.cpp`

**Interfaces:**
- Consumes: `VkDeviceContext::create_ray_tracing_pipeline()`, `compute_sbt_layout()`, Set 0 bindings 0..29.
- Produces:
  - `slw::renderer::RtPipeline`:
    - `VoidResult initialize(rhi::vk::VkDeviceContext& rhi, const std::filesystem::path& shader_dir)` (lazy — called on first RT enable)
    - `void shutdown()` (frees pipeline + SBT buffer when RT disabled or renderer shuts down)
    - `bool is_initialized() const noexcept`
    - `void cmd_trace_contact_shadow(VkCommandBuffer cmd, uint32_t width, uint32_t height, const RtTracePushConstantsGpu& pc) const`
    - `void cmd_trace_opaque_reflect(VkCommandBuffer cmd, uint32_t width, uint32_t height, const RtTracePushConstantsGpu& pc) const`
    - `void cmd_trace_water_reflect(VkCommandBuffer cmd, uint32_t width, uint32_t height, const RtTracePushConstantsGpu& pc) const`
  - `slw::renderer::rt_detail::compute_half_res_extent(uint32_t w, uint32_t h)` -> `{ max(1u, (w + 1u) / 2u), max(1u, (h + 1u) / 2u) }`

- [ ] **Step 1: Write failing half-res extent & push-constant layout tests**

Add to `tests/test_rt_scene.cpp`:
```cpp
TEST_CASE("RtPipeline half-res extent rounds up for odd viewports (Review Focus #5)") {
    const auto e1 = slw::renderer::rt_detail::compute_half_res_extent(1920u, 1080u);
    CHECK(e1.first == 960u);
    CHECK(e1.second == 540u);

    const auto e2 = slw::renderer::rt_detail::compute_half_res_extent(1281u, 721u);
    CHECK(e2.first == 641u);
    CHECK(e2.second == 361u);

    const auto e3 = slw::renderer::rt_detail::compute_half_res_extent(1u, 1u);
    CHECK(e3.first == 1u);
    CHECK(e3.second == 1u);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug --target slw_tests && ctest --preset win-clang-debug -R rt_scene --output-on-failure"`
Expected: FAIL (`compute_half_res_extent` not defined).

- [ ] **Step 3: Author `shaders/rt_pipeline.hlsl` and `libs/renderer/src/rt_pipeline.{hpp,cpp}`**

1. `shaders/common/types.hlsli`:
   - Add 6-face 2D skybox metadata (`uint4 skyFaceTex03`, `uint4 skyFaceTex45AndHdr`, `float4 skyParams` with `vScale` and `skyOriginOffset`) to `FrameGlobalsData` (keep 16-byte aligned and update `static_assert` in `world_renderer.cpp`).
   - Add `RtTracePushConstants` (`<= 128` bytes): `uint2 traceExtent`, `uint depthTexIdx`, `uint normalMaskTexIdx`, `uint outRwSlot`, `uint tlasSlot`, `uint flags` (bit 0 = hasSky3D, bit 1 = halfRes), `float maxReflectDist`.
2. `shaders/rt_pipeline.hlsl` (`lib_6_6`, `max_recursion_depth = 1`):
   - **RayGen:**
     - `RayGenContactShadow`: reconstructs world pos from `depthTexIdx` + `invViewProj`, reads normal from `normalMaskTexIdx`, traces shadow ray (`tMax = 56.0`, matching `RtContactVisibility` bias/fade formula), writes `R8_UNORM` visibility to `g_rwTex2DFloat[outRwSlot]`.
     - `RayGenOpaqueReflect`: reads `normalMaskTexIdx` (mapping half-res pixel `(x, y)` to `min(int2(x * 2, y * 2), fullExtent - 1)` when `halfRes` flag is set; skips if `.w <= 0`), reconstructs world pos, traces `reflect(V, N)` against `g_tlas[tlasSlot]`; if miss and `hasSky3D`, transforms ray to 3D skybox space (`(origin - skyOriginOffset) / skyScale + skyCamPos`) and traces `g_tlas[3]`; if still miss, evaluates 6-face 2D skybox; writes `float4(rgb, 1.0)` to `g_rwTex2D[outRwSlot]`.
     - `RayGenWaterReflect`: reads water depth + animated `waveN` from `normalMaskTexIdx` (skips if `.w <= 0`), traces `reflect(V, waveN)` against `g_tlas[tlasSlot]` (+ `g_tlas[3]` on miss + 6-face 2D skybox fallback), writes `float4(rgb, 1.0)` to `g_rwTex2D[outRwSlot]`.
   - **AnyHit (alpha-tested geometries):** fetches 3 triangle UVs from `g_rtGeoBuffers`, interpolates with barycentrics, samples `baseTexIndex` via `SampleLevel(..., 0)`, calls `IgnoreHit()` if `alpha < alphaTestRef`.
   - **ClosestHit (World / RigidProp / SkinnedProp):** fetches 3 vertices from `g_rtGeoBuffers`, interpolates `baseUv`, `lightmapUv` (World) or `rgb9e5` VHV (RigidProp), geometric normal, evaluates albedo (+ displacement blend + `$detail`), baked lightmap / VHV / `PropLightingEntry` ambient cube, directional sun + bounded loop over non-baked dynamic lights in `g_lights` (sphere/spot culled), `$selfillum`, `$unlit`, and `EvalFog`.
   - **Miss:** `MissReflect` sets `payload.hit = false`; `MissShadow` sets `payload.hitT = -1.0`.
3. `libs/renderer/src/rt_pipeline.{hpp,cpp}`:
   - Loads `rt_pipeline_lib.spv`, creates `VkPipeline` via `rhi.create_ray_tracing_pipeline`, fetches group handles, allocates host-visible `k_buffer_usage_shader_binding_table` buffer using `compute_sbt_layout`, copies handles into aligned RayGen/Miss/Hit regions, and implements `cmd_trace_*` calling `vkCmdBindPipeline(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, ...)` + `vkCmdBindDescriptorSets` + `vkCmdPushConstants` + `vkCmdTraceRaysKHR`.
4. Add `rt_pipeline_lib.spv` to `shaders/CMakeLists.txt` and `src/rt_pipeline.cpp` to `libs/renderer/CMakeLists.txt`.

- [ ] **Step 4: Build shaders + C++ and run tests**

Run: `cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"`
Expected: `rt_pipeline_lib.spv` compiles cleanly via DXC with 0 errors, C++ builds warning-free, all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add shaders/rt_pipeline.hlsl shaders/common/types.hlsli shaders/CMakeLists.txt libs/renderer/src/rt_pipeline.hpp libs/renderer/src/rt_pipeline.cpp libs/renderer/CMakeLists.txt tests/test_rt_scene.cpp
git commit -m "feat(rt): add unified SM 6.6 RT pipeline shader library and SBT manager"
```

---

### Task 5: Opaque RT Prepass & Migrate `ShadowQuality::RtContact` Off Inline Ray-Query

**Files:**
- Create: `shaders/rt_prepass.hlsl`
- Modify: `shaders/common/clustered.hlsli`
- Modify: `shaders/world.hlsl`
- Modify: `shaders/prop.hlsl`
- Modify: `shaders/CMakeLists.txt`
- Modify: `libs/renderer/src/world_renderer.cpp`

**Interfaces:**
- Consumes: `RtScene` (Task 3), `RtPipeline::cmd_trace_contact_shadow` (Task 4).
- Produces:
  - 1x `RT_OpaqueDepth` (`D32_SFLOAT`, sampled) and `RT_NormalMask` (`RGBA16F`: `xyz` = world normal, `w` = reflectivity eligibility `[0..1]`).
  - 1x `RT_ContactVis` (`R8_UNORM` / `R16_SFLOAT` storage+sampled, bound via bindless texture index in `FrameGlobalsData`).
  - Zero `SLW_RT_CONTACT` inline ray-query shader permutations remaining in `shaders/CMakeLists.txt`, `clustered.hlsli`, or `world_renderer.cpp`.

- [ ] **Step 1: Add `shaders/rt_prepass.hlsl` and compile variants**

Write `shaders/rt_prepass.hlsl` with world, rigid prop, and skinned prop vertex/pixel entry points (`SLW_PREPASS_WORLD`, `SLW_PREPASS_PROP`, `SLW_PREPASS_SKINNED`) outputting `float4(worldNormal, reflectMask)`:
- Alpha-tested draws sample `baseTexIndex` and `discard` when `alpha < alphaTestRef`.
- Computes `reflectMask`: if `SLW_MAT_HAS_ENVMAP` is set and `mask * max(envTint.r, max(envTint.g, envTint.b)) >= 0.15f`, outputs `saturate(mask)` (else `0.0f`).
- Uses perturbed bump/normal map when present on envmap draws so `RayGenOpaqueReflect` traces normal-perturbed reflections.

- [ ] **Step 2: Replace inline `RtContactVisibility` in `clustered.hlsli` with texture lookup**

In `shaders/common/clustered.hlsli`:
- Remove the `#if defined(SLW_RT_CONTACT)` `RayQuery` implementation.
- When `(g_frame.shadowAndVolMeta.w & SLW_FRAME_META_RT_CONTACT) != 0u`, sample `g_textures[rtContactVisTexIdx].Load(int3(clamp(int2(fragCoordXY), int2(0,0), maxPx), 0)).r` in `SampleSunVisibility` (pass `fragCoordXY` from `world.hlsl` / `prop.hlsl`).
- Remove all `*_rt_contact_ps` targets from `shaders/CMakeLists.txt` and remove the `rt_contact` pipeline table duplication from `world_renderer.cpp`.

- [ ] **Step 3: Wire lazy RT target allocation, opaque prepass, and `RayGenContactShadow` in `world_renderer.cpp`**

1. Lazily allocate `rt_pipeline`, `rt_opaque_depth`, `rt_normal_mask`, and `rt_contact_vis` only when `rt_shadows_active || rt_materials_active || rt_water_active`; release them (after `wait_idle()`) when all RT flags become false or on resize/shutdown.
2. When `rt_shadows_active`:
   - Run `RtScene::record_frame_update`.
   - Record 1x `rt_prepass` over visible opaque + alpha-test world/prop/skinned batches.
   - Sync2 barrier -> `rt_pipeline.cmd_trace_contact_shadow(...)` -> Sync2 barrier (`RAY_TRACING_SHADER` -> `FRAGMENT_SHADER`).
   - Pass `rt_contact_vis` bindless index in `FrameGlobalsData`.
3. Update `RtStaticSceneInput` population in `WorldRenderer::load_scene()` to also include `AlphaTest` batches (with `alpha_test = true`, `draw_data_index`), `sky3d_world_batches`, and `sky3d_rigid_props`, and add `k_buffer_usage_storage` to `vertex_buffer`, `index_buffer`, `prop_vertex_buffer`, `prop_index_buffer`, `skinned_vertex_buffer` when `rhi->supports_ray_tracing()`.

- [ ] **Step 4: Build, run `ctest`, and verify `RtContact` under Vulkan Validation + Sync Validation**

Run:
```powershell
cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --shadow-quality rt_contact --width 1280 --height 720 --screenshot rt_contact_check.bmp
```
Expected: 0 `[ERR]` validation/sync messages, clean contact shadows visible on `rt_contact_check.bmp`.

- [ ] **Step 5: Commit**

```bash
git add shaders/rt_prepass.hlsl shaders/common/clustered.hlsli shaders/world.hlsl shaders/prop.hlsl shaders/CMakeLists.txt libs/renderer/src/world_renderer.cpp
git commit -m "feat(rt): migrate RtContact shadows to VK_KHR_ray_tracing_pipeline with opaque prepass"
```

---

### Task 6: Opaque Material & Water RT Reflections Integration + Full Verification

**Files:**
- Create: `shaders/rt_water_prepass.hlsl`
- Modify: `shaders/world.hlsl`
- Modify: `shaders/prop.hlsl`
- Modify: `shaders/water.hlsl`
- Modify: `shaders/CMakeLists.txt`
- Modify: `libs/renderer/src/world_renderer.cpp`
- Modify: `libs/rhi/vulkan/src/vk_device.cpp` (remove unused `VK_KHR_ray_query` requirement if no longer used anywhere)

**Interfaces:**
- Consumes: `RtPipeline::cmd_trace_opaque_reflect`, `RtPipeline::cmd_trace_water_reflect`, `WaterDetail::RayTraced`, `GraphicsConfig::rt_material_reflections`, `WaterReflectionQuality`.
- Produces: Complete end-to-end RT reflections on shiny `$envmap` world/prop materials and water (both `Medium` half-res and `High` full-res), skipping planar water pass when `WaterDetail::RayTraced` is active, with graceful non-RT GPU fallback.

- [ ] **Step 1: Add `shaders/rt_water_prepass.hlsl` and register in `shaders/CMakeLists.txt`**

Write `shaders/rt_water_prepass.hlsl` reusing the exact wave normal (`waveN`, including dual-layer animated `$normalmap` / `$bumpmap` and helicopter rotor-wash slope) from `water.hlsl`, outputting `float4(waveN, 1.0f)` into `RT_WaterNormal` (`RGBA16F`) alongside `RT_WaterDepth` (`D32_SFLOAT`) for visible above-water batches.

- [ ] **Step 2: Wire `RayGenOpaqueReflect`, `RayGenWaterReflect`, and 2D/3D skybox metadata in `world_renderer.cpp`**

1. Populate 6-face 2D skybox texture indices, `vScale`, `hdrMode`, and `sky_camera` origin offset in `FrameGlobalsData`.
2. Compute RT reflection extent: full `(internal_w, internal_h)` when `WaterReflectionQuality::High`, or `rt_detail::compute_half_res_extent(internal_w, internal_h)` when `WaterReflectionQuality::Medium`.
3. Lazily allocate/resize `rt_reflect` (`RGBA16F`), `rt_water_depth` (`D32_SFLOAT`), `rt_water_normal` (`RGBA16F`), `rt_water_reflect` (`RGBA16F`) at the RT reflection extent.
4. When `rt_materials_active`:
   - Dispatch `rt_pipeline.cmd_trace_opaque_reflect(...)` right after `rt_prepass` (alongside `cmd_trace_contact_shadow` if also active), followed by Sync2 barrier (`RAY_TRACING_SHADER` -> `FRAGMENT_SHADER`).
5. When `rt_water_active`:
   - **Skip the planar reflection render pass** (`planar_refl_enabled = false`).
   - Run `rt_water_prepass` at RT reflection extent -> Sync2 barrier -> `rt_pipeline.cmd_trace_water_reflect(...)` -> Sync2 barrier (`RAY_TRACING_SHADER` -> `FRAGMENT_SHADER`).
6. Enforce non-RT GPU fallback (`!rhi->supports_ray_tracing()`): log one-time warning and fall back `WaterDetail::RayTraced` -> `ReflectAll`, `rt_material_reflections` -> `false`, `ShadowQuality::RtContact` -> `Contact` (Review Focus #1).

- [ ] **Step 3: Composite `g_rtReflect` in `world.hlsl` / `prop.hlsl` and `g_rtWaterReflect` in `water.hlsl`**

1. `world.hlsl` & `prop.hlsl`: when `SLW_FRAME_META_RT_REFLECT` is set and the surface passes the reflectivity threshold (`mask * max(envTint) >= 0.15f`), sample `g_rtReflect`:
   - Full-res (`High`): direct texel `Load` at `int2(input.position.xy)`.
   - Half-res (`Medium`): 4-tap depth/normal-aware bilateral upsample against `RT_OpaqueDepth` + `RT_NormalMask` to reject silhouette discontinuities (Review Focus #5).
   - Smoothly blend between RT reflection and `SampleCubemapBlended` across `[0.15, 0.25]` reflectivity and fall back to cubemap when `rtSample.a < 0.5f`. Translucent draws stay on cubemap.
2. `water.hlsl`: when `SLW_FRAME_META_RT_WATER` is set on above-water non-sky3d surfaces, sample `g_rtWaterReflect` (direct `Load` at `High`, depth-aware 4-tap shoreline-safe upsample at `Medium`), multiply by `reflectTint`, and fall back to cubemap when `rtSample.a < 0.5f`.

- [ ] **Step 4: Build Debug & Release, run `ctest`, validation, screenshots, and benchmark**

Run:
```powershell
# 1. Debug & Release build + 100% ctest
cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
cmd /c "<vcvars64.bat> && cmake --build --preset win-clang-release && ctest --preset win-clang-release --output-on-failure"

# 2. Vulkan Validation + Sync2 Validation (0 [ERR] required)
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --water-detail ray_traced --rt-materials --shadow-quality rt_contact --water-reflection-quality high --width 1280 --height 720 --screenshot bg01_rt_high.bmp
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --water-detail ray_traced --rt-materials --shadow-quality rt_contact --water-reflection-quality medium --width 1281 --height 721 --screenshot bg01_rt_med_odd.bmp
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background02 --water-detail ray_traced --rt-materials --shadow-quality rt_contact --width 1280 --height 720 --screenshot bg02_rt.bmp
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background05 --water-detail ray_traced --rt-materials --shadow-quality rt_contact --width 1280 --height 720 --screenshot bg05_rt.bmp

# 3. Release 1080p benchmark (Off vs Medium vs High)
.\build\win-clang-release\tools\viewer\slw-viewer.exe --map background01 --width 1920 --height 1080 --bench 60
.\build\win-clang-release\tools\viewer\slw-viewer.exe --map background01 --water-detail ray_traced --rt-materials --water-reflection-quality medium --width 1920 --height 1080 --bench 60
.\build\win-clang-release\tools\viewer\slw-viewer.exe --map background01 --water-detail ray_traced --rt-materials --water-reflection-quality high --width 1920 --height 1080 --bench 60
```
Inspect screenshots with `read_file` to verify wave-perturbed water reflections, shiny metal/wet reflections, alpha-tested grates, animated NPCs, 3D skybox + 2D skybox, no matte mirror-fication, no shoreline/silhouette halos on half-res odd viewport, and clean `RtContact` shadows.

- [ ] **Step 5: Commit**

```bash
git add shaders/ libs/renderer/src/world_renderer.cpp libs/rhi/vulkan/src/vk_device.cpp
git commit -m "feat(renderer): integrate RT pipeline material and water reflections with half/full-res quality"
```
