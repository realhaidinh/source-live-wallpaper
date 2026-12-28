# Clustered Forward Rendering & EnTT ECS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Migrate `SimWorld`, `SceneBuilder`, and `WorldRenderer` onto a two-registry EnTT ECS (`libs/ecs`) and implement GPU compute Clustered Forward lighting (`16×9×24` log-Z, `1,024` max lights, `128`/cluster) with HL2 dynamic lights, water specular glints, `--debug-clusters` heatmap, and `--stress-lights`/`--stress-entities` benchmark mode.

**Architecture:** A lightweight `slw_ecs` module wraps header-only EnTT (`ENTT_NOEXCEPTION`) with shared POD components. `SimWorld` owns `SimRegistry` (20 Hz `SimThread`) and publishes `SimSnapshot` (extended with `LightSnapshot`) via the lock-free `TripleBuffer`; `WorldRenderer` owns `RenderRegistry`, dispatches `cluster_build_cs` (on resize/FOV/near-far change) and `cluster_cull_cs` (shared-memory tiled sphere-AABB cull every frame), and evaluates clustered lights in `world.hlsl` (non-baked only), `prop.hlsl` (all lights + shrunk `96 B` `ambientCube`), and `water.hlsl` (dynamic specular-only).

**Tech Stack:** C++23, MSVC 19.52+ / VS 2026, CMake 3.28+ / Ninja, EnTT (FetchContent), GLM, Vulkan 1.3 (Dynamic Rendering, Sync2, Compute, Bindless), HLSL SM 6.6 (DXC), doctest.

**Spec:** [clustered_forward_and_ecs_specification.md](../specs/clustered_forward_and_ecs_specification.md)

## Global Constraints

- C++23, `_HAS_EXCEPTIONS=0` / `/EHs-c-` (`slw_no_exceptions`), `ENTT_NOEXCEPTION`, `/W4` clean.
- `slw_ecs`, `slw_formats`, `slw_scene`, and `slw_sim` must have zero Win32/Vulkan dependencies.
- Push constants `<= 128` bytes; `FrameGlobalsData` 16-byte aligned with `static_assert`.
- `fragmentStoresAndAtomics` is NOT enabled: use `#ifdef SLW_CLUSTER_WRITE` so `g_clusterGrid` (binding 10) and `g_clusterIndices` (binding 11) are `RWStructuredBuffer` only in `cluster_cull_cs.hlsl`.
- `kFramesInFlight = 2`: guard every per-frame updated GPU buffer (`g_frame`, `g_waterMats`, `g_lights`, `g_clusterAabbs`, `g_clusterGrid`, `g_clusterIndices`, `g_exposure`) with explicit Sync2 barriers.
- `vkCmdUpdateBuffer` updates must be 4-byte aligned and `<= 65536` bytes (`1,024 × 64 B = 65,536 B`).
- Keep `3D skybox` and half-res `planar reflection` on `ambientCube` + directional sun (no second cluster grid).
- Zero Vulkan/SyncVal `[ERR]` messages on Debug builds; preserve HL2 baked-lightmap parity (no double-lighting).

## Review Focus

1. **Double-lighting HL2 rooms/props:** unnamed static `style == 0` `light`/`light_spot` entities coexisting with `BspWorldLight`s must NOT be emitted twice into `g_lights`, and `world.hlsl` must skip `SLW_LIGHT_FLAG_BAKED_LM`.
2. **Cluster overflow / out-of-bounds write:** more than `128` lights overlapping one cluster must clamp cleanly at `kMaxLightsPerCluster` (never corrupting adjacent cluster slices or GPU memory).
3. **Zero / degenerate attenuation, cone, or radius:** `light` entities missing attenuation keys or having `_inner_cone >= _cone` must avoid division by zero and NaN in both CPU radius estimation and HLSL evaluation.
4. **Dynamic resize / FOV / `zNear`/`zFar` invalidation & `kFramesInFlight = 2`:** `cluster_build_cs` must re-run whenever `width`, `height`, `fov43`, `zNear`, or `zFar` changes, with proper `COMPUTE → COMPUTE` barrier before `cluster_cull_cs` reads `g_clusterAabbs`.
5. **Empty light list / non-water / `SimSnapshot` teardown:** scenes with `0` lights, `0` dynamic entities, or `UnloadScene()`/`Shutdown()` must rebind persistent dummy buffers (bindings 2, 6, 8) and never index out of bounds or leak GPU buffers.

---

## File Structure

These paths describe the original implementation baseline. For the current
renderer, RHI, and simulation source split, see the
[project structure guide](../project_structure.md#source-ownership).

- **Create:**
  - `libs/ecs/CMakeLists.txt`
  - `libs/ecs/include/slw/ecs/components.hpp`
  - `libs/ecs/include/slw/ecs/light_style.hpp`
  - `libs/ecs/src/light_style.cpp`
  - `shaders/common/clustered.hlsli`
  - `shaders/cluster_build.hlsl`
  - `shaders/cluster_cull.hlsl`
  - `tests/test_ecs.cpp`
- **Modify:**
  - `cmake/Dependencies.cmake` (add EnTT FetchContent)
  - `CMakeLists.txt` (add `libs/ecs`)
  - `libs/formats/include/slw/formats/entity.hpp`, `libs/formats/src/entity.cpp` (add `MapLightInfo`, `ExtractMapLights`)
  - `libs/scene/include/slw/scene/scene_ir.hpp`, `libs/scene/src/scene_builder.cpp` (populate `staticLights`, `dynamicLights`, `PropBatch::ambientCube`, drop 4-light cap)
  - `libs/sim/CMakeLists.txt`, `libs/sim/include/slw/sim/sim_snapshot.hpp`, `libs/sim/include/slw/sim/sim_world.hpp`, `libs/sim/src/sim_world.cpp` (migrate to EnTT `SimRegistry` + light I/O + `LightStyleSystem` + `StressOrbitComponent`)
  - `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`, `libs/rhi/vulkan/src/vk_device.cpp` (Set 0 bindings 8–11 + bind helpers)
  - `shaders/CMakeLists.txt`, `shaders/common/types.hlsli`, `shaders/world.hlsl`, `shaders/prop.hlsl`, `shaders/water.hlsl`
  - `libs/renderer/CMakeLists.txt`, `libs/renderer/include/slw/renderer/renderer.hpp`, `libs/renderer/src/world_renderer.cpp` (EnTT `RenderRegistry`, cluster build/cull passes, `96 B` `PropLightingEntry`, 7-slot GPU timestamps, debug heatmap)
  - `apps/daemon/src/main.cpp` (forward `SimSnapshot::lights` into `AtmosphereParams`)
  - `tools/viewer/src/main.cpp` (add `--stress-lights`, `--stress-entities`, `--debug-clusters`, 7-slot timestamp logging)
  - `tests/CMakeLists.txt`, `tests/test_materials.cpp`, `tests/test_scene.cpp`, `tests/test_sim.cpp`

---

**Status:** **COMPLETED** (`master` @ `21ec84a` — all tasks implemented, code-reviewed, optimized, verified with `VK_LAYER_VALIDATE_SYNC=1`, and benchmarked).

### Task 1: Add EnTT & Create `libs/ecs` (`slw_ecs`) — DONE (`e2d336a`)

**Files:**
- Modify: `cmake/Dependencies.cmake`, `CMakeLists.txt`
- Create: `libs/ecs/CMakeLists.txt`, `libs/ecs/include/slw/ecs/components.hpp`, `libs/ecs/include/slw/ecs/light_style.hpp`, `libs/ecs/src/light_style.cpp`
- Test: `tests/test_ecs.cpp`, `tests/CMakeLists.txt`

**Interfaces:**
- Produces: `slw_ecs` target (links `EnTT::EnTT`, `glm`, `slw_core`, defines `ENTT_NOEXCEPTION`, `slw_no_exceptions`), `slw::ecs` POD components (`EntityId`, `NameTag`, `LocalTransform`, `WorldTransform`, `ParentLink`, `Visibility`, `LocalBounds`, `LightKind`, `LightComponent`, `LightStyle`, `StressOrbitComponent`, `kLightFlag*`), and `float EvaluateLightStyle(int32_t styleIndex, std::string_view customPattern, double timeSec) noexcept`.

- [x] **Step 1: Add EnTT (`v3.14.0`, `GIT_SHALLOW TRUE`) to `cmake/Dependencies.cmake` with `ENTT_BUILD_TESTING OFF` and `ENTT_NOEXCEPTION`**
- [x] **Step 2: Create `libs/ecs/CMakeLists.txt`, `components.hpp`, `light_style.hpp`, and `light_style.cpp`**
  - Implement Source `'a'..'z'` patterns (`0..11`) and custom pattern string evaluation at 10 Hz (`floor(timeSec * 10.0) % len`), returning `1.0f` for invalid/empty patterns and `clamp((ch - 'a') / 12.0f, 0.0f, 3.0f)`.
- [x] **Step 3: Write failing tests in `tests/test_ecs.cpp`**
  - Verify `entt::registry` compiles and runs with `_HAS_EXCEPTIONS=0` + `ENTT_NOEXCEPTION`.
  - Verify `EvaluateLightStyle(0, "", 0.5) == 1.0f`, `'a'` == `0.0f`, `'z'` == `25.0f/12.0f`, custom pattern wraps cleanly, empty/out-of-range style returns `1.0f`.
- [x] **Step 4: Build & run `ctest --preset win-msvc-debug -R slw_tests`**
  - Expected: PASS (zero warnings under `/W4`).
- [x] **Step 5: Commit `feat(ecs): add EnTT dependency and slw_ecs core components`**

---

### Task 2: HL2 Light Entity Parsing & Scene IR Integration — DONE (`a92d4c7`)

**Files:**
- Modify: `libs/formats/include/slw/formats/entity.hpp`, `libs/formats/src/entity.cpp`
- Modify: `libs/scene/include/slw/scene/scene_ir.hpp`, `libs/scene/src/scene_builder.cpp`
- Test: `tests/test_materials.cpp`, `tests/test_scene.cpp`

**Interfaces:**
- Produces: `formats::MapLightInfo`, `std::vector<MapLightInfo> ExtractMapLights(const EntityList&)`, `scene::SceneLight`, `WorldScene::staticLights`, `WorldScene::dynamicLights` (non-baked / toggleable / animated only), `PropBatch::ambientCube` (unchanged 6-vec3; removes 4-light packing cap).

- [x] **Step 1: Write failing tests in `tests/test_materials.cpp` and `tests/test_scene.cpp`**
  - Parse `light`, `light_spot` (`_inner_cone`/`_cone`/`pitch`/`angles`), `light_dynamic`, and `point_spotlight`; check sRGB→linear conversion, zero-attenuation default (`quadratic = 1.0f`), finite radius clamping `[64, 4096]`, `_inner_cone >= _cone` guard, and `bakedInLightmap` classification.
  - Real HL2 check (`background01`, `background03`, `background05`): assert `staticLights` populated from `BspWorldLight` (flagged `kLightFlagBakedInLightmap`) and no unnamed static `style == 0` `light`/`light_spot` is duplicated into `dynamicLights`.
- [x] **Step 2: Run tests to confirm FAIL**
- [x] **Step 3: Implement `ExtractMapLights` in `libs/formats/src/entity.cpp` and wire into `libs/scene/src/scene_builder.cpp`**
- [x] **Step 4: Build & run `ctest --preset win-msvc-debug`** — Expected: PASS.
- [x] **Step 5: Commit `feat(scene): extract HL2 light entities and remove 4-light prop cap`**

---

### Task 3: Migrate `SimWorld` to EnTT `SimRegistry` + Dynamic Light I/O + Stress Spawner — DONE (`7d7cfca`)

**Files:**
- Modify: `libs/sim/CMakeLists.txt`, `libs/sim/include/slw/sim/sim_snapshot.hpp`, `libs/sim/include/slw/sim/sim_world.hpp`, `libs/sim/src/sim_world.cpp`
- Test: `tests/test_sim.cpp`, `tests/test_ecs.cpp`

**Interfaces:**
- Consumes: `slw_ecs` components, `EvaluateLightStyle`, `scene::SceneLight`.
- Produces: `sim::LightSnapshot`, `SimSnapshot::lights`, EnTT-backed `SimWorld` supporting `TurnOn`/`TurnOff`/`Toggle`/`SetLightStyle`/`Color` on light entities, `SpawnStressLights(uint32_t count, const glm::vec3& center)`, and `SpawnStressEntities(uint32_t count, const glm::vec3& center)`.

- [x] **Step 1: Write failing tests in `tests/test_sim.cpp` and `tests/test_ecs.cpp`**
  - Verify `TurnOff`/`TurnOn`/`Toggle`, `SetLightStyle`, and `Color` mutate `LightSnapshot` on the next tick.
  - Verify `HierarchySystem` cycle safety (`A -> B -> A` terminates without hang).
  - Verify `SpawnStressLights(1024, ...)` and `SpawnStressEntities(1000, ...)` publish bounded, finite snapshots with deterministic tick motion.
  - Verify all existing M6/M7 tests remain unchanged in expected behavior.
- [x] **Step 2: Run tests to confirm FAIL**
- [x] **Step 3: Refactor `SimWorld` onto `entt::registry m_registry` with focused tick systems (`Timer`, `Door`, `Rotating`, `TrackTrain`, `StressMotion`, `Hierarchy`, `LightStyle`, `Fog`, `Tonemap`, `Sprite`, `SnapshotPublish`)**
- [x] **Step 4: Build & run `ctest --preset win-msvc-debug`** — Expected: PASS.
- [x] **Step 5: Commit `refactor(sim): migrate SimWorld to EnTT SimRegistry with dynamic lights and stress spawners`**

---

### Task 4: Vulkan RHI Descriptor Set 0 Bindings `8..11` — DONE (`b230370`)

**Files:**
- Modify: `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`, `libs/rhi/vulkan/src/vk_device.cpp`

**Interfaces:**
- Produces: Set 0 bindings `8` (`g_lights`, SSBO, `VS|FS|CS`), `9` (`g_clusterAabbs`, SSBO, `CS`), `10` (`g_clusterGrid`, SSBO, `FS|CS`), `11` (`g_clusterIndices`, SSBO, `FS|CS`), plus `BindGlobalLightsBuffer(BufferHandle)`, `BindGlobalClusterBuffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices)` (with documented `WaitIdle()` preconditions where `UPDATE_AFTER_BIND` is not set).

- [x] **Step 1: Expand descriptor set layout from 8 → 12 bindings and bump pool `STORAGE_BUFFER` count `3 → 7`**
- [x] **Step 2: Implement `BindGlobalLightsBuffer` and `BindGlobalClusterBuffers`**
- [x] **Step 3: Build Debug & Release** — Expected: clean compile, zero `/W4` warnings.
- [x] **Step 4: Commit `feat(rhi): add clustered forward SSBO bindings (8..11) to Set 0`**

---

### Task 5: Clustered Forward Compute & Fragment Shaders — DONE (`048d8db`)

**Files:**
- Create: `shaders/common/clustered.hlsli`, `shaders/cluster_build.hlsl`, `shaders/cluster_cull.hlsl`
- Modify: `shaders/CMakeLists.txt`, `shaders/common/types.hlsli`, `shaders/world.hlsl`, `shaders/prop.hlsl`, `shaders/water.hlsl`
- Test: `tests/test_scene.cpp` (CPU mirror of cluster Z-slice math + sphere-AABB test covering overflow, tangent, behind-camera, `z == zNear`, `z == zFar`, radius 0)

**Interfaces:**
- Produces: `cluster_build_cs.spv`, `cluster_cull_cs.spv`, `GpuLightData` (`64 B`), `ClusterAabb` (`32 B`), `ClusterGridEntry` (`8 B`), `ClusterBuildPushConstants` (`80 B`), `ClusterCullPushConstants` (`80 B`), shrunk `PropLightingEntry` (`96 B`), extended `FrameGlobalsData` (`448 B`).

- [x] **Step 1: Add unit test in `tests/test_scene.cpp` for log-Z slice round-trip & sphere-AABB culling edge cases**
- [x] **Step 2: Write `shaders/common/types.hlsli` updates and `shaders/common/clustered.hlsli`**
  - Implement `GetClusterIndex`, `EvalClusterLight`, `EvalClusteredLightingWorld`, `EvalClusteredLightingProp`, `EvalClusteredSpecularWater`, and `ApplyClusterDebugHeatmap`.
- [x] **Step 3: Write `shaders/cluster_build.hlsl` and `shaders/cluster_cull.hlsl`**
  - `cluster_build_cs`: `[numthreads(16, 9, 1)]`, dispatch `(1, 1, 24)` — builds view-space `ClusterAabb` (RH view space, `-Z` forward).
  - `cluster_cull_cs`: `[numthreads(16, 9, 1)]`, dispatch `(1, 1, 24)` — shared-memory batches of 144 lights (`groupshared float4 s_lightBounds[144]`), clamps `localCount` at `128`, writes fixed-stride `g_clusterIndices[clusterIdx * 128 + i]`.
- [x] **Step 4: Update `world.hlsl` (non-baked only + heatmap), `prop.hlsl` (all lights + `ambientCube` + heatmap), `water.hlsl` (dynamic specular-only), and register both compute shaders in `shaders/CMakeLists.txt`**
  - Guard `SLW_PLANAR_CLIP` and `SLW_MAT_SKY3D` so planar reflection & 3D skybox skip clustered lookups and keep `ambientCube` + directional sun.
- [x] **Step 5: Build Debug & Release (`slw_shaders` compiles all `.spv` cleanly)**
- [x] **Step 6: Commit `feat(shaders): add clustered forward build/cull compute and fragment lighting`**

---

### Task 6: Migrate `WorldRenderer` to EnTT `RenderRegistry` & Wire Clustered Passes — DONE (`6fef223`)

**Files:**
- Modify: `libs/renderer/CMakeLists.txt`, `libs/renderer/include/slw/renderer/renderer.hpp`, `libs/renderer/src/world_renderer.cpp`
- Modify: `apps/daemon/src/main.cpp`

**Interfaces:**
- Consumes: `slw_ecs`, `cluster_build_cs.spv`, `cluster_cull_cs.spv`, `SimSnapshot::lights`.
- Produces: `WorldRenderer` backed by `entt::registry m_renderRegistry`, `AtmosphereParams::lights`, `AtmosphereParams::debugClusters`, `7`-slot `FrameGpuQuery` (`[0] start`, `[1] afterClusterCull`, `[2] afterPlanarRefl`, `[3] afterPassAOpq`, `[4] afterPassASky`, `[5] afterPassB`, `[6] afterTonemap`), persistent dummy buffers for bindings 2, 6, 8 on empty scenes / `UnloadScene()`.

- [x] **Step 1: Add `slw_ecs` link, `RenderRegistry` components, and dummy `lightsBuffer` + cluster buffers (`g_clusterAabbs`, `g_clusterGrid`, `g_clusterIndices`)**
  - Cleanly destroy & rebind dummy buffers in `DestroySceneResources()` and `Shutdown()`.
- [x] **Step 2: Migrate `UploadScene()` and `RecordFrame()` culling/draw loops onto `RenderRegistry` views**
- [x] **Step 3: Wire `cluster_build_cs` (dirty on resize/FOV/`zNear`/`zFar`) and `cluster_cull_cs` (every frame with `COMPUTE → VS|FS` Sync2 barrier and pre-write WAR/WAW guards for `kFramesInFlight = 2`)**
  - Sort directional lights cleanly to `[dirLightOffset .. dirLightOffset + dirLightCount)`.
  - Update `g_lights` via `vkCmdUpdateBuffer` for `activeCount * 64 B` (guaranteed `<= 65,536 B`).
- [x] **Step 4: Shrink `PropLightingEntryGpu` to `96 B` (`ambientCube[6]`) and update `FrameGlobalsGpu` to `448 B`**
- [x] **Step 5: Update `apps/daemon/src/main.cpp` to forward `SimSnapshot::lights` into `AtmosphereParams`**
- [x] **Step 6: Build Debug & Release and run `ctest`** — Expected: PASS, zero warnings.
- [x] **Step 7: Commit `feat(renderer): migrate WorldRenderer to EnTT RenderRegistry and dispatch clustered forward`**

---

### Task 7: Viewer Stress/Debug CLI & End-to-End Verification — DONE (`a6f66ef`, `586d749`)

**Files:**
- Modify: `tools/viewer/src/main.cpp`

**Interfaces:**
- Produces CLI flags: `--stress-lights <N>`, `--stress-entities <M>`, `--debug-clusters`, and 7-slot GPU timestamp logging (`cull_l=...`, `refl=...`, `p1_opq=...`, `p1_sky=...`, `p2_water_trans=...`, `p3_tone=...`).

- [x] **Step 1: Wire `--stress-lights`, `--stress-entities`, `--debug-clusters`, and 7-slot `VkQueryPool` into `tools/viewer/src/main.cpp`**
- [x] **Step 2: Build Debug & Release + run full `ctest` for both**
- [x] **Step 3: Debug Vulkan Validation + SyncVal verification (`0` `[ERR]` messages)**
  - Screenshots (`1280×720`): `background01`, `background02`, `background04`, `background05`, `background02 --debug-clusters`, `background02 --stress-lights 256 --debug-clusters`, `background01 --stress-lights 256 --stress-entities 200`, `background02 --stress-lights 256`.
  - Visually inspected screenshots (`0` double-lighting, crisp heatmap, colorful water specular glints).
  - `slw-daemon --smoke-test 4 --ignore-occlusion` on `background01` and `background02` (`0` errors, `0` recoveries).
- [x] **Step 4: Release 1080p 4× MSAA Benchmarks (AMD Radeon 780M, 60 frames)**
- [x] **Step 5: Review & Commit** — fixed all Critical/Important review findings in `586d749` (excluded `wl.style != 0` from `staticLights`, added `SyncEcsTransforms()`/`prevEffectiveIntensity` interpolation, removed dead `selectLocalLights`, optimized `cluster_cull.hlsl` `groupshared float4`, sorted non-baked dynamic lights first for `world.hlsl`/`water.hlsl` early-out, aligned `lightsBuffer` barriers to `VS|FS|CS`).

---

### Task 8: Pure EnTT ECS Migration & `SortDrawKey` Optimization — DONE (`21ec84a`)

- [x] **Step 1: Create `libs/sim/include/slw/sim/sim_components.hpp` and migrate `SimWorld` to pure `SimRegistry`**
  - Removed `SimEntityState`, `m_entities`, `m_renderTrackedIds`, `m_spriteIds`, and `SyncEcsTransforms()`; added allocation-free `HierarchyVisit::stamp` and `RenderTrackedTag` on stress entities.
- [x] **Step 2: Migrate `WorldRenderer` to pure `RenderRegistry`**
  - Removed parallel `propCullMeta`, `dynamicEntityDefaults`/`Active`, `sprites`/`spriteActiveStates`/`spriteEntityToSlot`, `batchCubemapBindless`, and duplicated `cullScene.batches`/`staticLights`/`dynamicLights`.
- [x] **Step 3: Precompute flat `SortDrawKey` arrays before `std::sort` in `DrawBatchList` and `DrawPropBatchList`**
- [x] **Step 4: Update `tests/test_sim.cpp` to assert directly against `world.Registry()` and verify `snap.transforms.size() >= 1000`**
- [x] **Step 5: Verified Debug/Release builds, `ctest`, `VK_LAYER_VALIDATE_SYNC=1` (`0` errors), daemon smoke tests, and 1080p 4× MSAA benchmarks (`bg01`: `2.456 ms` / `0.191 ms` CPU, `bg02`: `3.289 ms` / `0.210 ms` CPU, `bg01 + 1024L/200E`: `5.536 ms`)**
