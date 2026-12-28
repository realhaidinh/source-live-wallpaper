# Clustered Forward Rendering & EnTT ECS Technical Specification

**Status:** Implemented & verified (`master` @ `21ec84a`)  
**Target Branch / Baseline:** `master` @ `a788fdd` → `21ec84a`  
**Reading this baseline today:** This specification records the original clustered
forward/ECS implementation. Later shadow, animation, audio, physics, and RT work
extends it. For current file ownership, target boundaries, and descriptor layout
locations, see the [project structure guide](../project_structure.md).

**Related Docs:**
- Engine spec: [source_live_wallpaper_technical_specification.md](source_live_wallpaper_technical_specification.md)
- Roadmap: [source_live_wallpaper_implementation_plan.md](../plans/source_live_wallpaper_implementation_plan.md)
- Implementation plan: [clustered_forward_and_ecs_implementation_plan.md](../plans/clustered_forward_and_ecs_implementation_plan.md)

---

## 1. Goals & Non-Goals

### Goals
1. **EnTT-based Entity Component System (`libs/ecs`):** Replace the monolithic `SimEntityState` and ad-hoc parallel arrays in `WorldRenderer` with two thread-isolated `entt::registry` domains (`SimRegistry` on `SimThread`, `RenderRegistry` on `RenderThread`), synchronized via the lock-free `TripleBuffer<SimSnapshot>`.
2. **Clustered Forward Lighting (GPU Compute):** Replace the fixed 4-light `g_propLights` cap on static/dynamic props and enable dynamic/animated HL2 entity lights (`light`, `light_spot`, `light_dynamic`, `point_spotlight`) on world geometry, props, and water (specular-only) while preserving authentic baked BSP lightmaps.
3. **Real HL2 + Stress Workload Support:** Run cleanly on HL2 `background01..07.bsp` AND scale to `1,024` animated lights / hundreds of moving entities via `--stress-lights <N>` / `--stress-entities <M>` on `slw-viewer`.
4. **Observability:** Add `--debug-clusters` light-count heatmap visualization and a dedicated `cluster_cull` GPU timestamp slot in `FrameGpuQuery`.

### Non-Goals (Out of Scope)
- Dynamic shadow maps (deferred to a future milestone to preserve `< 4 ms` 1080p 4× MSAA target on AMD Radeon 780M iGPU).
- Replacing baked BSP lightmaps on world geometry.
- Separate cluster grids for the 3D skybox or half-resolution planar reflection pass (both retain `ambientCube` + directional sun).
- `prop_dynamic` skeletal animation (remains M9).

---

## 2. Global Constraints

- **Language & Build:** C++23 (`CMAKE_CXX_STANDARD 23`), MSVC 19.52+ / VS 2026 on Windows, Ninja, CMake 3.28+, `-DCMAKE_POLICY_VERSION_MINIMUM=3.5`.
- **Exception-free runtime:** `slw_ecs`, `slw_sim`, `slw_scene`, `slw_renderer`, `slw-daemon`, and `slw-viewer` compile with `_HAS_EXCEPTIONS=0` / `/EHs-c-` (`slw_no_exceptions`). EnTT MUST be configured with `ENTT_NOEXCEPTION` (and verified under `/W4`).
- **Platform isolation:** `slw_ecs`, `slw_formats`, `slw_scene`, and `slw_sim` must have **zero** Win32 or Vulkan dependencies.
- **Vulkan 1.3 constraints:**
  - Dynamic Rendering + Synchronization2 + Bindless Descriptor Indexing (`Set 0`).
  - Push constants `<= 128` bytes (`kMaxPushConstantBytes = 128`).
  - `fragmentStoresAndAtomics` is **NOT** enabled (all fragment-stage SSBOs are read-only `StructuredBuffer<T>`).
  - `shaderClipDistance` is **NOT** enabled.
  - `kFramesInFlight = 2`: every per-frame updated GPU buffer requires pre-write WAR/WAW `VkBufferMemoryBarrier2` guards.
  - `vkCmdUpdateBuffer` updates must be 4-byte aligned and `<= 65536` bytes.
- **Performance target:** Real HL2 maps (`background01`, `background02`, `background04`, `background05`) must remain comfortable on AMD Radeon 780M iGPU (`1920×1080`, 4× MSAA, `B10G11R11F`; baseline `a788fdd`: `2.366–3.244 ms` avg GPU). Stress test target: `512–1024` dynamic lights stays interactive with `0` Vulkan/SyncVal errors.

---

## 3. Architecture Overview

```mermaid
flowchart LR
    BSP["HL2 BSP / Entities / VMT"] --> FMT["libs/formats<br/>(ExtractMapLights)"]
    FMT --> SB["libs/scene<br/>(SceneBuilder)"]
    SB --> WS["WorldScene IR<br/>(lights, ambientCubes, meshes)"]
    WS --> SIM["libs/sim<br/>(SimWorld: EnTT SimRegistry, 20 Hz)"]
    SIM -->|"TripleBuffer&lt;SimSnapshot&gt;<br/>(+ LightSnapshot)"| REN["libs/renderer<br/>(WorldRenderer: EnTT RenderRegistry)"]
    REN --> CB["cluster_build_cs.spv<br/>(resize / FOV / zNear-zFar)"]
    REN --> CC["cluster_cull_cs.spv<br/>(16x9x24 log-Z, per frame)"]
    CC -->|"Sync2 Compute -> VS|FS"| PASS["Pass A (World/Props) + Pass B (Water)"]
```

### CMake Target Graph
```
slw_core
  └── slw_ecs (INTERFACE or STATIC, links EnTT::EnTT, slw_no_exceptions, glm)
        ├── slw_scene  (links slw_ecs, slw_formats, slw_vfs)
        ├── slw_sim    (links slw_ecs, slw_formats)
        └── slw_renderer (links slw_ecs, slw_scene, slw_rhi_vulkan)
```

- **EnTT FetchContent (`cmake/Dependencies.cmake`):**
  - Pin exact release tag `v3.14.0` (or `v3.15.0` — pin to latest verified tag with `GIT_SHALLOW TRUE`).
  - Disable EnTT tests/docs/tools.
  - Define `ENTT_NOEXCEPTION` on the `slw_ecs` target (`INTERFACE`).

---

## 4. ECS Design (`libs/ecs`)

### 4.1 Core Shared Components (`libs/ecs/include/slw/ecs/components.hpp`)
All components are plain-data structs in `namespace slw::ecs`:

| Component | Fields | Owner / Purpose |
| :--- | :--- | :--- |
| `EntityId` | `uint32_t value` | Stable external ID matching `EntityList::entities` index (and `SimSnapshot` keys) |
| `NameTag` | `std::string className, targetName, parentName` | Lookup / Entity I/O targeting |
| `LocalTransform` | `glm::vec3 origin, angles; glm::quat localQuat; bool useLocalQuat` | Local pose relative to parent |
| `WorldTransform` | `glm::vec3 pos, angles, prevPos; glm::quat rot, prevRot; glm::mat4 matrix` | Evaluated world pose & tick interpolation |
| `ParentLink` | `entt::entity parent; uint32_t parentExternalId; glm::vec3 localPosOffset; glm::quat localRotOffset` | Cycle-safe scene hierarchy |
| `Visibility` | `bool alive, enabled, visible, renderTracked; uint32_t bodyGroup` | Rendering & `SetBodyGroup` state |
| `LocalBounds` | `glm::vec3 mins, maxs` | Local AABB for doors and culling |
| `LightComponent` | `LightKind kind` (`Point`/`Spot`/`Directional`), `glm::vec3 linearColor`, `float intensity`, `float radius`, `float constantAttn`, `float linearAttn`, `float quadraticAttn`, `float stopDot`, `float stopDot2`, `float spotExponent`, `uint32_t flags` (`kLightFlagEnabled`, `kLightFlagBakedInLightmap`, `kLightFlagDynamic`), `bool on` | Common light data shared by Sim & Render |
| `LightStyle` | `int32_t styleIndex`, `std::string customPattern`, `float currentMultiplier`, `float prevEffectiveIntensity` | Source `'a'..'z'` flicker/pulse modulation & tick interpolation |

### 4.2 Simulation Domain (`SimRegistry` inside `libs/sim`)
Pure EnTT ownership (`SimEntityState` and `SyncEcsTransforms()` removed in `21ec84a`). Components live in `libs/sim/include/slw/sim/sim_components.hpp` and are attached only to entities that need them:
- `EntityIoComponent`: `std::vector<formats::EntityProperty> properties; std::vector<formats::EntityOutput> outputs;`
- `EntityKindTag`: `SimEntityKind kind;`
- `RenderTrackedTag`: zero-size tag marking entities emitted into `SimSnapshot::transforms` (including `SpawnStressEntities`).
- `HierarchyVisit`: `uint32_t stamp` memoization for allocation-free, cycle-safe `ResolveHierarchy()`.
- `DoorComponent`: closed/open pose, axis, angle, progress, target, speed, wait, `autoCloseAt`, `locked`, `isRotating`.
- `RotatingComponent`: `active`, `speed`, `maxSpeed`, `initialSign`, `axisLocal`.
- `TrackTrainComponent` & `PathTrackComponent`: train speed/height/orientation/`entt::entity` track links & reverse track link.
- `LogicTimerComponent`, `LogicCaseComponent`, `MathCounterComponent`, `PointTemplateComponent`.
- `CameraControlComponent`, `ZoomControlComponent`, `FogControllerComponent`, `TonemapControllerComponent`, `SpriteComponent`.
- `StressOrbitComponent` (optional, for `--stress-lights` / `--stress-entities`): `center`, `orbitRadius`, `angularSpeed`, `verticalAmp`, `phase`, `baseIntensity`, `flicker`.

**Tick Systems (executed strictly in order inside `SimWorld::Step()`):**
1. Snapshot `prevPos`/`prevRot` (`WorldTransform`) and `prevEffectiveIntensity` (`LightComponent` + `LightStyle`).
2. Drain due `EntityIoQueue` events → mutate target components (`TurnOn`/`TurnOff`/`Toggle`/`SetLightStyle`/`SetPattern`/`Color`/`Brightness`/doors/etc.).
3. `RunStressMotionSystem` (updates `StressOrbitComponent` positions/orientations/flicker).
4. `RunTimerSystem`, `RunDoorSystem`, `RunRotatingSystem`, `RunTrackTrainSystem`, `RunFogLerpSystem`.
5. Drain 0-delay outputs queued during step 4.
6. `ResolveHierarchy` (allocation-free memoized parent→child `WorldTransform` propagation).
7. `RunLightStyleSystem` (evaluates Source `'a'..'z'` style table at 10 Hz, updating `LightStyle::currentMultiplier`).
8. `UpdateCameraSnapshot`, `UpdateFogSnapshot`, `UpdateTonemapSnapshot`.
9. `WriteSnapshot` (packed EnTT views into `TripleBuffer<SimSnapshot>` for `transforms`, `sprites`, `lights`, `fog`, `tonemap`, `camera`).

**Entity ID → `entt::entity` Lookup Map:** `std::unordered_map<uint32_t, entt::entity>` (plus `targetName` index) for O(1) I/O and snapshot lookup.

**Source Light Style Table (`LightStyleSystem`):**
Standard HL2 lightstyle pattern strings (`0` = `"m"` normal, `1` = `"mmnmmommommnonmmonqnmmo"` flicker A, `2` = `"abcdefghijklmnopqrstuvwxyzyxwvutsrqponmlkjihgfedcba"` slow strong pulse, `3..11` matching Source `R_AnimateLight`), evaluated as `(pattern[idx] - 'a') / 12.0f` (`'m'` = `12/12 = 1.0`, `'a'` = `0.0`, `'z'` = `25/12 ≈ 2.083`). `styleIndex` 32..63 supports custom pattern strings from entity `pattern` keyvalue.

### 4.3 Snapshot Extension (`libs/sim/include/slw/sim/sim_snapshot.hpp`)
```cpp
struct LightSnapshot {
    uint32_t entityId = 0;
    uint8_t  kind = 0; // 0=Point, 1=Spot, 2=Directional
    uint32_t flags = 0;
    glm::vec3 prevPos{ 0.0f };
    glm::vec3 currPos{ 0.0f };
    glm::vec3 prevDir{ 0.0f, 0.0f, -1.0f };
    glm::vec3 currDir{ 0.0f, 0.0f, -1.0f };
    glm::vec3 linearColor{ 1.0f };
    float prevIntensity = 0.0f;
    float currIntensity = 0.0f;
    float radius = 256.0f;
    float constantAttn = 0.0f;
    float linearAttn = 0.0f;
    float quadraticAttn = 1.0f;
    float stopDot = 0.0f;
    float stopDot2 = 0.0f;
    float spotExponent = 1.0f;
};
```
Add `std::vector<LightSnapshot> lights;` to `SimSnapshot`. (Reused across TripleBuffer slots — zero steady-state allocations!)

### 4.4 Render Domain (`RenderRegistry` inside `libs/renderer`)
Pure EnTT ownership (parallel `propCullMeta`, `dynamicEntityDefaults`/`Active`, `sprites`/`spriteActiveStates`, `batchCubemapBindless`, and duplicated `cullScene.batches`/`staticLights`/`dynamicLights` removed in `21ec84a`):
- `RenderWorldBatchComponent`: `firstIndex`, `indexCount`, `materialIndex`, `envCubemapBindless`, `passKind`, `isDisplacement`, `isWater`, `isHorizontalWater`, `waterPlaneZ`, `waterApproxArea`.
- `RenderPropBatchComponent`: `firstIndex`, `indexCount`, `materialIndex`, `lightEntryIndex`, `passKind`, `useVhv`, `bodyPartIndex`, `subModelIndex`, `bodyPartBase`, `bodyPartModelCount`.
- `RenderSpriteComponent`: `materialIndex`, `baseWidth`, `baseHeight`, `hdrColorScale`, default/active `pos`, `color`, `alpha`, `scale`, `visible`, `renderMode`, `dirty`.
- `RenderLightComponent` (+ zero-size `StaticLightTag` / `DynamicLightTag`): `GpuLightDataGpu gpu`, `startsOn`, `isDirectional`.
- `DynamicEntityStateComponent`: `entityId`, default/active `model`, `pos`, `quat`, `visible`, `bodyGroup`, `dirty`.
- `DynamicEntityLinkComponent`: `entt::entity stateEntity` (direct link to `DynamicEntityStateComponent`).
- `CullBoundsComponent`: `boundsMin`, `boundsMax`, `sortCenter`, `cluster`, `is3DSkybox`.

`WorldRenderer` uses reusable `std::vector<entt::entity>` draw lists and precomputed `SortDrawKey` arrays before `std::sort` to avoid `O(N log N)` EnTT sparse-set lookups inside comparators (zero steady-state heap allocations per frame).

---

## 5. HL2 Light Extraction (`libs/formats` + `libs/scene`)

### 5.1 `ExtractMapLights` (`libs/formats/include/slw/formats/entity.hpp`, `.cpp`)
Parse all light entities from `EntityList`:
- `light` (Point)
- `light_spot` (Spot; parses `_inner_cone`, `_cone`, `_exponent`, `pitch`, `angles`)
- `light_dynamic` (Point or Spot if `_cone > 0 && _cone < 180`; **never** baked into BSP lightmaps!)
- `point_spotlight` (Spot; parses `spotlightwidth`, `spotlightlength`, `rendercolor`, `spawnflags`)

Color & intensity decoding (Source `_light` format `"R G B Brightness"`):
- `sRGB` `(R, G, B) / 255` → linear via `pow(c, 2.2f)`.
- `intensity = Brightness / 255.0f` (scaled consistently with Source `WorldLights` so dynamic/baked lights match in HDR).
- Attenuation keys: `_constant_attn`, `_linear_attn`, `_quadratic_attn` (default quadratic `1.0f` if all zero), `_zero_percent_distance` / `distance` for finite culling `radius` (fallback: solve `intensity / (c + l*r + q*r*r) = 0.01f`, clamped to `[64.0f, 4096.0f]`).
- **`BakedInLightmap` flag:**
  - `light` / `light_spot`: `true` if `style == 0` and has no `targetname` (Wait: unnamed `style == 0` lights are statically baked into the lightmap; named or `style != 0` lights can be toggled/animated so they are flagged non-baked unless VRAD baked them — document heuristic clearly: `bakedInLightmap = (style == 0 && targetName.empty() && className != "light_dynamic" && className != "point_spotlight")`).
  - Note: All `BspWorldLight`s from lumps 54/15 are flagged `kLightFlagBakedInLightmap` so `world.hlsl` always skips them while `prop.hlsl` evaluates all of them (preserving exact HL2 room lighting with **no** double-lighting!).
- `TurnOn` / `TurnOff` / `Toggle` / `SetLightStyle` / `Color` Entity I/O handlers wired in `SimWorld`.

### 5.2 Avoiding Duplicate Lights on Props
Wait — `BspWorldLight` contains baked `light` / `light_spot` entries for props. To prevent double-lighting props when an entity `light` / `light_spot` is also extracted:
- Extract **`BspWorldLight`s** with `wl.style == 0` (Point, Spot, Surface→Point, Skylight→Directional) directly into `WorldScene::staticLights` with `kLightFlagBakedInLightmap` — props evaluate these directly! Switchable/animated `wl.style != 0` lights are excluded so they cannot double-count or remain stuck on after `TurnOff`.
- Only add **`light` / `light_spot` entities** to `WorldScene::dynamicLights` when they are **non-baked** (i.e., `style != 0` or have a `targetname`), plus **all** `light_dynamic` and `point_spotlight` entities!
- That guarantees **zero** double-lighting on BOTH world geometry AND props!

---

## 6. Clustered Forward GPU Architecture

### 6.1 Grid & Capacity Constants (`shaders/common/types.hlsli` + `world_renderer.cpp`)
```cpp
inline constexpr uint32_t kClusterGridX = 16u;
inline constexpr uint32_t kClusterGridY = 9u;
inline constexpr uint32_t kClusterGridZ = 24u;
inline constexpr uint32_t kClusterCount = kClusterGridX * kClusterGridY * kClusterGridZ; // 3,456
inline constexpr uint32_t kMaxGpuLights = 1024u;
inline constexpr uint32_t kMaxDirectionalLights = 8u;
inline constexpr uint32_t kMaxLightsPerCluster = 128u;
inline constexpr uint32_t kClusterIndexListSize = kClusterCount * kMaxLightsPerCluster; // 442,368 uints (~1.77 MB)
```

Logarithmic Z slicing:
$$z_{\text{slice}}(k) = z_{\text{near}} \cdot \left(\frac{z_{\text{far}}}{z_{\text{near}}}\right)^{k / N_z}$$
$$k = \left\lfloor \frac{\ln(z_{\text{view}} / z_{\text{near}})}{\ln(z_{\text{far}} / z_{\text{near}})} \cdot N_z \right\rfloor$$

### 6.2 GPU Struct Layouts (16-byte aligned, `static_assert` enforced)

**`GpuLightData` — 64 bytes:**
```hlsl
static const uint SLW_LIGHT_POINT       = 0u;
static const uint SLW_LIGHT_SPOT        = 1u;
static const uint SLW_LIGHT_DIRECTIONAL = 2u;

static const uint SLW_LIGHT_FLAG_ENABLED    = 1u << 0u;
static const uint SLW_LIGHT_FLAG_BAKED_LM   = 1u << 1u; // Skip in world.hlsl (baked into BSP lightmap)
static const uint SLW_LIGHT_FLAG_DYNAMIC    = 1u << 2u; // Specular glint eligible in water.hlsl

struct GpuLightData
{
    float4 posAndRadius;     // xyz = world position (dir-to-light for directional), w = cull radius
    float4 colorAndType;     // rgb = linear HDR intensity (pre-multiplied by style), w = asfloat(type)
    float4 spotDirAndFlags;  // xyz = normalized spot direction (from light), w = asfloat(flags)
    float4 attnAndSpot;      // x = constantAttn, y = linearAttn, z = quadraticAttn, w = packed stopDot/stopDot2 (f16x2)
};
```
*(Wait: avoid `asfloat` on integers where possible — use `uint` directly with `float4x1` / separate `uint` fields! Better exact layout, still **64 bytes**:)*
```hlsl
struct GpuLightData // 64 bytes exact
{
    float3 position;     // world pos (or normalized dir-to-light for directional)
    float  radius;       // cull sphere radius (0 for directional)
    float3 color;        // linear HDR intensity (already multiplied by lightstyle & brightness)
    uint   type;         // 0=Point, 1=Spot, 2=Directional
    float3 spotDir;      // normalized direction FROM light (for Spot)
    uint   flags;        // SLW_LIGHT_FLAG_*
    float  constantAttn;
    float  linearAttn;
    float  quadraticAttn;
    uint   packedSpotDots; // f16x2: low16 = stopDot (inner cos), high16 = stopDot2 (outer cos)
};
```

**`ClusterAabb` — 32 bytes (`3,456 × 32 B = 110.6 KB`):**
```hlsl
struct ClusterAabb
{
    float4 minBounds; // xyz = view-space min, w = unused
    float4 maxBounds; // xyz = view-space max, w = unused
};
```

**`ClusterGridEntry` — 8 bytes (`3,456 × 8 B = 27.6 KB`):**
```hlsl
struct ClusterGridEntry
{
    uint offset;
    uint count;
};
```

**`ClusterParams` (push constant for `cluster_build_cs` and `cluster_cull_cs`, `<= 128 B`):**
- `ClusterBuildPushConstants` (`80 bytes`):
  - `float4x4 invProj` (64 B)
  - `float zNear, zFar, screenWidth, screenHeight` (16 B)
- `ClusterCullPushConstants` (`80 bytes`):
  - `float4x4 view` (64 B)
  - `uint lightCount, maxLightsPerCluster, clusterCount, _pad` (16 B)

**`PropLightingEntry` shrunk from `352 B` → `96 B`:**
```hlsl
struct PropLightingEntry
{
    float4 ambientCube[6]; // +X, -X, +Y, -Y, +Z, -Z linear HDR RGB
};
```
*(~73% memory reduction on `g_propLights`!)*

### 6.3 Descriptor Set 0 Layout (Bindings `0..11`)
| Binding | Type | Stages | Name | Notes |
| :---: | :--- | :--- | :--- | :--- |
| 0 | `SAMPLER[3]` | ALL | `g_samplers` | Existing |
| 1 | `SAMPLED_IMAGE[]` | ALL | `g_textures` | Existing (`kMaxBindlessTextures = 2048`) |
| 2 | `STORAGE_BUFFER` | VS \| FS | `g_propLights` | Existing, shrunk to `96 B` (`ambientCube[6]`) |
| 3 | `SAMPLED_IMAGE[]` | VS \| FS | `g_cubemaps` | Device descriptor budget, up to 65,535 slots |
| 4 | `UNIFORM_BUFFER` | ALL | `g_frame` | Existing (`FrameGlobalsData`, extended with `clusterParams` + `clusterZParams` + `dirLightCount` + `debugFlags`) |
| 5 | `STORAGE_BUFFER` | FS \| CS | `g_exposure` / `g_exposureRW` | Existing |
| 6 | `STORAGE_BUFFER` | VS \| FS | `g_waterMats` | Existing (`80 B` per water mat) |
| 7 | `SAMPLED_IMAGE` | FS | `g_depthMsaa` | Existing (`Texture2DMS<float>`) |
| **8** | `STORAGE_BUFFER` | **ALL** (`VS \| FS \| CS`) | **`g_lights`** | `StructuredBuffer<GpuLightData>` (1,024 × 64 B = `64 KB`) |
| **9** | `STORAGE_BUFFER` | **CS** | **`g_clusterAabbs`** | `RWStructuredBuffer<ClusterAabb>` in `cluster_build_cs`, `StructuredBuffer<ClusterAabb>` in `cluster_cull_cs` |
| **10** | `STORAGE_BUFFER` | **FS \| CS** | **`g_clusterGrid`** | `RWStructuredBuffer<ClusterGridEntry>` in `cluster_cull_cs`, read-only in fragment shaders |
| **11** | `STORAGE_BUFFER` | **FS \| CS** | **`g_clusterIndices`** | `RWStructuredBuffer<uint>` in `cluster_cull_cs`, read-only in fragment shaders |

> **Important Vulkan 1.3 Constraint:** Because `fragmentStoresAndAtomics` is NOT enabled, `g_clusterGrid` (binding 10) and `g_clusterIndices` (binding 11) MUST use `#ifdef SLW_CLUSTER_WRITE` to declare `RWStructuredBuffer` ONLY inside `cluster_cull_cs.hlsl`, and read-only `StructuredBuffer` in all fragment shaders! Same pattern as `SLW_EXPOSURE_WRITE` for binding 5.

**FrameGlobalsData additions (400 B → 448 B, 16-byte aligned):**
- `uint4 clusterDimsAndCounts;` — `x=16, y=9, z=24, w=debugClusters (0/1)`
- `float4 clusterZParams;` — `x=zNear, y=zFar, z=scale (Nz / log(zFar/zNear)), w=bias (-Nz * log(zNear) / log(zFar/zNear))`
- `uint4 lightCountsAndFlags;` — `x=totalLightCount, y=dirLightCount, z=dirLightOffset, w=nonBakedPointSpotCount`

> **Light Buffer Ordering:** Non-baked dynamic point/spot lights are packed first (`[0 .. nonBakedPointSpotCount)`), followed by baked `BspWorldLight`s, followed by directional lights (`[dirLightOffset .. dirLightOffset + dirLightCount)`). Dynamic lights are never truncated when `staticLights > 1024`, and `world.hlsl`/`water.hlsl` early-out immediately when `nonBakedPointSpotCount == 0` (or `break` once `lightIdx >= nonBakedPointSpotCount`).

### 6.4 Compute Shaders (Single Graphics Queue — No Async Compute)
All compute dispatches (`cluster_build_cs`, `cluster_cull_cs`, `exposure_cs`) run synchronously on `graphicsQueue` separated by `VkBufferMemoryBarrier2` (Sync2) barriers. Async compute is intentionally omitted because `cluster_cull_cs` takes only `0.010–0.021 ms` on normal HL2 maps (and `0.125 ms` at 1,024 stress lights), where cross-queue semaphore overhead outweighs potential overlap with planar reflection (`0.23–0.28 ms`).

1. **`shaders/cluster_build.hlsl` (`cluster_build_cs.spv`):**
   - Dispatch `(1, 1, 24)` with `[numthreads(16, 9, 1)]`.
   - Runs **only** when viewport dimensions, `fov43`, `zNear`, or `zFar` change (cached in `WorldRenderer::Impl`).
   - Unprojects screen tile corners to view space (RH view space where forward is `-Z`, Vulkan negative-Y `ndc.y = 1.0 - uv.y * 2.0`), intersects rays with near/far logarithmic Z planes, stores `ClusterAabb`.
   - Barrier: `COMPUTE SHADER_STORAGE_WRITE → COMPUTE SHADER_STORAGE_READ`.
2. **`shaders/cluster_cull.hlsl` (`cluster_cull_cs.spv`):**
   - Dispatch `(1, 1, 24)` with `[numthreads(16, 9, 1)]` (3,456 threads total, 1 thread per cluster).
   - Shared-memory batches of 144 lights caching only `groupshared float4 s_lightBounds[144]` (`viewPos.xyz, radius`, `2.3 KB/WG` vs. `9.2 KB/WG`); view-space transform runs **once per light on load** (encoding disabled/directional/zero-radius as `radius = -1.0f`).
   - Tests sphere-AABB intersection (`distSq <= radius * radius`).
   - Writes matching light indices monotonically into `g_clusterIndices[clusterIdx * kMaxLightsPerCluster + localCount]` (clamped at `128`).
   - Stores `{ clusterIdx * kMaxLightsPerCluster, localCount }` into `g_clusterGrid[clusterIdx]` (no global atomics; ~1.77 MB fixed stride).
   - Barrier: `COMPUTE SHADER_STORAGE_WRITE → FRAGMENT SHADER_STORAGE_READ`.

### 6.5 Fragment Shader Integration (`shaders/common/clustered.hlsli`)
- **`GetClusterIndex(float2 fragCoordXY, float viewDepth)`:**
  - `tileX = clamp(uint(fragCoordXY.x / viewport.x * 16), 0, 15)`
  - `tileY = clamp(uint(fragCoordXY.y / viewport.y * 9), 0, 8)`
  - `tileZ = clamp(uint(log(max(viewDepth, zNear)) * scale + bias), 0, 23)`
  - `clusterIdx = tileX + tileY * 16 + tileZ * 144`
- **Shared attenuation helper `EvalClusterLight(...)`:** matches Source attenuation `1 / (c + l*d + q*d^2)` with smooth distance window fade `saturate(1 - (d/r)^4)^2` so lights never pop at `radius`, plus spotlight cone `smoothstep(stopDot2, stopDot, dot(-L, spotDir))`.
- **`world.hlsl` (main pass only, `!isSky3D`):** skips lights with `SLW_LIGHT_FLAG_BAKED_LM`; accumulates diffuse `ndotl * color * atten` onto `lm` (inside `lightmapped` branch, skipped for `Unlit`/`SLW_PLANAR_CLIP`).
- **`prop.hlsl` (main pass only, `!isSky3D`):** keeps `EvalAmbientCube(n, entry)` + evaluates **all** directional lights + **all** clustered lights (both baked `WorldLight`s and dynamic/stress lights).
- **`water.hlsl` (main `worldWater` only, `aboveWater && !isSky3D`):** evaluates non-baked dynamic lights (`(flags & SLW_LIGHT_FLAG_DYNAMIC) != 0 && (flags & SLW_LIGHT_FLAG_BAKED_LM) == 0`) with `EvalGgxSpecular(...) * fresnel` only (no diffuse).
- **Cluster Debug Heatmap (`--debug-clusters`):** when `g_frame.clusterDimsAndCounts.w != 0u`, overlays a translucent blue (`1`) → cyan → green → yellow → red (`>= 32`) tint on `world.hlsl` and `prop.hlsl` based on `g_clusterGrid[clusterIdx].count`.

### 6.6 `g_lights` Upload & `kFramesInFlight = 2` Sync
- Upload `g_lights` (`<= 1,024 × 64 B = 64 KB`) via **`vkCmdUpdateBuffer`** when `byteSize <= 65536`!
  - Wait: `1,024 × 64 B = 65,536 B` — **exact** maximum for `vkCmdUpdateBuffer`!
  - Better safety: use a small host-visible mapped ring buffer (2 slots for `kFramesInFlight = 2`, `1,024 × 64 B = 64 KB × 2 = 128 KB`) bound per frame OR `vkCmdUpdateBuffer` only for `activeCount * 64 B` (never exceeding `65,536 B`, capped at `kMaxGpuLights = 1024`). A 2-slot host-visible buffer or `vkCmdUpdateBuffer` with pre-write `COMPUTE|FRAGMENT → COPY` barrier and post-write `COPY → COMPUTE|FRAGMENT` barrier both satisfy SyncVal cleanly; **`vkCmdUpdateBuffer`** requires zero descriptor rebinding per frame and updates only `activeLightCount * 64 B` (typically `< 4 KB` on real HL2 maps!).

### 6.7 GPU Timestamp Slots (6 → 7 slots)
- `[0]` start (before `cluster_cull`)
- `[1]` after `cluster_cull` (new!)
- `[2]` after planar reflection
- `[3]` after Pass A world opaque + A2C
- `[4]` after Pass A sky + resolve
- `[5]` after Pass B water + stamp + translucent + resolve
- `[6]` after exposure + tonemap

---

## 7. Stress & Debug CLI (`tools/viewer`)

- `--stress-lights <N>` (`0..1024`): spawns `N` orbiting/flickering dynamic Point + Spot lights around the camera / map center into `SimRegistry` (using `StressOrbitComponent`).
- `--stress-entities <M>` (`0..2000`): spawns `M` moving ECS entities (with `LocalTransform`, `WorldTransform`, `StressOrbitComponent`, `Visibility`) into `SimRegistry` to benchmark EnTT iteration & snapshot publish overhead.
- `--debug-clusters`: sets `clusterDimsAndCounts.w = 1u` to render the per-cluster light count heatmap.

---

## 8. Test Strategy

- **Unit tests (`tests/test_ecs.cpp`, new):** EnTT component creation/destruction, `ENTT_NOEXCEPTION` build, `HierarchySystem` cycle safety, `LightStyleSystem` `'a'..'z'` pattern evaluation & `styleIndex` clamping, `StressMotionSystem` determinism, and `SimRegistry` → `SimSnapshot` → `RenderRegistry` sync with `1,024` lights & `1,000` entities.
- **Format & Scene tests (`tests/test_materials.cpp`, `tests/test_scene.cpp`):** `ExtractMapLights` parsing of `light`, `light_spot`, `light_dynamic`, `point_spotlight`, `_light` color/brightness decoding, `BakedInLightmap` classification, cone angles, zero-attenuation default, and no duplicate prop lighting when `BspWorldLight` coexists with static `light` entities.
- **Cluster math tests (`tests/test_scene.cpp`):** logarithmic Z slice monotonicity, `scale`/`bias` round-trip, sphere-AABB cull edge cases (tangent, behind camera, `z == zNear`, `z == zFar`, radius 0).
- **Sim I/O tests (`tests/test_sim.cpp`):** `TurnOn`/`TurnOff`/`Toggle`/`SetLightStyle`/`Color` on dynamic lights, `SimWorld` full EnTT migration regression parity on all existing M6/M7 tests + real HL2 `background01`/`03`/`06`.
- **Runtime verification:** Debug Vulkan + SyncVal (`VK_LAYER_VALIDATE_SYNC=1`) `0` errors across `background01`/`02`/`04`/`05`, `--debug-clusters`, `--stress-lights 256 --debug-clusters`, `--stress-lights 256 --stress-entities 200`, `slw-daemon` smoke tests (`background01`, `background02`), and Release 1080p 4× MSAA benchmarks (AMD Radeon 780M, 60 frames):

| Workload | Baseline (`a788fdd`) GPU / CPU rec | Pure ECS + `SortDrawKey` (`21ec84a`) GPU / CPU rec | `cull_l` |
| :--- | :---: | :---: | :---: |
| `background01` | `2.366 ms` / `0.199 ms` | `2.456 ms` / `0.191 ms` | `0.011 ms` |
| `background02` | `3.244 ms` / `0.207 ms` | `3.289 ms` / `0.210 ms` | `0.010 ms` |
| `background04` | `2.395 ms` / — | `2.562 ms` / `0.365 ms` | `0.017 ms` |
| `background05` | `2.401 ms` / — | `2.857 ms` / `0.136 ms` | `0.021 ms` |
| `bg01` + 256L, 200E | n/a | `3.537 ms` / `0.221 ms` | `0.051 ms` |
| `bg01` + 512L, 200E | n/a | `4.224 ms` / `0.325 ms` | `0.073 ms` |
| `bg01` + 1024L, 200E | n/a | `5.536 ms` / `0.499 ms` (~181 FPS) | `0.125 ms` |
| `bg02` + 256L (water) | n/a | `5.638 ms` / `0.521 ms` (~177 FPS) | `0.045 ms` |
