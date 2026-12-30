# Technical Specification: Source Live Wallpaper Engine (v3.1)

A live desktop wallpaper engine that directly renders Source Engine maps from the user's installed game, built with **C++23** and **CMake**.

> Project name is provisional. Finalize a distinct name before release to avoid trademark conflicts with Valve ("Source") and Wallpaper Engine.

---

## 1. Scope & Phasing

| Version       | Included                                                                                                                                                                                                                                                                                                                | Out of Scope                                         |
| :------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------- |
| **v0.1**      | Windows 10/11, Vulkan 1.3, HL2 static map (`background05` → `background01`), static camera (`point_viewcontrol` + `env_zoom`), world brushes + static brush entities + displacements + HDR lightmaps + 2D/3D skybox, auto-pause, clean wallpaper restore                                                                | Props, animation, NPCs, audio, settings UI           |
| **v0.2**      | Static props & model lighting (Ambient Cubes + `.vhv`), `prop_dynamic` (bind pose + `SetBodyGroup`), Entity I/O, scripted camera, water (planar reflection + `Texture2DMS` depth), fog, **EnTT ECS (`SimRegistry` + `RenderRegistry`)**, **clustered forward lighting (`16×9×24`, 1,024 lights)**, disk cache, `slw-ui` | NPC AI, skeletal animation, physics (`prop_physics`) |
| **v0.3 + implemented extensions** | Skeletal animation, NPC navigation & ambient AI, mouse interaction, Jolt rigid bodies and ropes, spatial map audio, graphics quality upgrades, optional Direct3D 12 backend, and hardware RT reflections/contact shadows | Articulated ragdolls; automatic force/torque constraint breaking |
| **Post-v0.3** | Linux desktop runtime and Source 2 (evaluate separately) | |

**Guiding Principle:** Add architectural complexity only when profiling proves it necessary. CPU PVS/frustum culling and one graphics queue with explicit synchronization per backend remain the baseline. Depth-pyramid compute supports screen-space effects. Clustered forward and pure EnTT ECS were added in v0.2. M12 stabilization remains pending. [Clustered forward and ECS specification](clustered_forward_and_ecs_specification.md) · [Implementation roadmap](../plans/source_live_wallpaper_implementation_plan.md)

**Assets & Licensing:** Read strictly from the user's installed game. Never bundle or redistribute Valve assets. Disk caches stay local. Review the Source SDK 2013 license before referencing any SDK code.

---

## 2. Process & Threading Architecture

- **`slw-daemon`**: Runs rendering, simulation, desktop host, and the **system tray icon** (Pause, Reload, Settings, Exit).
- **`slw-ui`** (v0.2+): Standalone settings window launched on demand from the tray; exits completely when closed to free 100% of UI RAM. Communicates with `slw-daemon` via IPC.

| Thread          | Responsibility                                                        |
| :-------------- | :-------------------------------------------------------------------- |
| **Main**        | Win32 message loop, tray icon, desktop host, auto-pause events        |
| **Render**      | Command recording, submit, present; parks completely when paused      |
| **Sim** (v0.2+) | Fixed 20 Hz tick; parks completely when paused                        |
| **Loader**      | Orchestrates `LoadMap`: dispatches worker jobs, waits, merges results |
| **Worker Pool** | Asset decoding and preparation                                        |

The daemon maintains a **hidden top-level window** (not `HWND_MESSAGE`) to receive broadcast messages (`TaskbarCreated`, `WM_DISPLAYCHANGE`).

### 2.1. Error Recovery

- **`VK_ERROR_DEVICE_LOST`**: Destroy and recreate device, swapchain, and GPU resources (up to 3 retries, then pause and notify via tray).
- **Explorer Restart**: On `TaskbarCreated`, re-discover the desktop host, re-attach the wallpaper window, and restore the tray icon.
- **Display Change**: On `WM_DISPLAYCHANGE`, recompute primary monitor coordinates and recreate the swapchain.

---

## 3. Toolchain & Conventions

- **C++23**, `CXX_EXTENSIONS OFF`, CMake 3.28+.
- **Compilers:** Windows presets use Clang 19+ (GNU driver + LLD, recommended) or MSVC 19.38+; initialize the x64 Visual Studio developer environment for either. Linux (portable libraries + tests): GCC 13+ or **Clang 19+**.
- **Error Handling:** `slw::Result<T>` / `slw::VoidResult` (`std::expected<T, Error>`) across fallible APIs. Runtime targets link `slw_no_exceptions` (`TOML_EXCEPTIONS=0`, `ENTT_NOEXCEPTION`); exceptions remain enabled in unit tests.
- **Untrusted Input:** All binary parsers use `std::span`, `std::byte`, and `std::string_view` with strict bounds checks on every offset/length.

---

## 4. Dependencies (CMake FetchContent)

| Version       | Libraries                                                                                   | Purpose                        |
| :------------ | :------------------------------------------------------------------------------------------ | :----------------------------- |
| **v0.1**      | `volk`, `vulkan-headers`, `vulkan-memory-allocator`                                         | Vulkan 1.3                     |
| **v0.1 + implemented extensions** | DXC (build-time tool)                                                   | HLSL → SPIR-V and DXIL         |
| **Implemented extensions** | Windows SDK `d3d12`, `dxgi`, `dxguid`                                               | Direct3D 12 and DXR            |
| **v0.1**      | `glm`, `miniz`, `liblzma`                                                                   | Math; ZIP stored/deflate; LZMA |
| **v0.1**      | `tomlplusplus`, `doctest`                                                                   | Config; unit tests             |
| **v0.2**      | `imgui`                                                                                     | `slw-ui` settings window       |
| **Implemented extensions** | `EnTT`, `LZ4`, `Jolt`, `miniaudio`, optional Steam Audio SDK | ECS; scene cache compression; physics; spatial audio |

Pins and configuration live in `cmake/Dependencies.cmake`, with Jolt isolated in
`libs/physics/CMakeLists.txt`. There is no vcpkg manifest. Steam Audio is loaded
dynamically; DXC is an external build-time tool. See the
[project structure guide](../project_structure.md#build-boundaries-and-targets).

---

## 5. Desktop Host (Windows)

### 5.1. Window Attachment & Restoration

Detect the desktop hierarchy at runtime after sending `0x052C` to `Progman`:

- **Raised Desktop (Windows 11 24H2+):** Detected via `WS_EX_NOREDIRECTIONBITMAP` on `Progman`. Create a `WS_CHILD | WS_EX_LAYERED` (alpha 255) child of `Progman`, positioned behind `SHELLDLL_DefView` and above the child `WorkerW`. _(Note: untested on real 24H2+ hardware in P0; verify before release.)_
- **Classic Desktop (Windows 10 / pre-24H2):** Child of the top-level `WorkerW` behind the window hosting `SHELLDLL_DefView`. _(Verified in P0.)_

All logic sits behind `IDesktopHost` with Per-Monitor DPI Awareness v2. v0.1 targets the **primary monitor** (`MONITOR_DEFAULTTOPRIMARY`), mapped into parent coordinates via `MapWindowPoints`.

**Clean Detach (Required):** `IDesktopHost::Detach()` must hide, unparent (`SetParent(hwnd, nullptr)`), and destroy the wallpaper window, then call `SystemParametersInfoW(SPI_SETDESKWALLPAPER, 0, nullptr, SPIF_UPDATEINIFILE | SPIF_SENDCHANGE)` to restore the user's original wallpaper/slideshow.

### 5.2. Auto-Pause

Pause rendering and simulation whenever:

- The wallpaper monitor is covered by a fullscreen or **maximized** window (ignoring minimized and cloaked windows).
- `SHQueryUserNotificationState` reports D3D fullscreen or presentation mode.
- Session lock, user switch, display off, or system sleep.
- User clicks Pause, or system is on battery with "pause on battery" enabled (default: on).

Prefer event-driven hooks (`SetWinEventHook`, session/power notifications) over polling.

---

## 6. VFS & Assets

### 6.1. Game Discovery & Mount Priority

Locate Steam via Windows registry, parse `libraryfolders.vdf` and `appmanifest_220.acf` (HL2), or accept a manual path.

Mount priority: `User Override Dir` → `BSP Pakfile (Lump 40)` → `gameinfo.txt` search paths (VPK v1/v2 and loose files in declared order). Virtual paths are case-insensitive, normalized to `/`, and reject `..` or absolute paths.

**Mount Lifecycle:** Each `LoadMap` unmounts the previous map's BSP Pakfile and evicts all assets sourced from it. Asset cache keys include the mount source.

### 6.2. Formats (Confirmed by Phase 0 S3 Survey)

- **BSP:** v20 confirmed across all 7 HL2 background maps (`LUMP_MODELS` parsed: `models[0]` = worldspawn, `models[1..N]` = brush entities).
- **LZMA:** None observed in HL2 background maps (Pakfiles use ZIP `Stored(0)`), but retained for custom maps/mods: reconstruct a 13-byte `.lzma` header for both BSP `LZMA` lumps and ZIP Method 14 raw streams, decoded via `lzma_alone_decoder`.
- **VMT:** KeyValues parser with **recursive `Patch` resolution** (`include`, `replace`, `insert` — mandatory in M2, as `vbsp` generates `Patch` VMTs for most surfaces). Supported shaders: `LightmappedGeneric`, `WorldVertexTransition` (displacements), `UnlitGeneric`, `UnlitTwoTexture` (v0.1 fallback to `UnlitGeneric`), `Water` (v0.2), `VertexLitGeneric` (v0.2). Unknown shaders fall back to basic `LightmappedGeneric` with a log warning.
- **VTF:** Confirmed formats: `DXT1`, `DXT5` (v7.1–7.3), `UV88`, `BGRA8888`, `BGR888`. Push block-compressed (`DXT1/3/5`, `ATI2N`) directly to GPU; convert uncompressed formats on load.
- **Lightmaps & HDR/LDR:** Always pair `LUMP_LIGHTING_HDR` (53) with `LUMP_FACES_HDR` (58); fall back to `LUMP_LIGHTING` (8) + `LUMP_FACES` (7) only if HDR is absent. Decode `ColorRGBExp32` to `R16G16B16A16_SFLOAT`. Bumped faces store **1 flat + 3 directional lightmaps**; v0.1 uses the flat map only, while the atlas packer accounts for the full stride and light styles.
- **Color Space:** Albedo = sRGB; Normal, Mask, Lightmap, and HDR textures = Linear.

### 6.3. Model Lighting (v0.2)

- **Primary Path (Ambient Cubes + WorldLights):** 5 of 7 HL2 background maps (`background01..05`) have **no `.vhv` files**. All models (`prop_static`, `prop_dynamic`, NPCs) must support 6-sided leaf Ambient Cubes (`LUMP_LEAF_AMBIENT_LIGHTING_HDR` 55, index 51) + nearest static lights (`LUMP_WORLDLIGHTS_HDR` 54), with LDR fallback.
- **Vertex Lighting (`.vhv`):** Confirmed naming in `background06`/`background07` is `sp_<id>.vhv` (LDR) and `sp_hdr_<id>.vhv` (HDR) inside the Pakfile. Used for static props when present and `STATIC_PROP_NO_PER_VERTEX_LIGHTING` is not set.

### 6.4. Coordinate System & Camera

- **World Space:** Native Source **Z-up, right-handed** (X forward, Y left, Z up), Hammer units.
- **`QAngle`:** `(pitch, yaw, roll)` rotating around Y, Z, X (`Rz(yaw) · Ry(pitch) · Rx(roll)`); positive pitch looks **down**.
- Axis conversion happens once in the View/Projection matrix.
- **FOV:** Source FOV is horizontal 4:3; preserve vertical FOV and expand horizontal FOV for the monitor's aspect ratio. Read initial zoom FOV from `env_zoom` (since `point_viewcontrol` leaves `fov` empty and triggers `env_zoom` on `OnMapSpawn`).

### 6.5. Scene IR & Disk Cache

- **Scene IR:** `WorldScene` in `libs/scene/include/slw/scene/scene_ir.hpp` owns world/prop geometry, textures/materials, lighting/cubemap data, entities, animation/navigation data, physics and rope metadata. Scene construction, visibility, lightmap packing, cache serialization, and pose evaluation have separate source files.
- **Disk Cache:** Processed IR uses `SLWC v24` (`k_scene_cache_version` in `scene_cache.hpp`), keyed by format version, VFS mount fingerprint, and build options. Vulkan pipeline state uses a separate `vk_pipeline_cache.bin`; Steam Audio pathing uses `acoustics/*.iplp`.

---

## 7. RHI & Renderer

### 7.1. RHI Backends

`libs/rhi/interface` defines `IDevice`, `ICommandList`, shared types, and
generational handles. The renderer records work through this interface. The daemon
and viewer select either `VkDeviceContext` or `D3D12DeviceContext`. Vulkan is the
default. See the [project structure guide](../project_structure.md#rhi-abstract-interface-vulkan--directx-12-backends) for source ownership.

#### Vulkan 1.3

- **Required Vulkan 1.3 Features:** `dynamicRendering`, `synchronization2`, `timelineSemaphore`, descriptor indexing (`runtimeDescriptorArray`, non-uniform indexing, partially bound), `scalarBlockLayout`.
- **Swapchain Sync (P0 Lesson):** Allocate `renderFinished` semaphores **per swapchain image** (indexed by `imgIdx`), or use `VK_KHR_swapchain_maintenance1`.
- **Bindless (`Set 0`, bindings `0..23`, optional RT `24..29`):** Explicit unbounded texture/cubemap arrays in HLSL, global lighting/frame/material buffers, clustered-light grids, bone/draw buffers, shadow resources, froxel textures, storage images, and cubemap probes. RT adds TLASes, skinning buffers, instance/geometry metadata, and read-only geometry buffers. Layouts live in `shaders/common/types.hlsli` and `vk_device.cpp`; descriptor updates live in `vk_resources.cpp`, and matching renderer GPU structs/static assertions live in `world_renderer_internal.hpp`.
- **Queues:** Single `graphicsQueue` (graphics + compute + transfer) with explicit `VkBufferMemoryBarrier2` / `VkImageMemoryBarrier2` Synchronization2 barriers (no async compute queue).

#### Direct3D 12

- A hardware adapter must support feature level 12.0 and Shader Model 6.5. DXR Tier 1.0 enables RT pipelines. Tier 1.1 also enables inline ray queries.
- A single direct queue handles graphics, compute, and copies. Fences protect frame slots and resource reuse. DXGI handles presentation. A resize failure after releasing the back buffers returns device or surface loss so the daemon can recreate the runtime.
- The shader-visible root tables use `space0` for global CBV/SRV/UAVs, `space1` for bindless 2D SRVs, and `space2` for cubemap SRVs. The texture tables have 2,048 2D slots and 256 cubemap slots. Root constants at `b0, space0` carry the shared push-constant payload.
- Water uses a read-only DSV when it also samples depth. Skinning output transitions from UAV to acceleration-structure input and shader reads before BLAS construction. Reusing a skinning slot transitions it back to UAV.
- Storage-image capability checks require typed UAV load and store support. BC1 RGB SRVs force alpha to one to match Vulkan RGB sampling.

### 7.2. Shader Conventions

- DXC emits SM 6.6 SPIR-V for Vulkan with `-spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout` and SM 6.5 DXIL for D3D12 with `SLW_DX12=1`. The ray-tracing library uses `lib_6_6` for SPIR-V and `lib_6_5` for DXIL.
- Vulkan uses a negative-height viewport for Y-flip. D3D12 uses its native viewport orientation and HLSL vertex input semantics.
- Pass **Object ID** via per-instance vertex stream (never rely on `SV_InstanceID` due to base-instance divergence between SPIR-V and D3D12).

### 7.3. Render Pipeline (v0.1–v0.3)

- **CPU Culling:** Pure EnTT `RenderRegistry` PVS by camera leaf → frustum culling → precomputed `SortDrawKey` front-to-back sort → batch by pipeline/material.
- **Pass Organization:** `world_renderer_frame.cpp` prepares frame state, culling, lighting, and animation. `world_renderer_passes.cpp` records scene passes (shadows, monitor camera, planar or RT reflections, opaque/skybox, water, translucent geometry, sprites, and volumetrics as enabled). `world_renderer_post.cpp` records exposure, bloom, Source-style tonemap/color grading, and post AA. `world_renderer_draws.cpp` holds shared draw helpers; resource lifecycle and scene upload live in their own translation units. RT acceleration structures and SBT/pipeline management live in `rt_scene.*` and `rt_pipeline.*`.
- **Static Brush Entities (v0.1):** Render visible `func_brush` / `func_door` / `func_illusionary` sub-models statically at their entity `origin`/`angles`, skipping `StartDisabled=1`, triggers, and tool faces.
- **Target:** HDR render target, 4x MSAA, 30 or 60 FPS cap. Fixed exposure in v0.1; `env_tonemap_controller` in v0.2.
- **Cubemaps** use a direct lookup by bindless slot in `StructuredBuffer<CubemapProbeData>` (Set 0, binding 22). The table ends at the highest populated slot. Binding 3 uses the available Vulkan descriptor budget up to 65,535 slots because packed materials reserve `0xffff` for a missing texture.
  - Scene construction reads capture coordinates from map-local `cX_Y_Z[.hdr].vtf` paths, including direct material references on maps without `env_cubemap` entities. Each axis-aligned proxy face uses the median of at least three hits from five rays against solid static world geometry within 4,096 Source units. Open faces use probe spacing. Geometry-fitted estimates have been cached since SLWC v15.
  - World, prop, eye and fallback water reflections use the same box projection. Outside the box, the projection starts at the closest boundary point and fades to the raw direction over 12.5% of the box width per axis, clamped to 16–192 units. Planar water reflections retain priority. Generic cubemaps without capture coordinates remain unprojected.

---

## 8. Concurrency

### 8.1. Thread Pool

- `std::jthread`, mutex + condition variable, two queues: `High` and `Background`.
- Worker count: `clamp(max(hardware_concurrency, 4) - 2, 2, 8)`.
- **Deadlock-Free Rule:** Jobs **must never call `wait()`** (asserted in debug builds). Multi-step loading is orchestrated by the **Loader thread**. `ParallelFor` is only called from non-worker threads; Render/Sim only wait on `High` counters and may help execute `High` jobs while waiting.

### 8.2. Sim → Render (v0.2+)

**Triple Buffer:** Sim owns one slot, Render owns one slot, middle slot is held in a `std::atomic` with a "new data" flag.

- Snapshots store `simTime`, camera, fog, tonemap, sprites, `LightSnapshot` (dynamic/animated lights), previous/current transforms, and **previous/current `AnimState`** (`seq`, `prevSeq`, `cycle`, `blendWeight`, `poseParams`) — never bone matrices.
- Thread-isolated pure EnTT registries: `SimRegistry` on `SimThread` and `RenderRegistry` on `RenderThread` (`ENTT_NOEXCEPTION`, `_HAS_EXCEPTIONS=0`).
- Render interpolates `AnimState` with `alpha ∈ [0, 1]` and evaluates/blends bone poses in TRS (position + quaternion `slerp`/`nlerp`) so animation runs smoothly at render FPS.

---

## 9. Entities & Simulation (v0.2–v0.3, Finalized from S3)

- **v0.2 Entities:**
  - Logic: `logic_auto`, `logic_timer`, `logic_relay`, `logic_case`, `math_counter`, `point_template`.
  - Camera & Motion: `point_viewcontrol`, `info_target`, `env_zoom`, `path_track`, `func_tracktrain`, `func_rotating`, `func_door`.
  - Visuals: `sky_camera`, `func_brush`, `func_illusionary`, `prop_dynamic` (bind pose + parent + `Enable`/`Disable` + `SetBodyGroup`), `env_sprite`, `env_fog_controller`, `env_tonemap_controller`.
  - **M13 rigid bodies.** The simulation thread runs Jolt at 60 Hz inside the 20 Hz `SimWorld` tick. Unparented `prop_physics` variants and `func_physbox` use single-solid model PHY files and BSP collision hulls respectively. The current v17 scene cache stores hulls, mass, instances, displacement triangles, and updated rope geometry. The renderer continues to interpolate snapshot transforms.
  - **Map-authored behavior.** Motors respect start flags and entity I/O. In `background02` the barrel blocks the gear until released and moved clear. The suspended crate responds to its pulley, slider, lid hinge, upright limit, timed thruster and impacts. Floating bodies use submerged volume, water drag and rotor wash. Unsupported model solids retain the previous static or buoyancy behavior.
  - **Limits.** Jolt computes inertia from the hulls and uses approximate friction, damping and water forces. Multi-solid ragdolls, automatic breakage by force or torque, and player pickup are outside this implementation.
- **v0.3 Entities & NPCs:**
  - `scripted_sequence`, `aiscripted_schedule`, `ai_goal_actbusy` (`ForceThisNPCToActBusy` / `ForceThisNPCToLeave`), `npc_maker`, `npc_template_maker`, `info_npc_spawn_destination`, `path_corner`, `FlyAway` (`npc_crow`/`npc_seagull`).
- **Entity I/O:** Min-heap ordered by `fireTime` (FIFO tie-breaking).
- **NPC Navigation & Grounding:** Scripted override → Ambient FSM (`Idle → ReserveHintNode → MoveTo (A*) → PerformHint`). Paths from `.ain`; grounding via brush/displacement raycast.
- **Desktop Interaction:** Global cursor position for head tracking (`head_yaw`/`head_pitch`). Empty-desktop click hit-testing via **Windows UI Automation (`IUIAutomation::ElementFromPoint`)** on a dedicated thread (never inject into `explorer.exe`).

---

## 10. Configuration & IPC

- **v0.1:** TOML config (game dir, map, camera override, FPS cap) + tray menu.
- **v0.2:** Named Pipe `\\.\pipe\slw_ipc` restricted to current user. Frame: `[u32 length (max 1 MiB)][u16 msgType][u16 flags][payload]` (little-endian), starting with protocol version handshake. Commands: `Ping`, `LoadMap`, `SetFpsCap`, `SetCameraMode`, `Pause`, `Resume`, `QueryTelemetry`.

---

## 11. Build, Repo Layout & Performance SLOs

The [project structure guide](../project_structure.md) lists module targets and
source-file ownership. The current top-level layout is:

```text
source-live-wallpaper/
├── CMakeLists.txt, CMakePresets.json, AGENTS.md, README.md
├── cmake/        Dependencies, CompilerOptions, PchHeaders, ShaderCompile, PackagePortable
├── config/       slw.example.toml
├── docs/         project_structure.md, specs/, plans/, superpowers/{specs,plans}/
├── shaders/      shared raster, compute, and RT HLSL for SPIR-V and DXIL
├── libs/
│   ├── core/     utilities, config/map overrides, jobs, triangle BVH
│   ├── vfs/      pakfile, VPK, loose, gameinfo
│   ├── formats/  BSP, VTF, VMT, entities, MDL/VHV, ANI, AIN, PHY, VCD, audio scripts
│   ├── ecs/      shared EnTT components and lightstyle evaluator
│   ├── physics/  Jolt rigid bodies/constraints and Verlet ropes
│   ├── scene/    Scene IR, SLWC v24 cache, lightmaps, skeleton poses
│   ├── rhi/      interface/, vulkan/, d3d12/
│   ├── renderer/ modular WorldRenderer, render ECS, RT scene/pipeline
│   ├── sim/      SimWorld, systems/I/O, AI, ropes, navigation, SimThread
│   ├── audio/    miniaudio mixer and dynamic Steam Audio acoustics
│   ├── ipc/      portable protocol and Win32 named pipes
│   └── host/     win32/
├── apps/         daemon/, ui/
├── tools/        mapdump/, mdldump/, viewer/
└── tests/        doctest suites, fuzz/
```

- **Build & Test Presets:** Windows presets build the runtime, tools, and tests. Linux presets build portable libraries and inspection tools, with ASan/UBSan (`linux-gcc-debug`), TSan (`linux-clang-tsan`), or parser fuzzing (`linux-clang-fuzz`). CTest runs `slw_tests` and, on Windows, `slw_rhi_tests`.
- **Performance SLOs (1080p, 30 FPS, 4x MSAA, single monitor):**
  - **Paused:** `0%` GPU, `< 0.2%` CPU.
  - **Active:** `< 3%` total CPU; GPU frame time `< 4 ms` (iGPU) / `< 1.5 ms` (dGPU); RAM `< 400 MB` target (relaxed on unified-memory iGPUs where GPU heaps and Vulkan driver DLLs share process working set); VRAM `< 600 MB`.
  - **Sim Tick (v0.3, 15–20 NPCs):** `< 1 ms`.
  - **Map Load:** `< 5 s` (v0.1); `< 1.5 s` cached (v0.2+).
