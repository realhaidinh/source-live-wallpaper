# Implementation Plan: Source Live Wallpaper Engine (v3.1)

Roadmap for a single part-time developer (~15–20 hrs/week). Principle: **every milestone produces a runnable desktop build**. Re-estimate after each milestone.

| Phase                           | Est. Duration | Status / Outcome                                                        |
| :------------------------------ | :------------ | :---------------------------------------------------------------------- |
| **P0: Spike & Survey**          | 2–3 weeks     | **COMPLETED** — Vulkan 1.3 confirmed; HL2 `background01..07` surveyed   |
| **v0.1: Static Map on Desktop** | 10–14 weeks   | **M1–M4 DONE** (ready for 8-hr soak & Win11 24H2+ check)                |
| **v0.2: Living Scene**          | 11–16 weeks   | **M5–M8 DONE** (Props, Sim, Atmosphere, Clustered Forward + Pure EnTT ECS, Disk Cache, `slw-ui`, IPC, Multi-Monitor, Portable Package) |
| **v0.3: NPCs**                  | 16–24 weeks   | **M9–M10 DONE** (Skeletal Animation, GPU Skinning, `.ain` Navigation, BVH Grounding, Scripted AI); M11–M12 remaining |

**Remaining estimate (v0.1–v0.3, Windows):** ~37–54 weeks.

---

## P0: Spike & Survey — COMPLETED

- [x] **S1. Desktop Host:** Verified Classic Desktop (`WorkerW`) attachment on Windows. Identified requirement to call `SystemParametersInfoW(SPI_SETDESKWALLPAPER, 0, nullptr, ...)` on exit to restore original wallpaper. _(Win11 24H2+ Raised Desktop remains to be tested on 24H2+ hardware/VM before release.)_
- [x] **S2. Vulkan Present:** Verified Vulkan 1.3 swapchain (`AMD Radeon 780M`) with clean validation after indexing `renderFinished` semaphores per swapchain image. Passed `Win + D`, Explorer restart, display/DPI change, and fullscreen game exit.
- [x] **S3. Map Survey:** Scanned all 7 HL2 `background01..07.bsp` maps via Python/`srctools`:
  - Confirmed BSP v20, Static Prop v6, ZIP `Stored(0)` Pakfiles, 0 LZMA lumps, full HDR lump pairs.
  - Confirmed `Patch` VMTs dominate all maps; `env_zoom` sets camera FOV; 5/7 maps have 0 `.vhv` files (`background06`/`07` use `sp_<id>.vhv` + `sp_hdr_<id>.vhv`); all 108 `prop_dynamic` have `DefaultAnim=''`.
- [x] **S4. Target Maps Locked:**
  - Bring-up smoke test (M2–M3): **`background05.bsp`** (smallest, 0 displacements, 0 `sky_camera`).
  - v0.1 DoD & v0.3 NPC target: **`background01.bsp`** (3D skybox, static `func_brush`/`func_door`, full NPC nodegraph).
  - Displacement & Water test (M3/M7): **`background02.bsp`** (91 displacements, `Water` shader).

**Decision Gate Outcomes:**

- Keep **Vulkan 1.3** as the primary backend (no DXGI/DX12 pivot needed).
- Keep **`prop_dynamic` skeletal animation in M9 (v0.3)**; M6 (v0.2) only implements bind pose + parent transform + `SetBodyGroup`.

---

## v0.1: Static Map on Desktop

### M1. Foundation (2–3 weeks)

- [x] CMake, `CMakePresets.json`, FetchContent (`cmake/Dependencies.cmake`, replacing `vcpkg.json`), warning flags, DXC shader compilation. _(CI workflows not added yet.)_
- [x] `Error` + `std::expected`, logging, deadlock-free thread pool (jobs never `wait()`), TSan tests. _(Dedicated Loader thread pending.)_
- [x] `slw-daemon` skeleton with tray icon (Pause, Reload, Exit) and TOML config (`TOML_EXCEPTIONS=0`).

### M2. Asset Pipeline (3–5 weeks)

- [x] Steam registry discovery + `libraryfolders.vdf` + `gameinfo.txt` parser.
- [x] VFS: VPK v1/v2, loose files, Pakfile (`Stored`, `Deflate`, `LZMA` Method 14), clean Pakfile unmount on `LoadMap`.
- [x] BSP parser: geometry, displacements, `LUMP_MODELS`, HDR/LDR face+lightmap pairs (`58+53` / `7+8`), visibility (PVS), entity lump, LZMA lumps.
- [x] VMT parser with **recursive `Patch` resolver** (`include`/`replace`/`insert`); VTF parser (`DXT1/5`, `UV88`, `BGRA8888`, `BGR888`).
- [x] Fixture unit tests, `libFuzzer` targets (`linux-clang-fuzz`), and C++ `tools/mapdump` cross-checked against S3 report.

### M3. Renderer (3–4 weeks) — COMPLETED

- [x] Minimal Vulkan 1.3 RHI (`libs/rhi/vulkan/src/vk_device.cpp`): dynamic rendering, synchronization2, bindless Set 0 (fail-fast on exhaustion), VMA staging uploader, per-swapchain-image `renderFinished` semaphores, negative-Y viewport, graphics pipelines, Synchronization Validation in Debug, guarded `SubmitOneShot`, validated `ReadbackTextureBgra8` (BGRA8/RGBA8 swizzle, usage/sample/layout checks), and `tools/viewer` harness.
- [x] CPU-side scene IR (`libs/scene/`): world brushes, static brush entities (`StartDisabled=1` skipped), displacement tessellation, `LightmapAtlasPacker` (RGBA16F + 1-px clamped border + dynamic resize), sRGB/linear flags, 2D/3D skybox metadata, BSP PVS + Vulkan ZO frustum culling with back-to-front translucent sorting (guarded `skybox3D.scale`). _(Fixed VBSP `face.side` double-inversion bug so `side==0` and `side==1` faces align with `+plane.normal`; 2 outlier faces in `background01` are corrected by `AppendTriangle`.)_
- [x] GPU renderer (`libs/renderer/src/world_renderer.cpp`) + HLSL shaders (`shaders/world.hlsl`, `shaders/common/*.hlsli` tracked in CMake `DEPENDS`): world brushes, displacements (`WorldVertexTransition`), lightmap atlas upload, alpha-test (4x MSAA alpha-to-coverage with `fwidth` sharpening; mip coverage check deferred), translucent/additive draw passes, explicit Pass 1→Pass 2 `VkImageMemoryBarrier2` barriers, leak-free partial-failure cleanup, and clean scene unload. _(Pragmatic v0.1 note: `slw_renderer` links `slw_rhi_vulkan` directly rather than an abstract `IDevice`.)_
- [x] 2D & 3D skybox (`sky_camera`) rendering (`shaders/skybox.hlsl`: exact Valve `bk→rt→ft→lf` adjacency, `vScale=2.0` for `2:1` side faces, `RGBA16F` linear HDR + compressed HDR `RGBM` decoding), ACES filmic tonemap reading resolved 1x HDR texture via bindless (`shaders/tonemap.hlsl`), HDR `RGBA16F` target, 4x MSAA dynamic rendering resolve.
- [x] Wired `ResolveInitialCamera` (`point_viewcontrol` + `target` look-at + `env_zoom` FOV, 4:3 Hor+ conversion) and TOML `camera_override` into `tools/viewer/src/main.cpp` (plus strict CLI parsing, interactive WASD + right-drag fly camera, and `--screenshot` BMP capture using `rhi.SwapchainFormat()`).
- [x] Verified GPU rendering with Vulkan validation layers **and Synchronization Validation** ON (0 errors/warnings) on `background05.bsp`, `background01.bsp`, and `background02.bsp` (91 displacements), plus 15-frame swapchain present test and TOML config override test. _(Deferred: `prop_static` Citadel/skyline models in 3D skybox are M5; full `Water` shader is M7 — currently uses a translucent coastal tint fallback and dynamic `_rt_Camera` monitors render dark slate.)_

### M4. Wallpaper Behavior (2 weeks) — COMPLETED

- [x] Hidden top-level watcher window (`libs/host/win32/src/tray_watcher.cpp`) for `TaskbarCreated`, `WM_DISPLAYCHANGE`, `WM_WTSSESSION_CHANGE` (lock/unlock + console/remote disconnect/connect user switching), `WM_POWERBROADCAST` (suspend/resume, battery, `GUID_CONSOLE_DISPLAY_STATE`), synchronous `WM_ENDSESSION` teardown, main-thread-marshaled tray updates/balloon notifications, and checked Win32 registrations.
- [x] Production `IDesktopHost` (`libs/host/win32/src/desktop_host_win32.cpp`) supporting Classic (`WorkerW`) and Raised (`Progman` + `WS_EX_NOREDIRECTIONBITMAP` + `WS_EX_LAYERED` alpha 255) desktop attachment targeting primary monitor via `MapWindowPoints`, `SMTO_ABORTIFHUNG`, clean `Detach()` (clearing `WS_CHILD` before `SetParent`), and `RestoreDesktopWallpaper()` (`SPI_SETDESKWALLPAPER`, `nullptr`). _(Verified on Win10 build 19045 `ClassicWorkerW`; Win11 24H2+ `RaisedProgman` remains to be verified on 24H2+ hardware/VM per Risk Register.)_
- [x] Event-driven auto-pause (`libs/host/win32/src/auto_pause_win32.cpp` + thread-safe bitmask `PauseState` in `libs/core/include/slw/core/pause_state.hpp`): targeted debounced `SetWinEventHook` (`FOREGROUND`, `MOVESIZEEND`, `MINIMIZE`, `SHOW/HIDE`, `CLOAK`) fullscreen/maximized detection (skipping minimized/cloaked/tool/shell/own windows), `SHQueryUserNotificationState`, lock/user-switch/sleep/display-off, and battery power.
- [x] Dedicated Render thread (`apps/daemon/src/main.cpp`) with single-instance mutex (`Local\SlwDaemonSingleInstance`), full `VkDeviceContext::Shutdown()` state reset & RAII partial-init cleanup, `fencePending` guard, interruptible `VK_ERROR_DEVICE_LOST` / `SurfaceLost` recovery (1 initial + up to 3 retries with backoff + tray error balloon; fatal IO/config errors pause immediately), timeout-checked `TaskbarCreated` release/re-attach handshake, preserved resize/reload flags while paused, camera/game_dir reload fixes, and `--reinit-test` verified (2 full Init→Render→Shutdown cycles, 0 validation/sync errors).
- [x] High-resolution FPS cap (30/60 via `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`) and SLO logging (`<exe>/slw.log`). Verified on `AMD Radeon 780M` (1080p, 4x MSAA, `background01`, 100 Hz monitor):
  - **Release 30 FPS:** `29.8/30 FPS`, `0.65 ms` avg CPU frame time (`9.41 ms` max), `100.7 ms` map load, `422.1 MB` active RAM (`367.3 MB` after release), `0` errors.
  - **Release 60 FPS:** `48.4/60 FPS` (FIFO VSync quantizes `16.66 ms` budget onto 100 Hz VBlanks → ~50 Hz; uncapped FIFO ran at `100.6 FPS`), `420.6 MB` active RAM, `0` errors.
  - **Auto-pause (occluded):** `0` frames rendered, `12.2 MB` RAM, clean exit & wallpaper restore.
  - _(Optimized post-M6: `B10G11R11F` HDR targets, `32 MiB` VMA block cap, reusable/trimmed staging buffer, `FinalizeAndReleasePixels()`, early `rawBsp`/CPU buffer release, and `kMaxBindlessTextures = 2048` reduced Release `1080p` `4x MSAA` active RAM on `AMD Radeon 780M` iGPU from `422.0 MB` → **`250.8–307.6 MB`** steady, Peak `476–512 MB` → **`294.5–381.8 MB`**, post-release `364.8 MB` → **`193.1–251.0 MB`**, WDDM committed `379.0 MB` → **`202.7–234.8 MB`**; `0` validation/sync errors.)_

**v0.1 Definition of Done**

- `background01.bsp` matches an in-game screenshot from the same camera angle (excluding props).
- 8-hour soak test with zero crashes and flat memory usage.
- Fullscreen or maximized window triggers pause (`0%` GPU).
- Cleanly survives `Win + D`, Explorer restart, sleep/resume, monitor hot-plug, and restores original desktop wallpaper on exit.

---

## v0.2: Living Scene

- [x] **M5. Props & Model Lighting (4–6 weeks) — COMPLETED:**
  - `sprp` static props (v4–v6+, optional LZMA), `.mdl` (`IDST` v44–v49) / `.vvd` (`IDSV` v4 + fixups) / `.dx90.vtx` (v7 trilist/tristrip, CW→CCW) parser (`libs/formats/src/mdl.cpp`), and `.vhv` v2 (`sp_hdr_<id>.vhv` / `sp_<id>.vhv`, checksum-verified, BGRA8888 → linear with Source `OVERBRIGHT` `4.5947934f`).
  - `VertexLitGeneric` prop shader (`shaders/prop.hlsl`) + global storage buffer (`Set 0 binding 2`, `PARTIALLY_BOUND`) + 6 prop pipelines (opaque/alpha-test/translucent/additive × CullBack/NoCull) in `libs/renderer/src/world_renderer.cpp` drawn in both 3D skybox and world passes with PVS + frustum culling.
  - **Ambient Cubes + WorldLights** (primary path for `background01..05`): Lumps 54/15 `WorldLights` (spotlight cone filtering on CPU) + Lumps 51+55/52+56 `LeafAmbientIndex` & `LeafAmbientLighting` (`CompressedLightCube` decoded as `rgb * 2^exponent`).
  - **Bumped lightmap normal mapping (HL2 RNM):** `AddBumpedLightmap` packing 4 side-by-side blocks (`[flat][b1][b2][b3]`) with 1-px clamped borders, 64-byte `WorldVertex` with tangent + `bumpLmStrideU`, and `kBumpBasis0/1/2` evaluation in `shaders/world.hlsl`.
  - Unit & integration tests in `tests/test_scene.cpp` (`AddBumpedLightmap`, `ParseVhv`, and real HL2 checks on `background01`, `background02`, `background05`, `background06`, `background07`) passing 100% in Debug (`3.37 s`) and Release (`1.50 s`).
  - Visually verified with Vulkan + Synchronization Validation ON (`0` validation/sync errors, `0` warnings) across all 5 maps: `background01` (`118` props, `170` prop batches, `528` bumped faces, Citadel + bridges + trees + benches), `background02` (`108` props, `687` bumped faces, water tower + crane + cattails + rocks), `background05` (`105` prop batches, `537` bumped faces), `background06` (`267` props / `265` `.vhv`, `607` bumped faces), and `background07` (`211` props / `203` `.vhv`, `1528` bumped faces).
  - Release `slw-daemon` smoke test (`1920x1080`, 4x MSAA, `background01`, 30 FPS cap): `243.5 ms` load, `100` frames in `3.4 s`, `694` draw calls, `493.4 MB` active / `365.5 MB` post-release RAM on unified-memory iGPU (tracked for v0.2 optimization), `0` recoveries, clean exit & wallpaper restore. _(Deferred: `com_shield001a` `refract` shader & `Water` / `dev_combinemonitor` are M7; `prop_dynamic` animation is M9.)_
- [x] **M6. Entities & Simulation (3–4 weeks) — COMPLETED:**
  - Portable `libs/sim` library (`slw_sim`, zero Win32/Vulkan dependencies, `slw_no_exceptions`): lock-free SPSC `TripleBuffer<SimSnapshot>` (`Acquire`/`Publish` with dirty bit), FIFO-tie-breaking `EntityIoQueue` min-heap (`(fireTime, seq)`, wildcard `*` matching, `timesToFire`), fixed 20 Hz `SimWorld` (`kSimDt = 0.05 s`), and dedicated `SimThread` (`std::jthread`, parks on `PauseState` via `condition_variable`, capped catch-up).
  - Entities implemented: `logic_auto`, `logic_timer`, `logic_relay`, `logic_case` (`InValue`, `PickRandom`, `PickRandomShuffle`), `math_counter`, `point_template`, `point_viewcontrol` + `env_zoom` scripted camera (dynamic target tracking + shortest-arc angle/FOV interpolation), `func_brush`, `func_illusionary`, `func_door`, `func_door_rotating`, `func_rotating`, `func_tracktrain` + `path_track` (`OnPass`), parenting (`parentname`, `SetParent`, `ClearParent`, cycle-safe), and `prop_dynamic` / `prop_dynamic_override` (bind pose, `Enable`/`Disable`/`Toggle`, `SetBodyGroup`).
  - Extended `mdl.hpp`/`mdl.cpp` to parse all bodypart sub-models with `bodyPartBaseValues`/`bodyPartModelCounts` for `SetBodyGroup`; kept static props locked to `subModelIndex == 0`.
  - Emitted brush entities (`models[1..N]`) and `prop_dynamic` in local entity space tagged with `entityId`; updated `WorldRenderer` to transform/cull them with world-space AABBs, interleave translucent sort centers in world space, filter `SetBodyGroup`, and fall back to initial map poses when no `SimSnapshot` is supplied.
  - Integrated `SimWorld` + `TripleBuffer<SimSnapshot>` + `SimThread` into `apps/daemon/src/main.cpp` (interpolates `prev`/`curr` transforms with `glm::slerp` and camera origin/QAngle/FOV; stops cleanly on reload/release/exit and wakes immediately on unpause).
  - Unit & integration tests in `tests/test_sim.cpp` (plus M1–M5 tests) passing 100% in Debug (`7.28 s`) and Release (`1.40 s`), covering `TripleBuffer`, `EntityIoQueue`, logic chains, `func_door`/`func_rotating`/`func_tracktrain`/parenting/camera, `SimThread` pause/wake, and real HL2 maps (`background01`, `background03`, `background06`).
  - Visually verified with Vulkan + Synchronization Validation ON (`0` `[ERR]` messages) on `background01`, `background03` (Ravenholm night scene), and `background06`. Release `slw-daemon` smoke test on `background03` (`1920x1080`, 4x MSAA, 30 FPS cap): `226.4 ms` load, `35` dynamic entities, `100` frames in `3.45 s`, `496` draw calls, `486.6 MB` active / `365.2 MB` post-release RAM, `0` recoveries, clean exit & wallpaper restore. _(Deferred: `prop_dynamic` skeletal animation is M9; dynamic `point_template` cloning of fresh entity instances beyond re-enabling template targets and world-space normal rotation on rotated `prop_dynamic` can be refined as needed in M7/M9.)_
- [x] **M7. Atmosphere (2–3 weeks) — COMPLETED:**
  - Extended `vmt.hpp/.cpp` and `entity.hpp/.cpp` with `Water` params (`$abovewater`, `$bumpmap`/`$normalmap`, `$refractamount`, `$reflectamount`, `$fogenable`, `$fogcolor`, `$fogstart`/`$fogend`, `$refracttint`/`$reflecttint`), `UnlitTwoTexture` (`$texture2`, `$mod2x`), `$envmaptint`/`$envmapmask`/`$basealphaenvmapmask`/`$normalmapalphaenvmapmask`, `$nosrgb`, `TextureScroll` proxies, `env_fog_controller` (color/color2/blend/radial/dir/start/end/maxdensity/farZ), `sky_camera` full fog fields, and `env_cubemap` extraction.
  - Extended `libs/sim` (`SimSnapshot`, `SimWorld`) with `env_fog_controller` (`TurnOn`/`TurnOff`, `SetStartDist`/`SetEndDist`, `SetColor`/`SetColorSecondary`, lerp transitions), `env_tonemap_controller` (`SetAutoExposureMin`/`Max`, `SetTonemapRate`, `SetBloomScale`, defaults), and `env_sprite` (`ShowSprite`/`HideSprite`/`ToggleSprite`, `SetScale`, `Color`/`Alpha`, unnamed-sprite default-visible spawn rule matching Source `CSprite`).
  - Extended `scene_ir.hpp`/`scene_builder.cpp` to load BSP-pakfile HDR/LDR `env_cubemap` textures (including 7-face legacy spheremap handling verified on `background02`: layer 4 = `+Z` sky, layer 5 = `-Z` ground), resolve nearest cubemap for `Water` materials, tag water batches, and build `env_sprite` billboard metadata.
  - Extended Vulkan 1.3 RHI (`vk_device.hpp/.cpp`, `types.hpp`) with bindless cubemap array (`Set 0 binding 3`, `kMaxBindlessCubemaps = 128`, `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT`), global `FrameGlobals` uniform buffer (`binding 4`, updated via `vkCmdUpdateBuffer` + Sync2 barrier), `exposure` storage buffer (`binding 5`, `StructuredBuffer` in fragment / `RWStructuredBuffer` in compute to satisfy `NonWritable` without `fragmentStoresAndAtomics`), and compute pipeline support (`CreateComputePipeline`).
  - Implemented M7 HLSL shaders: `EvalFog` (linear `viewDepth` + radial, dual-color `fogblend`, `sky_camera` scale-aware fog, additive fade-to-black) across `world.hlsl`, `prop.hlsl`, `water.hlsl`, and `sprite.hlsl`; `UnlitTwoTexture` + `$mod2x` + `TextureScroll` + `env_cubemap` reflections in `world.hlsl`; `water.hlsl` (dual-scrolling `UV88`/normal ripples, Schlick Fresnel, cubemap reflection, refraction, underwater fog, `CullMode::Back` so coplanar `waterbeneath` faces never overwrite abovewater); `sprite.hlsl` billboard pass; `exposure.hlsl` (144×4 log-luminance auto-exposure compute shader) wired into `tonemap.hlsl` (`mode=2`).
  - Lazy 2-pass water-refraction split in `world_renderer.cpp`: allocates 1× refraction target only when `scene.hasWater` is true (non-water maps stay single-pass MSAA with zero overhead). Pass A resolves opaque + skybox into `hdrRefractTex`; Pass B samples `hdrRefractTex` for water and resolves water + translucent + sprites into `hdrResolveTex`.
  - Unit & integration tests in `tests/test_materials.cpp`, `tests/test_sim.cpp`, and `tests/test_scene.cpp` passing 100% in Debug and Release (`4.81 s`), including intermediate-tick linear fog lerp, `SF_FOG_MASTER`, `TurnOff` with `fogend <= fogstart`, `$envmap*`/`$nosrgb`/scroll VMT parsing, square 6-face cubemap checks, and per-batch water cubemap resolution.
  - Code-review hardening applied: cross-frame WAR/WAW `VkBufferMemoryBarrier2` guards on `frameGlobalsBuffer` and `exposureBuffer`, true linear fog lerp (`fogFrom*` snapshot), `FogSnapshot::active` + `SF_FOG_MASTER`, per-batch `env_cubemap` resolution for both `Water` and `LightmappedGeneric`, `WaterPushConstants` packed `modelPos` + `snorm16x4` `modelQuat` for dynamic brush-entity water, and square-cubemap validation in `GetOrLoadCubemap` and `CreateTexture`.
  - Verified with Vulkan + Synchronization Validation ON (`0` `[ERR]` messages in `slw-viewer` screenshots on `background01`/`02`/`04`/`05` and live multi-frame `slw-daemon` smoke tests on `background01`/`02`).
  - Release performance on `AMD Radeon 780M` iGPU (`1920x1080`, 4x MSAA): `background01` **`2.440 ms` avg GPU** (`0.251 ms` CPU rec, `695` draws); `background02` (2-pass water refraction + cubemap + fog) **`3.256 ms` avg GPU** (`0.176 ms` CPU rec, `318` draws), `slw-daemon` **`29.7/30 FPS`**, `302.5 MB` active / `212.1 MB` post-release RAM, `269.2 ms` load, `0` recoveries.
- [x] **M7.5. Clustered Forward Rendering & Pure EnTT ECS — COMPLETED (`e2d336a..21ec84a`):**
  - Spec & plan: [clustered_forward_and_ecs_specification.md](../specs/clustered_forward_and_ecs_specification.md), [clustered_forward_and_ecs_implementation_plan.md](clustered_forward_and_ecs_implementation_plan.md).
  - Added header-only EnTT `v3.14.0` (`ENTT_NOEXCEPTION`) via `libs/ecs` (`slw_ecs`) and migrated both `SimWorld` (`SimRegistry`, sparse components in `sim_components.hpp`, allocation-free `HierarchyVisit::stamp`, zero `SimEntityState` / `SyncEcsTransforms()`) and `WorldRenderer` (`RenderRegistry`, self-contained batch/prop/sprite/light/dynamic-entity components, precomputed `SortDrawKey`) to pure EnTT ECS.
  - Added HL2 light entity extraction (`light`, `light_spot`, `light_dynamic`, `point_spotlight`, `wl.style != 0` exclusion from `staticLights` to prevent double-counting on props), Source `'a'..'z'` lightstyles with `prevEffectiveIntensity` interpolation, and `LightSnapshot` forwarding in `slw-daemon`.
  - Extended Set 0 to bindings `0..11` (`g_lights`, `g_clusterAabbs`, `g_clusterGrid`, `g_clusterIndices`), added `cluster_build_cs` & `cluster_cull_cs` (`16×9×24` log-Z, `1,024` max lights, `128`/cluster, `groupshared float4 s_lightBounds[144]`, single graphics queue with Sync2 barriers — no async compute), shrunk `PropLightingEntry` (`352 B → 96 B`), sorted non-baked dynamic lights first (`nonBakedPointSpotCount`) for `world.hlsl`/`water.hlsl` early-out, and added `--stress-lights`, `--stress-entities`, `--debug-clusters`, and 7-slot GPU timestamps to `slw-viewer`.
  - Verified Debug/Release builds & `ctest` (100% pass), `VK_LAYER_VALIDATE_SYNC=1` (`0` errors across 6 screenshots + daemon smoke tests), and Release 1080p 4× MSAA benchmarks (AMD Radeon 780M, 60 frames): `background01` **`2.456 ms` GPU / `0.191 ms` CPU** (`cull_l=0.011 ms`), `background02` **`3.289 ms` GPU / `0.210 ms` CPU** (`cull_l=0.010 ms`), `background04` **`2.562 ms`**, `background05` **`2.857 ms`**, `bg01 + 256L/200E` **`3.537 ms`**, `bg01 + 512L/200E` **`4.224 ms`**, `bg01 + 1024L/200E` **`5.536 ms` (~181 FPS)**, `bg02 + 256L` **`5.638 ms`**.
- [x] **M8. Productization (2–3 weeks) — COMPLETED:**
  - **Config & VFS (`libs/core`, `libs/vfs`):** Added `SerializeConfig` + atomic `SaveConfigFile` and M8 fields (`monitor`, `enable_disk_cache`, `cache_dir`) in `config.hpp/.cpp` & `config/slw.example.toml`; added `FileSystem::ListFiles` (map enumeration across VPK + loose dirs) and `FileSystem::ComputeMountFingerprint` (64-bit FNV-1a over override dirs, VPK sizes/mtimes, and target `.bsp` size/mtime).
  - **Disk Cache (`libs/scene/src/scene_cache.cpp`, `libs/rhi/vulkan/src/vk_device.cpp`):** Implemented bounds-checked, checksummed (`SLWC` v1 + FNV-1a 64-bit) atomic Scene IR disk cache (`SaveSceneCache`, `LoadSceneCache`, `LoadWorldSceneCached`, `ClearDiskCache`) and persistent `VkPipelineCache` (`vk_pipeline_cache.bin`, loaded at `VkDeviceContext::Initialize` and saved atomically after pipeline creation and on `Shutdown`).
  - **Multi-Monitor Support (`libs/host/win32`):** Added `EnumerateMonitors()`, `IDesktopHost::AttachMonitor(selector)` supporting primary (`""`/`"primary"`), specific monitor device name/index, and virtual-desktop span (`"span"`/`"all"`) with primary fallback on disconnect, plus span-aware `AutoPauseWatcher` and live monitor switching on `WM_DISPLAYCHANGE` / IPC.
  - **Named Pipe IPC (`libs/ipc`):** Added portable little-endian framed protocol (`[u32 len <= 1 MiB][u16 type][u16 flags][payload]`) and Win32 `PipeServer`/`PipeClient` on `\\.\pipe\slw_ipc` restricted to current user SID (`D:P(A;;GA;;;<userSID>)` + `PIPE_REJECT_REMOTE_CLIENTS`) with `Hello`/`HelloAck` version handshake and commands (`Ping`, `LoadMap`, `SetFpsCap`, `SetCameraMode`, `Pause`, `Resume`, `QueryTelemetry`, `GetConfig`, `SetSettings`, `ListMaps`, `ListMonitors`, `ClearCache`, `ReloadConfig`).
  - **Settings UI (`apps/ui`, `slw-ui.exe`):** Standalone Dear ImGui (`v1.91.8`) + Win32/D3D11 settings window launched on demand from the tray **Settings...** menu item (exits completely when closed to free 100% of UI RAM), with searchable map selector (HL2 `background01..07` highlighted), monitor selector, FPS cap, exposure, battery pause, disk cache toggle/clear, camera override editor, game directory config, and live telemetry table.
  - **Portable Package (`cmake/PackagePortable.cmake`):** Added `slw-package` CMake target assembling `build/<preset>/portable/source-live-wallpaper-v0.2.0-win64/` and `.zip` (`slw-daemon.exe`, `slw-ui.exe`, 16 compiled `shaders/*.spv`, `slw.example.toml`, `README.md`) with all runtime paths (`slw.toml`, `slw.log`, `cache/`, `shaders/`) resolved relative to `<exe_dir>`.
  - **Verified (v0.2 DoD):**
    - Debug (`7.94 s`) and Release (`4.83 s`) `ctest` suites 100% passing (including config round-trip, VFS `ListFiles`/fingerprint, Scene IR cache round-trip/invalidation/corruption rejection, IPC framing + live Named Pipe loopback).
    - All 7 HL2 background maps (`background01..07`) verified in Debug `slw-viewer` with `VK_LAYER_VALIDATE_SYNC=1`: **`0` validation/sync errors** across all 7 maps.
    - Live portable E2E verification (`slw-daemon` + `slw-ui --self-test` + Named Pipe IPC `background01 → background02 → background01` + `SetFpsCap(60)`): cold `background01` load `395.6 ms` → warm cached load **`160.6–165.1 ms`** (`< 1.5 s` SLO, **8× faster** `WorldRenderer` init via `VkPipelineCache` `680 ms → 85 ms`), RAM `244.7–327.6 MB` active / `189.0–196.3 MB` post-release across A→B→A, `slw.toml` persisted via IPC, `0` recoveries, clean exit & wallpaper restore.

**v0.2 Definition of Done**

- All 7 HL2 background maps load with no major missing static geometry/props (`prop_physics` documented as known limitation).
- Repeated `LoadMap` A → B → A returns RAM/VRAM to baseline with zero leaked Pakfile/cubemap assets.
- Cached map load `< 1.5 s`.
- Users can switch maps and settings via `slw-ui` without editing TOML.

---

## v0.3: NPCs

- [x] **M9. Skeletal Animation (6–9 weeks) — COMPLETED:**
  - **Formats (`libs/formats/include/slw/formats/ani.hpp`, `src/ani.cpp`, `mdl.hpp/.cpp`):** Extended VVD vertex loading to preserve per-vertex bone weights/indices (`mstudioboneweight_t`); implemented bounds-checked Source 1 StudioMDL v44–v49 skeleton & animation parser (`mstudiobone_t` + `poseToBone`, `mstudioposeparamdesc_t`, `mstudioanimdesc_t`, `mstudioseqdesc_t`, `mstudioautolayer_t`, `mstudioanimblock_t` external `.ani` loading, `mstudioanimsections_t` sectioned animations, legacy RLE `mstudioanim_t` + `STUDIO_FRAMEANIM`, `Quaternion48`, `Quaternion64`, `Vector48`, `RadianEulerToQuat`), and recursive `$includemodel` merging with case-insensitive bone-name remapping.
  - **Verification CLI (`tools/mdldump`, `slw-mdldump`):** Dumps bones, pose parameters, sequences, `.ani` blocks, and `$includemodel` provenance; mathematically verified across `combine_soldier`, `crow` (`.ani` + sectioned), `gman` (`.ani` + 3 includes + 9×1 blend grid), `male_07` (4 includes, 1,416 sequences), `police`, and 38 `background01..07` dynamic/NPC models (`0.000000` Euler→quat error, `<= 0.00003` `restWorld * poseToBone` error, `0` invalid bone weights/indices).
  - **TRS Pose Evaluation & Blending (`libs/scene/include/slw/scene/skeleton_pose.hpp`, `src/skeleton_pose.cpp`):** Frame interpolation (wrapping/clamping), 1D/2D pose-parameter bilinear blend grids (including looping parameters, reversed ranges, and non-uniform `poseKeys`), sequence crossfading via hemisphere-aligned TRS `slerp`/`nlerp`, additive/delta & blended autolayers with per-bone `weightlist`, and compact 48-byte `SkinMatrix3x4` generation.
  - **Scene IR & Disk Cache (`libs/scene`):** Added 64-byte `SkinnedVertex`, `WorldScene::skinnedVertices`/`skinnedIndices`/`skeletons`, `PropBatch::isSkinned`/`skeletonIndex`, and `DynamicEntityMeta` animation metadata; bumped `kSceneCacheVersion` to `3` with full skeleton & skinned-geometry serialization.
  - **Simulation (`libs/sim`):** Added `AnimComponent` in `SimRegistry`, `AnimSnapshot` (`SimSnapshot::anims` carrying prev/curr `AnimState`, never bone matrices), 20 Hz `RunAnimSystem` (looping/non-looping, `OnAnimationBegun`/`OnAnimationDone`, `DefaultAnim`, `HoldAnimation`, `RandomAnimation`, crossfade blending), and `prop_dynamic` I/O (`SetAnimation`, `SetAnimationNoReset`, `SetDefaultAnimation`, `SetPlaybackRate`, `SetPoseParameter`).
  - **GPU Skinning (`libs/rhi`, `shaders/prop.hlsl`, `libs/renderer`, `apps/daemon`, `tools/viewer`):** Added `VertexFormat::Uint4`, Set 0 binding 12 (`g_boneMatrices` SSBO, 4,096 bones), `SLW_SKINNED` vertex shader variant (`prop_skinned_vs.spv`), 6 skinned prop pipelines + 2 planar-reflection skinned pipelines, per-frame Render-thread TRS evaluation + chunked `vkCmdUpdateBuffer` Sync2 upload, `slw-daemon` `SimSnapshot::anims` cycle/blend/pose-param interpolation, and `slw-viewer --preview-model <mdl> --seq <name> --anim-time <sec>`.
  - **Verified:**
    - Debug (`10.07 s`) and Release (`4.59 s`) `ctest` suites 100% passing (including `tests/test_ani.cpp`: compressed math decoders, synthetic TRS/pose-param/crossfade/autolayer, `SimWorld` `prop_dynamic` I/O, SceneCache v3 round-trip, and real HL2 `crow`/`male_07`/`gman`).
    - Visually verified GPU-skinned renders (`gman.mdl` `walk_all_Moderate`, `crow.mdl` `Fly01`, `combine_soldier.mdl` `Idle1`) plus `background01` and `background02` (planar reflection) in Debug with `VK_LAYER_VALIDATE_SYNC=1`: **`0` validation/sync errors**.
    - Release 1080p 4× MSAA benchmark (AMD Radeon 780M, 60 frames): `models/gman.mdl` (70 bones) **`0.045 ms` CPU rec / `1.142 ms` GPU**; `background01` **`0.191 ms` CPU rec / `2.468 ms` GPU** (zero regression).
- [x] **M10. Navigation & Scripted AI (4–6 weeks) — COMPLETED:**
  - **`.ain` Nodegraph Parser (`libs/formats/include/slw/formats/ain.hpp`, `src/ain.cpp`):** Bounds-checked `std::span` parser for Source Engine v37 `.ain` nodegraphs (`61`-byte node records with 10-hull Z offsets, `14`-byte link records with per-hull movement capability bitmasks, trailing WorldCraft `nodeid` lookup table), `LoadAinFromVfs`, and `BuildFallbackAinFromEntities` for maps without `.ain`. Verified on real HL2 `background01.ain` (`142` nodes, `420` links, `mapRev=4048`), `background02.ain`, `background06.ain`, `background07.ain`.
  - **BVH Grounding & A\* Pathfinding (`libs/sim/include/slw/sim/nav_collision.hpp`, `nav_graph.hpp`, `src/nav_collision.cpp`, `src/nav_graph.cpp`):** Compact triangle BVH over solid static world brushes and tessellated displacements (`ExtractSolidWorldTriangles` in `libs/scene`) with division-free vertical grounding raycast (`TraceGround`, highest walkable surface `normal.z >= 0.55`) and 3D `TraceSegment`; hull/capability-filtered A\* (`NavGraph`) with nearest-node queries and hull Z offsets.
  - **Scene IR, NPC Loading & Cache v4 (`libs/scene`):** Extended `scene_builder.cpp` to load HL2 `npc_*` models & skeletons (with default model table, legacy path fallback, idle sequence selection, and template visibility hiding for `SF_NPC_TEMPLATE`/maker templates); stored `WorldScene::navGraph` and `npcCount`; bumped `kSceneCacheVersion` to `4` in `scene_cache.hpp/.cpp`.
  - **Scripted AI, Spawners & Local Separation (`libs/sim/src/sim_ai.cpp`, `sim_world.cpp`, `sim_components.hpp`, `sim_snapshot.hpp`):** Implemented `NpcComponent` navigation with pairwise local separation steering, speed-matched animation `playbackRate` (eliminating foot sliding), stuck detection (`< 10 s` guarantee), `path_corner` chains (`OnPass`/`wait`/`speed`), `npc_template_maker` / `npc_maker` + `info_npc_spawn_destination` (`ReuseDelay`, `OnSpawnNPC` with `!activator`, `OnAllSpawned`/`OnAllSpawnedDead`), `ai_goal_actbusy` + `info_node_hint` (exclusive reservation, `ForceThisNPCToActBusy`/`ForceThisNPCToLeave`, `EnableHint`/`DisableHint`, activity-to-sequence mapping), `scripted_sequence` (MoveTo/Entry/Play/PostIdle phases), and `aiscripted_schedule`.
  - **Runtime NPC Clone Instancing (`libs/renderer`, `apps/daemon`, `tools/viewer`):** Added `templateEntityId` to `EntityRenderTransform` / `DynamicDrawTransform` so `WorldRenderer` instantiates runtime `npc_template_maker` clones on demand reusing the template's GPU skinned mesh batches & skeleton with zero extra VRAM; wired `NavCollisionBvh` + `SetNavigationData` in `slw-daemon` and `slw-viewer` (plus `--sim-time <sec>` CLI flag).
  - **Verified:**
    - Debug (`20.10 s`) and Release (`7.45 s`) `ctest` suites 100% passing (including `tests/test_nav.cpp`: `.ain` v37 parser + malformed rejection, BVH grounding & segment raycast, A\* hull filtering, local separation, `npc_template_maker`/`info_npc_spawn_destination`/`ai_goal_actbusy`/`scripted_sequence`/`aiscripted_schedule`/`path_corner`, SceneCache v4 round-trip, and 400-tick real HL2 `background01` soak).
    - Real HL2 `background01` 15-NPC Release sim benchmark: **`0.028 ms` avg tick** (`< 1.0 ms` SLO), **`maxStuck = 0.95 s`** (`< 10 s`), **`maxFloorDelta = 0.0` units** (zero floor clipping).
    - Visually verified with `VK_LAYER_VALIDATE_SYNC=1` (`0` errors) on `background01` (`t=15s`, grounded walking metropolice & plaza citizens), `background02` (`t=10s`, water + birds), `background06` (`t=10s`), and `background07` (`t=10s`, stalker `scripted_sequence` + combine soldier).
    - Release 1080p 4× MSAA 60-frame benchmark (`background01`, live SimWorld + active NPCs, AMD Radeon 780M): **`2.633 ms` avg GPU / `0.333 ms` CPU rec** (`697` draws).
- [ ] **M11. Ambient Behavior & Interaction (4–6 weeks):** Ambient FSM, `FlyAway` birds, mouse head tracking, empty-desktop click `SoundStimulus` via UI Automation (`IUIAutomation::ElementFromPoint` on worker thread).
- [ ] **M12. Stabilization (2–3 weeks):** Profiling/optimization and 24-hour soak test.

**v0.3 Definition of Done**

- NPCs navigate `background01.bsp` without floor clipping, getting stuck > 10 s, or noticeable foot sliding.
- Sim tick `< 1 ms` with 15–20 active NPCs.

---

## Post-v0.3 & Risk Register

- **Post-v0.3 (evaluate individually):** Linux (Wayland/X11), ambient audio (`miniaudio` + WASAPI auto-mute), DX12, Source 2.
- **Key Risks:**
  - _Windows 11 24H2+ Raised Desktop untested in P0:_ Verify on a 24H2+ VM/machine before v0.1 release; `IDesktopHost` isolates any required fallback.
  - _Untrusted game/mod files:_ Mitigated via bounds-checked `std::span` parsers, ASan, and `libFuzzer`.
  - _Source 1 animation complexity:_ Mitigated by dedicated dump/verification tool in M9; v0.1–v0.2 remain shippable independently.
