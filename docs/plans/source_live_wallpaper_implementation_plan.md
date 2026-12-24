# Implementation Plan: Source Live Wallpaper Engine (v3.1)

Roadmap for a single part-time developer (~15–20 hrs/week). Principle: **every milestone produces a runnable desktop build**. Re-estimate after each milestone.

| Phase                           | Est. Duration | Status / Outcome                                                        |
| :------------------------------ | :------------ | :---------------------------------------------------------------------- |
| **P0: Spike & Survey**          | 2–3 weeks     | **COMPLETED** — Vulkan 1.3 confirmed; HL2 `background01..07` surveyed   |
| **v0.1: Static Map on Desktop** | 10–14 weeks   | **M1–M4 DONE** (ready for 8-hr soak & Win11 24H2+ check)                |
| **v0.2: Living Scene**          | 11–16 weeks   | **M5–M6 DONE**; M7–M8 remaining (Water/fog/atmosphere, `slw-ui`)        |
| **v0.3: NPCs**                  | 16–24 weeks   | Skeletal animation, NPC navigation & ambient AI, mouse interaction      |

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
- [ ] **M7. Atmosphere (2–3 weeks):** `Water` shader (`UV88` + refraction/cubemap), `UnlitTwoTexture`, `env_fog_controller`, `env_tonemap_controller`, `env_cubemap`, `env_sprite`.
- [ ] **M8. Productization (2–3 weeks):** Disk cache (IR + `VkPipelineCache`), `slw-ui` + Named Pipe IPC, map selector, multi-monitor support, portable package.

**v0.2 Definition of Done**

- All 7 HL2 background maps load with no major missing static geometry/props (`prop_physics` documented as known limitation).
- Repeated `LoadMap` A → B → A returns RAM/VRAM to baseline with zero leaked Pakfile/cubemap assets.
- Cached map load `< 1.5 s`.
- Users can switch maps and settings via `slw-ui` without editing TOML.

---

## v0.3: NPCs

- [ ] **M9. Skeletal Animation (6–9 weeks):** `.ani`, `$includemodel`, sequence blending, pose parameters, GPU skinning (TRS `slerp`/`nlerp` from triple-buffered `AnimState`), plus `prop_dynamic` animation. Build skeleton/sequence dump tool first.
- [ ] **M10. Navigation & Scripted AI (4–6 weeks):** `.ain`, A\*, brush/displacement raycast grounding, local separation, `scripted_sequence`, `aiscripted_schedule`, `ai_goal_actbusy`, `npc_template_maker`, `info_npc_spawn_destination`, `path_corner`.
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
