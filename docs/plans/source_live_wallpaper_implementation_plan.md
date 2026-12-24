# Implementation Plan: Source Live Wallpaper Engine (v3.1)

Roadmap for a single part-time developer (~15–20 hrs/week). Principle: **every milestone produces a runnable desktop build**. Re-estimate after each milestone.

| Phase                           | Est. Duration | Status / Outcome                                                        |
| :------------------------------ | :------------ | :---------------------------------------------------------------------- |
| **P0: Spike & Survey**          | 2–3 weeks     | **COMPLETED** — Vulkan 1.3 confirmed; HL2 `background01..07` surveyed   |
| **v0.1: Static Map on Desktop** | 10–14 weeks   | `background05` → `background01` running as live desktop wallpaper       |
| **v0.2: Living Scene**          | 11–16 weeks   | Props, model lighting, Entity I/O, scripted camera, water/fog, `slw-ui` |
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

- [x] CMake, `CMakePresets.json`, `vcpkg.json`, warning flags, DXC shader compilation, CI (Windows full + Linux core libs/tests).
- [x] `Error` + `std::expected`, logging, deadlock-free thread pool (jobs never `wait()`) + Loader thread, TSan tests.
- [x] `slw-daemon` skeleton with tray icon (Pause, Reload, Exit) and TOML config (`TOML_EXCEPTIONS=0`).

### M2. Asset Pipeline (3–5 weeks)

- [x] Steam registry discovery + `libraryfolders.vdf` + `gameinfo.txt` parser.
- [x] VFS: VPK v1/v2, loose files, Pakfile (`Stored`, `Deflate`, `LZMA` Method 14), clean Pakfile unmount on `LoadMap`.
- [x] BSP parser: geometry, displacements, `LUMP_MODELS`, HDR/LDR face+lightmap pairs (`58+53` / `7+8`), visibility (PVS), entity lump, LZMA lumps.
- [x] VMT parser with **recursive `Patch` resolver** (`include`/`replace`/`insert`); VTF parser (`DXT1/5`, `UV88`, `BGRA8888`, `BGR888`).
- [x] Fixture unit tests, `libFuzzer` targets (`linux-clang-fuzz`), and C++ `tools/mapdump` cross-checked against S3 report.

### M3. Renderer (3–4 weeks)

- [ ] Minimal Vulkan 1.3 RHI (per-swapchain-image `renderFinished` semaphores, clean validation layers).
- [ ] World brushes, static brush entities (filtering `StartDisabled=1`), displacements (`WorldVertexTransition`), lightmap atlas, correct sRGB/linear handling.
- [ ] 2D & 3D skybox (`sky_camera`), tonemap (fixed exposure), 4x MSAA.
- [ ] CPU PVS + frustum culling; alpha-test (alpha-to-coverage) and translucent passes.
- [ ] Static camera from `point_viewcontrol` + `target` look-at + `env_zoom` FOV (4:3 horizontal → monitor aspect), with TOML override.
- [ ] Bring-up on `background05.bsp`, then verify `background01.bsp` and `background02.bsp` displacements.

### M4. Wallpaper Behavior (2 weeks)

- [ ] Production `IDesktopHost` (Classic + Raised Desktop) targeting primary monitor, with clean wallpaper restore on exit (`SPI_SETDESKWALLPAPER` with `nullptr`).
- [ ] Hidden top-level watcher window for `TaskbarCreated` and `WM_DISPLAYCHANGE`.
- [ ] Event-driven auto-pause (fullscreen/maximized, D3D notification state, lock/sleep, battery).
- [ ] `VK_ERROR_DEVICE_LOST` recovery and Explorer restart recovery.
- [ ] FPS cap (30/60) and SLO measurements.

**v0.1 Definition of Done**

- `background01.bsp` matches an in-game screenshot from the same camera angle (excluding props).
- 8-hour soak test with zero crashes and flat memory usage.
- Fullscreen or maximized window triggers pause (`0%` GPU).
- Cleanly survives `Win + D`, Explorer restart, sleep/resume, monitor hot-plug, and restores original desktop wallpaper on exit.

---

## v0.2: Living Scene

- [ ] **M5. Props & Model Lighting (4–6 weeks):** `sprp` static props (v6), `.mdl`/`.vvd`/`.dx90.vtx`, `VertexLitGeneric`, **Ambient Cubes + WorldLights** (primary path for `background01..05`), `.vhv` (`sp_hdr_<id>.vhv` / `sp_<id>.vhv` for `background06..07`), bumped lightmap normal mapping.
- [ ] **M6. Entities & Simulation (3–4 weeks):** Fixed 20 Hz sim thread, triple buffer, Entity I/O min-heap, scripted camera, rigid motion (`func_brush`, `func_illusionary`, `func_door`, `func_tracktrain`, `func_rotating`, parenting), `prop_dynamic` (bind pose + `Enable`/`Disable` + `SetBodyGroup`), `logic_case`, `point_template`.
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
