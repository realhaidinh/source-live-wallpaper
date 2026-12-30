# Source Live Wallpaper Engine

A live desktop wallpaper engine that directly renders Source Engine maps (e.g. Half-Life 2 `background01..07`) from your local game installation. It uses **C++23**, **Vulkan 1.3** or **Direct3D 12**, **EnTT**, **Jolt Physics**, **miniaudio / Steam Audio**, and **Dear ImGui**.

> **Assets & Licensing:** Maps, textures, models, and audio are read strictly from your locally installed game (auto-detected via Steam or configured via `game_dir`). No Valve assets are bundled or redistributed.

## Features

- The **shared renderer** uses bindless 2D and cubemap textures, 4× MSAA HDR (`B10G11R11F`) + Edge AA with perceptual RCAS sharpening, clustered forward dynamic lighting (`16×9×24` log-Z, cone-culled spotlights & `env_projectedtexture` bindless cookies, up to 1,024 lights), 8-tap Poisson PCF shadow atlas + CSM crossfade & contact shadows, froxel volumetrics + screen-space godrays, Source neutral-toe tonemapping + auto-exposure + bloom + 3D LUT color grading (presets, `.cube`, VFS `color_correction` `.raw`) + optional vignette, 2D/3D skybox, planar-reflection + refraction water with shoreline foam & underwater caustics, bumped RNM/`$ssbump` lightmaps, Source materials (`$detail`, `$halflambert`, `$envmapfresnel`, `Refract`, `$phong`, `$rimlight`, eyes/teeth), O(1) parallax-corrected cubemap blending, GPU-skinned props/NPCs, and pure EnTT ECS.
- **Hardware ray tracing** uses `VK_KHR_ray_tracing_pipeline` on Vulkan or DXR on D3D12 where supported. It powers ray-traced water reflections (`WaterDetail::RayTraced`), ray-traced `$envmap` material reflections (`rt_material_reflections`), and ray-traced contact shadows (`ShadowQuality::RtContact`). The renderer falls back to raster or screen-space effects when the needed RT capabilities are unavailable.
- **Simulation, Animation, AI & Rigid-Body Physics:** Fixed 20 Hz simulation (`logic_*`, `func_door`, `func_rotating`, `func_tracktrain`, `env_fog_controller`, `env_tonemap_controller`, `env_sprite`, dynamic light styles, scripted `point_viewcontrol` + `env_zoom` camera); StudioMDL v44–v49 skeletal animation (`.ani`, `$includemodel`, `STUDIO_AUTOPLAY` pose layers, GPU skinning); `.ain` nodegraph A\* navigation, BVH grounding, scripted & ambient NPC AI (`npc_template_maker`, `ai_goal_actbusy`, `scripted_sequence`, `FlyAway` birds); and Jolt Physics 5.3.0 single-rigid-body simulation (`LUMP_PHYSCOLLIDE` & `.phy`, constraints, motors, thrusters, buoyancy, rotor wash).
- **Spatial Map Audio:** Portable `miniaudio` mixer with Source soundscripts, soundscapes, `.vcd` choreographed scenes, MDL animation sound events, dynamically loaded Steam Audio (`phonon.dll` + Embree) binaural HRTF & cached pathing acoustics, 4-category volume controls, and WASAPI auto-mute when other apps play audio.
- **Desktop Integration:** Classic (`WorkerW`) and Raised (`Progman` Win11 24H2+) desktop attachment, multi-monitor selection (primary, specific display, or span all), event-driven auto-pause (fullscreen/maximized/lock/sleep/battery), clean wallpaper restore on exit.
- **Disk Cache:** Persistent Scene IR cache (`*.slwcache`, `SLWC v24`), acoustics pathing cache (`*.iplp`), and Vulkan pipeline cache (`vk_pipeline_cache.bin`) under `<exe_dir>/cache`.
- **Settings UI (`slw-ui`) & IPC:** Launch the ImGui settings app from the tray menu (**Settings...**). It communicates with `slw-daemon` over a current-user-restricted named pipe (`\\.\pipe\slw_ipc`). Update the UI and daemon together. Both require IPC v4.

### Known Limitations

- Articulated ragdolls (e.g., pinned ragdolls in `background03`) and automatic force/torque constraint breaking are not yet simulated (physics currently covers single rigid bodies and entity-I/O constraint breaking).
- Windows 11 24H2+ Raised Desktop (`Progman`) mode and 24-hour stabilization soak (M12) are still pending final verification.

## Portable Usage (Windows)

Extract the portable package (`source-live-wallpaper-v0.2.0-win64.zip`) to any writable folder and run `slw-daemon.exe`:

- Right-click the system tray icon and choose **Settings...** to launch `slw-ui.exe`, browse maps, change display/FPS/camera settings, and monitor live telemetry.
- All runtime files (`slw.toml`, `slw.log`, `cache/`, `shaders/`) resolve relative to the folder containing `slw-daemon.exe`.

### Graphics backend

Vulkan 1.3 is the default. To select D3D12, set the top-level option in `slw.toml` and launch or reload the daemon. [Example configuration](config/slw.example.toml)

```toml
render_backend = "dx12"
```

D3D12 requires a hardware adapter with feature level 12.0 and Shader Model 6.5. The viewer accepts `--backend vulkan` or `--backend dx12` to override the config. Both backends are included in Windows runtime builds, and the portable package includes their `.spv` and `.dxil` shaders.

```powershell
.\build\win-clang-release\tools\viewer\slw-viewer.exe --backend dx12 --game hl2 --map background02 --screenshot bg02-dx12.bmp
```

Add `--gpu-validation` to enable D3D12 GPU-based validation. This requires the Windows Graphics Tools optional feature and can substantially increase shader compilation time and memory use. See the [validation commands](AGENTS.md#verification-tools) and [current validation status](docs/plans/source_live_wallpaper_implementation_plan.md#d3d12-backend-validation).

## Building from Source

See the [project structure guide](docs/project_structure.md) for directory layout,
build targets, source ownership, and links to specifications and implementation plans.
Dependencies are fetched by CMake; no vcpkg setup is required.

### Prerequisites

- **CMake 3.28+**, **Ninja**, **Git** (optional: **ccache** for fast warm rebuilds, auto-detected in `PATH` and `C:/ccache`)
- **Windows:** Clang 19+ (GNU driver + `lld-link`, recommended) or MSVC 19.38+ (Visual Studio 2022/2026), Windows SDK, and DXC with SPIR-V and DXIL support. The build prefers Windows SDK DXC with `dxil.dll` for signed DXIL.
- **Linux (core libs + tests):** GCC 13+ or Clang 19+

### Windows (Clang GNU driver + LLD, recommended)

Run Windows CMake/Ninja commands from an **x64 Visual Studio developer shell**
(or initialize `vcvars64.bat` first), including when using Clang. Both toolchains
need the Windows SDK and MSVC standard library environment. Use the corresponding
`win-*-debug` preset for Debug builds; release presets use `RelWithDebInfo`.

```powershell
cmake --preset win-clang-release
cmake --build --preset win-clang-release
ctest --preset win-clang-release --output-on-failure

# Assemble portable folder + .zip archive
cmake --build --preset win-clang-release --target slw-package
```

### Windows (MSVC)

```powershell
cmake --preset win-msvc-release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build --preset win-msvc-release
ctest --preset win-msvc-release --output-on-failure

# Assemble portable folder + .zip archive
cmake --build --preset win-msvc-release --target slw-package
```

### Linux (GCC ASan / Clang 19+ TSan)

```bash
cmake --preset linux-gcc-debug
cmake --build --preset linux-gcc-debug
ctest --preset linux-gcc-debug

cmake --preset linux-clang-tsan
cmake --build --preset linux-clang-tsan
ctest --preset linux-clang-tsan
```
