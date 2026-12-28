# Source Live Wallpaper Engine

A live desktop wallpaper engine that directly renders Source Engine maps (e.g. Half-Life 2 `background01..07`) from your local game installation, built with **C++23**, **Vulkan 1.3**, **EnTT**, **Jolt Physics**, **miniaudio / Steam Audio**, and **Dear ImGui**.

> **Assets & Licensing:** Maps, textures, models, and audio are read strictly from your locally installed game (auto-detected via Steam or configured via `game_dir`). No Valve assets are bundled or redistributed.

## Features

- **Vulkan 1.3 Renderer:** Dynamic rendering, Synchronization2, bindless 2D/cubemap descriptors (Set 0 bindings `0..23`, plus `24..29` for hardware ray tracing), 4× MSAA HDR (`B10G11R11F`) + Edge AA with perceptual RCAS sharpening, clustered forward dynamic lighting (`16×9×24` log-Z, cone-culled spotlights & `env_projectedtexture` bindless cookies, up to 1,024 lights), 8-tap Poisson PCF shadow atlas + CSM crossfade & contact shadows, froxel volumetrics + screen-space godrays, Source neutral-toe tonemapping + auto-exposure + bloom + 3D LUT color grading (presets, `.cube`, VFS `color_correction` `.raw`) + optional vignette, 2D/3D skybox, planar-reflection + refraction water with shoreline foam & underwater caustics, bumped RNM/`$ssbump` lightmaps, Source material parity (`$detail`, `$halflambert`, `$envmapfresnel`, `Refract`, `$phong`, `$rimlight`, eyes/teeth), O(1) parallax-corrected cubemap blending, GPU-skinned props/NPCs, and pure EnTT ECS.
- **Optional Hardware Ray Tracing (`VK_KHR_ray_tracing_pipeline`):** Unified SM 6.6 RT shader library and SBT powering normal-perturbed ray-traced water reflections (`WaterDetail::RayTraced`), ray-traced `$envmap` material reflections (`rt_material_reflections`, half- or full-resolution), and ray-traced contact shadows (`ShadowQuality::RtContact`) with alpha-tested geometry, compute-skinned dynamic props/NPCs, and 3D skybox TLAS support — falling back automatically on GPUs without RT support.
- **Simulation, Animation, AI & Rigid-Body Physics:** Fixed 20 Hz simulation (`logic_*`, `func_door`, `func_rotating`, `func_tracktrain`, `env_fog_controller`, `env_tonemap_controller`, `env_sprite`, dynamic light styles, scripted `point_viewcontrol` + `env_zoom` camera); StudioMDL v44–v49 skeletal animation (`.ani`, `$includemodel`, `STUDIO_AUTOPLAY` pose layers, GPU skinning); `.ain` nodegraph A\* navigation, BVH grounding, scripted & ambient NPC AI (`npc_template_maker`, `ai_goal_actbusy`, `scripted_sequence`, `FlyAway` birds, mouse head tracking, and UIA empty-desktop click interaction); and Jolt Physics 5.3.0 single-rigid-body simulation (`LUMP_PHYSCOLLIDE` & `.phy`, constraints, motors, thrusters, buoyancy, rotor wash).
- **Spatial Map Audio:** Portable `miniaudio` mixer with Source soundscripts, soundscapes, `.vcd` choreographed scenes, MDL animation sound events, dynamically loaded Steam Audio (`phonon.dll` + Embree) binaural HRTF & cached pathing acoustics, 4-category volume controls, and WASAPI auto-mute when other apps play audio.
- **Desktop Integration:** Classic (`WorkerW`) and Raised (`Progman` Win11 24H2+) desktop attachment, multi-monitor selection (primary, specific display, or span all), event-driven auto-pause (fullscreen/maximized/lock/sleep/battery), clean wallpaper restore on exit.
- **Disk Cache:** Persistent Scene IR cache (`*.slwcache`, `SLWC v17`), acoustics pathing cache (`*.iplp`), and `VkPipelineCache` (`vk_pipeline_cache.bin`) under `<exe_dir>/cache`, invalidated automatically on BSP/VPK/override changes.
- **Settings UI (`slw-ui`) & IPC:** On-demand ImGui settings app communicating with `slw-daemon` over a current-user-restricted Named Pipe (`\\.\pipe\slw_ipc`). Launch via the system tray menu (**Settings...**); closes completely to free 100% of UI RAM.

### Known Limitations

- Articulated ragdolls (e.g., pinned ragdolls in `background03`) and automatic force/torque constraint breaking are not yet simulated (physics currently covers single rigid bodies and entity-I/O constraint breaking).
- Windows 11 24H2+ Raised Desktop (`Progman`) mode and 24-hour stabilization soak (M12) are still pending final verification.

## Portable Usage (Windows)

Extract the portable package (`source-live-wallpaper-v0.2.0-win64.zip`) to any writable folder and run `slw-daemon.exe`:

- Right-click the system tray icon and choose **Settings...** to launch `slw-ui.exe`, browse maps, change display/FPS/camera settings, and monitor live telemetry.
- All runtime files (`slw.toml`, `slw.log`, `cache/`, `shaders/`) resolve relative to the folder containing `slw-daemon.exe`.

## Building from Source

See the [project structure guide](docs/project_structure.md) for directory layout,
build targets, source ownership, and links to specifications and implementation plans.
Dependencies are fetched by CMake; no vcpkg setup is required.

### Prerequisites

- **CMake 3.28+**, **Ninja**, **Git** (optional: **ccache** for fast warm rebuilds, auto-detected in `PATH` and `C:/ccache`)
- **Windows:** Clang 19+ (GNU driver + `lld-link`, recommended) or MSVC 19.38+ (Visual Studio 2022/2026), Vulkan SDK (provides `dxc`)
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
