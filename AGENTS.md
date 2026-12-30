# AGENTS.md — Source Live Wallpaper Engine

Guidance for AI coding agents working in this repository.

## Project Overview

A **C++23** live desktop wallpaper engine that renders Source Engine 1 maps directly from the user's local Steam installation. Vulkan 1.3 is the default backend. Windows users can select Direct3D 12 through `render_backend = "dx12"` in `slw.toml` or `--backend dx12` in the viewer.

- **Specs & Roadmap:**
  - Technical Spec: `docs/specs/source_live_wallpaper_technical_specification.md`
  - Clustered Forward & ECS Spec: `docs/specs/clustered_forward_and_ecs_specification.md`
  - Implementation Plan: `docs/plans/source_live_wallpaper_implementation_plan.md` (currently **M1–M11, M13, Audio, Graphics Upgrades & RT Pipeline completed**, next: **M12 Stabilization**)
- **Assets & Licensing:** Never bundle, copy, or commit Valve game assets (`.bsp`, `.vpk`, `.mdl`, `.vtf`, etc.). Always read from the user's local HL2 installation via `slw::vfs`.

---

## Repository Layout

See [docs/project_structure.md](docs/project_structure.md) for build targets and
the renderer, Vulkan and D3D12 RHI, and simulation source-file ownership tables.

```text
apps/
  daemon/        slw-daemon (main.cpp tray/IPC + daemon_loader.cpp async loader + daemon_render.cpp render thread)
  ui/            slw-ui (standalone Dear ImGui + Win32/D3D11 settings app, launched on demand)
libs/
  core/          Error/std::expected, logging, TOML config/map overrides (single-TU toml_impl.cpp), math (QAngle), thread pool, PauseState, triangle BVH, slw::util
  vfs/           Steam discovery, gameinfo.txt, VPK v1/v2, BSP Pakfile (Stored/Deflate/LZMA), loose files
  formats/       Bounds-checked binary parsers: bsp, vmt (recursive Patch, Refract/$detail/$halflambert/$envmapfresnel), vtf, entity, mdl, vhv, ani, ain, phy, vcd, audio_scripts
  audio/         Portable miniaudio + dynamically loaded Steam Audio (Embree) engine (soundscripts, soundscapes, acoustics pathing, streaming LRU, equal-power/HRTF)
  ecs/           Shared EnTT (ENTT_NOEXCEPTION) components & Source lightstyle evaluator
  physics/       Portable Jolt Physics 5.3.0 rigid bodies/constraints, buoyancy, rotor wash, Verlet rope solver
  scene/         Scene IR, LightmapAtlasPacker, scene_builder*.cpp (5 modular TUs), scene_cache (SLWC v24), skeleton_pose
  sim/           Portable 20 Hz SimWorld (sim_world*.cpp + sim_ai.cpp + sim_effects.cpp + sim_pcf.cpp + sim_rope.cpp, Pimpl'd EnTT registry), EntityIoQueue, TripleBuffer, SimThread
  ipc/           Framed Named Pipe protocol (\\.\pipe\slw_ipc, user-SID restricted)
  rhi/           interface/ (IDevice, ICommandList, handles/types), vulkan/ (Vulkan 1.3), d3d12/ (Direct3D 12 and DXR)
  renderer/      Modular WorldRenderer (world_renderer*.cpp, pure EnTT RenderRegistry, clustered forward 16x9x24, water, GPU skinning, rt_scene + rt_pipeline)
  host/win32/    IDesktopHost (Classic WorkerW & Raised Progman), TrayWatcher, AutoPauseWatcher, AudioMuteWatcher
shaders/         Shared HLSL -> Vulkan SPIR-V (SM 6.6) and D3D12 DXIL (SM 6.5) via DXC
tools/
  mapdump/       CLI BSP/VMT/VTF inspection tool
  mdldump/       CLI MDL/.ani/$includemodel skeleton & math verification tool
  viewer/        Interactive/offscreen Vulkan or D3D12 viewer (--backend, --screenshot, --bench, --preview-model, --gpu-validation)
tests/           doctest unit & real-HL2 integration tests + libFuzzer targets in tests/fuzz/
cmake/           FetchContent dependencies, compiler/PCH options, DXC compilation, portable packaging
config/          slw.example.toml runtime configuration template
docs/            project_structure.md, specs/, plans/, superpowers/{specs,plans}/
```

---

## Build & Test Commands (Windows)

Always initialize the Visual Studio 64-bit developer environment (`vcvars64.bat`) before running CMake/Ninja (provides Windows SDK / MSVC STL headers and libraries).

- **Build optimizations enabled by default:** `CMAKE_CXX_SCAN_FOR_MODULES OFF`, MSVC `/Z7` (`Embedded` debug info), shared precompiled headers (`SLW_USE_PCH=ON`, defined in `cmake/PchHeaders.cmake`), and automatic `ccache` detection (`SLW_USE_CCACHE=ON`, searches `PATH` and `C:/ccache`).
  - Under **Clang GNU driver + `ccache`**, PCH stays enabled via `CCACHE_SLOPPINESS=pch_defines,time_macros`.
  - Under **MSVC + `ccache`**, `SLW_USE_PCH` is automatically disabled because `ccache` cannot cache MSVC `/Yc`/`/Yu` PCH calls.
- **Recommended (Clang GNU driver + LLD + ccache + PCH):** `win-clang-debug` / `win-clang-release` (includes `CMAKE_POLICY_VERSION_MINIMUM=3.5`).
- **MSVC presets:** `win-msvc-debug` / `win-msvc-release` (pass `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` with CMake 4.x, required by `miniz`).

```powershell
$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"

# Recommended: Clang GNU driver + LLD + ccache + PCH
cmd /c "`"$vcvars`" && cmake --preset win-clang-debug && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
cmd /c "`"$vcvars`" && cmake --preset win-clang-release && cmake --build --preset win-clang-release && ctest --preset win-clang-release --output-on-failure"

# MSVC Debug / Release + tests
cmd /c "`"$vcvars`" && cmake --preset win-msvc-debug -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && cmake --build --preset win-msvc-debug && ctest --preset win-msvc-debug --output-on-failure"
cmd /c "`"$vcvars`" && cmake --preset win-msvc-release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && cmake --build --preset win-msvc-release && ctest --preset win-msvc-release --output-on-failure"

# Assemble portable Windows package (build/win-clang-release/portable/ or build/win-msvc-release/portable/)
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-release --target slw-package"
```

### Verification Tools

```powershell
# Vulkan Validation + Synchronization Validation screenshot check (must produce 0 [ERR] messages)
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --screenshot bg01.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --screenshot bg02.bmp

# D3D12 GPU-based validation requires the Windows Graphics Tools optional feature.
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --backend dx12 --gpu-validation --game hl2 --map background02 --aa 4x --water all --width 480 --height 270 --screenshot bg02-dx12-water.bmp
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --backend dx12 --gpu-validation --game hl2 --map background02 --aa 4x --water rt --shadows rt --rt-reflect --sim-time 3 --frames 5 --width 480 --height 270 --screenshot bg02-dx12-rt.bmp

# Animated GPU-skinned model preview
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --preview-model models/gman.mdl --seq walk_all_Moderate --anim-time 0.4 --screenshot gman.bmp

# Release 1080p GPU/CPU benchmark
.\build\win-msvc-release\tools\viewer\slw-viewer.exe --map background01 --width 1920 --height 1080 --bench 60

# Skeleton / .ani / $includemodel math verification
.\build\win-msvc-debug\tools\mdldump\slw-mdldump.exe --all-background-props --sequences --max-seq 4
```

---

## Coding Conventions & Hard Rules

1. **C++23, Naming Conventions, Formatting, No Exceptions in Runtime:**
   - Follow `.clang-format` at the repository root (`clang-format -i`). Keep `<windows.h>` separated ahead of dependent Win32 headers with a blank line so include sorting does not reorder it.
   - **Naming convention (STL-style `snake_case`):**
     - Types (`struct`, `class`, `enum`, `enum class`, aliases, template params) and scoped `enum class` enumerators: `PascalCase`.
     - Functions, methods, variables, parameters, and public struct fields: `snake_case`.
     - Private class members: `m_snake_case` (globals: `g_snake_case`, thread-local: `t_snake_case`).
     - Constants (including unscoped flag enums): `k_snake_case`.
     - Macros: `UPPER_SNAKE_CASE`.
     - Acronym rule: insert `_` between `[a-z0-9]` and `[A-Z]`, and between `[A-Z]` and `[A-Z][a-z]`, then lowercase (`QAngle` → `qangle`).
   - **Reuse shared `libs/core` utilities** instead of duplicating helpers locally:
     - `slw/core/binary_reader.hpp` (`slw::util`): `has_range`, `has_array_range`, `read_u16_le`, `read_u32_le`, `read_le`, `read_le_checked`, `read_cstr_bounded`, `BinaryReader`, `BinaryWriter`.
     - `slw/core/string_util.hpp` (`slw::util`): `to_lower_ascii`, `to_lower_ascii_char`, `equals_ignore_case`, `starts_with_ignore_case`, `ends_with_ignore_case`, `trim_ascii`, `is_all_digits`, `parse_int`, `parse_uint32`, `parse_float`, `normalize_slashes_in_place`, `normalize_map_virtual_path`, `strip_map_path_to_stem`.
     - `slw/core/file_util.hpp` (`slw::util`): `file_exists_nothrow`, `read_text_file` (kept out of `string_util.hpp` to avoid pulling `<filesystem>`/`<fstream>`/`<sstream>` transitively).
     - `slw/core/log.hpp` / `slw/core/log_file.hpp` (`slw::log`): `set_log_file` lives in `log_file.hpp` so `log.hpp` stays free of `<filesystem>`.
     - `slw/core/hash.hpp` (`slw::util`): `fnv1a_32`/`fnv1a_32_update`, `fnv1a_64`/`fnv1a_64_update`/`fnv1a_64_update_u64`, `TransparentStringHash`.
     - `slw/core/math.hpp` (`slw::math`): `qangle_to_basis`, `wrap_angle_deg`, `move_yaw_toward`, `direction_to_qangle`, `qangle_to_quat`, `quat_to_qangle`, `lerp_qangle`, `srgb_to_linear`, `gamma22_byte_to_linear`, `transform_aabb`, `parse_vec3_ascii`.
   - Non-test targets link `slw_no_exceptions` (`_HAS_EXCEPTIONS=0`, `TOML_EXCEPTIONS=0`, `ENTT_NOEXCEPTION`, `/EHs-c-` / `-fno-exceptions`).
   - Use `slw::Result<T>` / `slw::VoidResult` (`std::expected<T, Error>`) and `slw::make_error` for fallible APIs.
   - Keep `/W4` (MSVC) and `-Wall -Wextra -Wpedantic` (GCC/Clang) warning-free on all project files.
2. **Untrusted Binary Input:**
   - Every parser in `libs/formats`, `libs/vfs`, `libs/scene/src/scene_cache.cpp`, and `libs/ipc` MUST use `std::span<const std::byte>` with overflow-safe bounds checks on every offset, count, and stride (prefer `slw::util::read_le_checked`, `has_range`, `has_array_range`, and `BinaryReader`).
   - When changing `WorldScene` serialized fields, bump `k_scene_cache_version` in `libs/scene/include/slw/scene/scene_cache.hpp`.
3. **Architecture & Threading:**
   - Public APIs in `libs/core`, `libs/vfs`, `libs/formats`, `libs/ecs`, `libs/physics`, `libs/scene`, `libs/sim`, `libs/audio`, and the portable IPC protocol must stay free of Win32/Vulkan headers. Keep platform-specific discovery/audio backends guarded and the IPC named-pipe transport in its Win32-specific files.
   - `SimRegistry` (Sim thread, 20 Hz) and `RenderRegistry` (Render thread) are strictly thread-isolated; communicate only via `TripleBuffer<SimSnapshot>` (carrying prev/curr transforms, lights, sprites, and `AnimState`—never bone matrices).
   - Worker pool jobs must **never** call `wait()` (deadlock-free rule).
4. **RHI and Shaders**
   - Keep the shared renderer on `IDevice` and `ICommandList`. Device creation belongs in daemon/viewer, and native API types stay in their backend libraries.
   - Use one graphics queue per backend. Vulkan uses explicit Synchronization2 barriers. D3D12 translates resource-specific RHI barriers into resource-state transitions and uses UAV barriers for ordering.
   - Bindless Set 0 bindings `0..23` (plus `24..29` when hardware ray tracing is enabled: TLASes, RT skinning buffers, RT instance/geometry metadata, and read-only VB/IB buffers) are defined in `shaders/common/types.hlsli` and the descriptor layouts in `libs/rhi/vulkan/src/vk_device.cpp`; descriptor updates live in `vk_resources.cpp`. Keep these in lockstep (`binding 1` 2D textures, `binding 3` cubemaps, `binding 22` O(1) `CubemapProbeData[]` indexed by cubemap slot).
   - Keep D3D12 registers under `SLW_DX12` in sync with the root signatures and descriptor offsets in `d3d12_device.cpp` and `d3d12_device_internal.hpp`. Descriptor updates live in `d3d12_resources.cpp`. Match D3D12 vertex input semantics with HLSL and keep Vulkan locations synchronized.
   - D3D12 water binds a read-only depth view with both depth-read and shader-resource states. DXR skinning uses a buffer barrier to transition positions from UAV writes to acceleration-structure and shader reads, then transitions them back before reusing a slot.
   - Keep push constants `<= 128` bytes and `static_assert(sizeof(...))` every GPU struct against its HLSL layout.
   - Use Source right-handed Z-up coordinates (`QAngle` = `Rz(yaw) * Ry(pitch) * Rx(roll)`). Vulkan uses a negative-height viewport. D3D12 uses its native viewport orientation.
5. **SIMD Optimization Guidelines (Apply Where Profiling Warrants):**
   - **High-ROI hotspots:**
     - `libs/scene/src/skeleton_pose.cpp`: SoA bone TRS blending (`nlerp_shortest` / `mix`) and `SkinMatrix3x4` forward kinematics (`compute_skin_matrices`) for 15–20+ active NPCs.
     - `libs/scene/src/lightmap_atlas.cpp`: F16C (`_mm_cvtps_ph` / `_mm256_cvtps_ph`) for `ColorRGBExp32` → `RGBA16F` cold-load packing.
     - `libs/formats/src/vtf.cpp`: SSSE3/AVX2 `pshufb` (`_mm_shuffle_epi8`) for uncompressed `BGRA8888`/`BGR888` swizzles.
     - `libs/scene/src/scene_ir.cpp` / `libs/renderer/src/world_renderer_internal.hpp`: SoA frustum AABB culling; `libs/core/src/triangle_bvh.cpp` and `libs/sim/include/slw/sim/nav_collision.hpp`: shared BVH traversal and navigation/grounding adapters.
   - **Portability & safety rules:**
     - Always provide a clean scalar fallback alongside x86-64 SSE4.2/AVX2/F16C intrinsics (guarded by compile-time feature macros or runtime CPUID dispatch) so portable core libraries remain buildable on all targets.
     - Prefer SoA data layouts and 16/32-byte alignment for batched SIMD loops; avoid adding SIMD to driver/control-flow-bound paths (Vulkan command recording, `EntityIoQueue`, already-compressed DXT uploads).
     - Benchmark before and after (`slw-viewer --bench 60` or targeted microbenchmark) and verify bit-compatible or `< 1e-4` numerical parity in `ctest`.
6. **Definition of Done for Changes:**
   - Both Debug and Release presets (`win-clang-*` and/or `win-msvc-*`) build cleanly and pass `ctest` 100%.
   - Any renderer/shader/RHI change must be verified with `VK_LAYER_VALIDATE_SYNC=1` (0 validation/sync errors) and visual screenshot inspection.
   - For D3D12 changes, also exercise the affected paths with the D3D12 debug layer and use `--gpu-validation` for resource-state and descriptor checks. Confirm the enablement log, run completion, and diagnostic counts. If shader compilation blocks a full capture, record the blocker and the scope of any focused tests.
   - Keep `docs/plans/source_live_wallpaper_implementation_plan.md` updated when completing milestones.
