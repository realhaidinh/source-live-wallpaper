# AGENTS.md — Source Live Wallpaper Engine

Guidance for AI coding agents working in this repository.

## Project Overview

A **C++23 / Vulkan 1.3** live desktop wallpaper engine that renders Source Engine 1 (Half-Life 2) maps directly from the user's local Steam installation.

- **Specs & Roadmap:**
  - Technical Spec: `docs/specs/source_live_wallpaper_technical_specification.md`
  - Clustered Forward & ECS Spec: `docs/specs/clustered_forward_and_ecs_specification.md`
  - Implementation Plan: `docs/plans/source_live_wallpaper_implementation_plan.md` (currently **M1–M10 completed**, next: **M11 Ambient Behavior & Interaction**)
- **Assets & Licensing:** Never bundle, copy, or commit Valve game assets (`.bsp`, `.vpk`, `.mdl`, `.vtf`, etc.). Always read from the user's local HL2 installation via `slw::vfs`.

---

## Repository Layout

```text
apps/
  daemon/        slw-daemon (Win32 tray + desktop host + Render/Sim threads + Named Pipe IPC)
  ui/            slw-ui (standalone Dear ImGui + Win32/D3D11 settings app, launched on demand)
libs/
  core/          Error/std::expected, logging, TOML config, math (QAngle), thread pool, PauseState
  vfs/           Steam discovery, gameinfo.txt, VPK v1/v2, BSP Pakfile (Stored/Deflate/LZMA), loose files
  formats/       Bounds-checked binary parsers: bsp, vmt (recursive Patch), vtf, entity, mdl, vhv, ani
  ecs/           Shared EnTT (ENTT_NOEXCEPTION) components & Source lightstyle evaluator
  scene/         Scene IR, LightmapAtlasPacker, scene_builder, scene_cache (SLWC v3), skeleton_pose
  sim/           Portable 20 Hz SimWorld (pure EnTT SimRegistry), EntityIoQueue, TripleBuffer, SimThread
  ipc/           Framed Named Pipe protocol (\\.\pipe\slw_ipc, user-SID restricted)
  rhi/           interface/ (handles/types) + vulkan/ (Vulkan 1.3 dynamic rendering, Sync2, bindless Set 0)
  renderer/      WorldRenderer (pure EnTT RenderRegistry, clustered forward 16x9x24, water, GPU skinning)
  host/win32/    IDesktopHost (Classic WorkerW & Raised Progman), TrayWatcher, AutoPauseWatcher
shaders/         HLSL -> SPIR-V via DXC (world, prop/prop_skinned, skybox, water, sprite, cluster_*, exposure, tonemap)
tools/
  mapdump/       CLI BSP/VMT/VTF inspection tool
  mdldump/       CLI MDL/.ani/$includemodel skeleton & math verification tool
  viewer/        Interactive/offscreen Vulkan viewer (--screenshot, --bench, --preview-model, --stress-*)
tests/           doctest unit & real-HL2 integration tests + libFuzzer targets in tests/fuzz/
```

---

## Build & Test Commands (Windows / MSVC)

Always initialize the Visual Studio 64-bit developer environment (`vcvars64.bat`) before running CMake/Ninja. When configuring with CMake 4.x, pass `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` (required by `miniz`).

```powershell
$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"

# Configure & build Debug + run unit/integration tests
cmd /c "`"$vcvars`" && cmake --preset win-msvc-debug -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && cmake --build --preset win-msvc-debug && ctest --preset win-msvc-debug --output-on-failure"

# Configure & build Release + run tests
cmd /c "`"$vcvars`" && cmake --preset win-msvc-release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && cmake --build --preset win-msvc-release && ctest --preset win-msvc-release --output-on-failure"

# Assemble portable Windows package (build/win-msvc-release/portable/)
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-release --target slw-package"
```

### Verification Tools

```powershell
# Vulkan Validation + Synchronization Validation screenshot check (must produce 0 [ERR] messages)
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --screenshot bg01.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --screenshot bg02.bmp

# Animated GPU-skinned model preview
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --preview-model models/gman.mdl --seq walk_all_Moderate --anim-time 0.4 --screenshot gman.bmp

# Release 1080p GPU/CPU benchmark
.\build\win-msvc-release\tools\viewer\slw-viewer.exe --map background01 --width 1920 --height 1080 --bench 60

# Skeleton / .ani / $includemodel math verification
.\build\win-msvc-debug\tools\mdldump\slw-mdldump.exe --all-background-props --sequences --max-seq 4
```

---

## Coding Conventions & Hard Rules

1. **C++23, No Exceptions in Runtime:**
   - Non-test targets link `slw_no_exceptions` (`_HAS_EXCEPTIONS=0`, `TOML_EXCEPTIONS=0`, `ENTT_NOEXCEPTION`, `/EHs-c-` / `-fno-exceptions`).
   - Use `slw::Result<T>` / `slw::VoidResult` (`std::expected<T, Error>`) for fallible APIs.
   - Keep `/W4` (MSVC) and `-Wall -Wextra -Wpedantic` (GCC/Clang) warning-free on all project files.
2. **Untrusted Binary Input:**
   - Every parser in `libs/formats`, `libs/vfs`, `libs/scene/src/scene_cache.cpp`, and `libs/ipc` MUST use `std::span<const std::byte>` with overflow-safe bounds checks on every offset, count, and stride.
   - When changing `WorldScene` serialized fields, bump `kSceneCacheVersion` in `libs/scene/include/slw/scene/scene_cache.hpp`.
3. **Architecture & Threading:**
   - `libs/core`, `libs/vfs`, `libs/formats`, `libs/ecs`, `libs/scene`, `libs/sim`, and `libs/ipc` are portable (zero Win32/Vulkan headers).
   - `SimRegistry` (Sim thread, 20 Hz) and `RenderRegistry` (Render thread) are strictly thread-isolated; communicate only via `TripleBuffer<SimSnapshot>` (carrying prev/curr transforms, lights, sprites, and `AnimState`—never bone matrices).
   - Worker pool jobs must **never** call `wait()` (deadlock-free rule).
4. **Vulkan 1.3 / Shaders:**
   - Single graphics queue with explicit Synchronization2 barriers (`VkBufferMemoryBarrier2` / `VkImageMemoryBarrier2`); no async compute queue.
   - Bindless Set 0 bindings `0..12` are defined in `shaders/common/types.hlsli` and `libs/rhi/vulkan/src/vk_device.cpp`—keep both in lockstep.
   - Keep push constants `<= 128` bytes and `static_assert(sizeof(...))` every GPU struct against its HLSL layout.
   - Use negative-height viewport for Y-flip and Source right-handed Z-up coordinates (`QAngle` = `Rz(yaw) * Ry(pitch) * Rx(roll)`).
5. **SIMD Optimization Guidelines (Apply Where Profiling Warrants):**
   - **High-ROI hotspots:**
     - `libs/scene/src/skeleton_pose.cpp`: SoA bone TRS blending (`NlerpShortest` / `mix`) and `SkinMatrix3x4` forward kinematics (`ComputeSkinMatrices`) for 15–20+ active NPCs.
     - `libs/scene/src/lightmap_atlas.cpp`: F16C (`_mm_cvtps_ph` / `_mm256_cvtps_ph`) for `ColorRGBExp32` → `RGBA16F` cold-load packing.
     - `libs/formats/src/vtf.cpp`: SSSE3/AVX2 `pshufb` (`_mm_shuffle_epi8`) for uncompressed `BGRA8888`/`BGR888` swizzles.
     - `libs/scene/src/scene_ir.cpp` & M10 grounding: 4-wide/8-wide SoA frustum AABB culling and BVH ray-vs-AABB/triangle tests when entity/NPC counts scale up.
   - **Portability & safety rules:**
     - Always provide a clean scalar fallback alongside x86-64 SSE4.2/AVX2/F16C intrinsics (guarded by compile-time feature macros or runtime CPUID dispatch) so portable core libraries remain buildable on all targets.
     - Prefer SoA data layouts and 16/32-byte alignment for batched SIMD loops; avoid adding SIMD to driver/control-flow-bound paths (Vulkan command recording, `EntityIoQueue`, already-compressed DXT uploads).
     - Benchmark before and after (`slw-viewer --bench 60` or targeted microbenchmark) and verify bit-compatible or `< 1e-4` numerical parity in `ctest`.
6. **Definition of Done for Changes:**
   - Both `win-msvc-debug` and `win-msvc-release` build cleanly and pass `ctest` 100%.
   - Any renderer/shader/RHI change must be verified with `VK_LAYER_VALIDATE_SYNC=1` (0 validation/sync errors) and visual screenshot inspection.
   - Keep `docs/plans/source_live_wallpaper_implementation_plan.md` updated when completing milestones.
