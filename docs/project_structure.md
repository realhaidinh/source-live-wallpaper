# Project Structure

This guide maps the current source tree and build targets. The root
[CMakeLists.txt](../CMakeLists.txt) and each module's `CMakeLists.txt` define
which sources are compiled; files named `*_stub.cpp` are not runtime entry points.

## Top-level directories

```text
source-live-wallpaper/
├── AGENTS.md                 Coding, build, and verification rules
├── CMakeLists.txt            Target graph and portable-package target
├── CMakePresets.json         Windows and Linux configure/build/test presets
├── apps/
│   ├── daemon/              Win32 tray, desktop host, render/sim/audio orchestration
│   └── ui/                  On-demand Dear ImGui settings app (Win32/D3D11)
├── cmake/                   Dependencies, compiler/PCH options, shaders, packaging
├── config/                  Example runtime TOML
├── docs/
│   ├── specs/               Engine and clustered-forward/ECS specifications
│   ├── plans/               Roadmap and subsystem implementation plans
│   └── superpowers/         Dated feature designs and task plans
├── libs/
│   ├── core/                Shared utilities, config, jobs, triangle BVH
│   ├── vfs/                 Steam discovery, gameinfo, VPK, BSP pakfile, loose files
│   ├── formats/             Source binary/text parsers
│   ├── ecs/                 Shared EnTT components and lightstyle evaluation
│   ├── physics/             Jolt rigid bodies/constraints and Verlet ropes
│   ├── scene/               Scene IR, construction/cache, lightmaps, skeleton poses
│   ├── sim/                 Fixed-tick simulation, entity I/O, AI, snapshots
│   ├── audio/               miniaudio mixer and dynamic Steam Audio integration
│   ├── ipc/                 Framed protocol and Windows named-pipe transport
│   ├── rhi/
│   │   ├── interface/       Abstract RHI interfaces (IDevice, ICommandList), types, and handles
│   │   ├── vulkan/          Vulkan 1.3 backend (VkDeviceContext, VkCommandList, resources, pipelines, AS)
│   │   └── d3d12/           DirectX 12 backend (D3D12DeviceContext, D3D12CommandList, resources, pipelines, DXR)
│   ├── renderer/            WorldRenderer, render ECS, RT scene and shader binding table
│   └── host/win32/          Desktop attachment, tray, pause, and audio mute watchers
├── shaders/                 HLSL entry points and common includes, compiled with DXC
├── tests/                   doctest suites and fuzz/ parser harnesses
└── tools/
    ├── mapdump/             BSP/VMT/VTF inspection
    ├── mdldump/             MDL/ANI/skeleton inspection and verification
    └── viewer/              Interactive/offscreen rendering and benchmarks
```

`build/<preset>/` contains generated build files, fetched dependencies, binaries,
compiled shaders, and portable packages. It is not a source directory. Game assets
are read through `slw::vfs` from the local installation and must never be committed.

Libraries generally expose headers under `include/slw/<module>/` and keep
implementations under `src/`. Headers named `*_internal.hpp` under `src/` share
private implementation details across translation units.

## Build boundaries and targets

| Area | Targets | Build boundary |
| --- | --- | --- |
| Portable libraries | `slw_core`, `slw_vfs`, `slw_formats`, `slw_ecs`, `slw_physics`, `slw_scene`, `slw_sim`, `slw_audio`, `slw_ipc` | Added on Windows and Linux; IPC's named-pipe implementation is Windows-only |
| Inspection tools | `slw-mapdump`, `slw-mdldump` | `SLW_BUILD_TOOLS=ON` |
| Windows runtime | `slw_rhi_interface`, `slw_rhi_vulkan`, `slw_rhi_d3d12`, `slw_renderer`, `slw_host_win32`, `slw-daemon`, `slw-ui`, `slw_shaders` | `SLW_BUILD_RUNTIME=ON` |
| Rendering tool | `slw-viewer` | Both runtime and tools enabled |
| Tests | `slw_tests`, `slw_rhi_tests` | `SLW_BUILD_TESTS=ON`; RHI tests are Windows-only |
| Parser fuzzers | See [tests/fuzz/CMakeLists.txt](../tests/fuzz/CMakeLists.txt) | `SLW_ENABLE_FUZZ=ON`, Clang/libFuzzer |
| Portable distribution | `slw-package` | Windows runtime. Stages daemon, UI, SPIR-V and DXIL shaders, config, and licenses. |

Dependencies are pinned and fetched in [cmake/Dependencies.cmake](../cmake/Dependencies.cmake)
and [libs/physics/CMakeLists.txt](../libs/physics/CMakeLists.txt) using CMake
`FetchContent`; there is no vcpkg manifest. They include GLM, miniz,
XZ/liblzma, toml++, EnTT, LZ4, miniaudio, Jolt, doctest, Vulkan-Headers, volk,
VulkanMemoryAllocator, and Dear ImGui. `SLW_ENABLE_STEAM_AUDIO` controls fetching the
Steam Audio SDK; `phonon.dll` is dynamically loaded and staged on Windows.

## Source ownership

### Rendering

The public API is [renderer.hpp](../libs/renderer/include/slw/renderer/renderer.hpp).
Implementation files live in `libs/renderer/src/`:

| File | Responsibility |
| --- | --- |
| `world_renderer.cpp` | Renderer initialization/shutdown, settings, pipeline creation |
| `world_renderer_internal.hpp` | Private state, render ECS components, GPU layouts, frame context |
| `world_renderer_resources.cpp` | Render targets, shadows, volumetrics, RT resources, color LUTs |
| `world_renderer_scene.cpp` | Scene upload/unload, GPU geometry and material preparation |
| `world_renderer_draws.cpp` | Draw-data allocation and world/prop/skybox/sprite recording helpers |
| `world_renderer_particles.cpp` | Billboard/sprite/PCF particle sorting and instanced draw recording |
| `world_renderer_frame.cpp` | Per-frame preparation, culling, lighting, animation, pass orchestration |
| `world_renderer_passes.cpp` | Scene passes, including water and RT integration |
| `world_renderer_post.cpp` | Exposure, bloom, tonemap, post AA |
| `rt_scene.hpp/.cpp` | BLAS/TLAS ownership, RT geometry metadata, dynamic skinning updates |
| `rt_pipeline.hpp/.cpp` | Ray-tracing pipeline and shader binding table |

`shaders/common/types.hlsli` defines shader-visible layouts and Set 0 bindings
`0..23`, plus `24..29` for hardware RT. Keep it synchronized with GPU structures
in `world_renderer_internal.hpp`, descriptor layouts in `vk_device.cpp`, and
descriptor updates in `vk_resources.cpp`. Shader permutations and entry points
are listed in [shaders/CMakeLists.txt](../shaders/CMakeLists.txt).

### RHI (Abstract Interface, Vulkan & DirectX 12 Backends)

The backend-agnostic RHI contract lives in `libs/rhi/interface/include/slw/rhi/`
([device.hpp](../libs/rhi/interface/include/slw/rhi/device.hpp),
[command_list.hpp](../libs/rhi/interface/include/slw/rhi/command_list.hpp),
[types.hpp](../libs/rhi/interface/include/slw/rhi/types.hpp),
[handles.hpp](../libs/rhi/interface/include/slw/rhi/handles.hpp)). `slw_renderer`
uses `slw_rhi_interface` for GPU work. The daemon and viewer own the concrete device.
Both use the top-level `render_backend` config value, which defaults to `"vulkan"`.
The viewer also accepts `--backend vulkan|dx12`. The daemon recreates its GPU runtime
when a config reload changes the backend.

The concrete Vulkan 1.3 backend is exposed via
[vk_device.hpp](../libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp)
(`VkDeviceContext final : public IDevice`), and the concrete DirectX 12 backend
is exposed via
[d3d12_device.hpp](../libs/rhi/d3d12/include/slw/rhi/d3d12/d3d12_device.hpp)
(`D3D12DeviceContext final : public IDevice`). Each backend keeps its implementation
files under its own `src/` directory.

| File | Responsibility |
| --- | --- |
| `vk_device.cpp` | Device/swapchain lifecycle, capabilities, descriptor layouts, query pools, frame submission, pipeline cache |
| `vk_command_list.cpp` | `VkCommandList` implementation of `ICommandList` (barriers, rendering, draws, compute, queries, RT) |
| `vk_device_internal.hpp` | Shared private device state, resource slots, enum/struct converters, synchronization data |
| `vk_resources.cpp` | Buffers/textures, staging/readback, descriptor updates, acceleration structures |
| `vk_pipelines.cpp` | Graphics/compute/RT pipeline creation, shader-group handles, destruction |
| `vma_impl.cpp` | VulkanMemoryAllocator implementation |
| `d3d12_device.cpp` | Adapter selection, DXGI swapchain and recovery, root signatures, descriptor heaps, fences, query pools, and validation |
| `d3d12_command_list.cpp` | `D3D12CommandList` implementation of `ICommandList`, including per-subresource transitions, UAV barriers, rendering, indirect draws, and DXR commands |
| `d3d12_device_internal.hpp` | Private device state, resource slots, D3D12 conversions, and shader-visible descriptor offsets |
| `d3d12_resources.cpp` | Buffers, texture uploads and readback, SRV/UAV/RTV/DSV creation, descriptor updates, and acceleration structures |
| `d3d12_pipelines.cpp` | Graphics pipeline batches, compute pipelines, DXR state objects, and shader-group identifiers |

[ShaderCompile.cmake](../cmake/ShaderCompile.cmake) compiles shared HLSL into SPIR-V
for Vulkan and DXIL for D3D12. Keep the Vulkan binding annotations and the
`SLW_DX12` registers in `shaders/common/types.hlsli` in sync with their native
descriptor layouts. The renderer loads the binary extension reported by the
active device through `load_shader_binary`.

### Simulation and physics

The public API is [sim_world.hpp](../libs/sim/include/slw/sim/sim_world.hpp).
Implementation files live in `libs/sim/src/`:

| File | Responsibility |
| --- | --- |
| `sim_world.cpp` | Lifecycle (`entt::registry` Pimpl), hierarchy, tick orchestration, snapshots, light styles, stress entities |
| `sim_world_load.cpp` | BSP entity classification and component spawning (`SimWorld::load`) |
| `sim_world_internal.hpp` | Shared private EnTT/component includes, entity-property, and rotor-wash helpers |
| `sim_world_io.cpp` | Input dispatch, entity I/O, camera/fog/tonemap snapshots, physics outputs |
| `sim_world_systems.cpp` | Timers/motion, buoyancy, fog interpolation, animation, choreography, audio events |
| `sim_ai.cpp` | Scripted/ambient NPC behavior and navigation |
| `sim_effects.cpp` | Native Source point/env effects (tesla, fire, steam, sparks) |
| `sim_pcf.cpp` | Binary `.pcf` particle system emitter/operator simulation |
| `sim_rope.cpp` | Rope setup, simulation, and snapshot integration |
| `nav_graph.cpp` | Navigation graph queries and pathfinding |
| `entity_io.cpp` | Timed entity event queue |
| `sim_thread.cpp` | Fixed 20 Hz worker thread and pause handling |

`SimRegistry` and `RenderRegistry` have separate thread owners. They communicate
through `TripleBuffer<SimSnapshot>` containing previous/current transforms,
animation state, lights, sprites, ropes, and audio events, never bone matrices.
Jolt rigid bodies and constraints live in `libs/physics/src/world.cpp`; the rope
solver lives in `libs/physics/src/rope.cpp`. Physics runs three 60 Hz substeps per
20 Hz simulation tick.

### Scene loading and shared geometry

Scene assembly (`libs/scene/src/`) is split across five translation units sharing
`scene_builder_internal.hpp`:

| File | Responsibility |
| --- | --- |
| `scene_builder.cpp` | Top-level `build_world_scene` / `load_world_scene_from_vfs` orchestration and `.ain` loading |
| `scene_builder_materials.cpp` | VMT/VTF/cubemap resolution, parallel texture decode flush, 2D skybox |
| `scene_builder_geometry.cpp` | Worldspawn/brush face emission, lightmap packing, batch flattening, collision |
| `scene_builder_props.cpp` | Static props (`.mdl`/`.vvd`/`.vtx`/`.vhv`), `prop_dynamic`, and NPC skeletons |
| `scene_builder_effects.cpp` | `env_sprite`, native Source effects, `.pcf` particle systems, and ropes |

`scene_cache.cpp` serializes `WorldScene`; the current `SLWC` version is **17**,
defined by `k_scene_cache_version` in
[scene_cache.hpp](../libs/scene/include/slw/scene/scene_cache.hpp).
`lightmap_atlas.cpp` packs lightmaps, `skeleton_pose.cpp` evaluates skeletal poses,
and `scene_ir.cpp` provides scene visibility helpers. Shared triangle BVH code is
in `libs/core/src/triangle_bvh.cpp`; simulation-specific navigation/collision
adapters are in `libs/sim/include/slw/sim/nav_collision.hpp`.

### Applications, tools, and core build splits

- `apps/daemon/src/`: `main.cpp` (Win32 entry point, CLI, tray/IPC callbacks), `daemon_loader.cpp` (`AsyncMapLoader`, VFS/cache/config helpers), `daemon_render.cpp` (`RenderRuntime`, render loop, re-init test), sharing `daemon_internal.hpp`.
- `tools/viewer/src/` contains `main.cpp` (window, backend selection, and sim loop) and `viewer_helpers.cpp/.hpp` (CLI parsing, BMP capture, and `--preview-model` scene builder).
- `libs/core/src/`: `toml_impl.cpp` compiles `toml++` once (`TOML_HEADER_ONLY=0`) for `config.cpp` and `map_override.cpp`.
- `cmake/Dependencies.cmake`: `miniaudio` is fetched `EXCLUDE_FROM_ALL` so only `libs/audio/src/miniaudio_impl.c` compiles the stripped-down audio backend.

## Documentation map

- [README](../README.md): Features, portable usage, build commands.
- [AGENTS.md](../AGENTS.md): Coding conventions and required verification.
- [Engine specification](specs/source_live_wallpaper_technical_specification.md): Architecture and constraints.
- [Implementation roadmap](plans/source_live_wallpaper_implementation_plan.md): Milestones and remaining stabilization work.
- [Clustered forward/ECS specification](specs/clustered_forward_and_ecs_specification.md): Original subsystem design and verification baseline.
- `docs/plans/` and `docs/superpowers/`: Feature/task history. Older file paths,
  cache versions, API spellings, and proposed designs describe their original
  baseline; use this guide and current source/CMake files to locate today's code.
