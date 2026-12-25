# Source-Style Graphics Settings in `slw-ui` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Source Engine VGUI2-styled graphics presets and per-category quality settings (Resolution with supersampling/stretching, Anti-Aliasing, Texture Filtering, Model, Lighting, Water, Particle/Effects) in `slw-ui`, persisted in `slw.toml`, transmitted over IPC to `slw-daemon`, and applied live in `WorldRenderer` without reloading maps.

**Architecture:** `slw::GraphicsConfig` lives in `libs/core` (TOML `[graphics]` + pure preset/resolution helpers) and travels over Named Pipe IPC via a new `MsgType::SetGraphics` command plus a backward-compatible trailing extension on `ConfigData`. `VkDeviceContext` adds `2x MSAA`, capability clamping, runtime slot-0 sampler updates, and `PARTIALLY_BOUND` binding 7; `WorldRenderer` applies Model/Lighting/Water/Particle tiers per-frame, decouples internal HDR/depth target size from the swapchain for supersampling/stretching (4-tap supersample filter in `tonemap.hlsl`), and rebuilds MSAA pipelines/targets in-place with 1x-safe alpha-test and water depth shaders. `slw-ui` adopts a Source VGUI2 theme and adds a dedicated **Graphics** tab.

**Tech Stack:** C++23 (MSVC `/W4`, no exceptions in runtime), Vulkan 1.3 (Dynamic Rendering, Sync2, Bindless Set 0), HLSL/DXC, Dear ImGui + D3D11 (`slw-ui`), `toml++`, `doctest`, CMake/Ninja.

**Spec:** `docs/superpowers/specs/2026-12-25-slw-ui-graphics-settings-design.md`

## Global Constraints

- C++23, STL-style `snake_case` naming (`PascalCase` types/scoped enumerators, `m_snake_case` private members, `k_snake_case` constants), `.clang-format` formatting, `<windows.h>` separated ahead of dependent Win32 headers.
- Non-test targets link `slw_no_exceptions` (`/EHs-c-`, `_HAS_EXCEPTIONS=0`, `TOML_EXCEPTIONS=0`, `ENTT_NOEXCEPTION`); use `slw::Result<T>` / `slw::VoidResult` and `slw::make_error`.
- Keep `/W4` warning-free across all modified targets in both `win-msvc-debug` and `win-msvc-release`.
- `libs/core` and `libs/ipc` remain strictly portable (zero Win32 or Vulkan headers).
- Untrusted input validation: every IPC enum byte and TOML enum string must be bounds/value checked (`ErrorCode::InvalidFormat` / `ErrorCode::ConfigError`).
- Push constants remain `<= 128` bytes with `static_assert(sizeof(...))` matching `shaders/common/types.hlsli`; bindless Set 0 bindings `0..12` stay in lockstep between `types.hlsli` and `vk_device.cpp`.
- No `vkDeviceWaitIdle()` or GPU target reallocation inside `WorldRenderer::record_frame()`.
- Never touch `WorldScene` serialization or bump `k_scene_cache_version`.
- Always initialize MSVC 64-bit environment (`vcvars64.bat`) before CMake/Ninja/CTest and pass `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` when configuring.

## Review Focus

1. **Switching Anti-Aliasing across `4x MSAA` -> `None (1x)` -> `2x MSAA` on a water map (`background02`):** Must produce 0 Vulkan Validation / Sync2 errors (binding 7 never receives a 1x depth image; 1x water refraction copies `hdr_resolve_tex` -> `hdr_refract_tex` cleanly; 1x alpha-test discards foliage/fences properly) — pinned in Task 5.
2. **Supersampling (`1440p` on a `1280x720` or `1920x1080` swapchain) and Stretching (`720p` on `1920x1080` or `2560x1080`):** Internal passes, cluster grid, and water depth reads must use internal `(target_width, target_height)` while Tonemap draws to `(target.width, target.height)` with 4-tap downsampling when supersampling — pinned in Task 1 and Task 5.
3. **Cross-tier custom combos (`Lighting = Low` + `Water = Reflect World` or `Reflect All`):** Skipping `cluster_build`/`cluster_cull` and disabling water sun glint must never read uninitialized/stale `g_clusterGrid` entries and must preserve directional sunlight on hero NPCs, 3D skybox props, and reflected props — pinned in Task 4 and Task 5.
4. **Backward compatibility & malformed input:** Legacy `slw.toml` files without `[graphics]` and legacy IPC `ConfigData` payloads without trailing graphics bytes must default to **High**; invalid TOML strings or out-of-range IPC enum bytes must fail cleanly — pinned in Task 1 and Task 2.
5. **Display resize / monitor switch with non-Native resolution preset active:** `do_resize` and `init_gpu_and_scene` in `slw-daemon` must compute internal targets via `resolve_internal_resolution(swap_w, swap_h, cfg.graphics.resolution)` so fixed presets (`720p`, `1440p`) are not overwritten by monitor dimensions — pinned in Task 6.

---

### Task 1: `GraphicsConfig`, Source Presets, Resolution Math, and TOML Persistence (`libs/core`)

**Files:**
- Modify: `libs/core/include/slw/core/config.hpp`
- Modify: `libs/core/src/config.cpp`
- Modify: `config/slw.example.toml`
- Test: `tests/test_core.cpp`

**Interfaces:**
- Consumes: existing `slw::Config`, `slw::Result<T>`, `slw::make_error`, `toml++`.
- Produces (in `namespace slw`, `libs/core/include/slw/core/config.hpp`):
  - `enum class QualityPreset : uint8_t { Low = 0, Medium = 1, High = 2, Custom = 3 };`
  - `enum class ResolutionTarget : uint8_t { Native = 0, P1440 = 1, P1080 = 2, P900 = 3, P720 = 4 };`
  - `enum class AntiAliasingMode : uint8_t { None = 0, Msaa2x = 1, Msaa4x = 2 };`
  - `enum class TextureFilterMode : uint8_t { Bilinear = 0, Trilinear = 1, Aniso4x = 2, Aniso8x = 3, Aniso16x = 4 };`
  - `enum class QualityLevel : uint8_t { Low = 0, Medium = 1, High = 2 };`
  - `enum class WaterDetail : uint8_t { Simple = 0, ReflectWorld = 1, ReflectAll = 2 };`
  - `struct GraphicsConfig` with fields `resolution`, `anti_aliasing`, `texture_filtering`, `model_detail`, `lighting_detail`, `water_detail`, `particle_detail` (defaulting to High preset) and `operator==`.
  - `GraphicsConfig graphics{};` member on `slw::Config`.
  - `[[nodiscard]] GraphicsConfig graphics_preset_config(QualityPreset preset) noexcept;`
  - `[[nodiscard]] QualityPreset detect_graphics_preset(const GraphicsConfig& cfg) noexcept;`
  - `[[nodiscard]] std::pair<uint32_t, uint32_t> resolve_internal_resolution(uint32_t swapchain_w, uint32_t swapchain_h, ResolutionTarget target) noexcept;`
  - `[[nodiscard]] bool is_valid_graphics_config(const GraphicsConfig& cfg) noexcept;`

- [ ] **Step 1: Write failing unit tests in `tests/test_core.cpp`**

Add test cases covering:
1. `"GraphicsConfig presets and resolve_internal_resolution"` — verifies `Low`, `Medium`, `High` fields match Spec Section 5.1 table, `detect_graphics_preset` returns `Low`/`Medium`/`High` on exact matches and `Custom` when any single field differs, and `resolve_internal_resolution` returns:
   - `(1920, 1080, Native) -> {1920, 1080}`
   - `(1920, 1080, P1440) -> {2560, 1440}` (supersampling, uncapped)
   - `(1280, 720, P1440) -> {2560, 1440}`
   - `(2560, 1080, P720) -> {1280, 720}` (exact stretched target)
   - `(1920, 1080, P900) -> {1600, 900}`
   - `(1920, 1080, P1080) -> {1920, 1080}`
2. `"TOML [graphics] round-trip, legacy defaults, and invalid value rejection"` — verifies:
   - Parsing a config without `[graphics]` yields `High` defaults (`Native`, `Msaa4x`, `Aniso8x`, `High`, `High`, `ReflectAll`, `High`).
   - Serializing and re-parsing a custom `[graphics]` (`P1440`, `Msaa2x`, `Aniso16x`, `Low`, `Medium`, `ReflectWorld`, `Low`) round-trips identically.
   - Invalid string values for each key (e.g., `resolution = "4k"`, `anti_aliasing = "msaa8x"`, `water_detail = "ultra"`) return `ErrorCode::ConfigError`.

- [ ] **Step 2: Build and run `slw_tests` to verify failure**

Run (from initialized `vcvars64.bat`):
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && ctest --preset win-msvc-debug -R slw_tests --output-on-failure"
```
Expected: compile error because `GraphicsConfig` and helpers do not exist yet.

- [ ] **Step 3: Implement `GraphicsConfig`, helpers, and TOML `[graphics]` support**

- In `libs/core/include/slw/core/config.hpp`: declare the enums, `GraphicsConfig`, `Config::graphics`, and the 4 helper functions listed in **Interfaces**.
- In `libs/core/src/config.cpp`:
  - Implement `graphics_preset_config`, `detect_graphics_preset`, `resolve_internal_resolution`, `is_valid_graphics_config`.
  - Add `[graphics]` parsing in `parse_config()` using case-insensitive ASCII matching (`slw::util::equals_ignore_case`) for the exact TOML strings in Spec Section 5.1, returning `ErrorCode::ConfigError` on unknown values.
  - Emit `[graphics]` table in `serialize_config()`.
- In `config/slw.example.toml`: document the `[graphics]` table with default values and allowed string options in comments.

- [ ] **Step 4: Build and run tests to verify pass**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && ctest --preset win-msvc-debug --output-on-failure"
```
Expected: PASS (100% of tests pass, 0 warnings).

- [ ] **Step 5: Commit**

```powershell
git add libs/core/include/slw/core/config.hpp libs/core/src/config.cpp config/slw.example.toml tests/test_core.cpp
git commit -m "feat(core): add GraphicsConfig presets, resolution targets, and TOML persistence"
```

---

### Task 2: IPC `SetGraphics` Message & Backward-Compatible `ConfigData` (`libs/ipc`)

**Files:**
- Modify: `libs/ipc/include/slw/ipc/protocol.hpp`
- Modify: `libs/ipc/src/protocol.cpp`
- Test: `tests/test_ipc.cpp`

**Interfaces:**
- Consumes: `slw::GraphicsConfig`, `slw::is_valid_graphics_config` (Task 1), `slw::util::BinaryReader` / `BinaryWriter`.
- Produces (in `namespace slw::ipc`, `libs/ipc/include/slw/ipc/protocol.hpp`):
  - `MsgType::SetGraphics = 29`
  - `struct SetGraphicsPayload { GraphicsConfig graphics{}; bool persist = true; };`
  - `[[nodiscard]] std::vector<std::byte> serialize_set_graphics(const SetGraphicsPayload& p);`
  - `[[nodiscard]] Result<SetGraphicsPayload> deserialize_set_graphics(std::span<const std::byte> bytes);`
  - Extended `serialize_config_data` / `deserialize_config_data` carrying `cfg.graphics` as 7 trailing validated `uint8_t` bytes after `enable_desktop_click`.

- [ ] **Step 1: Write failing IPC unit tests in `tests/test_ipc.cpp`**

Add assertions/test cases for:
1. `SetGraphicsPayload` round-trip (`serialize_set_graphics` -> `encode_frame(MsgType::SetGraphics, ...)` -> `decode_frame` -> `deserialize_set_graphics`) preserving all 7 enum fields and `persist`.
2. Out-of-range enum byte rejection in `deserialize_set_graphics` (mutate each of the 7 enum bytes to `99` and assert `!res.has_value()` with `ErrorCode::InvalidFormat`) and truncated buffer rejection.
3. `ConfigData` round-trip with non-default `cfg.graphics` (`Low` preset and `Custom`), plus **legacy compatibility**: slicing off the trailing 7 graphics bytes from a serialized `ConfigData` buffer still deserializes cleanly with `High` defaults, while corrupting any trailing graphics byte to `99` fails with `ErrorCode::InvalidFormat`.
4. Live Win32 Named Pipe round-trip for `MsgType::SetGraphics` in the existing pipe test case.

- [ ] **Step 2: Build and run `slw_tests` to verify failure**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests"
```
Expected: compile error (`MsgType::SetGraphics`, `SetGraphicsPayload` undefined).

- [ ] **Step 3: Implement `SetGraphics` and `ConfigData` graphics serialization**

- In `libs/ipc/include/slw/ipc/protocol.hpp`: add `SetGraphics = 29`, `SetGraphicsPayload`, and serializer/deserializer declarations.
- In `libs/ipc/src/protocol.cpp`:
  - Add private helpers `write_graphics_config(BinaryWriter&, const GraphicsConfig&)` and `read_graphics_config(BinaryReader&, GraphicsConfig&)` that read 7 `uint8_t` values and check `is_valid_graphics_config()`.
  - Implement `serialize_set_graphics` / `deserialize_set_graphics` (requiring `r.at_end()`).
  - Append `write_graphics_config` at the end of `serialize_config_data`; in `deserialize_config_data`, after reading `enable_head_tracking` and `enable_desktop_click`, if `!r.at_end()` call `read_graphics_config` and require `r.at_end()`.

- [ ] **Step 4: Build and run `ctest` to verify pass**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && ctest --preset win-msvc-debug --output-on-failure"
```
Expected: PASS (0 warnings).

- [ ] **Step 5: Commit**

```powershell
git add libs/ipc/include/slw/ipc/protocol.hpp libs/ipc/src/protocol.cpp tests/test_ipc.cpp
git commit -m "feat(ipc): add SetGraphics message and extend ConfigData with GraphicsConfig"
```

---

### Task 3: RHI 2x MSAA, Capability Clamping, Sampler Update, and Binding 7 Safety (`libs/rhi`)

**Files:**
- Modify: `libs/rhi/interface/include/slw/rhi/types.hpp`
- Modify: `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`
- Modify: `libs/rhi/vulkan/src/vk_device.cpp`

**Interfaces:**
- Consumes: `slw::TextureFilterMode` (or `rhi::TextureFilterMode` — use `rhi::TextureFilter` in `types.hpp` so `libs/rhi/interface` stays decoupled from `config.hpp`).
- Produces:
  - `slw::rhi::SampleCount::Count2 = 2` in `libs/rhi/interface/include/slw/rhi/types.hpp`.
  - `enum class TextureFilter : uint8_t { Bilinear = 0, Trilinear = 1, Aniso4x = 2, Aniso8x = 3, Aniso16x = 4 };` in `slw::rhi`.
  - On `slw::rhi::vk::VkDeviceContext`:
    - `[[nodiscard]] SampleCount clamp_supported_msaa(SampleCount requested, TextureFormat color_fmt) const noexcept;`
    - `[[nodiscard]] bool supports_sampled_depth(SampleCount samples) const noexcept;`
    - `[[nodiscard]] VoidResult set_texture_filter(TextureFilter filter);` (caller ensures GPU idle; recreates `samplers[0]` and updates Set 0 binding 0 element 0).
  - Binding 7 (`g_depthMsaa`) in Set 0 includes `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT`.

- [ ] **Step 1: Add `SampleCount::Count2` and `TextureFilter` in `libs/rhi/interface/include/slw/rhi/types.hpp`**

Add `Count2 = 2` to `SampleCount` and `enum class TextureFilter : uint8_t { Bilinear = 0, Trilinear = 1, Aniso4x = 2, Aniso8x = 3, Aniso16x = 4 };`.

- [ ] **Step 2: Implement MSAA 2x, capability queries, `set_texture_filter`, and binding 7 flag in `vk_device.hpp` / `vk_device.cpp`**

- Update `to_vk_samples()` to map `Count1 -> VK_SAMPLE_COUNT_1_BIT`, `Count2 -> VK_SAMPLE_COUNT_2_BIT`, `Count4 -> VK_SAMPLE_COUNT_4_BIT`.
- Store `VkPhysicalDeviceLimits device_limits` (specifically `maxSamplerAnisotropy` and `framebufferColorSampleCounts & framebufferDepthSampleCounts`) and `VkSampleCountFlags sampled_depth_samples` (queried via `vkGetPhysicalDeviceImageFormatProperties` for `VK_FORMAT_D32_SFLOAT` with `DEPTH_STENCIL_ATTACHMENT | SAMPLED`) in `VkDeviceContext::Impl`.
- Implement `clamp_supported_msaa(SampleCount requested, TextureFormat color_fmt)`:
  - Query `vkGetPhysicalDeviceImageFormatProperties` for `to_vk_format(color_fmt)` (`COLOR_ATTACHMENT`) and `VK_FORMAT_D32_SFLOAT` (`DEPTH_STENCIL_ATTACHMENT`), intersect with framebuffer color/depth sample masks, and step down `Count4 -> Count2 -> Count1` until supported.
- Implement `supports_sampled_depth(SampleCount samples)`: checks `(sampled_depth_samples & to_vk_samples(samples)) != 0` (keep existing `supports_sampled_msaa_depth()` delegating to `supports_sampled_depth(SampleCount::Count4)`).
- Implement `set_texture_filter(TextureFilter filter)`:
  - Create new `VkSampler` matching Spec Section 5.3 (`Bilinear`: `MIPMAP_MODE_NEAREST`, no aniso; `Trilinear`: `MIPMAP_MODE_LINEAR`, no aniso; `Aniso4x/8x/16x`: `MIPMAP_MODE_LINEAR`, `anisotropyEnable = VK_TRUE`, `maxAnisotropy = std::min(level, maxSamplerAnisotropy)`).
  - Update Set 0 binding 0 array element 0 (`dstArrayElement = 0, descriptorCount = 1`) via `vkUpdateDescriptorSets`, destroy the previous `samplers[0]`, and store the new handle.
- Add `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT` to `bind_flags[7]` during descriptor set layout creation (verify `descriptorBindingPartiallyBound` is already enabled in `VkPhysicalDeviceVulkan12Features`; if not, enable it when supported).

- [ ] **Step 3: Build Debug and run `ctest` + Vulkan validation smoke check**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug && ctest --preset win-msvc-debug --output-on-failure"
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 640 --height 360 --screenshot $env:TEMP\slw_task3_check.bmp
```
Expected: 0 build warnings, all tests pass, 0 `[ERR]` Vulkan validation messages.

- [ ] **Step 4: Commit**

```powershell
git add libs/rhi/interface/include/slw/rhi/types.hpp libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp libs/rhi/vulkan/src/vk_device.cpp
git commit -m "feat(rhi): add 2x MSAA, capability clamping, runtime texture filter update, and partial binding 7"
```

---

### Task 4: Shaders — 1x Alpha-Test Discard, 1x Water Depth, Simple Water, Directional Lighting Guard, and 4-Tap Supersampling Tonemap (`shaders/`)

**Files:**
- Modify: `shaders/common/types.hlsli`
- Modify: `shaders/common/clustered.hlsli`
- Modify: `shaders/world.hlsl`
- Modify: `shaders/prop.hlsl`
- Modify: `shaders/water.hlsl`
- Modify: `shaders/tonemap.hlsl`
- Modify: `shaders/CMakeLists.txt`

**Interfaces:**
- Produces:
  - 3 new compiled SPIR-V outputs: `world_alphatest_ps.spv`, `prop_alphatest_ps.spv`, `water_1x_ps.spv`.
  - Updated `WaterPushConstants` (112 bytes): `uint depthTexIndex;` at bytes 104..107 (replacing `_pad`).
  - New material/draw flags in `types.hlsli`: `SLW_MAT_WATER_SIMPLE = 1u << 23u`, `SLW_MAT_WATER_NO_SUN_GLINT = 1u << 24u`.
  - Updated `TonemapPushConstants` (32 bytes): `{ uint hdrTextureIndex; float exposure; uint mode; uint flags; float2 invSrcSize; float2 _pad; }` where `flags & 1u` enables 4-tap supersampling filter (`uv + (±0.5, ±0.5) * invSrcSize`).
  - `EvalClusteredPropIrradiance` guards `g_clusterGrid[clusterIdx]` lookup on `if (dirOffset > 0u)`.

- [ ] **Step 1: Update `shaders/common/types.hlsli` and `shaders/common/clustered.hlsli`**

- In `shaders/common/types.hlsli`:
  - Guard `[[vk::binding(7, 0)]] Texture2DMS<float> g_depthMsaa;` with `#ifndef SLW_WATER_DEPTH_1X` so `water_1x_ps.spv` has zero static reference to binding 7.
  - Add `SLW_MAT_WATER_SIMPLE = 1u << 23u` and `SLW_MAT_WATER_NO_SUN_GLINT = 1u << 24u`.
  - Rename `WaterPushConstants::_pad` to `uint depthTexIndex;`.
  - Extend `TonemapPushConstants` to 32 bytes: `uint hdrTextureIndex; float exposure; uint mode; uint flags; float2 invSrcSize; float2 _pad;` (define `static const uint SLW_TONEMAP_FLAG_SUPERSAMPLE = 1u << 0u;`).
- In `shaders/common/clustered.hlsli`:
  - Wrap the `g_clusterGrid[clusterIdx]` loop inside `EvalClusteredPropIrradiance` with `if (dirOffset > 0u)`.

- [ ] **Step 2: Update `world.hlsl`, `prop.hlsl`, `water.hlsl`, `tonemap.hlsl`, and `shaders/CMakeLists.txt`**

- In `shaders/world.hlsl` and `shaders/prop.hlsl`:
  - Change `#ifdef SLW_PLANAR_CLIP` around the `if (outAlpha < g_pc.alphaTestRef) discard;` alpha-test block to `#if defined(SLW_PLANAR_CLIP) || defined(SLW_ALPHA_TEST_DISCARD)`.
- In `shaders/water.hlsl`:
  - When `(g_pc.drawFlags & SLW_MAT_WATER_SIMPLE) != 0u`: skip depth sampling and `refractTexIndex` texture sampling, setting `refractCol = fogColor * refractTint`.
  - Otherwise, inside the depth sampling block: under `#ifdef SLW_WATER_DEPTH_1X`, sample `g_textures[g_pc.depthTexIndex].Load(int3(refractPx, 0)).r` (and `centerPx`); under `#else`, keep `g_depthMsaa.Load(refractPx, 0)`.
  - Guard the GGX sun specular block with `(g_pc.drawFlags & SLW_MAT_WATER_NO_SUN_GLINT) == 0u`.
- In `shaders/tonemap.hlsl`:
  - When `g_pc.mode == 0u || g_pc.mode == 2u`: if `(g_pc.flags & SLW_TONEMAP_FLAG_SUPERSAMPLE) != 0u`, average 4 bilinear taps at `input.uv + float2(±0.5, ±0.5) * g_pc.invSrcSize` (clamped inside `[0, 1]` by `SLW_SAMPLER_LINEAR_CLAMP`); else single sample at `input.uv`.
- In `shaders/CMakeLists.txt`:
  - Add `world_alphatest_ps` (`world.hlsl`, `DEFINES SLW_ALPHA_TEST_DISCARD=1`), `prop_alphatest_ps` (`prop.hlsl`, `DEFINES SLW_ALPHA_TEST_DISCARD=1`), and `water_1x_ps` (`water.hlsl`, `DEFINES SLW_WATER_DEPTH_1X=1`).
- Also temporarily update `TonemapPushConstants` struct size in `libs/renderer/src/world_renderer.cpp` to 32 bytes (with `flags = 0`, `inv_src_size = {0, 0}`) so the build stays green at the end of Task 4!

- [ ] **Step 3: Compile all shaders and verify build + validation**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_shaders slw-viewer && ctest --preset win-msvc-debug --output-on-failure"
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 640 --height 360 --screenshot $env:TEMP\slw_task4_check.bmp
```
Expected: All `.spv` files including `world_alphatest_ps.spv`, `prop_alphatest_ps.spv`, `water_1x_ps.spv` compile cleanly; 0 Vulkan validation errors.

- [ ] **Step 4: Commit**

```powershell
git add shaders/ libs/renderer/src/world_renderer.cpp
git commit -m "feat(shaders): add 1x alpha-test/water depth variants, directional lighting guard, and supersample tonemap"
```

---

### Task 5: `WorldRenderer` Live Graphics Controls, In-Place MSAA Rebuild, Decoupled Resolution, and Viewer CLI (`libs/renderer`, `tools/viewer`)

**Files:**
- Modify: `libs/renderer/include/slw/renderer/renderer.hpp`
- Modify: `libs/renderer/src/world_renderer.cpp`
- Modify: `libs/renderer/src/renderer_stub.cpp`
- Modify: `tools/viewer/src/main.cpp`

**Interfaces:**
- Consumes: `slw::GraphicsConfig` & `slw::resolve_internal_resolution` (Task 1), `VkDeviceContext::clamp_supported_msaa`, `supports_sampled_depth`, `set_texture_filter` (Task 3), new `.spv` shaders and push constants (Task 4).
- Produces (on `slw::renderer::WorldRenderer`):
  - `[[nodiscard]] VoidResult apply_graphics_config(const GraphicsConfig& cfg);`
  - `[[nodiscard]] const GraphicsConfig& graphics_config() const noexcept;`
  - `[[nodiscard]] rhi::SampleCount effective_sample_count() const noexcept;`
  - `record_frame()` supports `target.width != target_width || target.height != target_height` (internal passes at `(target_width, target_height)`, Tonemap at `(target.width, target.height)` with supersampling flag when `target_width > target.width || target_height > target.height`).

- [ ] **Step 1: Declare `apply_graphics_config` and accessors in `renderer.hpp` (and stub in `renderer_stub.cpp`)**

Include `"slw/core/config.hpp"` in `libs/renderer/include/slw/renderer/renderer.hpp` and declare `apply_graphics_config`, `graphics_config`, and `effective_sample_count`. Add matching stubs in `renderer_stub.cpp`.

- [ ] **Step 2: Refactor MSAA pipeline & target creation in `world_renderer.cpp` for in-place `Count1` / `Count2` / `Count4` switching**

- Retain the loaded SPIR-V bytecode vectors needed for MSAA-dependent pipelines inside `WorldRenderer::Impl` (including `world_alphatest_ps`, `prop_alphatest_ps`, `water_1x_ps`), so `rebuild_msaa_pipelines(rhi::SampleCount samples)` can destroy and recreate ONLY the MSAA-dependent pipelines (using `VkPipelineCache`) without touching `tonemap`, `exposure`, `cluster_*`, or `refl_*` pipelines and without unloading the scene!
  - At `Count1`: alpha-test pipelines bind `world_alphatest_ps` / `prop_alphatest_ps` with `alpha_to_coverage = false`; `water_pipe` binds `water_1x_ps`.
  - At `Count2` / `Count4`: alpha-test pipelines bind `world_ps` / `prop_ps` with `alpha_to_coverage = true`; `water_pipe` binds `water_ps`.
- Update `resize_targets(width, height)` and `recreate_targets()`:
  - At `Count1`:
    - Do NOT allocate `hdr_msaa_tex`.
    - Allocate `hdr_resolve_tex` with `k_texture_usage_color_attachment | k_texture_usage_sampled | k_texture_usage_transfer_src`.
    - Allocate `depth_msaa_tex` at `Count1` with `k_texture_usage_depth_attachment | (sampled_depth ? k_texture_usage_sampled : 0)` and `register_bindless = sampled_depth`; cache `depth_1x_bindless`. Do NOT call `rhi->bind_global_depth_msaa(...)`.
    - Allocate `hdr_refract_tex` (in `ensure_water_targets()`) with `k_texture_usage_transfer_dst` in addition to color/sampled usage.
  - At `Count2` / `Count4`:
    - Allocate `hdr_msaa_tex` and `depth_msaa_tex` at `active_samples`, `register_bindless = false`; call `rhi->bind_global_depth_msaa(depth_msaa_tex)` when `supports_sampled_depth(active_samples)`.
- Update `apply_graphics_config(const GraphicsConfig& cfg)`:
  - If `cfg.texture_filtering != m_impl->graphics.texture_filtering`: call `rhi->wait_idle()` and `rhi->set_texture_filter(to_rhi_filter(cfg.texture_filtering))`.
  - Compute `desired_samples` (`None -> Count1`, `Msaa2x -> Count2`, `Msaa4x -> Count4`) and `effective = rhi->clamp_supported_msaa(desired_samples, m_impl->hdr_format)`. Log warning if clamped.
  - If `effective != m_impl->active_samples`: call `rhi->wait_idle()`, `rebuild_msaa_pipelines(effective)`, save pipeline cache, and recreate targets at current `(target_width, target_height)`.
  - Store `m_impl->graphics = cfg`.

- [ ] **Step 3: Decouple internal resolution `(rw, rh)` from swapchain `(target.width, target.height)` and wire per-frame quality tiers in `record_frame()`**

- Replace the `target.width != m_impl->target_width` check with `m_impl->target_width == 0 || m_impl->target_height == 0`.
- Use `const uint32_t rw = m_impl->target_width; const uint32_t rh = m_impl->target_height;` for:
  - `aspect = float(rw) / float(rh)` (stretching non-native targets cleanly across the swapchain)
  - `fg.viewport_and_sky_scale`, `cluster_build` (`screen_width`, `screen_height`, `last_cluster_width/height`)
  - Pass A, Pass B1, Pass B2, Pass B3 `renderArea`, `scissor`, `viewport`, and 2D skybox dimensions.
- Keep Pass 3 (Tonemap) at `(target.width, target.height)`:
  - Set `tpc.flags = (rw > target.width || rh > target.height) ? 1u : 0u;`
  - Set `tpc.inv_src_size = { 1.0f / float(rw), 1.0f / float(rh) };`.
- Handle `Count1` vs MSAA (`Count2`/`Count4`) attachment setup and Sync2 barriers cleanly in Pass A and Pass B:
  - At `Count1`:
    - Pass A renders directly to `hdr_resolve_tex` (no `resolveMode` / `resolveImageView`), `storeOp = STORE`.
    - When `has_water_draws && water_detail != WaterDetail::Simple`: after Pass A ends, transition `hdr_resolve_tex` (`COLOR_ATTACHMENT_OPTIMAL -> TRANSFER_SRC_OPTIMAL`) and `hdr_refract_tex` (`prev -> TRANSFER_DST_OPTIMAL`), issue `vkCmdCopyImage` (`rw x rh`), then transition `hdr_refract_tex` (`TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL`) and `hdr_resolve_tex` (`TRANSFER_SRC_OPTIMAL -> COLOR_ATTACHMENT_OPTIMAL`) before Pass B1!
    - When `has_water_draws && water_detail == WaterDetail::Simple`: skip refraction copy entirely! Pass B1 renders water directly into `hdr_resolve_tex` with `SLW_MAT_WATER_SIMPLE` (and `depth_att` in `DEPTH_READ_ONLY_OPTIMAL` or `DEPTH_ATTACHMENT_OPTIMAL` without sampling depth).
    - Pass B1/B3 render directly into `hdr_resolve_tex` (`resolveMode = VK_RESOLVE_MODE_NONE`), `storeOp = STORE`.
    - In `draw_water_list`, populate `pc.depth_tex_index = (active_samples == Count1 && can_sample_depth && water_detail != Simple) ? m_impl->depth_1x_bindless : 0u`, and set `SLW_MAT_WATER_SIMPLE` / `SLW_MAT_WATER_NO_SUN_GLINT` flags.
- Implement per-frame quality controls matching Spec Section 5.5 table:
  - **Model Detail:** distance/radius culling on static/dynamic/3D-skybox prop batches during culling (`Low`: static max `1536`, small `r < 24` max `768`, skip 3D skybox props, dynamic max `2560`; `Medium`: static max `3072`, small `r < 16` max `1536`; `High`: uncapped).
  - **Lighting Detail:**
    - `Low` & `Medium`: upload directional lights only (`dirOffset = 0, nonBaked = 0`), skip `cluster_build` & `cluster_cull`, disable auto-exposure compute (`use_auto_exposure = false`).
    - `Low` additionally: strip `k_mat_flag_has_bump | k_mat_flag_has_env_map` on world draws and pass `SLW_MAT_WATER_NO_SUN_GLINT` on water draws.
    - `High`: full clustered forward + bumped lightmaps + envmaps + auto-exposure.
  - **Water Detail:**
    - `Simple`: force `has_planar_refl = false`, skip refraction resolve/copy, pass `SLW_MAT_WATER_SIMPLE`.
    - `ReflectWorld`: run planar reflection pass with world + 3D skybox world + 2D skybox ONLY (skip `refl_prop_*` and `refl_sky3d_prop_*` draws).
    - `ReflectAll`: full planar reflection including all props.
  - **Particle / Effect Detail:**
    - `Low`: skip `env_sprite` billboard collection/draws, force `fg.fog_flags.y = 0; fg.fog_flags.z = 0; fg.sky_fog_flags.y = 0; fg.sky_fog_flags.z = 0;`, skip 3D skybox translucent draws.
    - `Medium`: skip `env_sprite` beyond `2048` units from camera, force `fg.fog_flags.z = 0; fg.sky_fog_flags.z = 0;` (keep blend).
    - `High`: full sprites, radial/blended fog, and 3D skybox translucents.

- [ ] **Step 4: Add graphics CLI flags to `tools/viewer/src/main.cpp`**

Add `--graphics-preset <low|medium|high>`, `--resolution <native|1440p|1080p|900p|720p>`, `--aa <none|2x|4x>`, `--water <simple|world|all>`, `--lighting <low|medium|high>`, `--model <low|medium|high>`, `--particles <low|medium|high>`, `--filter <bilinear|trilinear|aniso4x|aniso8x|aniso16x>`, and `--test-graphics-switch` to `slw-viewer`. Apply via `renderer.apply_graphics_config(gfx)` and `renderer.resize_targets(internal_w, internal_h)` where `[internal_w, internal_h] = resolve_internal_resolution(opt.width, opt.height, gfx.resolution)`. When `--test-graphics-switch` is set, execute an offscreen sequence on the same loaded scene: render `High (4x MSAA, Native)` -> switch in-place to `Low (1x, 720p, Simple, Bilinear)` -> render -> switch in-place to `1x + Reflect All + Low Lighting` -> render -> switch in-place to `Medium (2x MSAA, 900p, Reflect World, Aniso4x)` -> render -> switch in-place to `1440p supersampling + 2x MSAA` -> render, verifying zero errors on every in-place transition.

- [ ] **Step 5: Run Vulkan Validation + Sync Validation across all presets, supersampling, stretching, custom combos, and runtime in-place switching**

Run (in Debug with `VK_LAYER_VALIDATE_SYNC=1`, checking 0 `[ERR]` messages on every run):
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw-viewer && ctest --preset win-msvc-debug --output-on-failure"
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --test-graphics-switch
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --graphics-preset low --screenshot $env:TEMP\slw_bg01_low.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --graphics-preset medium --screenshot $env:TEMP\slw_bg01_med.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --graphics-preset high --screenshot $env:TEMP\slw_bg01_high.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --graphics-preset low --screenshot $env:TEMP\slw_bg02_low.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --graphics-preset medium --screenshot $env:TEMP\slw_bg02_med.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --graphics-preset high --screenshot $env:TEMP\slw_bg02_high.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --aa none --water all --lighting low --screenshot $env:TEMP\slw_bg02_1x_refl_lowlight.bmp
.\build\win-msvc-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --resolution 1440p --aa 2x --screenshot $env:TEMP\slw_bg02_ssaa1440p.bmp
```
Visually inspect the generated BMPs with `read_file` to verify:
- Foliage/fences render cleanly at `1x` (no solid black alpha-test quads).
- Water depth fog & reflections work at `1x` + `Reflect All`, `2x` + `Reflect World` (no props reflected), and `Simple` (cubemap only).
- Hero NPCs/props remain sunlit on `Low` and `Medium` lighting.
- `1440p` supersampling into `1280x720` looks crisp with no cropping or artifacts.

- [ ] **Step 6: Commit**

```powershell
git add libs/renderer/ tools/viewer/
git commit -m "feat(renderer): live graphics presets, in-place MSAA switching, and supersample/stretch resolution"
```

---

### Task 6: Daemon `SetGraphics` IPC Handler & Live Render-Thread Apply (`apps/daemon`)

**Files:**
- Modify: `apps/daemon/src/main.cpp`

**Interfaces:**
- Consumes: `slw::ipc::MsgType::SetGraphics`, `deserialize_set_graphics` (Task 2), `slw::resolve_internal_resolution` (Task 1), `WorldRenderer::apply_graphics_config` (Task 5).
- Produces: live IPC handling for `SetGraphics` and live in-place graphics/resolution application in `run_render_thread()`.

- [ ] **Step 1: Add `MsgType::SetGraphics` handler in `apps/daemon/src/main.cpp`**

Inside `handle_ipc_request`:
- Deserialize `SetGraphicsPayload`; validate with `slw::is_valid_graphics_config(p->graphics)`.
- Under `shared.mutex`, assign `shared.config.graphics = p->graphics`, set `shared.config_reload_pending = true`, snapshot `snap_cfg`.
- If `p->persist`, call `slw::save_config_file(config_path, snap_cfg)`.
- Notify `shared.cv.notify_all()` and return `make_ack("Graphics settings updated")`.

- [ ] **Step 2: Apply `GraphicsConfig` and `resolve_internal_resolution` in `RenderRuntime` and `run_render_thread`**

- Add a small helper `apply_graphics_and_targets(const slw::Config& cfg)`:
  - Calls `rt.renderer.apply_graphics_config(cfg.graphics)` (no-op when AA/filter unchanged; in-place rebuild when changed).
  - Computes `[iw, ih] = slw::resolve_internal_resolution(rt.rhi.swapchain_width(), rt.rhi.swapchain_height(), cfg.graphics.resolution)`.
  - Calls `rt.renderer.resize_targets(iw, ih)` (no-op when unchanged).
- Call this helper in:
  1. `init_gpu_and_scene()` (right after `renderer.initialize(...)`, before `load_scene_into_gpu(...)`).
  2. `do_resize` (after `rhi.resize_swapchain(...)`, so fixed presets stay fixed while `Native` follows the new monitor size).
  3. `do_reload` (applying graphics/resolution live without reloading the map when only graphics changed, and logging the updated preset/resolution).
  4. Per-frame safety check before `begin_frame()` (replacing the hardcoded `rt.renderer.resize_targets(rt.rhi.swapchain_width(), rt.rhi.swapchain_height())` with `resolve_internal_resolution(...)` so it NEVER snaps a `720p`/`1440p` preset back to native!).

- [ ] **Step 3: Build and run daemon smoke check + unit tests**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw-daemon && ctest --preset win-msvc-debug --output-on-failure"
```
Expected: clean build (0 warnings), 100% `ctest` pass.

- [ ] **Step 4: Commit**

```powershell
git add apps/daemon/src/main.cpp
git commit -m "feat(daemon): handle SetGraphics IPC and apply graphics/resolution settings live"
```

---

### Task 7: Source VGUI2 Theme & Dedicated `Graphics` Tab in `slw-ui` (`apps/ui`) + Full Verification

**Files:**
- Modify: `apps/ui/src/main.cpp`

**Interfaces:**
- Consumes: `slw::GraphicsConfig`, `slw::QualityPreset`, `graphics_preset_config`, `detect_graphics_preset`, `resolve_internal_resolution` (Task 1), `MsgType::SetGraphics` / `serialize_set_graphics` (Task 2).
- Produces: Source VGUI2-styled `slw-ui` with dedicated **Graphics** tab (`Maps`, `Display & Performance`, `Graphics`, `Camera`, `Game & Telemetry`).

- [ ] **Step 1: Replace `apply_dark_theme()` with `apply_vgui2_theme()` in `apps/ui/src/main.cpp`**

Implement authentic Half-Life 2 / Source VGUI2 ImGui styling per Spec Section 5.7:
- Sharp corners (`WindowRounding = 0`, `ChildRounding = 0`, `FrameRounding = 0`, `PopupRounding = 0`, `ScrollbarRounding = 0`, `GrabRounding = 0`, `TabRounding = 0`), 1px borders (`FrameBorderSize = 1.0f`, `ChildBorderSize = 1.0f`, `TabBorderSize = 1.0f`, `PopupBorderSize = 1.0f`).
- Olive-charcoal dialog chrome (`#4A5344` / `#3E4637`), darker inset wells (`#2E342A` / `#252A22`), muted borders (`#6E7A66`), classic HL2 amber/gold highlights (`#C4B550`, hover `#D6C35A`), crisp off-white text (`#D8DED3`), muted disabled text (`#8A9484`).
- Update clear color in `wWinMain` to match `ImGuiCol_WindowBg` and adjust initial window dimensions to `780 x 580` so all VGUI2 controls fit cleanly without scrollbars.

- [ ] **Step 2: Add `GraphicsConfig` editor state, `send_apply_graphics()`, and the VGUI2 **Graphics** tab**

- In `UiAppState`:
  - Add `slw::GraphicsConfig edit_graphics{};` synced in `sync_editors_from_config()`.
  - Add `send_apply_graphics()`: serializes `SetGraphicsPayload{ edit_graphics, true }`, sends `MsgType::SetGraphics`, updates `config.graphics = edit_graphics` on `Ack`, and calls `poll_telemetry()`.
  - Add helper to determine active monitor dimensions `(mon_w, mon_h)` from `app.monitors` + `app.monitor_selector` (falling back to primary monitor or `1920x1080` if unavailable).
- In `draw_ui()`:
  - Insert **Graphics** tab right after **Display & Performance**:
    - Top row: `Quality Preset` combo (`Low`, `Medium`, `High`, `Custom`) derived via `detect_graphics_preset(app.edit_graphics)`; selecting `Low`/`Medium`/`High` assigns `app.edit_graphics = graphics_preset_config(chosen)`. Show gold `* Unsaved changes` label when `app.edit_graphics != app.config.graphics`.
    - Bordered VGUI2 child panel **Display & Filtering** with aligned 2-column label/combo rows for **Resolution** (`Native (WxH)`, `1440p (2560x1440)`, `1080p (1920x1080)`, `900p (1600x900)`, `720p (1280x720)`), **Anti-Aliasing** (`None`, `2x MSAA`, `4x MSAA`), and **Texture Filtering** (`Bilinear`, `Trilinear`, `Anisotropic 4x`, `Anisotropic 8x`, `Anisotropic 16x`).
    - Bordered VGUI2 child panel **Detail Levels** with aligned 2-column label/combo rows for **Model Detail**, **Lighting Detail**, **Water Detail** (`Simple Reflections`, `Reflect World`, `Reflect All`), and **Particle / Effect Detail**.
    - Live render target readout computing `[rw, rh] = resolve_internal_resolution(mon_w, mon_h, app.edit_graphics.resolution)` and labeling `(Supersampling)` when `rw > mon_w || rh > mon_h`, `(Stretched)` when `rw != mon_w || rh != mon_h`, or `(Native 1:1)`.
    - Bottom-right VGUI2 action buttons: **Use Defaults** (sets `edit_graphics = graphics_preset_config(QualityPreset::High)`) and **Apply** (calls `app.send_apply_graphics()`).

- [ ] **Step 3: Full Debug + Release build, `ctest`, `slw-ui --self-test`, `slw-package`, and Release benchmark verification**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug && ctest --preset win-msvc-debug --output-on-failure"
.\build\win-msvc-debug\apps\ui\slw-ui.exe --self-test
cmd /c "`"$vcvars`" && cmake --preset win-msvc-release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && cmake --build --preset win-msvc-release && ctest --preset win-msvc-release --output-on-failure"
cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-release --target slw-package"
.\build\win-msvc-release\tools\viewer\slw-viewer.exe --map background02 --width 1920 --height 1080 --graphics-preset high --bench 60
.\build\win-msvc-release\tools\viewer\slw-viewer.exe --map background02 --width 1920 --height 1080 --graphics-preset medium --bench 60
.\build\win-msvc-release\tools\viewer\slw-viewer.exe --map background02 --width 1920 --height 1080 --graphics-preset low --bench 60
```
Verify:
- Debug and Release build with 0 warnings and pass `ctest` 100%.
- `slw-ui.exe --self-test` exits with code 0.
- `portable/.../shaders/` contains `world_alphatest_ps.spv`, `prop_alphatest_ps.spv`, and `water_1x_ps.spv`.
- Release benchmark shows clear GPU/frame-time scaling across `High` -> `Medium` -> `Low`.

- [ ] **Step 4: Commit**

```powershell
git add apps/ui/src/main.cpp
git commit -m "feat(ui): add Source VGUI2 theme and Graphics settings tab"
```
