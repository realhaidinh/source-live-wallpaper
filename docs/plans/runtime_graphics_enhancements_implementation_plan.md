# Runtime Graphics Enhancements Implementation Plan

This task plan retains its original source paths and proposed layouts. For current
file ownership, see the [project structure guide](../project_structure.md#source-ownership);
for milestone status, see the [implementation roadmap](source_live_wallpaper_implementation_plan.md).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add runtime dynamic shadows (local light shadow atlas + sun CSM), froxel volumetric lighting, godrays, optional bloom, and per-map sidecar TOML overrides / derived disk caching to the Source Live Wallpaper Engine without modifying any original HL2 `.bsp` or game assets.

**Architecture:** Extend `slw::core` with a portable per-map override schema (`overrides/<map>.toml`) and `GraphicsConfig` toggles (`Off / Low / High`), keep base `SLWC` scene caches isolated by storing optional enhancement overrides/derived metadata cleanly, extend Vulkan 1.3 RHI Set 0 bindings `15..20` with depth-only shadow-atlas pipelines and 3D storage textures, and layer shadow rendering, clustered froxel scattering + temporal integration, and volumetric/godray compositing into `WorldRenderer` on the single graphics queue using explicit Synchronization2 barriers.

**Tech Stack:** C++23 (`slw_no_exceptions`, `std::expected`, `TOML_EXCEPTIONS=0`, EnTT `ENTT_NOEXCEPTION`), Vulkan 1.3 (Dynamic Rendering, Sync2, Bindless Set 0, `VkPipelineCache`), HLSL compiled to SPIR-V via DXC, `doctest`, `slw-viewer` (`--screenshot`, `--bench`, `VK_LAYER_VALIDATE_SYNC=1`).

**Spec:** User design direction grounded in `docs/specs/source_live_wallpaper_technical_specification.md` and `docs/specs/clustered_forward_and_ecs_specification.md`.

## Global Constraints

- Never modify, copy, or bundle Valve assets (`.bsp`, `.vpk`, `.mdl`, `.vtf`); read-only via `slw::vfs`.
- Follow STL-style `snake_case` naming (`PascalCase` types/enum classes/enumerators, `m_snake_case` private members, `k_snake_case` constants, `UPPER_SNAKE_CASE` macros).
- Non-test targets compile with `slw_no_exceptions` (`_HAS_EXCEPTIONS=0`, `TOML_EXCEPTIONS=0`, `ENTT_NOEXCEPTION`, `/EHs-c-`) and warning-clean under `/W4`.
- Portable libraries (`libs/core`, `libs/vfs`, `libs/formats`, `libs/ecs`, `libs/scene`, `libs/sim`, `libs/ipc`) must contain zero Win32/Vulkan headers.
- Every untrusted file/binary parser uses bounds checks and returns `slw::Result<T>` / `slw::VoidResult` via `slw::make_error`.
- Single graphics queue with explicit Synchronization2 barriers; no async compute queue.
- Keep Set 0 bindings strictly in lockstep between `shaders/common/types.hlsli` and `libs/rhi/vulkan/src/vk_device.cpp`.
- Push constants `<= 128` bytes; `static_assert(sizeof(...))` every GPU struct against its HLSL layout.
- All new effects are opt-in/quality-gated in `GraphicsConfig` so default `< 4 ms` 1080p 4× MSAA performance on AMD Radeon 780M iGPU is preserved when disabled or set to Low.
- `GpuLightData` remains 64 bytes exact (`static_assert(sizeof(GpuLightDataGpu) == 64)`).
- Exclude `SLW_MAT_SKY3D` from main-world shadow maps (different coordinate scale).
- Both `win-msvc-debug` and `win-msvc-release` must build cleanly, pass `ctest` 100%, and produce `0` `[ERR]` messages under `VK_LAYER_VALIDATE_SYNC=1`.

## Review Focus

1. **Double-shadowing baked HL2 lightmaps:** Baked `sun_light` (`light_environment`) and `BspWorldLight` entries already encode static world shadows in the BSP lightmap. Task 4 must draw only dynamic casters (`prop_dynamic`, skinned NPCs, moving brush entities) for baked `sun_light` shadow evaluation onto static world diffuse, reserving full static+dynamic occlusion for non-baked dynamic lights and froxel volumetric scattering.
2. **Malformed or missing per-map override TOML:** Missing `overrides/<map>.toml` must silently use defaults; malformed syntax, `..` traversal in map names, out-of-range numeric values (NaN/inf, negative densities, invalid shadow budget), or unknown light flags must fail safely with `ErrorCode::ConfigError` or clamp cleanly without crashing.
3. **3D skybox / camera-relative scale & teleport resets:** When a camera jumps/teleports (e.g., `LoadMap`, scripted camera cut, or `--camera-override`), temporal froxel reprojection must detect discontinuity and reset history instead of smearing stale light shafts across the screen.
4. **Shadow atlas exhaustion & light churn:** When more lights request shadows than the atlas tile budget allows (e.g., `--stress-lights 512`), Task 4 must deterministically pick the top-N nearest/brightest visible shadow casters and gracefully leave remaining lights unshadowed (`k_invalid_shadow_slot`) with zero out-of-bounds descriptor/array indexing.
5. **Resize, pause, and scene unload/reload lifecycle:** Switching `GraphicsConfig` presets live (`--test-graphics-switch`), resizing targets, or unloading/reloading maps must cleanly destroy/recreate shadow atlas and froxel 3D textures, reset temporal history, update Set 0 descriptors only when GPU-idle, and leak zero Vulkan objects under validation.

---

## File Structure

| File | Responsibility |
| --- | --- |
| `libs/core/include/slw/core/config.hpp`, `libs/core/src/config.cpp` | Add `ShadowQuality` & `VolumetricQuality` to `GraphicsConfig` (plus TOML parse/serialize & presets) |
| `libs/core/include/slw/core/map_override.hpp`, `libs/core/src/map_override.cpp` (new) | Portable per-map visual override profile (`overrides/<map>.toml`): sun override, volumetric density/anisotropy/godray strength, shadow budget/bias, bloom scale, extra runtime lights, deterministic `hash_map_override()` |
| `libs/ecs/include/slw/ecs/components.hpp` | Add `k_light_flag_casts_shadow` (`1u << 3u`) and packed shadow-slot helpers (`k_light_shadow_slot_shift` / mask) keeping `GpuLightData` at 64 bytes |
| `libs/scene/include/slw/scene/scene_cache.hpp`, `libs/scene/src/scene_cache.cpp` | Optional companion sidecar cache metadata helper (`<map>.enh.slwcache`) keyed by VFS mount fingerprint + override hash (no forced bump to base `SLWC` v6 unless `WorldScene` changes) |
| `libs/rhi/interface/include/slw/rhi/types.hpp` | Extend `TextureUsageFlags` (`k_texture_usage_storage`), `TextureDesc` (`depth`, `is_3d`), `SamplerSlot` (`ShadowCompare`), and `GraphicsPipelineDesc` (`depth_bias_*`, allow `color_format = Unknown` for depth-only) |
| `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`, `libs/rhi/vulkan/src/vk_device.cpp` | Implement 3D/storage images, comparison sampler (`g_samplers[4]`), depth-only pipelines with dynamic/static depth bias, and Set 0 bindings `15..20` |
| `shaders/common/types.hlsli` | Add `ShadowSlotData`, `g_samplers[4]`, bindings `15..20`, volumetric/shadow params in `FrameGlobalsData` |
| `shaders/common/clustered.hlsli` | Add `SampleShadowSlotPcf()` and `SampleFroxelVolumetric()`, wire shadow factor into `EvalClusteredWorldDiffuse` & `EvalClusteredPropIrradiance` |
| `shaders/shadow.hlsl` (new) | Depth-only VS/PS shaders for world, static prop, skinned prop, and alpha-test discard |
| `shaders/froxel_inject.hlsl` (new) | Compute pass evaluating `g_clusterGrid` (point/spot including `BspWorldLight` lamps) + `sun_light` CSM shadow + Henyey-Greenstein phase into `g_froxelScatter` |
| `shaders/froxel_integrate.hlsl` (new) | Compute pass performing temporal reprojection + front-to-back Beer-Lambert transmittance integration into `g_froxelIntegrated` |
| `shaders/godray_screen.hlsl` (new) | Low/Medium cheap screen-space radial sun-shaft pass (no CSM required) |
| `shaders/volumetric_composite.hlsl` (new) | Fullscreen HDR composite applying froxel in-scattering/transmittance (and optional radial godrays) before tonemap |
| `shaders/bloom.hlsl` (new) | Optional lightweight dual-filter/kawase HDR bloom downsample + upsample driven by `tonemapParams.w` |
| `shaders/CMakeLists.txt` | Register DXC compilation for new `.hlsl` shaders |
| `libs/renderer/include/slw/renderer/renderer.hpp`, `libs/renderer/src/world_renderer.cpp` | Wire shadow atlas allocator, CSM cascade builder, static/dynamic split tile cache, froxel passes, screen-space godrays, bloom, override profile loading, and GPU timestamp slots |
| `tools/viewer/src/main.cpp` | Add CLI flags (`--shadows`, `--volumetrics`, `--godrays`, `--override-file`, `--bench`) for verification and A/B screenshots |
| `tests/test_core.cpp`, `tests/test_ecs.cpp`, `tests/test_map_override.cpp` (new), `tests/test_scene.cpp` | Unit tests for config presets, TOML override parsing/validation/sanitization, hash determinism, light flag bit-packing, and sidecar cache invalidation |

---

### Task 1: GraphicsConfig & Light Shadow Flag Contracts

**Files:**
- Modify: `libs/core/include/slw/core/config.hpp`
- Modify: `libs/core/src/config.cpp`
- Modify: `libs/ecs/include/slw/ecs/components.hpp`
- Test: `tests/test_core.cpp`, `tests/test_ecs.cpp`

**Interfaces:**
- Produces:
  - `enum class ShadowQuality : uint8_t { Off = 0, Contact = 1, Dynamic = 2, High = 3 };`
  - `enum class VolumetricQuality : uint8_t { Off = 0, ScreenSpace = 1, Froxel = 2 };`
  - Fields on `slw::GraphicsConfig`: `ShadowQuality shadow_quality = ShadowQuality::Off;`, `VolumetricQuality volumetric_quality = VolumetricQuality::Off;`, `bool enable_bloom = false;`
  - `slw::ecs::k_light_flag_casts_shadow = 1u << 3u`
  - `slw::ecs::k_light_shadow_slot_shift = 16u`, `slw::ecs::k_light_shadow_slot_mask = 0xFFu << 16u`, `slw::ecs::k_invalid_shadow_slot = 0xFFu`
  - `uint32_t slw::ecs::pack_light_shadow_slot(uint32_t flags, uint32_t slot) noexcept`
  - `uint32_t slw::ecs::unpack_light_shadow_slot(uint32_t flags) noexcept`

- [ ] **Step 1: Write failing unit tests for new config enums, presets, invalid values, and shadow-slot bit-packing**
  Assert:
  - Default `GraphicsConfig{}` keeps `shadow_quality == Off`, `volumetric_quality == Off`, `enable_bloom == false` (preserving existing `< 4 ms` baseline).
  - `parse_config` accepts `[graphics]` keys `shadows = "off" | "contact" | "dynamic" | "high"`, `volumetrics = "off" | "screen_space" | "froxel"`, `bloom = true/false`, and rejects unknown strings with `ErrorCode::ConfigError`.
  - `serialize_config` round-trips cleanly through `parse_config`.
  - `pack_light_shadow_slot` / `unpack_light_shadow_slot` preserve bits `0..3` and handle slot `0..254` plus `k_invalid_shadow_slot (255)` cleanly.
- [ ] **Step 2: Run tests to verify failure**
  Run debug `ctest` target for config/ecs tests; expect compile failure on missing symbols.
- [ ] **Step 3: Implement the enum fields, preset defaults (`Low/Medium` = Off or Contact/ScreenSpace only if explicitly opted in — keep `High` preset backwards-compatible with existing tests, and verify `detect_graphics_preset` matches), TOML parse/serialize, and `slw::ecs` flag helpers**
  Update `graphics_preset_config` and `is_valid_graphics_config` accordingly.
- [ ] **Step 4: Build and run `ctest` (debug)**
  Verify 100% pass with zero `/W4` warnings.

---

### Task 2: Per-Map Override Sidecar TOML & Derived Cache Helper

**Files:**
- Create: `libs/core/include/slw/core/map_override.hpp`
- Create: `libs/core/src/map_override.cpp`
- Modify: `libs/core/CMakeLists.txt`
- Modify: `libs/scene/include/slw/scene/scene_cache.hpp`
- Modify: `libs/scene/src/scene_cache.cpp`
- Test: `tests/test_map_override.cpp` (registered in `tests/CMakeLists.txt`)

**Interfaces:**
- Produces:
  - `struct ExtraLightOverride`: `LightKind kind`, `glm::vec3 origin`, `glm::vec3 direction`, `glm::vec3 color_srgb`, `float intensity`, `float radius`, `float inner_cone_deg`, `float outer_cone_deg`, `bool casts_shadow`.
  - `struct MapVisualOverride`:
    - `std::optional<glm::vec3> sun_dir_to_sun;`, `std::optional<glm::vec3> sun_color_srgb;`, `std::optional<float> sun_intensity;`
    - `float volumetric_density = 0.00045f;` (clamped `[0, 0.05]`)
    - `float volumetric_anisotropy = 0.55f;` (clamped `[-0.95, 0.95]`)
    - `float volumetric_max_distance = 4096.0f;` (clamped `[128, 32768]`)
    - `float godray_strength = 0.6f;` (clamped `[0, 4]`)
    - `float shadow_bias = 0.0012f;` (clamped `[0, 0.05]`)
    - `uint32_t max_shadow_lights = 6u;` (clamped `[0, 16]`)
    - `float csm_max_distance = 3072.0f;` (clamped `[256, 16384]`)
    - `bool enable_static_light_volumetrics = true;`
    - `std::optional<float> bloom_scale;` (clamped `[0, 2]`)
    - `std::vector<ExtraLightOverride> extra_lights;` (capped at 64 entries)
  - `[[nodiscard]] std::filesystem::path map_override_path(const std::filesystem::path& overrides_dir, std::string_view map_name);` (sanitizes via `strip_map_path_to_stem`, rejects `..` / path separators)
  - `[[nodiscard]] Result<MapVisualOverride> parse_map_override(std::string_view toml_text);`
  - `[[nodiscard]] Result<std::optional<MapVisualOverride>> load_map_override_file(const std::filesystem::path& path);` (`std::nullopt` if missing, `Error` if unreadable/invalid)
  - `[[nodiscard]] uint64_t hash_map_override(const MapVisualOverride& ov) noexcept;` (FNV-1a 64-bit via `slw::util::fnv1a_64_*`)
  - Sidecar cache path helper in `slw::scene`: `enhancement_cache_path_for_map(cache_dir, map_name)` returning `<stem>.enh.slwcache`, plus clearing `*.enh.slwcache` in `clear_disk_cache()`.

- [ ] **Step 1: Write failing tests in `tests/test_map_override.cpp`**
  Cover:
  - Missing override file returns `std::nullopt` (no error).
  - Path sanitization strips `maps/background01.bsp` → `background01.toml` and rejects `../evil` safely.
  - Valid TOML with `[volumetrics]`, `[shadows]`, `[sun]`, `[bloom]`, and `[[extra_lights]]` parses exact values and produces stable `hash_map_override`.
  - Malformed TOML, NaN/inf floats, `max_shadow_lights > 16`, or `> 64` extra lights return `ErrorCode::ConfigError`.
  - Modifying any field changes `hash_map_override`.
  - `clear_disk_cache()` removes `.enh.slwcache` files alongside `.slwcache` and `pipeline_cache.bin`.
- [ ] **Step 2: Run tests to verify failure**
- [ ] **Step 3: Implement `map_override.hpp/.cpp` and `scene_cache` companion path/cleanup helpers**
  Keep `k_scene_cache_version` unchanged (`6u`) so existing `.slwcache` files remain valid.
- [ ] **Step 4: Build and run `ctest` (debug)**
  Verify 100% pass.

---

### Task 3: Vulkan 1.3 RHI Extensions & Shared Set 0 Bindings (`15..20`)

**Files:**
- Modify: `libs/rhi/interface/include/slw/rhi/types.hpp`
- Modify: `libs/rhi/vulkan/include/slw/rhi/vulkan/vk_device.hpp`
- Modify: `libs/rhi/vulkan/src/vk_device.cpp`
- Modify: `shaders/common/types.hlsli`

**Interfaces:**
- Produces:
  - `k_texture_usage_storage = 1u << 5u` in `TextureUsageFlags`
  - `uint32_t depth = 1;` and `bool is_3d = false;` in `TextureDesc` (uses `VK_IMAGE_TYPE_3D` + `VK_IMAGE_VIEW_TYPE_3D`)
  - `SamplerSlot::ShadowCompare = 3` (`VK_FILTER_LINEAR`, `compareEnable = VK_TRUE`, `compareOp = VK_COMPARE_OP_LESS_OR_EQUAL`, `VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER`, white border) — grows `g_samplers[3]` → `g_samplers[4]`
  - `GraphicsPipelineDesc` depth-only support when `color_format == TextureFormat::Unknown && depth_format != TextureFormat::Unknown`, plus `bool depth_bias_enable = false; float depth_bias_constant = 0.0f; float depth_bias_slope = 0.0f;`
  - Set 0 bindings (in lockstep across `types.hlsli` and `vk_device.cpp`, total `21` bindings):
    - `binding 15`: `StructuredBuffer<ShadowSlotData> g_shadowSlots` (`STORAGE_BUFFER`, `VERTEX | FRAGMENT | COMPUTE`)
    - `binding 16`: `Texture2D<float> g_shadowAtlas` (`SAMPLED_IMAGE`, `FRAGMENT | COMPUTE`)
    - `binding 17`: `RWTexture3D<float4> g_froxelScatterRW` (`STORAGE_IMAGE`, `COMPUTE`)
    - `binding 18`: `RWTexture3D<float4> g_froxelIntegratedRW` (`STORAGE_IMAGE`, `COMPUTE`)
    - `binding 19`: `Texture3D<float4> g_froxelIntegratedSampled` (`SAMPLED_IMAGE`, `FRAGMENT | COMPUTE`)
    - `binding 20`: `Texture3D<float4> g_froxelHistorySampled` (`SAMPLED_IMAGE`, `COMPUTE`)
  - `VkDeviceContext` helpers (GPU-idle callers, matching `bind_global_depth_msaa`):
    - `void bind_global_shadow_resources(BufferHandle slots_buf, TextureHandle atlas_tex);`
    - `void bind_global_froxel_textures(TextureHandle scatter, TextureHandle integrated_rw, TextureHandle integrated_sampled, TextureHandle history_sampled);`
    - `VkImageView get_vk_texture_view(TextureHandle handle) const noexcept;` (for storage/atlas attachments)

- [ ] **Step 1: Update `types.hpp` and `vk_device.hpp/.cpp`**
  - Add 3D texture creation (`VK_IMAGE_TYPE_3D`, `VK_IMAGE_VIEW_TYPE_3D`, `VK_IMAGE_USAGE_STORAGE_BIT`), storage image descriptor write helper, 4th comparison sampler, depth-only `VkPipelineRenderingCreateInfo` (`colorAttachmentCount = 0`), depth bias rasterization state, and Set 0 bindings `15..20`.
  - Ensure `shutdown()` resets all new handles cleanly and `create_descriptor_pool` allocates sufficient `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` & `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE` counts.
- [ ] **Step 2: Update `shaders/common/types.hlsli` in lockstep**
  - Add `SLW_SAMPLER_SHADOW_COMPARE = 3u`, `g_samplers[4]`, `ShadowSlotData` (96 bytes exact: `float4x4 lightViewProj`, `float4 uvRect`, `float4 params` `[bias, normalOffset, texelSize, flags]`), and bindings `15..20`.
  - Extend `FrameGlobalsData` (keep 16-byte aligned and update matching C++ `FrameGlobalsGpu` + `static_assert` in `world_renderer.cpp`) with:
    - `float4 volumetricParams` (`x=density, y=anisotropy, z=maxDist, w=godrayStrength`)
    - `uint4 shadowAndVolMeta` (`x=sunCascadeCount, y=sunCascadeSlotOffset, z=volQualityMode, w=resetFroxelHistory`)
    - `float4 csmSplits` (`x=split0, y=split1, z=split2, w=maxDist`)
    - `float4x4 prevViewProj` (for temporal froxel reprojection)
    - `float4 screenGodrayParams` (`xy=sunScreenUV, z=sunInFront01, w=intensity`)
- [ ] **Step 3: Build `win-msvc-debug` and verify existing shaders still compile & `slw-viewer --screenshot` on `background01` passes `VK_LAYER_VALIDATE_SYNC=1` with 0 errors**

---

### Task 4: Dynamic Shadow Atlas & Sun CSM Pass

**Files:**
- Create: `shaders/shadow.hlsl`
- Modify: `shaders/CMakeLists.txt`
- Modify: `shaders/common/clustered.hlsli`
- Modify: `shaders/world.hlsl`, `shaders/prop.hlsl`
- Modify: `libs/renderer/src/world_renderer.cpp`
- Modify: `tools/viewer/src/main.cpp`

**Interfaces:**
- Consumes: `ShadowQuality`, `MapVisualOverride`, `k_light_flag_casts_shadow` / `pack_light_shadow_slot`, RHI bindings `15..16` & depth-only pipelines.
- Produces:
  - Depth-only SPIR-V shaders: `shadow_world_vs`, `shadow_prop_vs`, `shadow_prop_skinned_vs`, `shadow_alphatest_ps` (reuses `BaseInstance` `WorldDrawData`/`PropDrawData` for alpha-test discard).
  - Shadow atlas allocator in `WorldRenderer` (e.g., `2048×2048` `D32_SFLOAT` for `Dynamic`, `4096×4096` for `High`):
    - **Sun CSM:** 2 cascades (`Dynamic`) or 3 cascades (`High`) fitted to camera frustum slices up to `csm_max_distance` with texel-snapped orthographic projection to prevent shimmering.
    - **Local lights:** Top-N (`min(max_shadow_lights, atlas_capacity)`) nearest/brightest enabled visible non-baked spot/point lights (`1` tile per spot, `2` dual-paraboloid or `6` faces per point—start with spot `1`-tile perspective + point optional `6`-tile cubemap slot layout in v1).
  - **Static/dynamic split & double-shadowing rule:**
    - For **non-baked dynamic lights**, draw both static world + dynamic casters into the shadow tile (stopping light bleed through walls).
    - For **baked `sun_light`**, render:
      1. *Full static+dynamic* cascade(s) **or** a static-cached base tile + dynamic casters for **froxel volumetric occlusion** (so buildings block godrays), and
      2. Track `SLW_SHADOW_FLAG_DYNAMIC_ONLY` / skip static-world diffuse darkening so baked lightmaps are **never double-shadowed**; apply sun CSM cleanly to dynamic props/NPCs, specular/rim, and volumetric shafts.
  - **Static tile caching:** When a stationary shadow-casting light hasn't moved and no dynamic caster invalidates its static layer, blit/copy its cached static tile instead of re-drawing static world triangles.
  - `SampleShadowSlotPcf(uint slotIdx, float3 worldPos, float3 N)` in `shaders/common/clustered.hlsli` (4-tap rotated PCF via `g_samplers[SLW_SAMPLER_SHADOW_COMPARE]`).
  - `ShadowQuality::Contact` fallback: lightweight screen-space depth raymarch (or projected NPC shadow decal) when atlas pass is disabled.
  - CLI flags in `slw-viewer`: `--shadows off|contact|dynamic|high`.

- [ ] **Step 1: Add `shadow.hlsl` and register in `shaders/CMakeLists.txt`**
  Push constant `ShadowPushConstants` = `float4x4 lightViewProj` (64 bytes, `<= 128`). Exclude `SLW_MAT_SKY3D`.
- [ ] **Step 2: Create depth-only pipelines & lazy shadow atlas / slot SSBO allocation in `world_renderer.cpp`**
  Allocate only when `shadow_quality >= ShadowQuality::Dynamic` (zero VRAM cost when `Off`).
- [ ] **Step 3: Implement deterministic shadow-slot selection, CSM texel-snapping, dynamic-caster vs static+dynamic pass recording, and Sync2 barriers before Pass A/B**
  When `extra_lights` exist in `MapVisualOverride`, inject them into the GPU light buffer with `SLW_LIGHT_FLAG_DYNAMIC` (non-baked) and optional `k_light_flag_casts_shadow`.
- [ ] **Step 4: Wire `SampleShadowSlotPcf` into `EvalClusteredWorldDiffuse` and `EvalClusteredPropIrradiance` (and contact-shadow fallback in `prop.hlsl` for `Contact`)**
  Guard `slotIdx < k_max_shadow_slots` and `slotIdx != k_invalid_shadow_slot`.
- [ ] **Step 5: Verify**
  - Build Debug + Release & run `ctest`.
  - Run `VK_LAYER_VALIDATE_SYNC=1` `slw-viewer --map background01 --shadows dynamic --screenshot bg01_shadow.bmp` and `--shadows high --screenshot bg01_shadow_hi.bmp` and inspect images (no acne, no double-shadowed walls, NPCs/props grounded).
  - Run `--stress-lights 256 --shadows dynamic` to verify deterministic top-N tile capping with 0 validation errors.

---

### Task 5: Froxel Volumetric Lighting & Physically Grounded Godrays

**Files:**
- Create: `shaders/froxel_inject.hlsl`
- Create: `shaders/froxel_integrate.hlsl`
- Create: `shaders/godray_screen.hlsl`
- Create: `shaders/volumetric_composite.hlsl`
- Modify: `shaders/CMakeLists.txt`
- Modify: `libs/renderer/src/world_renderer.cpp`
- Modify: `tools/viewer/src/main.cpp`

**Interfaces:**
- Consumes: `g_clusterGrid`, `g_clusterIndices`, `g_lights` (including `BspWorldLight` static lights when `enable_static_light_volumetrics == true`), `g_shadowSlots`, `g_shadowAtlas`, `FrameGlobalsData` (`volumetricParams`, `prevViewProj`, `screenGodrayParams`).
- Produces:
  - Lazy 3D froxel targets (`160×90×64`, `RGBA16F`, `is_3d = true`, `k_texture_usage_storage | k_texture_usage_sampled`): `froxel_scatter_tex`, `froxel_integrated_a`, `froxel_integrated_b` (ping-pong history).
  - `froxel_inject_cs`: maps froxel `(x, y, z)` to `GetClusterIndex` (log-Z matched), adds blue-noise/IGN jitter along ray, accumulates point/spot in-scattering from `g_clusterGrid` (with optional shadow atlas lookup) + `sun_light` CSM-shadowed Henyey-Greenstein scattering into `g_froxelScatterRW` (or `Texture3D` read via a matching `g_froxelScatterSampled` / merged single-pass column march in `froxel_integrate` — prefer merging inject+temporal or adding `g_froxelScatterSampled` if keeping two compute passes separate so `froxel_integrate` never reads a `STORAGE_IMAGE` without `read-only` qualifiers).
  - `froxel_integrate_cs`: blends temporally with `g_froxelHistorySampled` using `prevViewProj` (skipping blend when `resetFroxelHistory == 1` or reprojected UV is out of bounds) and accumulates transmittance (`exp(-sigma_t * stepLen)`) + in-scattering front-to-back per `(x, y)` column into `g_froxelIntegratedRW`.
  - `volumetric_composite_ps`: fullscreen blend over resolved 1× HDR target before `tonemap.hlsl`, sampling `g_froxelIntegratedSampled` depth-aware using 1× depth, and optionally adding `godray_screen_ps` for `VolumetricQuality::ScreenSpace` (cheap Low/Medium fallback without CSM).
  - CLI flags in `slw-viewer`: `--volumetrics off|screen_space|froxel`.

- [ ] **Step 1: Add the 4 HLSL shaders and register in `shaders/CMakeLists.txt`**
  Verify every compute/PS shader compiles cleanly with DXC and matches bindings `15..20`.
- [ ] **Step 2: Create lazy froxel 3D textures, ping-pong swap logic, history-reset detection (camera jump / resize / map load / preset switch), and compute/composite pipelines in `world_renderer.cpp`**
- [ ] **Step 3: Record `froxel_inject` → Sync2 barrier → `froxel_integrate` → Sync2 barrier → `volumetric_composite` right before `exposure`/`tonemap`**
  Note: ensure `cluster_cull` runs even when `static_lights` only exist if `volumetrics == Froxel && enable_static_light_volumetrics`.
- [ ] **Step 4: Add `ScreenSpace` radial godray pass using projected `sun_dir` and 1× depth masking**
- [ ] **Step 5: Verify**
  - Build Debug + Release & run `ctest`.
  - Run `VK_LAYER_VALIDATE_SYNC=1` screenshots on `background01` (`--volumetrics froxel --shadows dynamic`) and `background03` (night streetlamps with `static_lights` glow cones), plus `--volumetrics screen_space`.
  - Test camera jump / `--test-graphics-switch` to confirm clean history reset and zero leaked Vulkan resources.

---

### Task 6: Optional Lightweight HDR Bloom & Daemon / Viewer Wiring

**Files:**
- Create: `shaders/bloom.hlsl`
- Modify: `shaders/CMakeLists.txt`
- Modify: `shaders/tonemap.hlsl`
- Modify: `libs/renderer/include/slw/renderer/renderer.hpp`
- Modify: `libs/renderer/src/world_renderer.cpp`
- Modify: `apps/daemon/src/main.cpp`
- Modify: `tools/viewer/src/main.cpp`

**Interfaces:**
- Consumes: `MapVisualOverride`, `GraphicsConfig::enable_bloom`, `tonemapParams.w`.
- Produces:
  - 4–5 mip Kawase/dual-filter bloom chain (`B10G11R11Float` or `RGBA16F`, lazy-allocated only when `enable_bloom == true`) composited in `tonemap.hlsl` (or additive pass right before tonemap).
  - `WorldRenderer::set_map_override(std::optional<MapVisualOverride>)` (applied cleanly on map load and hot-reload).
  - `slw-daemon` loads `<config_dir>/overrides/<map>.toml` (or `<exe_dir>/overrides/<map>.toml`) automatically on map load without touching HL2 files.
  - `slw-viewer` CLI flag `--override-file <path>` and `--bloom`.

- [ ] **Step 1: Add `bloom.hlsl` (threshold downsample + tent upsample) and register in `shaders/CMakeLists.txt`**
- [ ] **Step 2: Wire lazy bloom chain in `world_renderer.cpp` + `tonemap.hlsl` using `tonemapParams.w`**
- [ ] **Step 3: Wire `set_map_override` into `WorldRenderer`, `slw-daemon`, and `slw-viewer`**
- [ ] **Step 4: Final verification & benchmark pass**
  - Configure & build both `win-msvc-debug` and `win-msvc-release`, run `ctest` (100% pass).
  - Run `VK_LAYER_VALIDATE_SYNC=1` screenshot suite on `background01`, `background02`, `background03` (`0` `[ERR]` messages).
  - Run Release 1080p `--bench 60` comparing:
    - Baseline (`--shadows off --volumetrics off`) — confirm no regression (`~2.5 ms` on `background01`).
    - Screen-space (`--shadows contact --volumetrics screen_space`).
    - Full (`--shadows dynamic --volumetrics froxel --bloom`).
  - Document measured timings and update `docs/plans/source_live_wallpaper_implementation_plan.md` if merging as a milestone.
