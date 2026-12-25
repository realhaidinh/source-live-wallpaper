# Source-Style Graphics Settings in `slw-ui` — Design Document

**Date:** 2026-12-25  
**Scope:** `libs/core`, `libs/ipc`, `libs/rhi`, `shaders`, `libs/renderer`, `apps/daemon`, `apps/ui`, `tools/viewer`, `tests`

---

## 1. Intent & Why

Users running Source Live Wallpaper on integrated GPUs, laptops, or high-resolution (1440p/4K) monitors currently have no way to trade visual fidelity for lower GPU load—`slw-ui` only exposes target monitor, 30/60 FPS cap, and exposure. The Vulkan renderer is hardcoded to native swapchain resolution, 4x MSAA, 8x anisotropic filtering, full planar water reflections, and full clustered dynamic lighting.

This design adds a classic **Half-Life 2 / Source Engine–style Graphics settings panel** in `slw-ui`, persisted in `slw.toml`, transmitted over Named Pipe IPC to `slw-daemon`, and applied live inside `WorldRenderer` without reloading the active map or resetting simulation state.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Provide familiar Source-style quality presets (**Low**, **Medium**, **High**, **Custom**) and individual dropdowns in a dedicated **Graphics** tab in `slw-ui`, styled after Source Engine's **VGUI2** Options dialog:
  - **Resolution** (`Native`, `1440p` / `2560x1440`, `1080p` / `1920x1080`, `900p` / `1600x900`, `720p` / `1280x720`) — supports both **supersampling** when the target exceeds display resolution and **stretching** across the display surface when aspect ratios or dimensions differ.
  - **Anti-Aliasing** (`None`, `2x MSAA`, `4x MSAA`)
  - **Texture Filtering** (`Bilinear`, `Trilinear`, `Anisotropic 4x`, `Anisotropic 8x`, `Anisotropic 16x`)
  - **Model Detail** (`Low`, `Medium`, `High`)
  - **Lighting Detail** (`Low`, `Medium`, `High`)
  - **Water Detail** (`Simple Reflections`, `Reflect World`, `Reflect All`)
  - **Particle / Effect Detail** (`Low`, `Medium`, `High`)
- Apply every setting cleanly **without reloading the map** or disturbing running NPC/entity simulation.
- Keep **High** identical to today's default visual output so existing `slw.toml` files remain 100% backward-compatible with zero visual regression.
- Pass Vulkan Validation + Synchronization Validation (`VK_LAYER_VALIDATE_SYNC=1`) with **0 errors** across all combinations, including `None (1x)` MSAA, `2x MSAA`, `4x MSAA`, `Simple` water, and non-native internal resolutions.

### Non-Goals
- **Multi-LOD MDL parsing:** `libs/formats/src/mdl.cpp` continues loading LOD 0 only; **Model Detail** trades GPU/CPU work via prop draw/fade distance and small-prop/skybox-prop culling rather than new VVD/VTX LOD loaders.
- **New particle emitter systems:** No `env_steam`, `env_smokestack`, or PCF particle simulation; **Particle / Effect Detail** controls existing `env_sprite` glows/halos, fog complexity, and 3D skybox detail effects.
- **New post-processing passes:** No FXAA, bloom pass, or real-time shadow maps.
- **Scene cache format changes:** `WorldScene` / `SLWC v4` is untouched (`k_scene_cache_version` does not need a bump).

### Anti-Goals
- No mid-frame GPU stalls or `vkDeviceWaitIdle()` inside `record_frame()`.
- No wallpaper blanking or simulation reset when changing graphics settings.
- No silent divergence between the selected preset name and individual dropdowns.

---

## 3. Constraints

- **C++23, no exceptions in runtime (`slw_no_exceptions`), `/W4` warning-free.**
- **Portable core/IPC libraries:** `libs/core` and `libs/ipc` must remain free of Win32 and Vulkan headers.
- **Untrusted IPC/config input:** Every deserialized enum byte in `libs/ipc` and string in `libs/core` must be range-validated; out-of-range values return `ErrorCode::InvalidFormat` / `ErrorCode::ConfigError`.
- **Vulkan 1.3 contracts:**
  - Push constants must stay `<= 128` bytes with `static_assert(sizeof(...))` matching `shaders/common/types.hlsli`.
  - Bindless Set 0 bindings `0..12` stay in lockstep between `shaders/common/types.hlsli` and `libs/rhi/vulkan/src/vk_device.cpp`.
  - A 1x depth image must **never** be bound to `Texture2DMS<float>` (binding 7) under `None (1x)` MSAA; 1x alpha-test pipelines must use explicit `discard` rather than relying on MSAA alpha-to-coverage.

---

## 4. Approaches Considered

### Approach A: Live In-Place Switching + Dedicated Graphics Tab *(Selected)*
- Add `slw::GraphicsConfig` under `[graphics]` in `slw.toml`, a dedicated `MsgType::SetGraphics` IPC request (plus backward-compatible `ConfigData` extension), and a dedicated **Graphics** tab in `slw-ui`.
- Apply Model, Lighting, Water, and Particle/Effect detail per-frame with zero stall; apply Resolution by resizing only internal HDR/depth targets while tonemapping to the native swapchain; apply Texture Filtering by updating `samplers[0]` at GPU idle; apply Anti-Aliasing by rebuilding only MSAA-dependent pipelines (fast via `VkPipelineCache`) and HDR/depth targets in-place, paired with 1x-safe alpha-test and water depth shaders.
- **Tradeoff:** Adds targeted pipeline/target recreation logic inside `WorldRenderer` and 3 lightweight shader variants, in exchange for seamless in-place switching with zero map reload or simulation reset.

### Approach B: Full GPU Re-Init on Anti-Aliasing & Texture Filtering
- Same config, IPC, and UI as Approach A, but delegate AA and Texture Filtering changes to `slw-daemon`'s existing full `init_gpu_and_scene()` teardown/recreate path (reloading from `SLWC v4` disk cache).
- **Tradeoff:** Less pipeline lifecycle code in `WorldRenderer`, but changing AA or filtering blanks the desktop wallpaper and resets NPC positions and entity timers.

### Approach C: Per-Frame Knobs Only (Fixed 4x MSAA & 8x Aniso)
- Leave `WorldRenderer` hardcoded to 4x MSAA and 8x anisotropic filtering, exposing only Resolution, Water, Lighting, Model, and Particle/Effects.
- **Tradeoff:** Smallest code diff, but omits true Source-style `None / 2x / 4x MSAA` and Texture Filtering—two of the highest-impact GPU performance controls on integrated graphics.

**Why Approach A was chosen:** The user selected Approach A because `WorldRenderer` already uses `VkPipelineCache` and runtime `resize_targets()`, making in-place switching clean, fast, and faithful to the Source Engine Video menu experience without interrupting the live wallpaper.

---

## 5. Detailed Design

### 5.1 Configuration & Presets (`libs/core`)

Add to `libs/core/include/slw/core/config.hpp`:

```cpp
enum class QualityPreset : uint8_t { Low = 0, Medium = 1, High = 2, Custom = 3 };
enum class ResolutionTarget : uint8_t { Native = 0, P1440 = 1, P1080 = 2, P900 = 3, P720 = 4 };
enum class AntiAliasingMode : uint8_t { None = 0, Msaa2x = 1, Msaa4x = 2 };
enum class TextureFilterMode : uint8_t { Bilinear = 0, Trilinear = 1, Aniso4x = 2, Aniso8x = 3, Aniso16x = 4 };
enum class QualityLevel : uint8_t { Low = 0, Medium = 1, High = 2 };
enum class WaterDetail : uint8_t { Simple = 0, ReflectWorld = 1, ReflectAll = 2 };

struct GraphicsConfig {
    ResolutionTarget resolution = ResolutionTarget::Native;
    AntiAliasingMode anti_aliasing = AntiAliasingMode::Msaa4x;
    TextureFilterMode texture_filtering = TextureFilterMode::Aniso8x;
    QualityLevel model_detail = QualityLevel::High;
    QualityLevel lighting_detail = QualityLevel::High;
    WaterDetail water_detail = WaterDetail::ReflectAll;
    QualityLevel particle_detail = QualityLevel::High;

    bool operator==(const GraphicsConfig&) const noexcept = default;
};
```

Nest `GraphicsConfig graphics{};` on `slw::Config`.

#### Preset Table *(our call — derived automatically so preset and fields can never desync)*

| Setting | Low | Medium | High *(Default)* |
| :--- | :--- | :--- | :--- |
| Resolution | `720p` | `900p` | `Native` |
| Anti-Aliasing | `None` | `2x MSAA` | `4x MSAA` |
| Texture Filtering | `Bilinear` | `Anisotropic 4x` | `Anisotropic 8x` |
| Model Detail | `Low` | `Medium` | `High` |
| Lighting Detail | `Low` | `Medium` | `High` |
| Water Detail | `Simple Reflections` | `Reflect World` | `Reflect All` |
| Particle / Effect Detail | `Low` | `Medium` | `High` |

Provide pure helpers in `libs/core`:
- `GraphicsConfig graphics_preset_config(QualityPreset preset)` (returns the table entry for Low/Medium/High; defaults to High for Custom).
- `QualityPreset detect_graphics_preset(const GraphicsConfig& g)` (returns `Low`, `Medium`, `High` on exact match, else `Custom`).
- `std::pair<uint32_t, uint32_t> resolve_internal_resolution(uint32_t swapchain_w, uint32_t swapchain_h, ResolutionTarget target)`:
  - `Native` → `{swapchain_w, swapchain_h}`
  - `P1440` → `{2560, 1440}`
  - `P1080` → `{1920, 1080}`
  - `P900` → `{1600, 900}`
  - `P720` → `{1280, 720}`
  - **No capping to swapchain dimensions:** selecting a target taller/wider than the display renders internal HDR/depth targets at the full target resolution (**supersampling** down to the swapchain in the tonemap pass); selecting a lower target renders at the exact preset dimensions and **stretches** to fill the swapchain output. All preset dimensions are even, keeping half-res planar reflection targets exact.

#### TOML Persistence (`libs/core/src/config.cpp`)
Serialized under `[graphics]`:
```toml
[graphics]
resolution = "native"            # native | 1440p | 1080p | 900p | 720p
anti_aliasing = "msaa4x"         # none | msaa2x | msaa4x
texture_filtering = "aniso8x"    # bilinear | trilinear | aniso4x | aniso8x | aniso16x
model_detail = "high"            # low | medium | high
lighting_detail = "high"         # low | medium | high
water_detail = "reflect_all"     # simple | reflect_world | reflect_all
particle_detail = "high"         # low | medium | high
```
Missing `[graphics]` table or missing individual keys fall back to their **High** defaults. Unknown string values fail parsing with `ErrorCode::ConfigError`.

---

### 5.2 IPC Protocol (`libs/ipc`)

- Add `MsgType::SetGraphics = 29` and `struct SetGraphicsPayload { GraphicsConfig graphics{}; bool persist = true; };` with `serialize_set_graphics` / `deserialize_set_graphics`.
- Extend `serialize_config_data` / `deserialize_config_data` by appending the 7 `uint8_t` enum fields after `enable_desktop_click`, using the existing optional trailing-bytes pattern (`if (!r.at_end())`) so older `ConfigData` frames still deserialize with High defaults.
- Validate every deserialized enum byte against its valid maximum (`<= P720`, `<= Msaa4x`, `<= Aniso16x`, `<= High`, `<= ReflectAll`); reject out-of-range values with `ErrorCode::InvalidFormat`.

---

### 5.3 RHI Extensions (`libs/rhi/interface` & `libs/rhi/vulkan`)

1. **2x MSAA support:** Add `SampleCount::Count2 = 2` to `slw::rhi::SampleCount` and map it to `VK_SAMPLE_COUNT_2_BIT` in `to_vk_samples()`.
2. **Hardware capability queries on `VkDeviceContext`:**
   - `SampleCount clamp_supported_msaa(SampleCount requested, TextureFormat color_fmt) const noexcept;` — checks physical device framebuffer color/depth sample count masks and format image properties for `color_fmt` + `D32Float`, returning the highest supported sample count `<= requested` (`Count4` → `Count2` → `Count1`).
   - `bool supports_sampled_depth(SampleCount samples) const noexcept;` — checks `vkGetPhysicalDeviceImageFormatProperties` for `D32_SFLOAT` with `DEPTH_STENCIL_ATTACHMENT | SAMPLED` for the given sample count (generalizing `supports_sampled_msaa_depth()`).
3. **Runtime Texture Filtering update:**
   - Add `VoidResult VkDeviceContext::set_texture_filter(TextureFilterMode mode)` (or an RHI `TextureFilterDesc` struct so RHI doesn't need `config.hpp` if desired):
     - Caller guarantees GPU idle (`wait_idle()`).
     - Creates new `VkSampler` for slot `0` (`SLW_SAMPLER_LINEAR_WRAP_ANISO`):
       - `Bilinear`: `LINEAR / LINEAR`, `MIPMAP_MODE_NEAREST`, `anisotropyEnable = VK_FALSE`.
       - `Trilinear`: `LINEAR / LINEAR`, `MIPMAP_MODE_LINEAR`, `anisotropyEnable = VK_FALSE`.
       - `Aniso4x / 8x / 16x`: `LINEAR / LINEAR`, `MIPMAP_MODE_LINEAR`, `anisotropyEnable = VK_TRUE`, `maxAnisotropy = std::min(level, maxSamplerAnisotropy)`.
     - Writes the new sampler into Set 0 binding 0 element 0 via `vkUpdateDescriptorSets`, then destroys the previous `samplers[0]`.
4. **Descriptor Set Binding 7 safety at 1x MSAA:**
   - Add `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT` to binding 7 (`g_depthMsaa`) in `VkDeviceContext::initialize()` (already using `VkDescriptorSetLayoutBindingFlagsCreateInfo`), so binding 7 does not need a valid MSAA depth image when running in `None (1x)` AA with `water_1x_ps.spv`.

---

### 5.4 Shaders (`shaders/`)

1. **`shaders/world.hlsl` & `shaders/prop.hlsl`:**
   - Change `#ifdef SLW_PLANAR_CLIP` around the alpha-test `if (outAlpha < g_pc.alphaTestRef) discard;` check to `#if defined(SLW_PLANAR_CLIP) || defined(SLW_ALPHA_TEST_DISCARD)`.
   - Compile two new SPIR-V variants in `shaders/CMakeLists.txt`: `world_alphatest_ps` (`DEFINES SLW_ALPHA_TEST_DISCARD=1`) and `prop_alphatest_ps` (`DEFINES SLW_ALPHA_TEST_DISCARD=1`).
   - Main `world_ps` and `prop_ps` remain discard-free so hardware Early-Z/HiZ is preserved on opaque passes at every MSAA level.
2. **`shaders/common/types.hlsli`, `shaders/common/clustered.hlsli`, & `shaders/water.hlsl`:**
   - Rename `WaterPushConstants::_pad` (bytes 104..107) to `uint depthTexIndex;` (keeps `sizeof(WaterPushConstants) == 112`).
   - Add two draw flags in `types.hlsli`:
     - `static const uint SLW_MAT_WATER_SIMPLE = 1u << 23u;`
     - `static const uint SLW_MAT_WATER_NO_SUN_GLINT = 1u << 24u;`
   - In `shaders/common/clustered.hlsli` (`EvalClusteredPropIrradiance`): guard the `g_clusterGrid[clusterIdx]` lookup loop with `if (dirOffset > 0u)`. When `Lighting Detail` is `Low` or `Medium`, the renderer uploads **only directional lights** with `lightCountsAndFlags = { dirCount, dirCount, /*dirOffset=*/0u, /*nonBakedPointSpotCount=*/0u }` and skips `cluster_build`/`cluster_cull` compute dispatches entirely—so hero NPCs and props retain directional sun/skylight without reading uninitialized or stale cluster grid entries *(our call)*.
   - In `shaders/water.hlsl`:
     - Under `#ifdef SLW_WATER_DEPTH_1X`, read 1x depth via `g_textures[g_pc.depthTexIndex].Load(int3(px, 0)).r` instead of `g_depthMsaa.Load(px, 0)` (and omit `g_depthMsaa` reference when `SLW_WATER_DEPTH_1X` is defined so `water_1x_ps.spv` has zero reference to binding 7).
     - When `(g_pc.drawFlags & SLW_MAT_WATER_SIMPLE) != 0u`, skip sampling `refractTexIndex` and depth; set `refractCol = fogColor * refractTint`, still using wave normals + Fresnel + cubemap reflection.
     - Guard the water GGX sun specular lobe with `(g_pc.drawFlags & SLW_MAT_WATER_NO_SUN_GLINT) == 0u` rather than zeroing `g_frame.sunDirAndIntensity.w`, so directional sunlight on 3D-skybox and planar-reflected props remains intact in custom combinations such as `Lighting = Low` + `Water = Reflect World` *(our call)*.
   - Compile `water_1x_ps` in `shaders/CMakeLists.txt` with `DEFINES SLW_WATER_DEPTH_1X=1`.
3. **`shaders/tonemap.hlsl` & `shaders/common/types.hlsli`:**
   - Extend `TonemapPushConstants` (currently 16 bytes, well under the 128-byte cap) with `float2 invSrcSize` (32 bytes total, `static_assert(sizeof(TonemapPushConstants) == 32)`).
   - When the internal HDR render target is larger than the swapchain output (`supersample` flag or `invSrcSize` nonzero), `tonemap.hlsl` performs a clean 4-tap rotated-grid/box supersample filter (`uv ± 0.5 * invSrcSize` bilinear taps = 4x4 effective footprint) before ACES filmic tonemapping, giving crisp anti-aliased downsampling for supersampled presets (e.g., `1440p` on `1080p`/`720p`); for native or lower-than-native stretched targets, it samples once with `SLW_SAMPLER_LINEAR_CLAMP` to stretch cleanly across the full swapchain viewport.
4. Verify `slw-package` copies all compiled `.spv` files (including the 3 new variants) into `portable/shaders/`.

---

### 5.5 Renderer (`libs/renderer`)

#### New API on `WorldRenderer`
- `VoidResult apply_graphics_config(const GraphicsConfig& cfg);`
  - **Texture filtering change:** calls `rhi->wait_idle()` and `rhi->set_texture_filter(cfg.texture_filtering)`.
  - **Anti-aliasing change:** resolves `SampleCount desired` → `effective = rhi->clamp_supported_msaa(desired, hdr_format)`. If `effective != m_impl->active_samples`:
    - Calls `rhi->wait_idle()`.
    - Rebuilds only the MSAA-dependent pipelines (world/prop/skinned-prop opaque/alpha-test/translucent/additive, skybox, water, water depth-only, sprites) from retained SPIR-V bytecode using `VkPipelineCache`.
      - At `Count1`: alpha-test pipelines use `world_alphatest_ps` / `prop_alphatest_ps` with `alpha_to_coverage = false`; water uses `water_1x_ps`.
      - At `Count2` / `Count4`: alpha-test pipelines use `world_ps` / `prop_ps` with `alpha_to_coverage = true`; water uses `water_ps`.
    - Recreates render targets at `(target_width, target_height)` for `effective`:
      - At `Count1`: **skip allocating `hdr_msaa_tex`**; Pass A & Pass B render directly into `hdr_resolve_tex` (no MSAA resolve op). Allocate 1x `depth_tex` with `register_bindless = true` when `supports_sampled_depth(Count1)` and store `depth_1x_bindless`. Do **not** bind it to binding 7.
      - At `Count2` / `Count4`: allocate `hdr_msaa_tex` + `depth_msaa_tex` at `effective`, resolve into `hdr_resolve_tex`, bind `depth_msaa_tex` to binding 7.
    - Note for Pass B water refraction at `Count1`: when `WaterDetail != Simple` and water is visible, Pass A renders into `hdr_resolve_tex` and we copy `hdr_resolve_tex` → `hdr_refract_tex` via `vkCmdCopyImage` (just as MSAA resolves into `hdr_refract_tex`), with exact Sync2 barriers so `hdr_refract_tex` stays read-only while Pass B renders water back into `hdr_resolve_tex`. (Both `hdr_resolve_tex` and `hdr_refract_tex` add `k_texture_usage_transfer_src` / `k_texture_usage_transfer_dst` respectively when needed.)
  - Updates `m_impl->graphics = cfg`.

#### Decoupled Internal Resolution vs. Swapchain Target (Supersampling & Stretching)
- Remove the `target.width != m_impl->target_width` error in `record_frame()`; instead require `m_impl->target_width > 0 && m_impl->target_height > 0`.
- Internal passes (cluster build/cull, `fg.viewport_and_sky_scale`, Pass A, Pass B1/B2/B3) render at `(m_impl->target_width, m_impl->target_height)`.
- Projection `aspect` uses the internal target aspect `float(m_impl->target_width) / float(m_impl->target_height)` so non-native targets stretch cleanly across the swapchain viewport (matching Source Engine stretched fullscreen behavior) while native targets use exact display aspect.
- Final Tonemap pass renders to `(target.width, target.height)`, using the 4-tap supersample filter when `m_impl->target_width > target.width || m_impl->target_height > target.height` and linear stretch sampling otherwise.

#### Per-Frame Quality Mapping

| Setting | Low / Simple | Medium / Reflect World | High / Reflect All |
| :--- | :--- | :--- | :--- |
| **Model Detail** | Cull static props beyond `1536` units (small props `r < 24` beyond `768`), skip 3D skybox props; keep dynamic/NPC props up to `2560` units | Cull static props beyond `3072` units (small props `r < 16` beyond `1536`); keep 3D skybox & dynamic props | Full prop draw distance (current behavior) |
| **Lighting Detail** | Upload directional lights only (`dirOffset = 0, nonBaked = 0`), skip `cluster_build`/`cluster_cull`, strip `SLW_MAT_HAS_BUMP` & `SLW_MAT_HAS_ENVMAP` on world draws, skip auto-exposure compute (manual exposure), pass `SLW_MAT_WATER_NO_SUN_GLINT` on water | Upload directional lights only (`dirOffset = 0, nonBaked = 0`), skip `cluster_build`/`cluster_cull` and auto-exposure compute; keep bump maps, cubemap reflections, and water sun glint | Full clustered dynamic + baked point/spot lights, directional lights, bumped lightmaps, envmaps, sun glint, auto-exposure |
| **Water Detail** | `Simple`: skip planar reflection pass & refraction copy; pass `SLW_MAT_WATER_SIMPLE` (cubemap reflection + water fog tint + animated waves) | `ReflectWorld`: half-res planar reflection of **world + 3D/2D skybox only** (skip static/dynamic/skinned props in reflection pass) + full refraction & depth fog | `ReflectAll`: half-res planar reflection of world + all props + skybox + full refraction & depth fog |
| **Particle / Effect Detail** | Skip `env_sprite` billboard draws; simplify fog (disable directional blend & radial distance); skip 3D skybox translucent/additive draws | Draw `env_sprite` billboards within `2048` units; linear Z fog (radial off, blend on) | All `env_sprite` billboards at full range + radial/blended fog + full 3D skybox |

*(Exact distance thresholds in Model/Particle Detail are marked as builder-tunable constants so they can be verified visually on `background01`–`background07`.)*

---

### 5.6 Daemon Integration (`apps/daemon/src/main.cpp`)

- Add `MsgType::SetGraphics` IPC handler:
  - Deserialize and validate `SetGraphicsPayload`.
  - Under `shared.mutex`, update `shared.config.graphics`, set `shared.config_reload_pending = true`, snapshot config.
  - Persist `slw.toml` if `persist == true`.
  - Notify render thread (`shared.cv.notify_all()`) and return `Ack("Graphics settings updated")`.
- In `run_render_thread`:
  - Helper computes `[internal_w, internal_h] = slw::resolve_internal_resolution(rhi.swapchain_width(), rhi.swapchain_height(), cfg.graphics.resolution)`.
  - Call `rt.renderer.apply_graphics_config(cfg_copy.graphics)` and `rt.renderer.resize_targets(internal_w, internal_h)` during `init_gpu_and_scene`, `do_resize`, and `do_reload`.
  - Log effective graphics summary when updated.

---

### 5.7 Settings UI (`apps/ui/src/main.cpp`) — Source VGUI2 Style

- **VGUI2 Theme (`apply_vgui2_theme()` replacing `apply_dark_theme()`):**
  - Style the entire `slw-ui` window after classic Half-Life 2 / Source Engine **VGUI2** Options dialogs:
    - **Sharp rectangular geometry:** `WindowRounding = 0`, `ChildRounding = 0`, `FrameRounding = 0`, `PopupRounding = 0`, `ScrollbarRounding = 0`, `GrabRounding = 0`, `TabRounding = 0`, with crisp 1px borders (`FrameBorderSize = 1.0f`, `ChildBorderSize = 1.0f`, `TabBorderSize = 1.0f`).
    - **Authentic VGUI2 palette:** olive-charcoal dialog surface (`#4A5344` / `#3E4637`), darker inset property-sheet / input wells (`#2E342A` / `#252A22`), muted beveled borders (`#6E7A66` / `#1D211B`), classic Source gold/amber accents (`#C4B550` active/highlight text & active grab/selection, `#D6C35A` hover), crisp light sage-white text (`#D8DED3`), and muted disabled text (`#8A9484`).
    - **Property-sheet tabs:** classic VGUI2 top tab strip with raised active tab (`#4A5344` + gold highlight text) sitting directly atop a bordered inset page body.
- **Tab Order:** `Maps` | `Display & Performance` | `Graphics` | `Camera` | `Game & Telemetry`.
- Keep **Exposure** in **Display & Performance** *(our call — avoids moving an existing control users already know; Graphics focuses on quality presets)*.
- **Inside the `Graphics` Tab (modeled on HL2 *Options → Video → Advanced*):**
  1. Top **Quality Preset** row: `Overall Quality` combo (`Low`, `Medium`, `High`, `Custom`) + inline VGUI2 status indicator (`* Unsaved changes` in gold when editor differs from applied config). Choosing `Low`/`Medium`/`High` fills all 7 dropdowns below; changing any individual dropdown recalculates the preset via `detect_graphics_preset()`.
  2. Two bordered VGUI2 group panels with aligned 2-column label/combo rows:
     - **Display & Filtering:**
       - **Resolution**: `Native (WxH)` *(uses active monitor size when known)*, `1440p (2560x1440)`, `1080p (1920x1080)`, `900p (1600x900)`, `720p (1280x720)`.
       - **Anti-Aliasing**: `None`, `2x MSAA`, `4x MSAA`.
       - **Texture Filtering**: `Bilinear`, `Trilinear`, `Anisotropic 4x`, `Anisotropic 8x`, `Anisotropic 16x`.
     - **Detail Levels:**
       - **Model Detail**: `Low`, `Medium`, `High`.
       - **Lighting Detail**: `Low`, `Medium`, `High`.
       - **Water Detail**: `Simple Reflections`, `Reflect World`, `Reflect All`.
       - **Particle / Effect Detail**: `Low`, `Medium`, `High`.
  3. Live target readout below the panels showing the exact internal vs. display dimensions and scaling mode: e.g., `Render Target: 2560 x 1440  ->  Display: 1920 x 1080  (Supersampling)` or `(Stretched)` or `(Native 1:1)`.
  4. Bottom-right VGUI2 button strip: **Use Defaults** (sets editor fields to **High** so user can inspect before applying) and **Apply** (sends `MsgType::SetGraphics` with `persist = true` and updates `app.config.graphics` on Ack).
- Adjust default `slw-ui` window size slightly (e.g., `780 x 580`) if needed so all VGUI2 panels and buttons fit cleanly without scrolling.

---

### 5.8 Viewer & Test Verification

- **`tools/viewer`:** Add CLI flags `--graphics-preset <low|medium|high>`, `--resolution <native|1440p|1080p|900p|720p>`, `--aa <none|2x|4x>`, `--water <simple|world|all>` so automated `VK_LAYER_VALIDATE_SYNC=1` screenshot and `--bench 60` runs can validate every graphics tier directly.
- **Unit tests (`tests/test_core.cpp`, `tests/test_ipc.cpp`):**
  - TOML round-trip, defaults on missing `[graphics]`, rejection of invalid strings, preset detection/application, and `resolve_internal_resolution()` cases (`Native`, `1440p` supersampling on `1080p`, `720p` stretching on `1080p`/ultrawide).
  - IPC round-trip for `SetGraphics`, `ConfigData` with `[graphics]`, backward compatibility with legacy `ConfigData` frames lacking graphics bytes, and rejection of out-of-range enum bytes.
- **Runtime / Visual verification:**
  - `VK_LAYER_VALIDATE_SYNC=1` with `slw-viewer` on `background01` (props/world/lighting) and `background02` (water/reflections/skybox) across `Low` (`720p`, `None` 1x MSAA, `Simple` water), `Medium` (`900p`, `2x MSAA`, `Reflect World`), and `High` (`Native`, `4x MSAA`, `Reflect All`) — **0 validation/sync errors**.
  - `slw-ui --self-test` passes cleanly.
  - Benchmark comparison (`--bench 60`) confirming measurable GPU/frame-time reduction from `High` → `Medium` → `Low`.

---

## 6. Left to the Builder

- Exact C++ helper decomposition inside `world_renderer.cpp` (e.g., `rebuild_msaa_pipelines()`, `recreate_color_depth_targets()`, keeping SPIR-V buffers in `WorldRenderer::Impl`).
- Fine-tuning the prop/sprite culling distance thresholds if visual inspection on `background01`–`background07` shows any hero prop popping out too aggressively on `Low`.
- Exact ImGui column widths/spacing and bevel highlight accents in the Source VGUI2 theme (`apply_vgui2_theme()` and `Graphics` tab) in `apps/ui/src/main.cpp`.
- Whether `VkDeviceContext::set_texture_filter` takes `slw::TextureFilterMode` directly or a small RHI-local enum/struct (as long as `libs/core` stays portable and RHI stays clean).
