# Rough / Glossy Ray-Traced Reflections Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add automatically synthesized, Toksvig-antialiased mipmapped PBR roughness maps (`R8Unorm`, cached in `SLWC` v24), GGX VNDF glossy RT reflection tracing, and a reflection-tuned spatiotemporal compute denoiser for opaque `$envmap` surfaces.

**Architecture:** `libs/scene` synthesizes mipmapped `R8Unorm` roughness textures from existing Source 1 VMT/VTF material data (`$surfaceprop`, `$phongexponent`/`$phongexponenttexture`, `$envmapmask`/alpha masks, `$envmapcontrast`, `$envmaptint`, and normal/bump maps) with Toksvig mip variance folding and caches them in `SLWC` v24. `rt_prepass.hlsl` packs oct-encoded world normals, roughness, and reflection mask into the existing `RGBA16F` target; `RayGenOpaqueReflect` traces 1 spp GGX VNDF rays (with mirror fast-path and high-roughness cubemap fallback) plus linear `hitT`; two compute passes (`rt_denoise_temporal.hlsl` and `rt_denoise_atrous.hlsl`) perform dual surface/virtual-hit reprojection, YCoCg neighborhood clamping, and roughness/hitT-guided À-Trous filtering before `world.hlsl`/`prop.hlsl` composite the denoised reflection.

**Tech Stack:** C++23 (`slw_no_exceptions`), Vulkan 1.3 (Sync2, `VK_KHR_ray_tracing_pipeline`), HLSL SM 6.6 (DXC → SPIR-V), EnTT, doctest, CMake/Ninja (`win-clang-debug` / `win-clang-release`).

**Spec:** [2026-12-29-rough-glossy-rt-reflections-design.md](../specs/2026-12-29-rough-glossy-rt-reflections-design.md)

## Global Constraints

- Never bundle, copy, or commit Valve game assets; read exclusively from the user's local Steam installation via `slw::vfs`.
- Non-test targets link `slw_no_exceptions` (`slw::Result<T>` / `slw::VoidResult`, zero exceptions); keep `-Wall -Wextra -Wpedantic` / `/W4` warning-free.
- `libs/formats` and `libs/scene` must remain free of Win32/Vulkan headers; `ThreadPool` worker jobs must never call `wait()`.
- Single graphics queue with explicit Vulkan 1.3 Synchronization2 barriers (`VkImageMemoryBarrier2` / `VkBufferMemoryBarrier2`); `VK_LAYER_VALIDATE_SYNC=1` must produce 0 `[ERR]` messages.
- Keep Set 0 bindings synchronized across `shaders/common/types.hlsli`, `libs/rhi/vulkan/src/vk_device.cpp`, and `libs/rhi/vulkan/src/vk_resources.cpp`; `static_assert(sizeof(...))` every GPU struct against its HLSL layout; keep push constants `<= 128` bytes.
- Bump `k_scene_cache_version` from `23u` to `24u` in `libs/scene/include/slw/scene/scene_cache.hpp`.
- Opaque `$envmap` reflections only: do not alter water RT reflections (`RayGenWaterReflect`) or RT contact shadow ray logic (`RayGenContactShadow` only updates its normal decode from `xyz` to oct-encoded `rg`).

## Review Focus

1. **BC-compressed source textures (`Bc1`/`Bc3`/`Bc4`/`Bc5`) in roughness synthesis:** Most HL2/BMS `$envmapmask`, `$bumpmap`, and `$phongexponenttexture` VTFs are block-compressed rather than RGBA8; synthesis must decode BC1/BC3/BC4/BC5 blocks accurately (or safely fall back) rather than crashing or outputting zero roughness. *(Pinned in Task 2)*
2. **Mismatched source texture dimensions on a single material:** A material may pair a 512×512 `$bumpmap` with a 256×256 `$envmapmask` or 128×128 `$phongexponenttexture`; synthesis must UV-resample inputs without out-of-bounds reads. *(Pinned in Task 2)*
3. **Oct-normal decode on cleared sky pixels (`(0,0,0,0)`):** `DecodeOctSnorm(float2(0,0))` returns `(0,0,1)` (unit length), not zero; `RayGenContactShadow`, `RayGenOpaqueReflect`, and `SampleRtReflection` must reject background/non-reflective pixels via depth (`rawD >= 0.99999f`) or `reflectMask` (`a <= 1e-3f`), never `dot(N, N) < 1e-4f`. *(Pinned in Task 4)*
4. **Uninitialized/stale denoiser history on frame 0, resize, scene swap, or camera teleport:** First-frame `VK_IMAGE_LAYOUT_UNDEFINED` history images must be cleared/transitioned cleanly and `resetRtHistory` must bypass temporal accumulation without NaN/ghosting or sync validation errors. *(Pinned in Task 6)*
5. **Below-hemisphere GGX VNDF rays on bumped surfaces:** A microfacet normal `H` on a steep bump can reflect `V` below the geometric normal, causing black self-hit spots; `RayGenOpaqueReflect` must clamp/reflect invalid rays back into the valid upper hemisphere. *(Pinned in Task 5)*

---

## File Structure Overview

- **RHI & Formats:**
  - Modify: `libs/formats/include/slw/formats/vtf.hpp` (add `GpuTextureFormat::R8Unorm`)
  - Modify: `libs/rhi/interface/include/slw/rhi/types.hpp` (add `TextureFormat::R8Unorm`)
  - Modify: `libs/rhi/vulkan/src/vk_device.cpp` (map `R8Unorm` → `VK_FORMAT_R8_UNORM`, expand binding 21 to 16 and binding 23 to 8)
  - Modify: `libs/rhi/vulkan/src/vk_resources.cpp` (update `bind_global_rw_texture_2d` limit `8 -> 16`, `bind_global_rw_texture_2d_float` limit `4 -> 8`, `R8Unorm` bytes-per-pixel handling)
  - Modify: `tests/test_rhi.cpp` (test `R8Unorm` texture creation and expanded storage slots)
- **Scene Roughness Synthesis & Cache:**
  - Create: `libs/scene/include/slw/scene/roughness_synth.hpp`
  - Create: `libs/scene/src/roughness_synth.cpp`
  - Modify: `libs/scene/CMakeLists.txt`
  - Modify: `libs/scene/include/slw/scene/scene_ir.hpp` (`SceneMaterial::roughness_texture_idx`, `base_roughness`)
  - Modify: `libs/scene/include/slw/scene/scene_cache.hpp` (`k_scene_cache_version = 24u`)
  - Modify: `libs/scene/src/scene_cache.cpp` (serialize/deserialize new `SceneMaterial` fields and `GpuTextureFormat::R8Unorm`)
  - Modify: `libs/scene/src/scene_builder_materials.cpp` (synthesize roughness maps after `flush_pending_textures()`)
  - Modify: `tests/test_materials.cpp`, `tests/test_scene.cpp`
- **Shaders:**
  - Modify: `shaders/common/types.hlsli` (`EncodeOctSnorm`, expanded `g_rwTex2D[16]`/`g_rwTex2DFloat[8]`, `WorldDrawData`/`PropDrawData` roughness fields, `RtTracePushConstants`, `RtDenoisePushConstants`)
  - Modify: `shaders/common/materials.hlsli` (`SampleRtReflection` oct-normal decode + roughness-aware bilateral upsample)
  - Modify: `shaders/rt_prepass.hlsl` (oct-normal + roughness + `reflectMask` output)
  - Modify: `shaders/rt_pipeline.hlsl` (`RayGenContactShadow` oct-normal decode; `RayGenOpaqueReflect` GGX VNDF + mirror fast-path + high-roughness skip + `hitT` output)
  - Create: `shaders/rt_denoise_temporal.hlsl`
  - Create: `shaders/rt_denoise_atrous.hlsl`
  - Modify: `shaders/world.hlsl`, `shaders/prop.hlsl` (smooth cubemap fade across `[0.65, 0.75]` roughness)
  - Modify: `shaders/CMakeLists.txt`
- **Renderer:**
  - Modify: `libs/renderer/src/world_renderer_internal.hpp` (`WorldDrawDataGpu`, `PropDrawDataGpu`, `GpuMaterial`, denoiser pipelines/targets/history state)
  - Modify: `libs/renderer/src/world_renderer_scene.cpp` (upload `R8Unorm` textures, populate `GpuMaterial` roughness)
  - Modify: `libs/renderer/src/world_renderer_draws.cpp` (pack roughness fields into draw data)
  - Modify: `libs/renderer/src/world_renderer_resources.cpp` (allocate/destroy `rt_reflect_hit_dist_tex`, denoiser history/moments/ping-pong targets & compute pipelines)
  - Modify: `libs/renderer/src/world_renderer_frame.cpp` (frame counter, `reset_rt_history` tracking on load/resize/toggle/teleport)
  - Modify: `libs/renderer/src/world_renderer_passes.cpp` (dispatch `RayGenOpaqueReflect` + temporal + À-Trous compute passes with Sync2 barriers)
  - Modify: `libs/renderer/src/rt_pipeline.hpp` (`RtTracePushConstantsGpu` layout match)

---

### Task 1: `R8Unorm` Texture Format & Expanded Storage Image Slots

**Files:**
- Modify: `libs/formats/include/slw/formats/vtf.hpp:54-65`
- Modify: `libs/rhi/interface/include/slw/rhi/types.hpp:11-34`
- Modify: `libs/rhi/vulkan/src/vk_device.cpp:958-975` (and `to_vk_format` helper)
- Modify: `libs/rhi/vulkan/src/vk_resources.cpp:953-988` (and texture upload format helpers)
- Modify: `shaders/common/types.hlsli:222-224`
- Test: `tests/test_rhi.cpp`

**Interfaces:**
- Produces:
  - `slw::formats::GpuTextureFormat::R8Unorm`
  - `slw::rhi::TextureFormat::R8Unorm` (maps to `VK_FORMAT_R8_UNORM`, 1 byte/pixel)
  - Set 0 binding 21 `g_rwTex2D[16]` (`bind_global_rw_texture_2d(slot, handle)` accepts `slot < 16u`)
  - Set 0 binding 23 `g_rwTex2DFloat[8]` (`bind_global_rw_texture_2d_float(slot, handle)` accepts `slot < 8u`)

- [ ] **Step 1: Write failing RHI unit test for `R8Unorm` upload and expanded RW slots**

In `tests/test_rhi.cpp`, add a `TEST_CASE("R8Unorm texture upload and expanded RW storage slots")` that creates a 4×4 mipmapped `rhi::TextureFormat::R8Unorm` texture (3 mips: 4×4, 2×2, 1×1), verifies `create_texture` succeeds with a valid bindless index, creates a 4×4 `Rgba16Float` storage texture and binds it to `bind_global_rw_texture_2d(15u, ...)`, creates a 4×4 `R16Float` storage texture and binds it to `bind_global_rw_texture_2d_float(7u, ...)`, and cleans up cleanly.

- [ ] **Step 2: Run RHI test to verify it fails**

Run (from VS 64-bit dev environment):
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug --target slw_rhi_tests"
```
Expected: FAIL to compile (`TextureFormat::R8Unorm` does not exist).

- [ ] **Step 3: Add `R8Unorm` and expand Set 0 storage image arrays**

1. Add `R8Unorm` to `formats::GpuTextureFormat` in `libs/formats/include/slw/formats/vtf.hpp` and `rhi::TextureFormat` in `libs/rhi/interface/include/slw/rhi/types.hpp`.
2. In `libs/rhi/vulkan/src/vk_device.cpp` and `libs/rhi/vulkan/src/vk_resources.cpp`:
   - Map `rhi::TextureFormat::R8Unorm` to `VK_FORMAT_R8_UNORM` (1 byte per pixel, non-compressed) in all format-switch helpers.
   - Change `bindings[21].descriptorCount` from `8` to `16` and `bindings[23].descriptorCount` from `4` to `8` (and update any descriptor pool `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` count if fixed).
   - Update `bind_global_rw_texture_2d` guard from `slot >= 8u` to `slot >= 16u`, and `bind_global_rw_texture_2d_float` guard from `slot >= 4u` to `slot >= 8u`.
3. Update `shaders/common/types.hlsli`: `RWTexture2D<float4> g_rwTex2D[16]` and `RWTexture2D<float> g_rwTex2DFloat[8]`.

- [ ] **Step 4: Build and run `slw_rhi_tests` and `slw_tests`**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
```
Expected: PASS (100% of tests pass, 0 compiler warnings).

- [ ] **Step 5: Commit**

```powershell
git add libs/formats/include/slw/formats/vtf.hpp libs/rhi/ shaders/common/types.hlsli tests/test_rhi.cpp
git commit -m "rhi: add R8Unorm texture format and expand Set 0 storage image slots"
```

---

### Task 2: PBR Roughness Derivation & Toksvig Mip Synthesis (`libs/scene`)

**Files:**
- Create: `libs/scene/include/slw/scene/roughness_synth.hpp`
- Create: `libs/scene/src/roughness_synth.cpp`
- Modify: `libs/scene/CMakeLists.txt`
- Test: `tests/test_materials.cpp`

**Interfaces:**
- Consumes: `slw::formats::VmtMaterial`, `slw::formats::VtfTexture`, `slw::formats::GpuTextureFormat::R8Unorm` (from Task 1).
- Produces:
  ```cpp
  namespace slw::scene {
  struct RoughnessSynthInputs {
      const formats::VmtMaterial* vmt = nullptr;
      const formats::VtfTexture* base_tex = nullptr;       // optional ($basealphaenvmapmask)
      const formats::VtfTexture* bump_tex = nullptr;       // optional (Toksvig + $normalmapalphaenvmapmask)
      const formats::VtfTexture* env_mask_tex = nullptr;   // optional ($envmapmask)
      const formats::VtfTexture* phong_exp_tex = nullptr;  // optional ($phongexponenttexture)
      bool bump_is_ssbump = false;
  };

  [[nodiscard]] float derive_base_roughness(const formats::VmtMaterial& vmt) noexcept;
  [[nodiscard]] bool material_needs_roughness_map(const RoughnessSynthInputs& in) noexcept;
  [[nodiscard]] formats::VtfTexture synthesize_roughness_map(const RoughnessSynthInputs& in);
  }
  ```

- [ ] **Step 1: Write failing unit tests in `tests/test_materials.cpp`**

Add tests pinning all derivation rules and Review Focus items 1 & 2:
1. `TEST_CASE("derive_base_roughness maps surfaceprop, phongexponent, and envmapcontrast")`:
   - `glass` `< 0.15f`, `metal`/`combine_metal` in `[0.20f, 0.42f]`, `concrete`/`brick` `> 0.50f`.
   - When `vmt.phong = true` and `vmt.phong_exponent = 100.0f`, roughness matches `sqrt(2.0f / 102.0f)` (~0.14) clamped to `[0.04f, 0.95f]`.
   - Higher `env_map_contrast` lowers roughness relative to `0.0f`.
2. `TEST_CASE("synthesize_roughness_map folds Toksvig normal variance monotonically across mips")`:
   - Build an 8×8 checkerboard tangent-space normal map (`Rgba8`, alternating `(+0.6, 0, 0.8)` and `(-0.6, 0, 0.8)`) with a smooth base roughness (`glass`, ~0.08).
   - Call `synthesize_roughness_map`: verify `gpu_format == GpuTextureFormat::R8Unorm`, `mip_count == 4` (8, 4, 2, 1), mip 0 average roughness is near base (~0.08), and mip 1 average roughness is strictly greater than mip 0 average roughness (Toksvig variance increase).
3. `TEST_CASE("synthesize_roughness_map handles BC-compressed masks/normals and mismatched dimensions")` *(Review Focus #1 & #2)*:
   - Build a 16×16 `Bc5` normal map paired with an 8×8 `Bc1Rgb` `$envmapmask` (bright top half, dark bottom half) and 4×4 `Bc3` `$phongexponenttexture`.
   - Verify `synthesize_roughness_map` succeeds with 16×16 output, valid mip chain, non-zero finite bytes, and smoother (lower) roughness in the bright-mask half than the dark-mask half.

- [ ] **Step 2: Run `slw_tests` to verify compilation failure**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug --target slw_tests"
```
Expected: FAIL (`roughness_synth.hpp` not found).

- [ ] **Step 3: Implement `roughness_synth.hpp` and `roughness_synth.cpp`**

1. Register `src/roughness_synth.cpp` in `libs/scene/CMakeLists.txt`.
2. Implement `derive_base_roughness(vmt)`:
   - Lookup table for `$surfaceprop` (`glass`/`ice` → 0.08, `tile`/`porcelain`/`water` → 0.22, `metal`/`combine_metal`/`solidmetal`/`metalpanel`/`metalvent` → 0.30, `plastic`/`rubber` → 0.42, `wood`/`plaster` → 0.58, `concrete`/`rock`/`brick`/`asphalt`/`dirt` → 0.68, default → 0.45).
   - If `vmt.phong`, blend/override with `clamp(sqrt(2.0f / (max(vmt.phong_exponent, 0.1f) + 2.0f)), 0.04f, 0.95f)`.
   - Modulate gently by `vmt.env_map_contrast` (higher contrast → slightly smoother) and `vmt.env_map_tint` luminance (very dark tint → slightly rougher), clamping final output to `[0.04f, 0.95f]`.
3. Implement `material_needs_roughness_map(in)`:
   - Returns `true` when any per-pixel variation source is present (`phong_exp_tex`, `env_mask_tex`, `bump_tex`, or `base_tex` with `base_alpha_env_map_mask`).
4. Implement `synthesize_roughness_map(in)`:
   - Include compact, bounds-checked BC1/BC3/BC4/BC5 block-to-RGBA8/XY decoders (using `slw::util::has_range`) for mip 0 of source textures; support `Rgba8`, `Rg8Snorm`, `Bc1Rgb`, `Bc1Rgba`, `Bc3`, `Bc4`, `Bc5`.
   - Choose output dimensions as `min(max_source_dim, 512u)` (power-of-two, clamped to `[1, 512]` to keep VRAM and cold-load fast), UV-sampling inputs with bilinear filtering so mismatched dimensions never read out of bounds.
   - Compute mip 0 per-pixel roughness from `base_roughness`, `$phongexponenttexture.r` (`exp = r * 150.0f`), and mask (`$envmapmask.r`, `bump.a`, or `1 - base.a`: higher mask pulls roughness down toward `base * 0.55`, lower mask pushes up toward `lerp(base, 0.90, 1 - mask)`).
   - Generate full `R8Unorm` mip chain (2×2 box downsample of `r^2` + parallel 2×2 box downsample of decoded unit tangent normals when `bump_tex` is present, folding `sigma^2 = (1 - |N_avg|) / max(|N_avg|, 1e-4)` into `r_mip = sqrt(clamp(r_avg_sq + sigma^2, 0, 1))`, quantized to `uint8_t`).

- [ ] **Step 4: Build and run `slw_tests`**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug --target slw_tests && ctest --preset win-clang-debug -R materials --output-on-failure"
```
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add libs/scene/include/slw/scene/roughness_synth.hpp libs/scene/src/roughness_synth.cpp libs/scene/CMakeLists.txt tests/test_materials.cpp
git commit -m "scene: add Source PBR roughness derivation and Toksvig mip synthesis"
```

---

### Task 3: Integrate Roughness Synthesis into Scene Builder & `SLWC` v24 Cache

**Files:**
- Modify: `libs/scene/include/slw/scene/scene_ir.hpp:135-195` (`SceneMaterial`)
- Modify: `libs/scene/include/slw/scene/scene_cache.hpp:14` (`k_scene_cache_version = 24u`)
- Modify: `libs/scene/src/scene_cache.cpp` (serialize/deserialize `roughness_texture_idx`, `base_roughness`, and `GpuTextureFormat::R8Unorm`)
- Modify: `libs/scene/src/scene_builder_materials.cpp` (derive `base_roughness` and synthesize roughness textures after `flush_pending_textures()`)
- Modify: `libs/scene/src/scene_builder_internal.hpp` (if helper declaration needed)
- Test: `tests/test_scene.cpp`

**Interfaces:**
- Consumes: `derive_base_roughness`, `material_needs_roughness_map`, `synthesize_roughness_map` (Task 2).
- Produces:
  - `SceneMaterial::roughness_texture_idx` (`uint32_t`, `k_invalid_index` when scalar fallback)
  - `SceneMaterial::base_roughness` (`float`, default `0.45f`)
  - `k_scene_cache_version = 24u`

- [ ] **Step 1: Write failing scene cache round-trip test in `tests/test_scene.cpp`**

Add `TEST_CASE("SLWC v24 round-trips SceneMaterial roughness fields and R8Unorm texture")` that constructs a minimal `WorldScene` containing an `R8Unorm` 4×4 mipmapped `SceneTexture` and a `SceneMaterial` with `roughness_texture_idx = 0` and `base_roughness = 0.27f`, calls `save_scene_cache` + `load_scene_cache`, and asserts exact round-trip of `gpu_format == GpuTextureFormat::R8Unorm`, mip bytes, `roughness_texture_idx`, and `base_roughness`.

- [ ] **Step 2: Run test to verify failure**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug --target slw_tests"
```
Expected: FAIL (`roughness_texture_idx` / `base_roughness` not members of `SceneMaterial`).

- [ ] **Step 3: Wire roughness fields into `SceneMaterial`, `scene_cache.cpp`, and `scene_builder_materials.cpp`**

1. Add `uint32_t roughness_texture_idx = k_invalid_index;` and `float base_roughness = 0.45f;` to `SceneMaterial` in `libs/scene/include/slw/scene/scene_ir.hpp`.
2. Bump `k_scene_cache_version` from `23u` to `24u` in `libs/scene/include/slw/scene/scene_cache.hpp`.
3. Update `libs/scene/src/scene_cache.cpp` to read/write `roughness_texture_idx`, `base_roughness`, and accept `GpuTextureFormat::R8Unorm` in format validation.
4. In `libs/scene/src/scene_builder_materials.cpp`:
   - In `resolve_material(...)`, compute `sm.base_roughness = derive_base_roughness(vmt);` and store `sm.surface_prop` or pass needed info.
   - At the end of `flush_pending_textures()`, iterate over opaque/alpha-test reflective materials (`pass_kind != Translucent && (wants_nearest_cubemap || env_map_cubemap_idx != k_invalid_index)`): build `RoughnessSynthInputs` from the already-decoded `scene.textures` entries and synthesize `R8Unorm` `SceneTexture`s in parallel (via `ThreadPool` when available, without any worker calling `wait()`), appending them to `scene.textures` and setting `sm.roughness_texture_idx`.

- [ ] **Step 4: Build and run full `ctest`**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
```
Expected: PASS (100% of unit & real-HL2 integration tests pass).

- [ ] **Step 5: Commit**

```powershell
git add libs/scene/ tests/test_scene.cpp
git commit -m "scene: synthesize roughness maps on load and bump SLWC cache to v24"
```

---

### Task 4: RT Prepass Oct-Normal + Roughness Packing & GPU Draw Data

**Files:**
- Modify: `shaders/common/types.hlsli` (`EncodeOctSnorm`, `WorldDrawData` 128 → 144 B, `PropDrawData` 176 → 192 B)
- Modify: `shaders/common/materials.hlsli` (`SampleRtReflection` decodes oct-normal from `tapN.xy`)
- Modify: `shaders/rt_prepass.hlsl` (sample `roughnessTexIndex` or `baseRoughness`, output `float4(EncodeOctSnorm(N), roughness, reflectMask)`)
- Modify: `shaders/rt_pipeline.hlsl` (`RayGenContactShadow` and `RayGenOpaqueReflect` decode oct-normal from `.xy`, guarding sky pixels by `rawD >= 0.99999f`)
- Modify: `libs/renderer/src/world_renderer_internal.hpp` (`WorldDrawDataGpu`, `PropDrawDataGpu`, `GpuMaterial`)
- Modify: `libs/renderer/src/world_renderer_scene.cpp` (upload `GpuTextureFormat::R8Unorm` → `rhi::TextureFormat::R8Unorm`, populate `GpuMaterial::roughness_tex_bindless` and `base_roughness`)
- Modify: `libs/renderer/src/world_renderer_draws.cpp` (populate `roughness_tex_index` and `base_roughness` in draw data)

**Interfaces:**
- Consumes: `rhi::TextureFormat::R8Unorm` (Task 1), `SceneMaterial::roughness_texture_idx` & `base_roughness` (Task 3).
- Produces:
  - `EncodeOctSnorm(float3 n) -> float2` in `shaders/common/types.hlsli`
  - `rt_normal_mask_tex` (`RGBA16F`) layout: `rg = EncodeOctSnorm(N)`, `b = roughness [0..1]`, `a = reflectMask [0..1]`
  - `WorldDrawDataGpu` (`144` bytes) & `PropDrawDataGpu` (`192` bytes) carrying `roughness_tex_index` (`0xFFFFFFFFu` if scalar) and `base_roughness`

- [ ] **Step 1: Add `EncodeOctSnorm` and roughness fields to GPU draw structs**

1. In `shaders/common/types.hlsli`:
   - Add `float2 EncodeOctSnorm(float3 n)` (exact inverse of `DecodeOctSnorm`).
   - Append `uint roughnessTexIndex; float baseRoughness; uint _padRough0; uint _padRough1;` to `WorldDrawData` (144 bytes) and `PropDrawData` (192 bytes).
2. Mirror exact fields and `static_assert(sizeof(WorldDrawDataGpu) == 144u)` / `static_assert(sizeof(PropDrawDataGpu) == 192u)` in `libs/renderer/src/world_renderer_internal.hpp`.
3. Add `uint32_t roughness_tex_bindless = rhi::k_invalid_bindless_index;` and `float base_roughness = 0.45f;` to `GpuMaterial`.

- [ ] **Step 2: Upload `R8Unorm` textures and populate draw data in `world_renderer_scene.cpp` & `world_renderer_draws.cpp`**

1. Map `formats::GpuTextureFormat::R8Unorm` → `rhi::TextureFormat::R8Unorm` in `world_renderer_scene.cpp` texture upload switch.
2. Populate `GpuMaterial::roughness_tex_bindless` and `base_roughness` from `SceneMaterial`.
3. Populate `roughness_tex_index` and `base_roughness` in `build_world_draw_data` and `build_prop_draw_data` in `world_renderer_draws.cpp`.

- [ ] **Step 3: Update `rt_prepass.hlsl`, `rt_pipeline.hlsl`, and `materials.hlsli` for oct-normal + roughness**

1. In `shaders/rt_prepass.hlsl` (both world and prop `PSMain`):
   - When `reflectMask > 0.0f`, compute `float roughness = (roughnessTexIndex != 0xFFFFFFFFu) ? SampleBindless2D(roughnessTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv).r : baseRoughness;` (clamped to `[0.0, 1.0]`).
   - Return `float4(EncodeOctSnorm(N), roughness, reflectMask)`.
2. *(Review Focus #3)* In `shaders/rt_pipeline.hlsl`:
   - In `RayGenContactShadow`: rely on `rawD >= 0.99999f` for sky early-out, then decode `float3 N = DecodeOctSnorm(g_textures[g_pc.normalMaskTexIdx].Load(int3(px, 0)).xy);` (do not check `dot(N, N) < 1e-4f` on oct-encoded normals).
   - In `RayGenOpaqueReflect`: decode `float3 N = DecodeOctSnorm(nMask.xy);` after `nMask.w <= 1e-3f` and `rawD >= 0.99999f` guards.
3. In `shaders/common/materials.hlsli` (`SampleRtReflection`): decode `float3 tapNormal = DecodeOctSnorm(tapN.xy);` after `tapN.w <= 1e-3f` guard.

- [ ] **Step 4: Build, run `ctest`, and verify `VK_LAYER_VALIDATE_SYNC=1` screenshot parity**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --screenshot bg01_t4.bmp
```
Expected: 0 compiler warnings, 100% `ctest` pass, 0 `[ERR]` validation/sync messages, visually identical mirror RT reflections to before Task 4.

- [ ] **Step 5: Commit**

```powershell
git add shaders/ libs/renderer/
git commit -m "renderer: pack oct-normals and PBR roughness into RT prepass"
```

---

### Task 5: Glossy GGX VNDF Ray Generation & Hit-Distance Output

**Files:**
- Modify: `libs/renderer/src/rt_pipeline.hpp` (`RtTracePushConstantsGpu` 48 → 64 bytes)
- Modify: `shaders/common/types.hlsli` (`RtTracePushConstants` 48 → 64 bytes)
- Modify: `shaders/rt_pipeline.hlsl` (`RayGenOpaqueReflect` GGX VNDF + mirror fast-path + high-roughness skip + `hitT` writeout)
- Modify: `libs/renderer/src/world_renderer_internal.hpp` (`rt_reflect_hit_dist_tex`, `rt_frame_index`)
- Modify: `libs/renderer/src/world_renderer_resources.cpp` (allocate/destroy `rt_reflect_hit_dist_tex` `R16Float`, bind to `g_rwTex2DFloat[4]`)
- Modify: `libs/renderer/src/world_renderer_passes.cpp` (transition `rt_reflect_hit_dist_tex`, pass `frame_index` and `hit_dist_rw_slot = 4u`)

**Interfaces:**
- Consumes: `rt_normal_mask_tex` (`rg = octNormal`, `b = roughness`, `a = reflectMask`) from Task 4; `g_rwTex2DFloat[4]` from Task 1.
- Produces:
  - `rt_reflect_tex` (`RGBA16F`, `g_rwTex2D[6]`): `rgb = noisy 1 spp HDR radiance`, `a = confidence` (0 when skipped/invalid)
  - `rt_reflect_hit_dist_tex` (`R16Float`, `g_rwTex2DFloat[4]`): linear hit distance `hitT` (`maxReflectDist` on sky miss, `0.0` when skipped/invalid)
  - `RtTracePushConstantsGpu` (`64` bytes): adds `uint32_t frame_index`, `uint32_t hit_dist_rw_slot`, `uint32_t _pad0`, `uint32_t _pad1`

- [ ] **Step 1: Extend `RtTracePushConstants` and allocate `rt_reflect_hit_dist_tex`**

1. Add `frame_index`, `hit_dist_rw_slot`, and 2 padding `uint32_t` fields to `RtTracePushConstantsGpu` (`static_assert(sizeof == 64)`) in `libs/renderer/src/rt_pipeline.hpp` and `RtTracePushConstants` in `shaders/common/types.hlsli`.
2. Add `rhi::TextureHandle rt_reflect_hit_dist_tex{}` and `uint32_t rt_frame_index = 0u;` to `WorldRenderer::Impl` in `world_renderer_internal.hpp`.
3. In `world_renderer_resources.cpp` (`ensure_rt_resources` / `destroy_rt_resources`), allocate `rt_reflect_hit_dist_tex` (`refl_w x refl_h`, `R16Float`, `storage | sampled`, `register_bindless = true`) and bind to `rhi->bind_global_rw_texture_2d_float(4u, rt_reflect_hit_dist_tex)`.
4. In `world_renderer_passes.cpp`, transition `rt_reflect_hit_dist_tex` `UNDEFINED -> GENERAL` before `cmd_trace_opaque_reflect` and `GENERAL -> SHADER_READ_ONLY_OPTIMAL` after, setting `pc.frame_index = rt_frame_index++` and `pc.hit_dist_rw_slot = 4u`.

- [ ] **Step 2: Implement GGX VNDF sampling in `RayGenOpaqueReflect` (`shaders/rt_pipeline.hlsl`)**

Implement in `RayGenOpaqueReflect`:
1. Early-out if `nMask.w <= 1e-3f`, `rawD >= 0.99999f`, or `roughness > 0.75f`: write `float4(0,0,0,0)` to `g_rwTex2D[g_pc.outRwSlot][px]` and `0.0f` to `g_rwTex2DFloat[g_pc.hitDistRwSlot][px]`.
2. If `roughness < 0.04f`: deterministic mirror ray `R = reflect(V, N)` (no jitter).
3. Otherwise (`0.04f <= roughness <= 0.75f`):
   - Compute spatiotemporal `(u1, u2)` using Interleaved Gradient Noise + R2 quasirandom sequence offset by `g_pc.frameIndex & 1023u`.
   - Clamp `u2 = u2 * 0.90f` to trim extreme grazing VNDF tails.
   - Sample GGX VNDF microfacet normal `H` (Heitz 2018) with `alpha = roughness * roughness` in tangent space around `N`, compute `R = reflect(V, H)`.
   - *(Review Focus #5)* Hemisphere guard: if `dot(R, N) <= 0.01f`, reflect `R` across `N` or blend toward `reflect(V, N)` so `dot(R, N) > 0.01f` is guaranteed (prevents below-surface self-hits).
4. Trace `TraceReflectionRayWithDist(origin, R, viewDist, hitT)`, attenuate concave-mirror caustic suppression by `saturate(1.0f - roughness * 5.0f)`, apply soft HDR firefly compression, write `float4(col, confidence)` to `g_rwTex2D[g_pc.outRwSlot][px]` and `hitT` to `g_rwTex2DFloat[g_pc.hitDistRwSlot][px]`.

- [ ] **Step 3: Build, run `ctest`, and verify `VK_LAYER_VALIDATE_SYNC=1`**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --screenshot bg01_t5.bmp
```
Expected: 0 `[ERR]` messages; glossy surfaces show expected 1 spp stochastic GGX spread (not yet denoised) while mirrors (`r < 0.04`) stay crisp.

- [ ] **Step 4: Commit**

```powershell
git add shaders/ libs/renderer/
git commit -m "rt: trace GGX VNDF glossy reflections and output linear hit distance"
```

---

### Task 6: Reflection-Tuned Spatiotemporal Denoiser & Shading Composite

**Files:**
- Create: `shaders/rt_denoise_temporal.hlsl`
- Create: `shaders/rt_denoise_atrous.hlsl`
- Modify: `shaders/CMakeLists.txt` (compile `rt_denoise_temporal_cs` and `rt_denoise_atrous_cs`)
- Modify: `shaders/common/types.hlsli` (`RtDenoisePushConstants`)
- Modify: `shaders/common/materials.hlsli` (`SampleRtReflection` roughness-aware bilateral upsample)
- Modify: `shaders/world.hlsl`, `shaders/prop.hlsl` (smooth cubemap fade across `[0.65, 0.75]` roughness)
- Modify: `libs/renderer/src/world_renderer_internal.hpp` (denoiser pipelines, double-buffered history/moments/prev-G-buffer targets, `rt_history_reset_pending`, `rt_history_ping`, `rt_prev_cam_pos`)
- Modify: `libs/renderer/src/world_renderer_resources.cpp` (create/destroy denoiser compute pipelines and textures)
- Modify: `libs/renderer/src/world_renderer_frame.cpp` (detect camera teleport / resize / scene upload / RT toggle → `rt_history_reset_pending`, expose denoised texture index in `fg.rt_tex_meta.y`)
- Modify: `libs/renderer/src/world_renderer_passes.cpp` (record temporal + 3–4 À-Trous compute passes + Sync2 barriers + prev-frame copy/swap)

**Interfaces:**
- Consumes: `rt_normal_mask_tex` (Task 4), `rt_reflect_tex` & `rt_reflect_hit_dist_tex` (Task 5), `g_rwTex2D[8..15]` (Task 1), `g_frame.prevViewProj`.
- Produces:
  - `RtDenoisePushConstants` (`<= 80` bytes, `static_assert`ed in C++)
  - `fg.rt_tex_meta.y` pointing to the final denoised reflection texture for `world.hlsl` / `prop.hlsl`

- [ ] **Step 1: Define `RtDenoisePushConstants` and allocate denoiser resources**

1. Add `RtDenoisePushConstants` (trace/full extents, input/history/moments/depth/normal/hitT bindless texture indices, output `g_rwTex2D` slots, `stepSize`, `flags` with `bit 0 = resetHistory`, `bit 1 = halfRes`, `zNear`, `zFar`) to `shaders/common/types.hlsli` and `world_renderer_internal.hpp` (`static_assert(sizeof <= 128)`).
2. In `world_renderer_resources.cpp` (`ensure_rt_resources` / `destroy_rt_resources`):
   - Allocate double-buffered (`[2]`, ping-ponged by `rt_history_ping` so frame N reads `[prev]` and writes `[curr]` with zero read/write race) at `refl_w x refl_h`:
     - `rt_refl_history_tex[2]` (`Rgba16Float`, `storage | sampled`) — denoised/accumulated radiance + confidence (`g_rwTex2D[8..9]`)
     - `rt_refl_moments_tex[2]` (`Rgba16Float`, `storage | sampled`) — `(E[L], E[L^2], historyLen, filteredHitT)` (`g_rwTex2D[10..11]`)
     - `rt_refl_atrous_ping_tex` (`Rgba16Float`, `storage | sampled`) — À-Trous ping-pong buffer (`g_rwTex2D[12]`)
     - `rt_prev_normal_rough_tex[2]` (`Rgba16Float`, `storage | sampled`) — G-buffer oct-normal/roughness/mask snapshot (`g_rwTex2D[13..14]`)
     - `rt_prev_depth_tex[2]` (`R32Float`, `storage | sampled`) — linear depth snapshot (`g_rwTex2DFloat[5..6]`)
   - Storage slots fit cleanly inside `g_rwTex2D[16]` and `g_rwTex2DFloat[8]` without colliding with bloom (`0..5`), raw reflect (`6`), water (`7`), or contact/froxel depth (`1..4`).
   - Create compute pipelines `rt_denoise_temporal_pipe` and `rt_denoise_atrous_pipe` from `rt_denoise_temporal_cs.spv` and `rt_denoise_atrous_cs.spv`.
   - Set `rt_history_reset_pending = true;` on allocation, `upload_scene`, `unload_scene`, RT toggle, or camera teleport (`length(camera.origin - rt_prev_cam_pos) > 128.0f`).

- [ ] **Step 2: Implement `shaders/rt_denoise_temporal.hlsl` and `shaders/rt_denoise_atrous.hlsl`**

1. Register both in `shaders/CMakeLists.txt` (`STAGE cs ENTRY CSMain`).
2. `shaders/rt_denoise_temporal.hlsl` (`[numthreads(8, 8, 1)]`):
   - Read current `nMask` (`octNormal`, `roughness`, `reflectMask`), `rawD`, `rawRefl` (`rgb`, `confidence`), and `hitT`.
   - Always write current linear depth to `rt_prev_depth` and `nMask` to `rt_prev_normal_rough` for next frame.
   - *(Review Focus #4)* If `resetHistory` is set, or `reflectMask <= 1e-3f`, or `rawD >= 0.99999f`, or `roughness < 0.04f` (mirror fast-path): bypass history read completely, write `rawRefl` and fresh moments `(luma, luma*luma, 1.0, hitT)`.
   - Otherwise:
     - Compute surface reprojected UV (`prevViewProj * worldPos`) and virtual hit-point UV (`prevViewProj * (worldPos + reflect(V, N) * hitT)`). Blend/select virtual UV when `roughness < 0.35f` and virtual sample passes normal/depth check.
     - Validate previous depth (`abs(linPrev - linCurr) / max(linCurr, 1.0) < 0.05`), normal (`dot(prevN, N) > 0.90`), and roughness (`abs(prevR - roughness) < 0.15`).
     - Compute 3×3 neighborhood mean & standard deviation in YCoCg space from `rawRefl`; clamp reprojected history color to `[mean - k * sigma, mean + k * sigma]` (`k = 1.5f` tuned for anti-ghosting).
     - Accumulate radiance, luminance moments `(E[L], E[L^2])`, `historyLen = min(prevLen + 1, 20.0)`, and `filteredHitT`, writing to `outHistory` and `outMoments`.
3. `shaders/rt_denoise_atrous.hlsl` (`[numthreads(8, 8, 1)]`):
   - Read center radiance, moments/variance (`var = max(0, E[L^2] - E[L]^2)`), `octNormal`, `roughness`, `rawD`, `filteredHitT`.
   - Bypass blur when `roughness < 0.04f` or `reflectMask <= 1e-3f` or `rawD >= 0.99999f`.
   - 3×3 À-Trous kernel (`h = {1/4, 1/8, 1/16}` outer product) at stride `g_pc.stepSize` (`1, 2, 4`):
     - Scale effective lobe/contact-hardening factor by `roughness` and `saturate(filteredHitT / max(viewDist * 0.25f, 16.0f))` so near-contact reflections stay crisp.
     - Edge-stopping weights for linear depth, oct-normal (`pow(saturate(dot(n0, n1)), 32)`), roughness (`exp(-abs(r0 - r1) * 16.0)`), and luminance variance.

- [ ] **Step 3: Record denoiser passes in `world_renderer_passes.cpp` and update composite shaders**

1. In `world_renderer_passes.cpp` (immediately after `RayGenOpaqueReflect` barrier):
   - Transition `rt_refl_history_tex[curr]`, `rt_refl_moments_tex[curr]`, `rt_prev_depth_tex`, `rt_prev_normal_rough_tex` → `GENERAL` (using `UNDEFINED` on `reset_history` for prev buffers so no validation hazard occurs).
   - Dispatch `rt_denoise_temporal_pipe` (`ceil(rt_refl_w/8), ceil(rt_refl_h/8), 1`).
   - Run 3 À-Trous ping-pong passes (`stepSize = 1, 2, 4`) with explicit `COMPUTE_SHADER -> COMPUTE_SHADER` (`SHADER_STORAGE_WRITE -> SHADER_SAMPLED_READ`) Sync2 barriers between iterations, landing final output in `rt_refl_history_tex[curr]`.
   - Transition final denoised reflection texture to `SHADER_READ_ONLY_OPTIMAL` for `FRAGMENT_SHADER_BIT` and flip `rt_history_ping ^= 1u; rt_history_reset_pending = false;`.
2. In `world_renderer_frame.cpp`, point `fg.rt_tex_meta.y` to the denoised reflection texture bindless index.
3. In `shaders/world.hlsl` and `shaders/prop.hlsl`:
   - Sample the surface's roughness (or read `rt_normal_mask_tex.b` / material roughness) and fade `rtWeight` smoothly to `0` across roughness `[0.65, 0.75]` into the parallax-corrected cubemap.
4. In `shaders/common/materials.hlsli` (`SampleRtReflection`): add roughness-difference weight `exp(-abs(tapN.b - centerRoughness) * 12.0f)` to the half-res 4-tap bilateral upsample so rough and glossy adjacent materials don't bleed across edges.

- [ ] **Step 4: Full Debug + Release build, `ctest`, `VK_LAYER_VALIDATE_SYNC=1`, and `--bench 60` verification**

Run:
```powershell
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-release && ctest --preset win-clang-release --output-on-failure"

$env:VK_LAYER_VALIDATE_SYNC = "1"
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --width 1280 --height 720 --screenshot bg01_glossy.bmp
.\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background02 --width 1280 --height 720 --screenshot bg02_glossy.bmp

.\build\win-clang-release\tools\viewer\slw-viewer.exe --map background01 --width 1920 --height 1080 --bench 60
```
Expected:
- Both Debug and Release build cleanly with 0 warnings and 100% `ctest` pass.
- `VK_LAYER_VALIDATE_SYNC=1` produces **0 `[ERR]`** messages on both maps.
- Visual inspection of `bg01_glossy.bmp` and `bg02_glossy.bmp` confirms glossy contact-hardening reflections without chrome-mirror harshness or sparkle noise.
- `--bench 60` confirms denoiser overhead stays within the ~0.6–1.1 ms GPU budget.

- [ ] **Step 5: Commit**

```powershell
git add shaders/ libs/renderer/
git commit -m "rt: add spatiotemporal reflection denoiser and roughness-blended composite"
```
