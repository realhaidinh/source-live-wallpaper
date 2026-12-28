# Chemical Liquid Shaders (Normal & Raytraced) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add dedicated normal (rasterized) and raytraced chemical liquid shaders alongside animated `$basetexture` and `LinearRamp`+`TextureTransform` VMT proxy support so toxic/chemical waste pools and pouring waterfalls visibly animate, glow, and reflect in both rasterized and RT modes.

**Architecture:** `libs/formats` parses `AnimatedTexture` on `$basetexture` and `LinearRamp`+`TextureTransform` scroll velocities. `libs/scene` loads all frames for animated `$basetexture` VTFs, classifies chemical `Water` materials (`$surfaceprop "slime"` or toxic/slime/chemical/acid material paths), and persists both in `SLWC` v19. `libs/renderer` uploads and cycles multi-frame `$basetexture` bindless slots on world draws and sets `SLW_MAT_WATER_CHEMICAL` on chemical `WaterMaterialData`. A shared HLSL module (`shaders/common/chemical.hlsli`) drives synchronized viscous wave normals and glowing sludge/foam shading across `water.hlsl` (normal + RT composite) and `rt_water_prepass.hlsl` (RT reflection normals), while `rt_pipeline.hlsl` adds `SLW_MAT_UNLIT_TWO_TEX` support for secondary RT hits.

**Tech Stack:** C++23, Vulkan 1.3, HLSL (DXC → SPIR-V), EnTT, doctest, CMake/Ninja (`win-clang-debug` / `win-clang-release`).

**Spec:** `docs/superpowers/specs/2026-12-29-chemical-shaders-design.md`

## Global Constraints

- C++23 with no exceptions in runtime targets (`slw::Result<T>`, `/W4` and `-Wall -Wextra -Wpedantic` warning-free).
- `libs/formats` and `libs/scene` public headers must stay free of Win32/Vulkan headers.
- Bump `k_scene_cache_version` from `18u` to `19u` in `libs/scene/include/slw/scene/scene_cache.hpp`.
- Keep `WaterMaterialData` at 96 bytes (`static_assert`) and push constants `<= 128` bytes.
- Ordinary `$surfaceprop "water"` materials must remain visually unchanged.
- Never bundle or copy Valve / Crowbar Collective game assets.
- Both `win-clang-debug` and `win-clang-release` build cleanly, pass `ctest` 100%, and pass `VK_LAYER_VALIDATE_SYNC=1` with 0 `[ERR]` messages.

## Review Focus

1. **Corrupt or out-of-range `base_tex_fps` in VMT or SLWC cache (NaN, Inf, negative, >120):** Clamp to `[0.5, 120.0]` on valid positive VMT values (else `0.0`), and sanitize to `[0.0, 120.0]` on `scene_cache.cpp` load so frame indexing never divides by zero or overflows.
2. **Partial `LinearRamp` proxy (only `[0]` or only `[1]` component, or `TextureTransform` referencing an undefined `translateVar`):** Missing axis defaults to `0.0f`; missing `translateVar` leaves scroll velocity unchanged without crashing.
3. **`TextureScroll` vs `LinearRamp`+`TextureTransform` precedence:** Explicit `TextureScroll` on `$basetexturetransform`/`$texture2transform` must not be overwritten by a zero/fallback `TextureTransform`.
4. **Chemical `Water` VMT without `$scroll1`/`$scroll2`:** Provide a non-zero default viscous scroll velocity in `world_renderer_scene.cpp` so chemical pools always animate even if the VMT omits `$scroll1`/`$scroll2`.
5. **Non-chemical water materials (`$surfaceprop "water"`, e.g. `hl2:background01` or `bms:background14`):** Must never trigger `is_chemical_water` or `SLW_MAT_WATER_CHEMICAL`.

---

### Task 1: VMT Proxy Parsing (`AnimatedTexture` `$basetexture`, `LinearRamp` + `TextureTransform`)

**Files:**
- Modify: `libs/formats/include/slw/formats/vmt.hpp:130-150`
- Modify: `libs/formats/src/vmt.cpp:290-335`
- Test: `tests/test_materials.cpp`

**Interfaces:**
- Consumes: `KvNode` proxy children in `libs/formats/src/vmt.cpp`.
- Produces:
  - `VmtMaterial::base_tex_fps` (`float`, default `0.0f`, clamped `[0.5f, 120.0f]` when active).
  - Populated `VmtMaterial::base_tex_scroll` and `VmtMaterial::tex2_scroll` from `LinearRamp` + `TextureTransform` proxies.

- [ ] **Step 1: Write the failing unit tests in `tests/test_materials.cpp`**

Add a `TEST_CASE("VMT AnimatedTexture basetexture and LinearRamp+TextureTransform proxies")` verifying:
1. A VMT matching `materials/liquids/rp_model_slime.vmt` (`UnlitTwoTexture` with `LinearRamp` on `$tex2offset[0]` rate `0.001`, `$tex2offset[1]` rate `-0.01`, `TextureTransform` `translateVar "$tex2offset"` → `resultVar "$texture2transform"`, and `AnimatedTexture` on `$basetexture` framerate `8`) parses `base_tex_fps == doctest::Approx(8.0f)` and `tex2_scroll` `x == doctest::Approx(0.001f)`, `y == doctest::Approx(-0.01f)`.
2. A VMT with only `$offset[1]` `LinearRamp` (`rate 0.05`) → `$basetexturetransform` parses `base_tex_scroll == (0.0f, 0.05f)`.
3. A VMT with `TextureTransform` referencing an unknown `translateVar` and an `AnimatedTexture` with negative/NaN framerate leaves `base_tex_fps == 0.0f` and `base_tex_scroll == (0.0f, 0.0f)`.
4. A VMT with both `TextureScroll` and `TextureTransform` on `$texture2transform` preserves the `TextureScroll` velocity.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "<vcvars64> && cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe -tc=\"*LinearRamp*\""`
Expected: FAIL (compile error: `base_tex_fps` not a member of `VmtMaterial`).

- [ ] **Step 3: Implement `base_tex_fps` and `LinearRamp`+`TextureTransform` parsing**

In `libs/formats/include/slw/formats/vmt.hpp`:
- Add `float base_tex_fps = 0.0f;` next to `base_tex_scroll` / `tex2_scroll`.

In `libs/formats/src/vmt.cpp`:
- In the `Proxies` loop:
  - In `AnimatedTexture`: also handle `var_lower == "$basetexture"` → set `mat.base_tex_fps = std::clamp(fps, 0.5f, 120.0f)` when `std::isfinite(fps) && fps > 0.0f`.
  - Track `bool has_base_scroll = false;` and `bool has_tex2_scroll = false;` when `TextureScroll` sets `base_tex_scroll` / `tex2_scroll`.
  - Collect `LinearRamp` entries into `std::unordered_map<std::string, glm::vec2> ramp_vel`: parse `resultVar` (trimmed lowercase), check for trailing `[0]` or `[1]`, and if `rate` is finite, write `ramp_vel[base_var][axis] = rate`.
  - Collect `TextureTransform` entries (or run a second pass over `proxies->children`): read `translateVar` and `resultVar` (trimmed lowercase); if `ramp_vel` contains `translateVar`, apply to `mat.base_tex_scroll` (when `resultVar == "$basetexturetransform"` and `!has_base_scroll`) or `mat.tex2_scroll` (when `resultVar == "$texture2transform"` and `!has_tex2_scroll`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cmd /c "<vcvars64> && cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe -tc=\"*LinearRamp*\""`
Expected: PASS (100% assertions passed).

- [ ] **Step 5: Commit**

```bash
git add libs/formats/include/slw/formats/vmt.hpp libs/formats/src/vmt.cpp tests/test_materials.cpp
git commit -m "feat(formats): parse AnimatedTexture basetexture and LinearRamp+TextureTransform proxies"
```

---

### Task 2: Scene IR, Chemical Water Classification & SLWC v19 Cache

**Files:**
- Modify: `libs/scene/include/slw/scene/scene_ir.hpp:150-240`
- Modify: `libs/scene/include/slw/scene/scene_cache.hpp:10-20`
- Modify: `libs/scene/src/scene_builder.cpp:600-670`
- Modify: `libs/scene/src/scene_cache.cpp:385-455`
- Test: `tests/test_scene.cpp`

**Interfaces:**
- Consumes: `VmtMaterial::base_tex_fps`, `VmtMaterial::surface_prop`, `VmtMaterial::shader`.
- Produces:
  - `SceneMaterial::base_tex_fps` (`float`, default `0.0f`).
  - `SceneMaterial::is_chemical_water` (`bool`, default `false`).
  - `k_scene_cache_version = 19u`.

- [ ] **Step 1: Write the failing unit tests in `tests/test_scene.cpp`**

Add a `TEST_CASE("SceneCache v19 round-trips base_tex_fps and is_chemical_water")` verifying:
1. A synthetic `WorldScene` containing two `SceneMaterial` entries — one chemical `Water` (`is_chemical_water = true`, `base_tex_fps = 0.0f`) and one animated `UnlitTwoTexture` (`is_chemical_water = false`, `base_tex_fps = 8.0f`) — round-trips through `save_scene_cache` / `load_scene_cache` preserving both fields identically.
2. Out-of-range `base_tex_fps` (`-5.0f` or `999.0f`) written into a material is sanitized on load (`0.0f` / `120.0f`).

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "<vcvars64> && cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe -tc=\"*SceneCache v19*\""`
Expected: FAIL (compile error: `base_tex_fps` / `is_chemical_water` not members of `SceneMaterial`).

- [ ] **Step 3: Update `SceneMaterial`, `scene_builder.cpp`, and `scene_cache.hpp`/`scene_cache.cpp`**

In `libs/scene/include/slw/scene/scene_ir.hpp`:
- Add `float base_tex_fps = 0.0f;` and `bool is_chemical_water = false;` to `SceneMaterial`.

In `libs/scene/src/scene_builder.cpp`:
- Copy `sm.base_tex_fps = vmt.base_tex_fps;`.
- Pass `const bool anim_base_tex = (vmt.base_tex_fps > 0.0f);` to `get_or_load_texture(primary_tex, want_srgb_albedo, anim_base_tex)`.
- Compute `sm.is_chemical_water`: true iff `vmt.shader == formats::ShaderKind::Water` and (`vmt.surface_prop == "slime"` or `vmt_path` contains `"slime"`, `"toxic"`, `"chemical"`, or `"acid"` case-insensitively).

In `libs/scene/include/slw/scene/scene_cache.hpp`:
- Bump `k_scene_cache_version = 19u;`.

In `libs/scene/src/scene_cache.cpp`:
- In `write_material` / `read_material`: serialize and deserialize `m.base_tex_fps` (sanitizing `!std::isfinite` or `< 0.0f` → `0.0f`, `> 120.0f` → `120.0f`) and `m.is_chemical_water` (as `uint8_t`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cmd /c "<vcvars64> && cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe -tc=\"*SceneCache*\""`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add libs/scene/include/slw/scene/scene_ir.hpp libs/scene/include/slw/scene/scene_cache.hpp libs/scene/src/scene_builder.cpp libs/scene/src/scene_cache.cpp tests/test_scene.cpp
git commit -m "feat(scene): classify chemical water, load animated basetextures, bump SLWC v19"
```

---

### Task 3: Renderer Animated `$basetexture` & `SLW_MAT_WATER_CHEMICAL` Wiring

**Files:**
- Modify: `shaders/common/types.hlsli:425-445`
- Modify: `libs/renderer/src/world_renderer_internal.hpp:60-75, 875-940, 1615-1625`
- Modify: `libs/renderer/src/world_renderer_scene.cpp:680-780`
- Modify: `libs/renderer/src/world_renderer_draws.cpp:68-120`
- Modify: `libs/renderer/src/world_renderer_frame.cpp` (pass `frame_time` into `build_world_draw_data` call sites)

**Interfaces:**
- Consumes: `SceneMaterial::base_tex_fps`, `SceneMaterial::is_chemical_water`.
- Produces:
  - `SLW_MAT_WATER_CHEMICAL = 1u << 25u` (HLSL) and `k_mat_flag_water_chemical = 1u << 25u` (C++), aliasing `SLW_MAT_SSBUMP` (world-only, never used on `Water`).
  - `GpuMaterial::base_frame_bindless` (`std::vector<uint32_t>`) and `GpuMaterial::base_tex_fps` (`float`).
  - Animated `wd.base_tex_index` selection per frame in `build_world_draw_data(..., float frame_time)`.
  - `cwm.static_gpu.flags |= k_mat_flag_water_chemical` and non-zero default viscous scroll fallback for chemical `Water` materials.

- [ ] **Step 1: Add `SLW_MAT_WATER_CHEMICAL` / `k_mat_flag_water_chemical` and `GpuMaterial` animation fields**

- In `shaders/common/types.hlsli`: add `static const uint SLW_MAT_WATER_CHEMICAL = 1u << 25u; // Water-only alias of SLW_MAT_SSBUMP.`
- In `libs/renderer/src/world_renderer_internal.hpp`:
  - Add `constexpr uint32_t k_mat_flag_water_chemical = 1u << 25u; // Water-only alias of ss_bump.`
  - Add `std::vector<uint32_t> base_frame_bindless;` and `float base_tex_fps = 0.0f;` to `GpuMaterial`.
  - Update `build_world_draw_data` signature to accept `float frame_time`.

- [ ] **Step 2: Upload multi-frame `$basetexture` and wire chemical water flag in `world_renderer_scene.cpp`**

- Factor or reuse the animated VTF frame upload helper in `world_renderer_scene.cpp` (deduplicated via `anim_frame_cache` keyed by texture index) for `m.base_tex_fps > 0.0f && m.base_texture_idx != scene::k_invalid_index`, populating `gm.base_frame_bindless` and `gm.base_tex_fps` (and registering uploaded frame textures in `m_impl->anim_frame_textures` so cleanup destroys them cleanly).
- In the `m.shader == formats::ShaderKind::Water` block:
  - If `m.is_chemical_water`:
    - `cwm.static_gpu.flags |= k_mat_flag_water_chemical;`
    - If `cwm.scroll1 == glm::dvec2(0.0)` and `cwm.scroll2 == glm::dvec2(0.0)`: set `cwm.scroll1 = glm::dvec2(0.015, 0.012)` and `cwm.scroll2 = glm::dvec2(-0.020, 0.018)`.

- [ ] **Step 3: Select animated `$basetexture` frame in `world_renderer_draws.cpp` & pass `frame_time`**

- In `build_world_draw_data`: if `mat.base_frame_bindless.size() > 1u && std::isfinite(mat.base_tex_fps) && mat.base_tex_fps > 0.0f`, compute `fmod(frame_time * mat.base_tex_fps, n_frames)` (wrapping negative values) and assign `wd.base_tex_index = mat.base_frame_bindless[frame_idx]`.
- Pass `frame_time` at all `build_world_draw_data` call sites in `world_renderer_draws.cpp` / `world_renderer_frame.cpp`.

- [ ] **Step 4: Build Debug and run `ctest`**

Run: `cmd /c "<vcvars64> && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure"`
Expected: 0 compiler warnings, 100% `ctest` PASS.

- [ ] **Step 5: Commit**

```bash
git add shaders/common/types.hlsli libs/renderer/src/world_renderer_internal.hpp libs/renderer/src/world_renderer_scene.cpp libs/renderer/src/world_renderer_draws.cpp libs/renderer/src/world_renderer_frame.cpp
git commit -m "feat(renderer): animate multi-frame basetextures and wire SLW_MAT_WATER_CHEMICAL"
```

---

### Task 4: Normal & Raytraced Chemical Liquid Shaders + Visual & Validation Verification

**Files:**
- Create: `shaders/common/chemical.hlsli`
- Modify: `shaders/water.hlsl`
- Modify: `shaders/rt_water_prepass.hlsl`
- Modify: `shaders/rt_pipeline.hlsl:585-620`
- Modify: `shaders/CMakeLists.txt` (if header dependencies are listed explicitly; verify)

**Interfaces:**
- Consumes: `SLW_MAT_WATER_CHEMICAL`, `WaterMaterialData`, `g_frame.camPosAndTime.w`, `SLW_MAT_UNLIT_TWO_TEX`, `SLW_MAT_HAS_BASE2`.
- Produces:
  - `ChemicalWaveSample EvalChemicalWaveField(float3 worldPos, float2 uv, float4 uvOffsets, float3 tNormal, float timeSec)` in `shaders/common/chemical.hlsli`.
  - Synchronized normal + raytraced chemical liquid shading in `water.hlsl` and `rt_water_prepass.hlsl`.
  - `SLW_MAT_UNLIT_TWO_TEX` multiplication in `rt_pipeline.hlsl` (`ClosestHitWorld`).

- [ ] **Step 1: Create `shaders/common/chemical.hlsli`**

Implement `ChemicalWaveSample` (`float2 waveSlope; float crestMask; float boilPattern;`) and `EvalChemicalWaveField(float3 worldPos, float2 uv, float4 uvOffsets, float3 tNormal, float timeSec)`:
- Combine the VMT tangent normal (`tNormal.xy`) with two counter-drifting viscous swell layers in world XY space (smooth trigonometric + value-noise fBM derivatives so large vats show continuous, unmistakable rolling liquid waves with no visible tiling seams).
- Compute `crestMask` (`[0, 1]`) from the combined wave height/ridge and `boilPattern` (`[0, 1]`) from slow cellular/warped noise so deep chemical pools show animated caustic veins and roiling sludge variation instead of flat constant `fogColor`.

- [ ] **Step 2: Wire Normal & RT Chemical shading in `shaders/water.hlsl`**

- `#include "common/chemical.hlsli"`.
- Detect `const bool isChemical = ((wm.flags & SLW_MAT_WATER_CHEMICAL) != 0u) && aboveWater;`.
- When `isChemical`:
  - Call `EvalChemicalWaveField(input.worldPos, input.uv, wm.uvOffset0AndOffset1, tNormal, g_frame.camPosAndTime.w)` and use its `waveSlope` for `waveXY` (plus any rotor wash).
  - Use a viscous chemical Fresnel curve (`F0 = 0.07`, stronger grazing ramp `saturate(0.07f + 0.78f * f5 * max(reflGain, 0.75f))`, with a softer shoreline fade) so cubemap/`slimeglow`/planar/RT reflections stay clearly visible even at steep indoor downward angles.
  - Break up the saturated murky `refractCol` using `crestMask` and `boilPattern`: deepen troughs (~0.68×), brighten rolling crests (~1.32×), add subtle radioactive caustic vein glow tinted by `fogColor`, and add soft glowing meniscus rim foam near shorelines/immersed barrels (`submergedDepth < 28`).
  - Use viscous roughness (`~0.18`) for GGX sun glint and `EvalClusteredWaterSpecular` so room lights paint broad animated highlights across the rolling chemical waves.
  - When `SLW_FRAME_META_RT_WATER` is active, blend `rtWater.rgb` with the chemical reflection tint (flooring tint luminance slightly if VMT `$reflecttint` is very dark so RT reflections of barrels/pipes/mixer visibly ripple on the vat).
- When `!isChemical`: preserve the exact existing code path unchanged.

- [ ] **Step 3: Wire RT Chemical Wave Normals in `shaders/rt_water_prepass.hlsl` and `SLW_MAT_UNLIT_TWO_TEX` in `shaders/rt_pipeline.hlsl`**

- In `shaders/rt_water_prepass.hlsl`:
  - `#include "common/chemical.hlsli"`.
  - When `(wm.flags & SLW_MAT_WATER_CHEMICAL) != 0u`, evaluate `EvalChemicalWaveField(...).waveSlope` identically to `water.hlsl` so `RayGenWaterReflect` traces reflections off the exact animated chemical wave surface.
- In `shaders/rt_pipeline.hlsl` (`ClosestHitWorld`):
  - When `(geom.matFlags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u`, sample `geom.baseTex2Index` and multiply `baseRgb *= tex2.rgb * mult` (matching `world.hlsl` so pouring chemical waterfalls look right in secondary RT reflections).

- [ ] **Step 4: Build Debug & Release and run full `ctest`**

Run:
```powershell
cmd /c "<vcvars64> && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure && cmake --build --preset win-clang-release && ctest --preset win-clang-release --output-on-failure"
```
Expected: 0 warnings, 100% `ctest` PASS in both Debug and Release.

- [ ] **Step 5: Verify `VK_LAYER_VALIDATE_SYNC=1` and visually inspect screenshots**

Run `slw-viewer.exe` with `VK_LAYER_VALIDATE_SYNC=1`:
1. `bms:bm_c2a4a` (camera positioned overlooking the circular chemical vat and left waterfall) in **normal** mode at two animation timestamps (`t1`, `t2`) — verify 0 `[ERR]` messages and visible wave animation + waterfall motion.
2. `bms:bm_c2a4a` in **raytraced** water mode (`--water-detail raytraced` or RT preset) at two animation timestamps — verify 0 `[ERR]` messages and rippling RT reflections of barrels/mixer/pipes across the animated chemical waves.
3. `hl2:background01` regression check — verify 0 `[ERR]` messages and unchanged regular water appearance.

- [ ] **Step 6: Commit**

```bash
git add shaders/common/chemical.hlsli shaders/water.hlsl shaders/rt_water_prepass.hlsl shaders/rt_pipeline.hlsl
git commit -m "feat(shaders): add normal and raytraced chemical liquid shaders"
```
