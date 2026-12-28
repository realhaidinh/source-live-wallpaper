# Chemical Liquid Shaders (Normal & Raytraced) — Design Specification

**Date:** 2026-12-29
**Size:** Small–Medium focused feature (`formats`, `scene`, `renderer`, `shaders`, `tests`)
**Status:** Approved

---

## 1. Intent & Why

Chemical and toxic waste liquids in Black Mesa (e.g. Residue Processing's `bm_c2a4a` circular vat and pouring waterfall, `background06`) and Half-Life 2 (`toxicslime`) currently appear flat and motionless for two separate reasons:

1. **Chemical/slime `Water` surfaces (`liquids/slime`, `liquids/slime_cheap`):**
   - Deep murky fog (`$fogcolor {85 170 0}`, `$fogstart 59`, `$fogend 196`) saturates `refractCol` to a 100% uniform flat green.
   - At downward viewing angles with `$reflectamount 0.2`, Schlick Fresnel evaluates to ~2%, and indoor maps have no sun glint — leaving ~98% of the surface as constant `fogColor`, completely hiding the scrolling normal map (`water_frame01_normal`) and any cubemap/planar/raytraced reflections.
2. **Animated `UnlitTwoTexture` chemical surfaces (`liquids/rp_model_slime`, `liquids/!greenslime_beneath`):**
   - These use `AnimatedTexture` on `$basetexture` (`Toxic_Slime_Anim`, 10 frames @ 8 fps) and `LinearRamp` + `TextureTransform` proxies to scroll `$texture2` (`Toxic_Slime_Base`).
   - `vmt.cpp` currently only parses `AnimatedTexture` for `$normalmap`/`$bumpmap` and `TextureScroll` proxies, leaving pouring chemical waterfalls frozen on frame 0 with zero scrolling.

The goal is to add dedicated **normal (rasterized)** and **raytraced** chemical liquid shading alongside full VMT animation/proxy support so chemical vats, pools, and waterfalls visibly churn, glow, and reflect their surroundings.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Animated `$basetexture` & `LinearRamp`+`TextureTransform` proxies:**
  - Parse `AnimatedTexture` targeting `$basetexture` (`base_tex_fps`) and `LinearRamp` + `TextureTransform` (`translateVar` → `$basetexturetransform` / `$texture2transform`) in `libs/formats/src/vmt.cpp`.
  - Upload and animate multi-frame `$basetexture` VTFs on world materials in `WorldRenderer`, so pouring chemical waterfalls and animated slime textures play smoothly.
- **Dedicated chemical `Water` shading (Normal version):**
  - Detect chemical/slime `Water` materials (`$surfaceprop "slime"` or toxic/slime/chemical/acid material paths) and mark them with `SLW_MAT_WATER_CHEMICAL`.
  - Add a shared HLSL helper (`shaders/common/chemical.hlsli`) used by `water.hlsl` that combines the scrolling normal map with multi-layer viscous wave motion, animated glowing sludge/caustic body variation (breaking up flat `fogColor`), shoreline/barrel meniscus foam, and boosted viscous Fresnel + specular sheen from clustered room lights and reflections (`slimeglow`/cubemap/planar).
- **Raytraced chemical shading (RT version):**
  - Use the exact same chemical wave normal function in `shaders/rt_water_prepass.hlsl` so `RayGenWaterReflect` traces reflections off the animated chemical wave surface (making floating barrels, mixer blades, and pipes visibly ripple across the green liquid).
  - Blend RT water reflections cleanly into `water.hlsl`'s chemical Fresnel/sheen curve so RT reflections remain crisp and unmistakable at steep indoor angles.
  - Evaluate `SLW_MAT_UNLIT_TWO_TEX` (two-texture multiply + animated UV scroll) in `shaders/rt_pipeline.hlsl` (`ClosestHitWorld`) so pouring chemical waterfalls appear accurately in secondary RT reflections.
- **Zero regressions on regular water:** Ordinary `$surfaceprop "water"` materials in Half-Life 2 and Black Mesa remain bit-for-bit unchanged.

### Non-Goals
- General-purpose Source MaterialProxy bytecode/expression VM (only `AnimatedTexture` on `$basetexture`/`$normalmap`/`$bumpmap`, `TextureScroll`, and `LinearRamp` + `TextureTransform` translation).
- Geometric vertex displacement / tessellation of water meshes (all wave animation stays per-pixel so water geometry and RT BLAS/TLAS remain static).
- Fluid physics or splash particle emission.

### Anti-Goals
- Do not alter clear/murky non-chemical water shading (`$surfaceprop "water"`).
- Do not grow `WaterMaterialData` beyond 96 bytes or push constants beyond 128 bytes.
- Do not bundle or copy any game assets.

---

## 3. Constraints

- **C++23, no exceptions in runtime targets** (`slw::Result<T>`, `/W4` and `-Wall -Wextra -Wpedantic` warning-free).
- **Scene cache versioning:** Bump `k_scene_cache_version` in `libs/scene/include/slw/scene/scene_cache.hpp` from `18u` to `19u` to serialize `base_tex_fps` and `is_chemical_water` on `SceneMaterial`.
- **Vulkan 1.3 & Shader layout:** Keep `WaterMaterialData` at 96 bytes (`static_assert`), keep push constants `<= 128` bytes, and verify with `VK_LAYER_VALIDATE_SYNC=1` (0 `[ERR]` messages).
- **Portability:** `libs/formats` and `libs/scene` remain free of Win32/Vulkan headers.

---

## 4. Approaches Considered

### Approach A — Dedicated Chemical/Slime Liquid Shader (Normal + RT) *(Selected)*
- **What it does:** Adds `AnimatedTexture` (`$basetexture`) and `LinearRamp`+`TextureTransform` proxy support, plus a dedicated chemical liquid shading path (`shaders/common/chemical.hlsli`) shared by `water.hlsl` (normal + RT composite) and `rt_water_prepass.hlsl` (RT reflection normals), with `SLW_MAT_UNLIT_TWO_TEX` support in `rt_pipeline.hlsl`.
- **Tradeoffs:** Medium shader/renderer scope, but breaks up flat murky fog into visibly churning, glowing viscous chemical waves with matching raytraced reflections.

### Approach B — Strict Source Parity Only
- **What it does:** Adds the VMT animation/proxy fixes and slightly raises minimum Fresnel on murky water without a dedicated chemical wave-body shading pass.
- **Tradeoffs:** Smaller shader diff, but deep indoor slime pools still look mostly like flat dark green water with faint ripples rather than animated chemical sludge.

### Why Approach A Was Chosen
Deep indoor chemical vats like `bm_c2a4a` saturate water fog to a constant color and lack directional sunlight. A dedicated chemical shading branch keeps normal water untouched while giving toxic/slime pools unmistakable animated wave motion in both rasterized and raytraced modes.

---

## 5. Decided Design

### 5.1 VMT Proxy Parsing (`libs/formats`)
- Extend `VmtMaterial` (`libs/formats/include/slw/formats/vmt.hpp`) with:
  - `float base_tex_fps = 0.0f;`
- In `libs/formats/src/vmt.cpp`:
  - In `AnimatedTexture` proxy parsing: when `animatedtexturevar` is `$basetexture`, store `base_tex_fps` (clamped `[0.5, 120.0]`).
  - Add `LinearRamp` + `TextureTransform` proxy parsing:
    - Collect `LinearRamp` proxies targeting `$<var>[0]` / `$<var>[1]` (recording `rate` into a `glm::vec2` velocity map keyed by lowercase variable name, e.g. `"$tex2offset"`).
    - When a `TextureTransform` proxy references `translateVar` matching a collected ramp variable, apply its velocity to `base_tex_scroll` (when `resultVar == "$basetexturetransform"`) or `tex2_scroll` (when `resultVar == "$texture2transform"`), unless already set by `TextureScroll`.

### 5.2 Scene IR & Cache (`libs/scene`)
- Extend `SceneMaterial` (`libs/scene/include/slw/scene/scene_ir.hpp`):
  - `float base_tex_fps = 0.0f;`
  - `bool is_chemical_water = false;`
- In `libs/scene/src/scene_builder.cpp`:
  - Copy `sm.base_tex_fps = vmt.base_tex_fps;`.
  - When loading `sm.base_texture_idx`, pass `load_all_frames = (vmt.base_tex_fps > 0.0f)` so multi-frame VTFs like `Toxic_Slime_Anim.vtf` decode all frames.
  - Set `sm.is_chemical_water = (vmt.shader == formats::ShaderKind::Water) && is_chemical_material(vmt.surface_prop, vmt_path)` where `is_chemical_material` matches `surface_prop == "slime"` or path keywords (`"slime"`, `"toxic"`, `"chemical"`, `"acid"`).
- Bump `k_scene_cache_version` from `18u` to `19u` in `libs/scene/include/slw/scene/scene_cache.hpp` and serialize/deserialize `base_tex_fps` and `is_chemical_water` in `libs/scene/src/scene_cache.cpp`.

### 5.3 Renderer Multi-Frame Base Texture & Chemical Water Flag (`libs/renderer`)
- **Flag:** Define `SLW_MAT_WATER_CHEMICAL = 1u << 25u` (aliasing `SLW_MAT_SSBUMP`, which `Water` never uses) in `shaders/common/types.hlsli` and `k_mat_flag_water_chemical` in `libs/renderer/src/world_renderer_internal.hpp`.
- **Chemical water flag wiring:** In `world_renderer_scene.cpp`, when `m.is_chemical_water` is true, OR `k_mat_flag_water_chemical` into `cwm.static_gpu.flags`. Also ensure a default slow scroll velocity (`(0.015, 0.012)` / `(-0.020, 0.018)`) is applied if a chemical `Water` VMT omits `$scroll1`/`$scroll2`.
- **Animated `$basetexture` on world materials:**
  - In `GpuMaterial` (`world_renderer_internal.hpp`), store `std::vector<uint32_t> base_frame_bindless;` and `float base_tex_fps = 0.0f;`.
  - In `world_renderer_scene.cpp`, when `m.base_tex_fps > 0.0f` and the decoded `SceneTexture` has `frames > 1`, upload frames `1..min(frames, 64)` into bindless slots (reusing the same deduplicated frame cache pattern used for animated water normals).
  - In `world_renderer_draws.cpp` (`build_world_draw_data`), when `mat.base_frame_bindless.size() > 1` and `mat.base_tex_fps > 0.0f`, select the current frame index from `frame_time * mat.base_tex_fps` mod `frame_count` and write it into `wd.base_tex_index`.

### 5.4 Normal & Raytraced Chemical Shaders (`shaders/`)
- **New shared header `shaders/common/chemical.hlsli`:**
  - `EvalChemicalWaveField(float3 worldPos, float2 uv, float2 scroll0, float2 scroll1, float3 tNormal, float timeSec)` → returns a `ChemicalWaveSample`:
    - `float2 waveSlope`: combines the VMT normal map (`tNormal.xy`) with two counter-drifting procedural viscous swell layers in world XY space so large vats and pools show unmistakable, smooth, non-repeating wave motion even when `$normalmap` is single-frame or subtle.
    - `float crestMask`: `[0, 1]` animated wave crest / caustic ridge factor used to modulate the chemical body color (brighter radioactive-green crests, deeper darker troughs) so deep opaque chemical pools never collapse to flat solid `fogColor`.
    - `float boilPattern`: subtle slow bubbling/roiling surface cellular variation.
- **Normal version (`shaders/water.hlsl`):**
  - When `(wm.flags & SLW_MAT_WATER_CHEMICAL) != 0u && aboveWater`:
    - Evaluate `EvalChemicalWaveField(...)` and add its slope into `waveXY` (alongside any rotor wash).
    - Compute a viscous chemical Fresnel curve with a higher base reflectance floor (`F0 ≈ 0.06` and stronger grazing ramp) so overhead reflections (`liquids/slimeglow` / cubemap / planar / RT) remain visible even at steep downward angles.
    - Modulate the fogged/refracted chemical body with `crestMask` and `boilPattern` (deepening troughs to ~0.72× `fogColor`, brightening crests and caustic veins up to ~1.35× with a subtle emissive radioactive glow), and add soft glowing chemical meniscus foam along shorelines and immersed props/barrels using `submergedDepth`.
    - Keep clustered dynamic light specular (`EvalClusteredWaterSpecular`) and GGX sun glint active with a slightly broader viscous roughness (`~0.16–0.24`) so overhead room lights produce broad moving highlights across the waves.
- **Raytraced version (`shaders/rt_water_prepass.hlsl`, `shaders/water.hlsl`, `shaders/rt_pipeline.hlsl`):**
  - `rt_water_prepass.hlsl`: When `(wm.flags & SLW_MAT_WATER_CHEMICAL) != 0u`, evaluate the exact same `EvalChemicalWaveField` slope to output the animated chemical `waveN` to the RT water normal prepass target. `RayGenWaterReflect` traces reflections directly off this animated normal map, causing barrels, mixer blades, walls, and pipes to ripple across the chemical waves.
  - `water.hlsl`: When `SLW_FRAME_META_RT_WATER` is active on a chemical surface, blend the ray-traced reflection (`rtWater.rgb`) using the chemical Fresnel curve (tinted subtly toward the chemical surface sheen) so RT reflections integrate naturally with the glowing viscous waves.
  - `rt_pipeline.hlsl` (`ClosestHitWorld`): When `(geom.matFlags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u`, sample `geom.baseTex2Index` and multiply into `baseRgb` so pouring chemical waterfalls (`rp_model_slime`) appear correctly in secondary RT reflections.

### 5.5 Verification & Acceptance Criteria
- **Unit tests (`ctest`):**
  - `vmt` tests for `AnimatedTexture` on `$basetexture` (`base_tex_fps`) and `LinearRamp` + `TextureTransform` proxy scrolling (matching `rp_model_slime.vmt` and `!greenslime_beneath.vmt`).
  - `scene_cache` round-trip test verifying `SLWC` v19 preserves `base_tex_fps` and `is_chemical_water`.
- **Build & Validation:**
  - Both `win-clang-debug` and `win-clang-release` build cleanly with 0 warnings and pass `ctest` 100%.
  - `VK_LAYER_VALIDATE_SYNC=1` screenshot checks on `bms:bm_c2a4a` (both normal and RT water modes) and `hl2:background01` produce 0 `[ERR]` messages.
- **Visual inspection:**
  - Capture screenshots of `bms:bm_c2a4a` at two timestamps (e.g. `t = 0s` and `t = 1.5s`) in both normal and RT modes to confirm visible animated waves on the vat, rippling reflections of barrels/mixer in RT mode, and animated scrolling on the pouring waterfall.
  - Confirm `hl2:background01` water renders identically with zero regressions.

---

## 6. What's Left to the Builder

- Exact tuning constants (wave frequencies, crest contrast, meniscus foam width, viscous roughness, and Fresnel floor) verified visually against `bm_c2a4a` screenshots in both normal and RT modes.
- Exact camera position/angle flags for `slw-viewer` verification captures of the `bm_c2a4a` vat room.
