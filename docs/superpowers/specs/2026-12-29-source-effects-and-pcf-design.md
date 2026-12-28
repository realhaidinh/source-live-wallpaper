# Source Effects & Binary `.pcf` Particle System — Design Spec

**Date:** 2026-12-29  
**Status:** Draft (pending user approval)  
**Scope:** Native Source effect entities (`point_tesla`, `env_fire`, `env_steam`, `env_spark`) + full binary DMX `.pcf` parser and `info_particle_system` runtime + unified instanced GPU particle/beam renderer.

---

## 1. Intent & Why

Maps in Half-Life 2 and Black Mesa — most visibly Black Mesa `background03` (the destroyed Anti-Mass Spectrometer test chamber), `background06` (slimefall & splash particles), and HL2 `background03` (fires) — rely heavily on Source's built-in effect entities and `.pcf` particle systems for atmosphere and motion. Today none of `point_tesla`, `env_fire`, `env_steam`, `env_spark`, or `info_particle_system` are simulated or rendered.

This design adds a unified, portable CPU particle/beam simulation in `libs/sim` paired with a single instanced GPU particle/beam pass in `libs/renderer`, plus a bounds-checked binary DMX `.pcf` parser in `libs/formats`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Native Source Effect Entities** (map-driven via BSP keyvalues, parenting, and Entity I/O):
   - **`point_tesla`**: Jagged multi-segment lightning arcs (`beamcount_min/max`, `thick_min/max`, `lifetime_min/max`, `interval_min/max`, `m_flRadius`, `m_Color`, `texture`, parenting to `func_rotating` / physics props, inputs `TurnOn`, `TurnOff`, `DoSpark`).
   - **`env_fire`**: Animated rising flame billboards + glowing embers + optional dynamic flicker light (`firesize`, `fireattack`, `health`, `spawnflags` Start On / Infinite Duration / Smokeless / Start Full, inputs `StartFire`, `Extinguish`, `Enable`, `Disable`).
   - **`env_steam`**: Directional rising/spraying steam puffs (`SpreadSpeed`, `Speed`, `StartSize`, `EndSize`, `Rate`, `JetLength`, `RollSpeed`, `rendercolor`, `renderamt`, `InitialState`, inputs `TurnOn`, `TurnOff`, `JetLength`).
   - **`env_spark`**: Electrical spark showers with gravity + velocity-stretched streaks (`Magnitude`, `TrailLength`, `MaxDelay`, `spawnflags` Start On / Glow / Silent, parenting, inputs `StartSpark`, `StopSpark`, `ToggleSpark`, `SparkOnce`).
2. **Full Binary DMX `.pcf` Parser (`libs/formats`)**:
   - Parse `particles/particles_manifest.txt` and binary DMX `.pcf` files (`encoding binary 2` through `binary 5`, `format pcf 1`, with overflow-safe `std::span<const std::byte>` bounds checks, no exceptions).
   - Extract `DmeParticleSystemDefinition` elements: `material`, `max_particles`, `initial_particles`, `color`, `radius`, `children` (with `delay`), `emitters`, `initializers`, `operators`, `forces`, `constraints`, and `renderers`.
   - Support VTF sprite-sheet metadata (`.sht` / `VTF` `RSRC_SHEET` chunk `0x10` when present) and multi-frame VTFs.
3. **`.pcf` Runtime (`libs/sim`) for `info_particle_system`**:
   - Resolve map-referenced `info_particle_system` entities (`effect_name`, `start_active`, `cpoint1..cpoint7`, `parentname`, inputs `Start`, `Stop`, `Kill`).
   - Simulate core Source `.pcf` emitters, initializers, operators, forces, and renderers (`render_animated_sprites`, `render_trail`, `render_rope`) including recursive child systems.
4. **Unified Instanced GPU Particle/Beam Renderer (`libs/renderer`, `shaders/particle.hlsl`)**:
   - Single host-visible per-instance vertex buffer ring (`k_draw_ring_slots = 3`, `VK_VERTEX_INPUT_RATE_INSTANCE`) — **zero changes** to Vulkan Set 0 descriptor layout.
   - Supports both camera-facing quads and oriented beam/streak ribbons, additive & alpha-blended pipelines, sprite-sheet sub-UVs, fog (`EvalFog`), 3D skybox support, and soft depth fade (optional / graceful when depth is bound).
   - Respects the existing `particles` quality level (`Low` / `Medium` / `High` via spawn-rate / max-particle budget scaling).
5. **Smooth 60–144 FPS Interpolation & Strict Thread Isolation**:
   - `SimWorld` (20 Hz) publishes `prev_pos` + `curr_pos` (and beam endpoints) in `SimSnapshot::particles`; the render thread interpolates at display framerate.

### Non-Goals
- Full Source `.pcf` parity with all 100+ esoteric TF2/Dota/CS:GO operators (unknown operators are parsed cleanly and logged once at debug level without failing the system).
- Full `env_shooter` gib physics spawning (out of scope for this spec; can be added separately if needed).
- GPU-side compute particle simulation or GPU depth-buffer particle collisions.
- Ray-traced reflections of particles (particles render in the main translucent pass, same as `env_sprite`).

### Anti-Goals
- Never break `libs/formats`, `libs/scene`, or `libs/sim` portability (no Win32/Vulkan headers, no exceptions).
- Never eagerly load all 137 `.pcf` files in `particles_manifest.txt` into memory/GPU when a map only uses 1–5 effects.
- Never cause per-quad draw call explosions (must batch by blend mode in instanced draws, not 1 `vkCmdDraw` per particle).

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs |
|---|---|---|
| **A. CPU Simulation + Instanced GPU Sprite/Ribbon Pass (Chosen)** | Parse `.pcf` in `libs/formats`; simulate native effects + `.pcf` systems in `SimWorld` (20 Hz); publish compact `ParticleSnapshot` array in `SimSnapshot`; render via instanced per-instance vertex buffer in `WorldRenderer` (1–2 `vkCmdDraw` calls). | Cleanly handles heterogeneous `.pcf` operators, child systems, control points, parenting, and Entity I/O; 100% unit-testable in `slw_tests`; <0.05 ms CPU and <0.1 ms GPU for typical Source counts (200–2,000 active particles). |
| **B. GPU Compute Simulation + CPU `.pcf` Compiler** | Compile `.pcf` graphs into HLSL compute buffers and run advection on GPU. | High complexity (divergent warps, child spawning, control-point/parent marshaling, multi-stage Sync2 barriers); hard to test in `ctest`; overkill for Source's particle counts. |
| **C. Reuse `draw_sprite_list` Push-Constant Loop** | Feed particles into existing per-sprite 128B push-constant draw loop. | 1 `vkCmdDraw` per quad; lacks sub-UVs, velocity-stretched trails, and beam ribbons. |

**Decision:** **Approach A** (approved by user).

---

## 4. Architecture & Data Flow

```text
VFS (particles_manifest.txt + *.pcf + *.vmt + *.vtf)
   │
   ▼  (cold load, scene_builder.cpp)
libs/formats/pcf   ──► Parse only .pcf files containing effects referenced by the map
   │                   (plus recursive child definitions & referenced VMT/VTF textures)
   ▼
WorldScene (SLWC v20)
   • particle_systems: std::vector<SceneParticleSystem> (parsed definitions + material indices)
   • effect_textures: built-in material indices for tesla/fire/steam/spark fallbacks
   │
   ▼  (SimWorld::load + 20 Hz tick)
libs/sim
   • Native emitters: PointTeslaComponent, EnvFireComponent, EnvSteamComponent, EnvSparkComponent
   • PCF runtime:     ParticleSystemComponent (active instances + child instances + control points)
   • Entity I/O:      TurnOn/TurnOff/DoSpark/StartFire/Extinguish/StartSpark/StopSpark/Start/Stop
   │
   ▼  (TripleBuffer<SimSnapshot>)
SimSnapshot::particles: std::vector<ParticleInstanceSnapshot>
   • prev_pos, curr_pos (or ribbon prev/curr start & end)
   • color (linear/sRGB), alpha, prev_size, curr_size, prev_rot, curr_rot
   • uv_min, uv_max, material_index, flags (additive / ribbon / stretched / sky3d)
   │
   ▼  (Render thread, WorldRenderer)
WorldRenderer (world_renderer_particles.cpp + shaders/particle.hlsl)
   • Interpolate prev -> curr by snapshot alpha
   • Sort alpha-blended particles back-to-front; keep additive particles unsorted in one contiguous run
   • Upload GpuParticleInstance[N] (64 B each) to per-frame host-visible ring vertex buffer
   • Draw in 2 instanced calls: vk_particle_alpha_pipe, vk_particle_additive_pipe
```

---

## 5. Component Specifications

### 5.1 Binary DMX `.pcf` Parser (`libs/formats/include/slw/formats/pcf.hpp`, `libs/formats/src/pcf.cpp`)
- **Manifest parser:** `parse_particles_manifest(std::string_view text)` returns ordered list of `.pcf` virtual paths (stripping leading `!` precache prefixes used by Source).
- **Binary DMX header:** Parse `<!-- dmx encoding binary <enc_ver> format <fmt> <fmt_ver> -->\n\0`.
  - Support `enc_ver` 2 (uint16 string count & indices, uint32 element count), 3, 4, and 5 (uint32 string count & indices).
  - Support all standard DMX attribute types (`ELEMENT`, `INT`, `FLOAT`, `BOOL`, `STRING`, `BINARY`, `TIME`, `COLOR` RGBA8, `VECTOR2`, `VECTOR3`, `VECTOR4`, `QANGLE`, `QUATERNION`, `VMATRIX`, and their array counterparts `15..28`).
  - Every read MUST use `slw::util::BinaryReader` / overflow-safe bounds checks; cap element counts, attribute counts, and string lengths against remaining bytes to remain fuzz-safe.
- **Typed `PcfSystemDef` extraction:**
  - From root `particleSystemDefinitions` array, extract each `DmeParticleSystemDefinition`:
    - `name`, `material` (VMT path), `max_particles` (clamped `[1, 4096]`), `initial_particles`, `base_color` (`glm::vec4`), `base_radius`, `bounding_box_min/max`, `view_model_effect`.
    - `children`: list of `{ child_name, delay, end_cap }`.
    - `emitters`, `initializers`, `operators`, `forces`, `constraints`, `renderers`: parsed into typed structs (`PcfEmitter`, `PcfInitializer`, `PcfOperator`, `PcfForce`, `PcfRenderer`) covering the core Source operator set:
      - **Emitters:** `emit_continuously`, `emit_instantaneously`.
      - **Initializers:** `Lifetime Random`, `Radius Random`, `Alpha Random`, `Color Random`, `Rotation Random`, `Rotation Speed Random`, `Position Within Sphere Random`, `Position Within Box Random`, `Position Along Path Random`, `Velocity Random`, `Velocity Noise`, `Sequence Random`, `Create Within Box`, `Remap Scalar`.
      - **Operators:** `Movement Basic` (gravity, drag), `Alpha Fade and Decay`, `Alpha Fade In Random`, `Alpha Fade Out Random`, `Alpha Fade In Simple`, `Alpha Fade Out Simple`, `Radius Scale`, `Color Fade`, `Rotation Basic`, `Rotation Spin Roll`, `Noise Scalar`, `Oscillate Scalar`, `Position Lock to Control Point`, `Lifespan Decay`, `Sequence Life-Time`.
      - **Forces:** `Random Force`, `Twist Around Axis`, `Pull Towards Control Point`.
      - **Renderers:** `render_animated_sprites`, `render_trail` (velocity-stretched), `render_rope` (ribbon connecting sequential particles).
  - Unrecognized operators are skipped cleanly without failing the parse.
  - **VMT `SpriteCard` support (`libs/formats/include/slw/formats/vmt.hpp`, `libs/formats/src/vmt.cpp`):**
    - Add `ShaderKind::SpriteCard` and parse `$overbrightfactor` (float, default `1.0f`) and `$addself` (float, default `0.0f`).
    - Skip `$blendframes` frame cross-fading in V1 (snap to nearest sequence frame so `GpuParticleInstance` stays 64 B).
  - **`.pcf` `constraints`:** Parsed cleanly into raw/skipped records in `libs/formats/pcf` and skipped by the V1 runtime (no per-particle BVH raycasts in V1).
  - **VTF Sprite Sheet (`RSRC_SHEET`):**
    - Extend `libs/formats/src/vtf.cpp` to optionally parse VTF 7.3+ `RSRC_SHEET` (`'S','H','T',0x00` / tag `0x10`) sequence UV rects (`frames[seq][frame] -> (u0, v0, u1, v1)`) when present, with fallback to full `(0, 0, 1, 1)` UV rect for standard single-image or multi-frame VTFs.

### 5.2 Scene IR & Cache (`libs/scene`)
- Add `SceneParticleSystem` and `SceneEffectDefaults` (material indices for built-in fallback textures: `sprites/lgtning.vmt`, `effects/fire_cloud1.vmt` / `sprites/flamelet1.vmt`, `particle/particle_smokegrenade.vmt`, `effects/spark.vmt` — with procedural white/soft-circle fallback if a mod lacks a specific VMT).
- During `build_world_scene`:
  - Collect all `effect_name` values from `info_particle_system` entities in the BSP.
  - Only if non-empty, read `particles/particles_manifest.txt` and scan `.pcf` files (quick substring check for referenced names before full DMX parse, so maps without matching effects pay near-zero load cost), recursively pulling child definitions and loading their referenced `material` VMT/VTFs (with `load_all_frames = true` for particle textures so multi-frame VTFs support per-particle frame indexing).
  - Also load any custom `texture` VMT referenced by `point_tesla` entities (e.g. `sprites/lgtning.vmt`), and sample the BSP ambient cube average (`bsp.sample_ambient_cube(origin)`) for alpha-blended `env_steam` / `info_particle_system` emitters so non-emissive smoke/steam/fog is naturally scene-lit rather than glowing full-bright in dark rooms.
- Bump `k_scene_cache_version` from `19u` to `20u` in `libs/scene/include/slw/scene/scene_cache.hpp` and serialize/deserialize `particle_systems`, `effect_defaults`, and `SceneMaterial` `overbright_factor` / `add_self`.

### 5.3 Simulation (`libs/sim`)
- **Components (`sim_components.hpp`):**
  - `PointTeslaComponent`: radius, color, beam_count min/max, thick min/max, lifetime min/max, interval min/max, material_index, next_spark_time, active flag, active bolt list (each bolt = polyline of 6–10 jittered 3D vertices from emitter origin to a random point within `radius`, snapping toward nearby BSP geometry via `NavCollision` raycast when available).
  - `EnvFireComponent`: fire_size, fire_attack, health, start_on, infinite, smokeless, active, growth_t, optional linked dynamic orange flicker light.
  - `EnvSteamComponent`: spread_speed, speed, start_size, end_size, rate, jet_length, roll_speed, color, alpha, active, emit_accum.
  - `EnvSparkComponent`: magnitude, trail_length, max_delay, start_on, glow, active, next_spark_time.
  - `ParticleSystemComponent`: system_index, active, start_time, control_point_entities[8], child_timers, local particle pool (capped by quality budget).
- **Entity I/O (`sim_world_io.cpp`):**
  - `PointTesla`: `TurnOn`, `TurnOff`, `DoSpark`.
  - `EnvFire`: `StartFire`, `Extinguish`, `Enable`, `Disable`.
  - `EnvSteam`: `TurnOn`, `TurnOff`, `JetLength`.
  - `EnvSpark`: `StartSpark`, `StopSpark`, `ToggleSpark`, `SparkOnce`.
  - `InfoParticleSystem`: `Start`, `Stop`, `Kill`.
- **Parenting:** All 5 entity kinds participate in existing `ParentComponent` hierarchy updates so effects parented to `chamber_ams_rotor` (`ams_tesla`, `burst_spark`) or `cap_fall` (`spark_cap_fall`) follow their parent's animated/physics world transform.
- **Audio:** Emit one-shot `SimSoundEvent`s for `point_tesla` (`m_SoundName`, if non-empty) and `env_spark` (when `SF_SPARK_SILENT` bit 128 is unset, using soundscript `DoSpark`). Looping fire/steam audio is deferred (maps already provide `ambient_generic` room loops).
- **Snapshot (`sim_snapshot.hpp`):**
  - `ParticleInstanceSnapshot`:
    - `glm::vec3 prev_pos, curr_pos`
    - `glm::vec3 prev_end, curr_end` (ribbon end point when ribbon/stretched, or unit quad normal when world-aligned)
    - `glm::vec3 color` (linear RGB, pre-multiplied by emitter ambient tint for non-additive lit smoke/steam/fog)
    - `float prev_alpha, curr_alpha`
    - `float prev_size, curr_size`
    - `float prev_rot, curr_rot`
    - `glm::vec4 uv_rect` (`u0, v0, u1, v1`)
    - `uint32_t material_index`
    - `uint16_t frame_index` (selects frame in `gm.base_frame_bindless` for multi-frame VTFs)
    - `uint16_t flags` (`k_particle_additive`, `k_particle_ribbon`, `k_particle_world_aligned`, `k_particle_sky3d`)
  - Hard cap per snapshot (`k_max_snapshot_particles = 8192u`, scaled by `ParticleDetail`: Low = 2048 / 0.35× rate, Medium = 4096 / 0.7× rate, High = 8192 / 1.0× rate).

### 5.4 Instanced GPU Particle/Beam Renderer (`libs/renderer`, `shaders/particle.hlsl`)
- **GPU Instance Struct (`GpuParticleInstance`, 64 bytes exact, `static_assert(sizeof == 64)`):**
  - `glm::vec3 pos; float size;` (16 B)
  - `glm::vec3 axis; float rot_or_mode;` (16 B — for billboard: unused/rot; for ribbon/beam: `end - pos`, with `flags` bit distinguishing billboard vs ribbon)
  - `uint32_t packed_color_rg; uint32_t packed_color_ba;` (8 B — f16x4 HDR linear RGBA)
  - `uint32_t packed_uv_min; uint32_t packed_uv_max;` (8 B — unorm16x2 each)
  - `uint32_t tex_index; uint32_t flags;` (8 B — bindless texture slot + additive/ribbon/world-aligned/sky3d flags)
  - `float overbright; float add_self;` (8 B — `SpriteCard` `$overbrightfactor` and `$addself`)
- **Push Constants (`ParticlePushConstants`, 112 bytes <= 128 B):**
  - `float4x4 viewProj` (64 B)
  - `float4 camRightAndPad` (16 B)
  - `float4 camUpAndPad` (16 B)
  - `float4 camPosAndFlags` (16 B)
- **Shader (`shaders/particle.hlsl`):**
  - Vertex shader (`vs_6_6`) expands 6 vertices (`SV_VertexID 0..5`) per instance in 3 modes (via 2 flag bits):
    - **Billboard mode (0):** camera-aligned quad rotated by `rot`, half-extent `size`.
    - **Ribbon / Streak mode (1):** camera-facing quad spanning `pos` to `pos + axis` with half-width `size` (`side = normalize(cross(axis, camPos - mid))`).
    - **World-aligned quad mode (2):** quad lying in the plane perpendicular to unit normal `axis` (for `render_animated_sprites` `orientation_type = 2`, e.g., horizontal splash ripples), rotated by `rot`.
  - Pixel shader (`ps_6_6`) samples `g_textures[texIndex]` at interpolated sub-UV (with fallback procedural soft radial glow when `texIndex == 0xFFFFFFFFu`), multiplies by HDR color/alpha and `overbright`, and applies `EvalFog`. For `vk_particle_alpha_pipe` (premultiplied alpha), outputs `float4(rgb * alpha, alpha * saturate(1.0 - add_self))` so both standard alpha and dual-blend `$addself` `SpriteCard` materials work in one pipeline.
- **Pipelines:** `vk_particle_alpha_pipe` (premultiplied alpha blend `ONE, ONE_MINUS_SRC_ALPHA`, depth test ON, depth write OFF) and `vk_particle_additive_pipe` (additive blend `SRC_ALPHA, ONE`, depth test ON, depth write OFF), built alongside existing sprite pipelines and rebuilt on MSAA changes.
- **Pass ordering:** Rendered in the main translucent pass immediately after `draw_sprite_list` (both 3D skybox and world passes).

---

## 6. Phased Delivery & Verification

1. **Stage 1 — Shared Instanced Renderer + Native Source Effects (`point_tesla`, `env_fire`, `env_steam`, `env_spark`):**
   - Instanced `particle.hlsl` + ring vertex buffer + `SimSnapshot::particles`.
   - Full `SimWorld` simulation & Entity I/O for `point_tesla`, `env_fire`, `env_steam`, `env_spark` (+ dynamic flicker light for `env_fire`).
   - Verified visually on `bms:background03` (lightning arcs, fires, steam jets, sparks) and `hl2:background03` (fires), plus `ctest` unit tests and `VK_LAYER_VALIDATE_SYNC=1`.
2. **Stage 2 — Binary DMX `.pcf` Parser + VTF `RSRC_SHEET` + `info_particle_system` Runtime:**
   - Bounds-checked `libs/formats/pcf` parser + `particles_manifest.txt` loader + SLWC v20 cache serialization.
   - `SimWorld` `.pcf` emitter/initializer/operator/renderer runtime + child systems + control points.
   - Verified visually on `bms:background03` (`c1a1a_testroom_fog`) and `bms:background06` (`c1a4e_slimefall_small`, `c1a4e_slimefall_splash`), plus `ctest` unit/fuzz tests and `VK_LAYER_VALIDATE_SYNC=1`.

---

## 7. What's Left to the Builder

- Exact procedural fallback texture appearance (soft radial circle / spark streak) if a map references an effect whose VMT is absent.
- Exact visual tuning of native `env_fire` flame/ember spawn rates, `env_steam` puff opacity, `env_spark` streak length, and `point_tesla` jaggedness/bolt brightness, verified against `bms:background03` screenshots.
- Exact operator parameter defaults for `.pcf` operators when optional DMX attributes are omitted.
