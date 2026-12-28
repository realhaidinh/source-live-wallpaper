# Source Effects & Binary `.pcf` Particle System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement native Source effect entities (`point_tesla`, `env_fire`, `env_steam`, `env_spark`), a bounds-checked binary DMX `.pcf` parser with `info_particle_system` runtime, and a unified instanced GPU particle/ribbon renderer.

**Architecture:** `libs/formats` parses `SpriteCard` VMTs, VTF `RSRC_SHEET` sprite-sheet UVs, `particles_manifest.txt`, and binary DMX `.pcf` files. `libs/scene` lazily resolves only map-referenced `.pcf` systems and effect materials (caching them in `SLWC v20`). `libs/sim` simulates native effect entities and `.pcf` systems at 20 Hz, publishing compact `ParticleInstanceSnapshot` entries in `SimSnapshot::particles`. `libs/renderer` interpolates snapshots and draws all particles/beams in 1–2 instanced `vkCmdDraw` calls via a host-visible per-instance vertex buffer ring and `shaders/particle.hlsl` without modifying Vulkan Set 0 descriptors.

**Tech Stack:** C++23 (`slw_no_exceptions`, `std::expected` / `slw::Result`), EnTT (`ENTT_NOEXCEPTION`), GLM, Vulkan 1.3 + DXC HLSL (`vs_6_6`/`ps_6_6`), doctest (`slw_tests`, `slw_rhi_tests`).

**Spec:** [docs/superpowers/specs/2026-12-29-source-effects-and-pcf-design.md](file:///e:/dev/source-live-wallpaper/docs/superpowers/specs/2026-12-29-source-effects-and-pcf-design.md)

## Global Constraints

- C++23, STL-style `snake_case` naming (`PascalCase` types, `m_` privates, `k_` constants), `-Wall -Wextra -Wpedantic` / `/W4` warning-free, no exceptions (`slw_no_exceptions`, `slw::Result<T>`).
- Portable libraries (`libs/formats`, `libs/scene`, `libs/sim`) must remain free of Win32 and Vulkan headers.
- Every binary parser (`libs/formats/src/pcf.cpp`, `libs/formats/src/vtf.cpp`, `libs/scene/src/scene_cache.cpp`) must use `std::span<const std::byte>` with overflow-safe bounds checks (`slw::util::BinaryReader`, `has_range`, `has_array_range`).
- Bump `k_scene_cache_version` from `19u` to `20u` in `libs/scene/include/slw/scene/scene_cache.hpp`.
- Keep push constants `<= 128` bytes (`ParticlePushConstants == 112 B`), `static_assert(sizeof(GpuParticleInstance) == 64)`, and keep Vulkan Set 0 bindings `0..29` untouched.
- Both `win-clang-debug` and `win-clang-release` must build cleanly and pass `ctest` 100%, and `VK_LAYER_VALIDATE_SYNC=1` must report 0 shader/sync `[ERR]` messages.

## Review Focus

- **Malformed/truncated `.pcf` DMX input (cyclic child references, absurd element/attribute/string counts, out-of-bounds string indices):** Parser must return `slw::Error` cleanly without OOB reads, integer overflow, or infinite recursion (pinned in Task 2).
- **Missing or empty VMT/VTF for an effect entity (`point_tesla` custom texture absent, or `.pcf` referencing a missing VMT):** Scene builder and renderer must fall back cleanly to procedural soft glow (`tex_index = 0xFFFFFFFFu`) without crashing or dropping the emitter (pinned in Tasks 3 & 4).
- **Particle budget overflow (dense emitters or many active systems exceeding 8,192 particles):** `SimWorld` must enforce `k_max_snapshot_particles` (and `ParticleDetail` scaling) without vector reallocation thrash or GPU ring-buffer overflow (pinned in Tasks 4 & 5).
- **Parented effect entities (`ams_tesla` / `burst_spark` on `chamber_ams_rotor`, `spark_cap_fall` on `cap_fall`) and Entity I/O toggling (`TurnOn`/`TurnOff`/`DoSpark`/`Start`/`Stop`):** Effects must track live parent world transforms and honor I/O state transitions immediately (pinned in Tasks 5 & 6).
- **Zero-length ribbon/normal degenerate cases (`prev_pos == curr_end`, zero-length `axis` in `particle.hlsl`):** Shader must guard `length(axis) <= 1e-5f` and `cross(axis, toCam)` degeneracies so no `NaN` pixels enter HDR/bloom (pinned in Task 4).

---

### Task 1: VMT `SpriteCard` & VTF `RSRC_SHEET` Sprite-Sheet Support

**Files:**
- Modify: `libs/formats/include/slw/formats/vmt.hpp`
- Modify: `libs/formats/src/vmt.cpp`
- Modify: `libs/formats/include/slw/formats/vtf.hpp`
- Modify: `libs/formats/src/vtf.cpp`
- Test: `tests/test_materials.cpp`

**Interfaces:**
- Produces:
  - `ShaderKind::SpriteCard` in `slw::formats::ShaderKind`.
  - `VmtMaterial::overbright_factor` (`float = 1.0f`) and `VmtMaterial::add_self` (`float = 0.0f`).
  - `struct VtfSheetFrame { glm::vec4 uv_min_max{ 0.0f, 0.0f, 1.0f, 1.0f }; float duration = 0.0f; };`
  - `struct VtfSheetSequence { uint32_t sequence_id = 0; bool clamp = false; std::vector<VtfSheetFrame> frames; };`
  - `VtfTexture::sheet_sequences` (`std::vector<VtfSheetSequence>`).

- [ ] **Step 1: Write failing tests in `tests/test_materials.cpp`**

Add doctest cases asserting:
1. Parsing a `SpriteCard` VMT with `"$basetexture" "particle/fire"`, `"$overbrightfactor" "2.5"`, `"$addself" "0.6"`, `"$translucent" "1"` yields `shader == ShaderKind::SpriteCard`, `overbright_factor == Approx(2.5f)`, `add_self == Approx(0.6f)`, and clamps/sanitizes NaN/negative values.
2. Parsing a synthetic VTF 7.3+ buffer with a valid `RSRC_SHEET` (`0x10`, `'S','H','T',0`) resource chunk extracts sequence IDs, clamp flags, frame durations, and `(u0, v0, u1, v1)` rects; truncated/malformed `RSRC_SHEET` chunks are ignored safely without failing VTF decode.

- [ ] **Step 2: Run `slw_tests` to verify failure**

Run: `ctest --preset win-clang-debug -R slw_tests --output-on-failure`
Expected: FAIL (compile error: `ShaderKind::SpriteCard` / `sheet_sequences` not defined).

- [ ] **Step 3: Implement `SpriteCard` VMT parsing and VTF `RSRC_SHEET` parsing**

- In `libs/formats/include/slw/formats/vmt.hpp` & `src/vmt.cpp`: add `ShaderKind::SpriteCard`, map `"spritecard"` in shader classification, parse `$overbrightfactor` (clamped `[0.0f, 16.0f]`) and `$addself` (clamped `[0.0f, 1.0f]`).
- In `libs/formats/include/slw/formats/vtf.hpp` & `src/vtf.cpp`: parse VTF 7.3+ resource entry with tag `{ 0x10, 0x00, 0x00 }` (`RSRC_SHEET` — format version 0/1: `uint32_t version`, `uint32_t num_seqs`, per-sequence `uint32_t seq_id`, `uint32_t clamp`, `uint32_t num_frames`, `float total_time`, per-frame `float duration` + 1 or 4 `(u0, v0, u1, v1)` float4s depending on version) using `slw::util::BinaryReader` with strict bounds checks.

- [ ] **Step 4: Build & run `slw_tests`**

Run: `cmake --build --preset win-clang-debug --target slw_tests && ctest --preset win-clang-debug -R slw_tests --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add libs/formats/include/slw/formats/vmt.hpp libs/formats/src/vmt.cpp libs/formats/include/slw/formats/vtf.hpp libs/formats/src/vtf.cpp tests/test_materials.cpp
git commit -m "feat(formats): add SpriteCard VMT fields and VTF RSRC_SHEET parser"
```

---

### Task 2: Binary DMX `.pcf` Parser & `particles_manifest.txt` Loader

**Files:**
- Create: `libs/formats/include/slw/formats/pcf.hpp`
- Create: `libs/formats/src/pcf.cpp`
- Modify: `libs/formats/CMakeLists.txt`
- Create: `tests/test_pcf.cpp`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Produces (`namespace slw::formats`):
  - `Result<std::vector<std::string>> parse_particles_manifest(std::string_view text);`
  - `enum class PcfEmitterKind : uint8_t { Unknown, Continuously, Instantaneously };`
  - `enum class PcfInitKind : uint8_t { Unknown, LifetimeRandom, RadiusRandom, AlphaRandom, ColorRandom, RotationRandom, RotationSpeedRandom, PositionWithinSphere, PositionWithinBox, VelocityRandom, SequenceRandom };`
  - `enum class PcfOpKind : uint8_t { Unknown, MovementBasic, AlphaFadeAndDecay, AlphaFadeInSimple, AlphaFadeOutSimple, AlphaFadeInRandom, AlphaFadeOutRandom, RadiusScale, ColorFade, RotationBasic, RotationSpinRoll, PositionLockToCp, LifespanDecay, SequenceLifetime, OscillateScalar };`
  - `enum class PcfForceKind : uint8_t { Unknown, RandomForce, TwistAroundAxis, PullTowardsCp };`
  - `enum class PcfRendererKind : uint8_t { Unknown, AnimatedSprites, Trail, Rope };`
  - Typed structs `PcfEmitter`, `PcfInitializer`, `PcfOperator`, `PcfForce`, `PcfRenderer`, `PcfChildRef`, `PcfSystemDef`, `ParsedPcfFile`.
  - `Result<ParsedPcfFile> parse_pcf(std::span<const std::byte> data);`
  - `bool pcf_buffer_contains_any_name(std::span<const std::byte> data, std::span<const std::string> names) noexcept;` (fast pre-filter on DMX binary string table before full parse).

- [ ] **Step 1: Write failing tests in `tests/test_pcf.cpp`**

Add doctest cases covering:
1. `parse_particles_manifest` strips leading `!` precache prefixes and normalizes slashes.
2. Synthetic binary DMX v2 `.pcf` fixture with 2 `DmeParticleSystemDefinition`s (parent + child), `emit_continuously`, `Lifetime Random`, `Radius Random`, `Movement Basic`, `Alpha Fade and Decay`, `render_animated_sprites`, plus an unknown operator and a `constraints` entry — asserts exact parsed values and that unknown ops/constraints do not fail parsing.
3. Fuzz/adversarial tests: truncated header, bad magic, `enc_ver = 99`, out-of-bounds string table index, `element_count = 0xFFFFFFFF`, cyclic child reference (`A -> B -> A`) — all return error or terminate cleanly without crash/OOB.
4. Real-game integration test (skipped if Black Mesa/HL2 not installed): parses `particles/particles_manifest.txt` and `particles/c1a1x_effects.pcf` (`c1a1a_testroom_fog`) and `particles/c1a4x_blastpit.pcf` (`c1a4e_slimefall_small`, `c1a4e_slimefall_splash`) from VFS with 0 errors.

- [ ] **Step 2: Register `src/pcf.cpp` and `test_pcf.cpp` in CMake and verify failure**

Run: `cmake --build --preset win-clang-debug --target slw_tests`
Expected: FAIL (`pcf.hpp` not implemented yet).

- [ ] **Step 3: Implement `libs/formats/include/slw/formats/pcf.hpp` and `libs/formats/src/pcf.cpp`**

Implement bounds-checked DMX binary v2–v5 reader using `slw::util::BinaryReader`:
- Parse `<!-- dmx encoding binary N format pcf M -->\n\0`.
- Read string table (uint16 count/indices for v2, uint32 for v3–v5; cap at remaining bytes).
- Read element headers (`type_idx`, `name_idx`, 16-byte GUID) and element attribute bodies (all 28 DMX scalar + array attribute types, capping counts).
- Extract `DmeParticleSystemDefinition` elements from root `particleSystemDefinitions` into `ParsedPcfFile::systems`.
- Implement `pcf_buffer_contains_any_name` by scanning the DMX string table only.

- [ ] **Step 4: Build & run `slw_tests`**

Run: `cmake --build --preset win-clang-debug --target slw_tests && ctest --preset win-clang-debug -R slw_tests --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add libs/formats/include/slw/formats/pcf.hpp libs/formats/src/pcf.cpp libs/formats/CMakeLists.txt tests/test_pcf.cpp tests/CMakeLists.txt
git commit -m "feat(formats): add bounds-checked binary DMX .pcf particle parser"
```

---

### Task 3: Scene IR, `.pcf` & Effect Resolution, and SLWC v20 Cache

**Files:**
- Modify: `libs/scene/include/slw/scene/scene_ir.hpp`
- Modify: `libs/scene/include/slw/scene/scene_cache.hpp`
- Modify: `libs/scene/src/scene_builder.cpp`
- Modify: `libs/scene/src/scene_cache.cpp`
- Test: `tests/test_scene.cpp`

**Interfaces:**
- Consumes: `slw::formats::parse_particles_manifest`, `slw::formats::parse_pcf`, `slw::formats::pcf_buffer_contains_any_name`, `VtfTexture::sheet_sequences`, `VmtMaterial::overbright_factor`, `VmtMaterial::add_self`.
- Produces:
  - `SceneMaterial::overbright_factor`, `SceneMaterial::add_self`.
  - `SceneTexture::sheet_sequences` (`std::vector<formats::VtfSheetSequence>`).
  - `struct SceneParticleSystem { formats::PcfSystemDef def; uint32_t material_index = k_invalid_index; uint32_t frame_count = 1u; };`
  - `struct SceneEffectDefaults { uint32_t tesla_mat = k_invalid_index; uint32_t fire_mat = k_invalid_index; uint32_t steam_mat = k_invalid_index; uint32_t spark_mat = k_invalid_index; };`
  - `struct SceneEffectAmbient { uint32_t entity_id = k_invalid_index; glm::vec3 ambient_rgb{ 1.0f }; };`
  - `WorldScene::particle_systems`, `WorldScene::effect_defaults`, `WorldScene::effect_ambients`, `WorldScene::tesla_entity_materials` (map/vec of `{entity_id, material_index}`).
  - `k_scene_cache_version = 20u`.

- [ ] **Step 1: Write failing tests in `tests/test_scene.cpp`**

Add doctest cases asserting:
1. `SLWC v20` round-trip preserves `SceneMaterial::overbright_factor`/`add_self`, `SceneTexture::sheet_sequences`, `WorldScene::particle_systems`, `WorldScene::effect_defaults`, and `WorldScene::effect_ambients`, and rejects v19 caches cleanly.
2. Real-game test (when Black Mesa installed): `load_world_scene_from_vfs` on `bms:background03` populates `particle_systems` containing `c1a1a_testroom_fog` and loads `effect_defaults` + `tesla_entity_materials` without warnings; missing VMT on a synthetic effect falls back to `k_invalid_index` cleanly.

- [ ] **Step 2: Run `slw_tests` to verify failure**

Run: `cmake --build --preset win-clang-debug --target slw_tests`
Expected: FAIL (`k_scene_cache_version == 20u` / new fields not defined).

- [ ] **Step 3: Implement Scene IR extensions, `scene_builder` `.pcf`/effect loading, and SLWC v20 serialization**

- In `scene_builder.cpp`:
  - Copy `overbright_factor` and `add_self` to `SceneMaterial`, and `sheet_sequences` to `SceneTexture`.
  - When map contains `point_tesla`, `env_fire`, `env_steam`, `env_spark`, or `info_particle_system`:
    - Load `effect_defaults` materials (`sprites/lgtning.vmt`, `effects/fire_cloud1.vmt` or `sprites/flamelet1.vmt`, `particle/particle_smokegrenade.vmt`, `effects/spark.vmt`) with `load_all_frames = true` (leaving `k_invalid_index` on miss — never failing scene build).
    - Load custom `point_tesla` `texture` VMTs into `tesla_entity_materials`.
    - Sample `bsp.sample_ambient_cube(origin)` average into `effect_ambients` for `env_steam` and `info_particle_system` entities.
    - For `info_particle_system`, scan `particles_manifest.txt` using `pcf_buffer_contains_any_name`, parse only matching `.pcf` files, resolve recursive children (with cycle guard!), and load each system's `material` with `load_all_frames = true`.
- Bump `k_scene_cache_version` to `20u` and serialize/deserialize all new fields with bounds checks in `scene_cache.cpp`.

- [ ] **Step 4: Build & run `slw_tests`**

Run: `cmake --build --preset win-clang-debug --target slw_tests && ctest --preset win-clang-debug -R slw_tests --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add libs/scene/include/slw/scene/scene_ir.hpp libs/scene/include/slw/scene/scene_cache.hpp libs/scene/src/scene_builder.cpp libs/scene/src/scene_cache.cpp tests/test_scene.cpp
git commit -m "feat(scene): resolve map-referenced .pcf systems and bump SLWC cache to v20"
```

---

### Task 4: Instanced GPU Particle & Ribbon Renderer (`shaders/particle.hlsl`)

**Files:**
- Create: `shaders/particle.hlsl`
- Modify: `shaders/CMakeLists.txt`
- Modify: `libs/sim/include/slw/sim/sim_snapshot.hpp`
- Modify: `libs/renderer/include/slw/renderer/world_renderer.hpp` (if needed for snapshot/particle types)
- Create: `libs/renderer/src/world_renderer_particles.cpp`
- Modify: `libs/renderer/CMakeLists.txt`
- Modify: `libs/renderer/src/world_renderer_internal.hpp`
- Modify: `libs/renderer/src/world_renderer.cpp`
- Modify: `libs/renderer/src/world_renderer_resources.cpp`
- Modify: `libs/renderer/src/world_renderer_frame.cpp`
- Modify: `libs/renderer/src/world_renderer_passes.cpp`
- Modify: `libs/renderer/src/world_renderer_scene.cpp`
- Test: `tests/test_rhi.cpp` or `tests/test_rt_scene.cpp` (layout/compile check + Sync Validation)

**Interfaces:**
- Produces:
  - `ParticleInstanceSnapshot` and `SimSnapshot::particles` in `libs/sim/include/slw/sim/sim_snapshot.hpp`.
  - `GpuParticleInstance` (64 B, `static_assert(sizeof == 64)`), `ParticlePushConstants` (112 B, `static_assert(sizeof == 112)`).
  - `WorldRenderer::Impl::upload_and_draw_particles(VkCommandBuffer cmd, const glm::mat4& view_proj, const glm::vec3& cam_pos, const glm::vec3& cam_right, const glm::vec3& cam_up, bool sky3d, uint32_t& io_draw_calls, uint32_t& io_pipe_binds, uint32_t& io_push_bytes)`.
  - Pipelines: `vk_particle_alpha_pipe` (`ONE, ONE_MINUS_SRC_ALPHA`, depth test ON, depth write OFF) and `vk_particle_additive_pipe` (`SRC_ALPHA, ONE`, depth test ON, depth write OFF).

- [ ] **Step 1: Define `ParticleInstanceSnapshot` in `sim_snapshot.hpp` and `GpuParticleInstance` / `ParticlePushConstants` in `world_renderer_internal.hpp`**

Pin exact `static_assert(sizeof(GpuParticleInstance) == 64)` and `static_assert(sizeof(ParticlePushConstants) == 112)`.

- [ ] **Step 2: Write `shaders/particle.hlsl` and register `particle_vs.spv`, `particle_alpha_ps.spv`, `particle_additive_ps.spv` in `shaders/CMakeLists.txt`**

Implement 3 vertex-expansion modes in `VSMain` (billboard `0`, camera-facing ribbon/streak `1` with degenerate `length(axis) <= 1e-5f` and `cross` guards returning collapsed zero-area quad, world-aligned quad `2` around unit normal `axis`). In `PSMain`, sample `g_textures[texIndex]` or fallback procedural soft radial glow (`texIndex == 0xFFFFFFFFu`), multiply by HDR color & `overbright`, apply `EvalFog`, and output premultiplied `float4(rgb * alpha, alpha * saturate(1.0 - addSelf))` for alpha mode or `float4(rgb, alpha)` for additive mode.

- [ ] **Step 3: Implement `world_renderer_particles.cpp` and wire into `WorldRenderer` lifecycle & translucent passes**

- Allocate 3-slot host-visible per-instance vertex buffer ring (`k_max_particles = 8192`, 512 KiB/slot).
- On frame update, interpolate `SimSnapshot::particles` (`prev -> curr`), resolve `mat.base_frame_bindless[frame_index % n_frames]` (or `0xFFFFFFFFu` when material is invalid), split into alpha-blended (sorted back-to-front) and additive (unsorted), upload into the current ring slot, and draw in `world_renderer_passes.cpp` right after `draw_sprite_list` (both 3D skybox and world).
- Rebuild `vk_particle_alpha_pipe` / `vk_particle_additive_pipe` on MSAA sample count changes.

- [ ] **Step 4: Build Debug & Release, run `ctest`, and verify `VK_LAYER_VALIDATE_SYNC=1`**

Run: `cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure`
Run: `VK_LAYER_VALIDATE_SYNC=1 .\build\win-clang-debug\tools\viewer\slw-viewer.exe --map background01 --screenshot scratch\bg01_p.bmp`
Expected: 0 warnings, 100% tests passed, 0 `[ERR]` validation messages.

- [ ] **Step 5: Commit**

```powershell
git add shaders/particle.hlsl shaders/CMakeLists.txt libs/sim/include/slw/sim/sim_snapshot.hpp libs/renderer/
git commit -m "feat(renderer): add instanced GPU particle and ribbon pass"
```

---

### Task 5: Native Source Effect Entities (`point_tesla`, `env_fire`, `env_steam`, `env_spark`) in `SimWorld`

**Files:**
- Modify: `libs/sim/include/slw/sim/sim_components.hpp`
- Modify: `libs/sim/include/slw/sim/sim_world.hpp`
- Create: `libs/sim/src/sim_effects.cpp`
- Modify: `libs/sim/CMakeLists.txt`
- Modify: `libs/sim/src/sim_world.cpp`
- Modify: `libs/sim/src/sim_world_io.cpp`
- Modify: `libs/sim/src/sim_world_systems.cpp`
- Modify: `apps/daemon/src/main.cpp` & `tools/viewer/main.cpp` (pass scene effect metadata into `SimWorld::set_effect_data(...)` — check all `SimWorld::load` call sites)
- Test: `tests/test_sim.cpp`

**Interfaces:**
- Consumes: `ParticleInstanceSnapshot`, `SceneEffectDefaults`, `SceneEffectAmbient`, `SimWorld::m_io_queue`, `ParentComponent`, `SimSoundEvent`.
- Produces:
  - `SimEntityKind::PointTesla`, `EnvFire`, `EnvSteam`, `EnvSpark`.
  - `SimWorld::set_effect_data(const scene::WorldScene& scene)` (or portable struct/span overload keeping `libs/sim` decoupled from `libs/scene` — check existing `libs/sim` dependencies first!).
  - `SimWorld::run_effects_system()` publishing active native particles/beams into `SimSnapshot::particles` and dynamic fire flicker lights into `SimSnapshot::lights`.

- [ ] **Step 1: Write failing tests in `tests/test_sim.cpp`**

Add doctest cases covering:
1. `point_tesla` parented to `func_rotating`: `DoSpark` emits jagged multi-segment ribbon particles anchored at the rotating world origin, respects `m_Color`/`thick`/`lifetime`, and emits a `SimSoundEvent` when `m_SoundName` is non-empty.
2. `env_fire` with `Start On` + `Infinite Duration`: emits rising flame & ember particles and a flickering orange `LightSnapshot`; `Extinguish` stops emission; `StartFire` resumes.
3. `env_steam` with `InitialState=1`: emits directional puffs along `angles` with `StartSize -> EndSize` growth; `TurnOff`/`TurnOn` toggle emission.
4. `env_spark` with `Start On` and `Silent` flag: emits gravity-affected stretched spark streaks; `Silent` suppresses `SimSoundEvent`; `StopSpark`/`SparkOnce` work via I/O.
5. Budget cap test: spawning >8,192 particles across emitters clamps cleanly at `k_max_snapshot_particles` without overflow.

- [ ] **Step 2: Run `slw_tests` to verify failure**

Run: `cmake --build --preset win-clang-debug --target slw_tests`
Expected: FAIL.

- [ ] **Step 3: Implement `libs/sim/src/sim_effects.cpp` and wire Entity I/O + snapshot publishing**

- Parse `point_tesla`, `env_fire`, `env_steam`, `env_spark` in `SimWorld::load`.
- Implement `TurnOn`/`TurnOff`/`DoSpark`, `StartFire`/`Extinguish`/`Enable`/`Disable`, `StartSpark`/`StopSpark`/`ToggleSpark`/`SparkOnce` in `sim_world_io.cpp`.
- In `sim_effects.cpp`: advance deterministic PRNG timers, update active particles/bolts (with gravity, drag, fade, size ramp), snap `point_tesla` endpoints to nearby geometry via `m_nav_collision` raycast when available, and emit `ParticleInstanceSnapshot`s + `env_fire` flicker lights + one-shot `SimSoundEvent`s.
- Wire `SimWorld` effect metadata in `slw-viewer` and `slw-daemon`.

- [ ] **Step 4: Build, run `slw_tests`, and visually verify `bms:background03` & `hl2:background03`**

Run: `cmake --build --preset win-clang-release && ctest --preset win-clang-release --output-on-failure`
Capture `bms:background03` at `sim-time 3.0` and verify orange tesla lightning arcs, floor fires, AMS steam jets, and electrical sparks are all visible and clean.

- [ ] **Step 5: Commit**

```powershell
git add libs/sim/ tools/viewer/ apps/daemon/ tests/test_sim.cpp
git commit -m "feat(sim): implement point_tesla, env_fire, env_steam, and env_spark effects"
```

---

### Task 6: Binary `.pcf` Runtime (`info_particle_system`) in `SimWorld`

**Files:**
- Create: `libs/sim/src/sim_pcf.cpp`
- Modify: `libs/sim/CMakeLists.txt`
- Modify: `libs/sim/include/slw/sim/sim_components.hpp`
- Modify: `libs/sim/include/slw/sim/sim_world.hpp`
- Modify: `libs/sim/src/sim_world.cpp`
- Modify: `libs/sim/src/sim_world_io.cpp`
- Test: `tests/test_sim.cpp`

**Interfaces:**
- Consumes: `formats::PcfSystemDef`, `formats::VtfSheetSequence`, `ParticleInstanceSnapshot`, `ParentComponent`, `SimWorld::m_io_queue`.
- Produces:
  - `SimEntityKind::InfoParticleSystem`, `ParticleSystemComponent`.
  - `SimWorld::run_pcf_system()` executing `.pcf` emitters, initializers, operators, forces, child systems, control points (`cpoint1..7`), and renderers (`render_animated_sprites` including `orientation_type = 2`, `render_trail`, `render_rope`).

- [ ] **Step 1: Write failing tests in `tests/test_sim.cpp`**

Add doctest cases covering:
1. Synthetic `PcfSystemDef` with `emit_continuously`, `Lifetime Random`, `Position Within Sphere`, `Velocity Random`, `Movement Basic`, `Alpha Fade and Decay`, `Radius Scale`, `Color Fade`, `render_animated_sprites`, and a delayed child system — asserts particles spawn, move, fade, trigger child after delay, and obey `Stop`/`Start`/`Kill` Entity I/O.
2. `render_trail` emits stretched ribbon snapshots (`k_particle_ribbon`), `render_rope` connects sequential particles, and `orientation_type = 2` emits `k_particle_world_aligned` with `(0,0,1)` normal.
3. Multi-frame VTF / `RSRC_SHEET` `Sequence Lifetime` advances `frame_index` and `uv_rect` over particle lifetime.
4. Control point attachment (`cpoint1`) and parent entity transform tracking update emission origin dynamically.

- [ ] **Step 2: Run `slw_tests` to verify failure**

Run: `cmake --build --preset win-clang-debug --target slw_tests`
Expected: FAIL.

- [ ] **Step 3: Implement `libs/sim/src/sim_pcf.cpp` and wire `info_particle_system` in `sim_world.cpp` / `sim_world_io.cpp`**

Implement all typed emitters, initializers, operators, forces, recursive child systems (depth-limited to 8 against cycles), control point resolution (`cpoint1..cpoint7`), and renderers (`AnimatedSprites`, `Trail`, `Rope`), respecting `ParticleDetail` budget scaling and emitter ambient tint for non-additive `SpriteCard` materials.

- [ ] **Step 4: Build, run `slw_tests`, and visually verify `bms:background03` & `bms:background06`**

Run: `cmake --build --preset win-clang-release && ctest --preset win-clang-release --output-on-failure`
Capture `bms:background03` (`c1a1a_testroom_fog`) and `bms:background06` (`c1a4e_slimefall_small` + `c1a4e_slimefall_splash`).

- [ ] **Step 5: Commit**

```powershell
git add libs/sim/ tests/test_sim.cpp
git commit -m "feat(sim): add info_particle_system binary .pcf runtime"
```

---

### Task 7: Full Verification, Sync Validation & Docs Update

**Files:**
- Modify: `docs/plans/source_live_wallpaper_implementation_plan.md`

- [ ] **Step 1: Build and test both `win-clang-debug` and `win-clang-release`**

Run:
```powershell
$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vcvars`" && cmake --build --preset win-clang-debug && ctest --preset win-clang-debug --output-on-failure && cmake --build --preset win-clang-release && ctest --preset win-clang-release --output-on-failure"
```
Expected: 0 warnings, 100% tests passed in both Debug and Release.

- [ ] **Step 2: Run `VK_LAYER_VALIDATE_SYNC=1` visual screenshot verification**

Capture and visually inspect `bms:background03` (`t=3.0s`), `bms:background06` (`t=2.0s`), `hl2:background03` (`t=2.0s`), and `hl2:background01` (`t=1.0s`) with `VK_LAYER_VALIDATE_SYNC=1`.
Expected: 0 shader/sync `[ERR]` messages, crisp animated effects on `background03`/`background06`, and zero regressions on `hl2:background01`.

- [ ] **Step 3: Update `docs/plans/source_live_wallpaper_implementation_plan.md` and commit**

Record completion of Source Effects (`point_tesla`, `env_fire`, `env_steam`, `env_spark`) and binary DMX `.pcf` particle system support.
