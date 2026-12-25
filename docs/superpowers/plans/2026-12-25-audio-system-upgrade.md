# Source Audio System Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the map audio engine to full Source Engine 1 fidelity across HL2/EP1/EP2 by adding dynamically loaded Steam Audio (`phonon.dll` v4.8.1 with **Intel Embree** `IPL_SCENETYPE_EMBREE` ray-tracing backend: Direct occlusion/transmission, Reflections hybrid reverb, baked probe Pathing, Binaural HRTF), MDL animation sound events with surface-aware footsteps, `.vcd` / `scenes.image` dialogue playback, interactive bird/NPC click reactions, and per-category mixer controls.

**Architecture:** `libs/formats` gains `$surfaceprop` on VMTs, `surfaceproperties.txt` parsing, `mstudioevent_t` sequence event parsing in `ani.cpp`, and `scenes.image`/`.vcd`/`.bvcd` parsing. `libs/sim` tracks ground surface indices in `NavCollisionBvh`, emits monotonic `SimSoundEvent` records for MDL event crossings, footsteps, `.vcd` dialogue cues, and bird/NPC click reactions. `libs/audio` adds a dynamic `phonon.dll` loader (`SteamAudioLoader`), BSP acoustic mesh builder, disk-cached `IPLProbeBatch` baker, dedicated async `AcousticWorker`, and 4-category mixer buses (`Ambience`, `Music`, `NpcSfx`, `Dialogue`) with clean dry-stereo fallback. `libs/core`, `libs/ipc`, `apps/daemon`, `apps/ui`, and `tools/viewer` expose the new settings end-to-end without bumping `k_scene_cache_version`.

**Tech Stack:** C++23 (`slw_no_exceptions`, `/W4`), CMake, `miniaudio` `0.11.26`, Steam Audio C SDK `v4.8.1` (`phonon.dll` loaded dynamically), `liblzma` (already linked for `.bvcd` / `scenes.image`), EnTT `v3.14.0`, Dear ImGui, doctest `v2.4.11`.

**Spec:** [docs/superpowers/specs/2026-12-25-audio-system-upgrade-design.md](../specs/2026-12-25-audio-system-upgrade-design.md)

## Global Constraints

- C++23, no exceptions in runtime (`slw_no_exceptions`), `/W4` warning-free across all project targets.
- Keep `WorldScene` / `SLWC` disk cache unchanged (`k_scene_cache_version = 8` MUST NOT be bumped).
- Never bundle, copy, or commit Valve game assets (`.wav`, `.mp3`, `.vcd`, `scenes.image`, etc.).
- Load `phonon.dll` dynamically at runtime (do NOT hard-link `phonon.lib`), keeping clean fallback to the dry stereo `miniaudio` mixer when missing or `Off`.
- Zero blocking, zero ray tracing, zero file I/O, and zero heap allocations inside the real-time `ma_device` callback.
- Untrusted input parsers (`surface_properties.cpp`, `ani.cpp`, `vcd.cpp`, probe cache loader, `protocol.cpp`) MUST bounds-check every offset, count, stride, and decompression size.
- Follow repository STL-style `snake_case` naming conventions (`PascalCase` types/enum class values, `snake_case` functions/fields, `m_` private members, `k_` constants).
- Always initialize MSVC `vcvars64.bat` and pass `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` when configuring CMake presets.

## Review Focus

1. Missing, corrupt, or ABI-mismatched `phonon.dll` must degrade cleanly to dry-stereo playback with zero crash and a single warning log.
2. Malformed `mstudioevent_t` offsets/counts, cyclic `surfaceproperties.txt` inheritance, or huge/corrupt `scenes.image` LZMA entries must fail safely with bounded caps.
3. Map reload (`A -> B -> A`) during an active Steam Audio probe bake must cancel the bake promptly without dangling pointers, deadlocks, or leaked `IPL*` handles.
4. Discrete `SimSoundEvent` entries must be consumed exactly once via monotonic `event_seq` (no missed footsteps when render drops frames, no double-triggers when render runs faster than 20 Hz).
5. Older `ConfigData` / `SetAudio` IPC frames missing the new category/acoustic fields must still deserialize cleanly with defaults.

---

### Task 1: Config & IPC Extensions for Categories, Output Mode & Acoustics Quality (`libs/core`, `libs/ipc`)

**Files:**
- Modify: `libs/core/include/slw/core/config.hpp`
- Modify: `libs/core/src/config.cpp`
- Modify: `config/slw.example.toml`
- Modify: `libs/ipc/include/slw/ipc/protocol.hpp`
- Modify: `libs/ipc/src/protocol.cpp`
- Modify: `tests/test_core.cpp`
- Modify: `tests/test_ipc.cpp`

**Interfaces:**
- Produces:
  - `enum class AudioOutputMode : uint8_t { Headphones = 0, Speakers = 1 };`
  - `enum class AcousticsQuality : uint8_t { Off = 0, Low = 1, High = 2 };`
  - `Config` fields: `audio_ambience_volume = 1.0f`, `audio_music_volume = 0.8f`, `audio_sfx_volume = 1.0f`, `audio_dialogue_volume = 1.0f`, `audio_output_mode = AudioOutputMode::Headphones`, `audio_acoustics_quality = AcousticsQuality::High`.
  - Backward-compatible extension to `SetAudioPayload` and `ConfigData` serialization/deserialization (reads new fields only when bytes remain, range-validating `[0.0, 1.0]` floats and enum bounds).

- [ ] **Step 1: Add failing config & IPC tests** (`test_core.cpp`, `test_ipc.cpp`) covering TOML round-trip, out-of-range float rejection, invalid enum rejection, and backward-compatible `ConfigData` / `SetAudioPayload` without trailing bytes.
- [ ] **Step 2: Run targeted tests to confirm failure.**
- [ ] **Step 3: Implement new enums, fields, TOML parse/serialize, and `config/slw.example.toml` entries.**
- [ ] **Step 4: Implement backward-compatible `SetAudioPayload` and `ConfigData` wire serialization/deserialization in `libs/ipc`.**
- [ ] **Step 5: Build and verify `*Config*,*IPC*` tests pass.**

---

### Task 2: `$surfaceprop`, `surfaceproperties.txt`, MDL Sequence Events & `.vcd`/`scenes.image` Parsers (`libs/formats`)

**Files:**
- Modify: `libs/formats/include/slw/formats/vmt.hpp`
- Modify: `libs/formats/src/vmt.cpp`
- Create: `libs/formats/include/slw/formats/surface_properties.hpp`
- Create: `libs/formats/src/surface_properties.cpp`
- Modify: `libs/formats/include/slw/formats/ani.hpp`
- Modify: `libs/formats/src/ani.cpp`
- Create: `libs/formats/include/slw/formats/vcd.hpp`
- Create: `libs/formats/src/vcd.cpp`
- Modify: `libs/formats/CMakeLists.txt`
- Modify: `tests/test_audio.cpp`

**Interfaces:**
- Produces:
  - `VmtMaterial::surface_prop` and `VmtMaterial::surface_prop2` (lowercase ASCII).
  - `enum class AcousticMaterialPreset : uint8_t { Generic = 0, Concrete, Brick, Metal, Wood, Glass, Plaster, Dirt, Grass, Carpet, Gravel, Water };`
  - `struct SurfacePropertyDef { std::string name; std::string base; AcousticMaterialPreset acoustic_preset = AcousticMaterialPreset::Generic; std::string step_left; std::string step_right; std::string run_left; std::string run_right; std::string impact_soft; std::string impact_hard; };`
  - `SurfacePropertyTable` + `parse_surface_properties_file(...)` + `load_surface_properties_from_vfs(const vfs::FileSystem& vfs)` (with `max_depth = 8` inheritance resolution and cycle guard).
  - `struct SequenceEvent { float cycle = 0.0f; int32_t event = 0; int32_t type = 0; std::string options; std::string event_name; };` on `SequenceDesc::events`, parsed from `mstudioseqdesc_t::numevents` / `eventindex` and preserved across `$includemodel` merging.
  - `struct VcdSpeakEvent { float start_time = 0.0f; float end_time = 0.0f; std::string actor_name; std::string sound_name; float volume = 1.0f; int32_t pitch = 100; };`
  - `struct ParsedVcdScene { std::vector<VcdSpeakEvent> speak_events; float duration = 0.0f; };`
  - `class ScenesImage` (`load_from_vfs`, `find_and_parse(std::string_view scene_path)` using Valve CRC32 lookup + LZMA bounds-checked decompression capped at `4 MiB`), plus `parse_vcd_text(...)`, `parse_bvcd(...)`, and `load_scene_from_vfs(vfs, scenes_image, scene_path)`.

- [ ] **Step 1: Add failing unit tests to `tests/test_audio.cpp`** for `$surfaceprop`, `surfaceproperties.txt` inheritance + cycle guard, synthetic `mstudioevent_t` parsing (legacy numeric ID + new-style string name + out-of-bounds rejection), text `.vcd` speak extraction, synthetic `bvcd` / `scenes.image` lookup + bounds check.
- [ ] **Step 2: Run targeted tests to confirm failure.**
- [ ] **Step 3: Parse `$surfaceprop` / `$surfaceprop2` in `vmt.cpp` and implement `surface_properties.{hpp,cpp}`.**
- [ ] **Step 4: Parse `mstudioevent_t` in `ani.cpp` (verify exact byte offsets for `numevents`/`eventindex` in `mstudioseqdesc_t` and `mstudioevent_t` layout for MDL v44–v49) and preserve events across `$includemodel` merges.**
- [ ] **Step 5: Implement `vcd.{hpp,cpp}` (`VCCD` `scenes.image`, `bvcd`, text `.vcd`, Valve CRC32) and register new sources in `libs/formats/CMakeLists.txt`.**
- [ ] **Step 6: Build and verify unit + real HL2/EP1/EP2 format tests pass (checking `crow.mdl`, `gman.mdl`, `cit_scan_id.vcd`, `surfaceproperties.txt`).**

---

### Task 3: `SimWorld` Sound Events, Ground Surface Tracking, `.vcd` Scenes & Bird Reactions (`libs/sim`)

**Files:**
- Modify: `libs/sim/include/slw/sim/nav_collision.hpp`
- Modify: `libs/sim/src/nav_collision.cpp`
- Modify: `libs/sim/include/slw/sim/sim_snapshot.hpp`
- Modify: `libs/sim/include/slw/sim/sim_components.hpp`
- Modify: `libs/sim/include/slw/sim/sim_world.hpp`
- Modify: `libs/sim/src/sim_world.cpp`
- Modify: `libs/sim/src/sim_ai.cpp`
- Modify: `tests/test_audio.cpp`

**Interfaces:**
- Produces:
  - `GroundHit::surface_index` (`uint16_t`, default `0` = unknown/default) + optional `build(positions, indices, tri_surfaces)` overload on `NavCollisionBvh`.
  - `enum class AudioCategory : uint8_t { Ambience = 0, Music = 1, NpcSfx = 2, Dialogue = 3 };`
  - `struct SimSoundEvent { uint64_t event_seq = 0; uint32_t entity_id = 0; AudioCategory category = AudioCategory::NpcSfx; glm::vec3 pos{ 0.0f }; float volume = 1.0f; float pitch = 100.0f; float soundlevel_db = 75.0f; bool is_footstep = false; bool is_left_foot = true; bool is_stop_entity = false; std::string sound_name; std::string surface_prop; };`
  - Note: to keep per-tick allocation minimal, `SimSnapshot::sound_events` carries a small bounded ring/vector (`k_max_sound_events_per_tick = 32`, using fixed-capacity `std::array<char, 96>` or interned `uint32_t string_id` so `SimSnapshot` stays allocation-free per tick!). Prefer fixed-size POD `std::array<char, 128> sound_name` and `std::array<char, 32> surface_prop` for zero-alloc simplicity.
  - `SimEntityKind::ChoreographedScene` + `ChoreographedSceneComponent`.
  - `SimWorld::set_skeleton_events(...)` (or reads directly from loaded `ParsedSkeleton` pointers / lightweight event index passed at `load()`), `SimWorld::set_scene_loader(...)` / pre-extracted scene speak timelines, and `SimWorld::set_surface_names(...)`.

- [ ] **Step 1: Add failing `SimWorld` tests to `tests/test_audio.cpp`**: MDL event crossing (non-loop + loop wraparound), surface-aware footstep emission with `surface_prop`, `logic_choreographed_scene` `Start`/`Pause`/`Resume`/`Cancel` + `OnCompletion`, bird click reaction vocalization cooldown (`>= 1.5 s`) & burst cap (`<= 3`), and monotonic `event_seq`.
- [ ] **Step 2: Run targeted tests to confirm failure.**
- [ ] **Step 3: Add `surface_index` support to `NavCollisionBvh` (backward-compatible default `0`).**
- [ ] **Step 4: Add `AudioCategory`, `SimSoundEvent`, `SimSnapshot::sound_events`, `ChoreographedSceneComponent`, and MDL event crossing tracking in `sim_world.cpp` / `sim_ai.cpp`.**
- [ ] **Step 5: Wire bird/NPC vocalization events into `trigger_bird_fly_away` / `emit_sound_stimulus` with per-entity cooldown and flock burst cap.**
- [ ] **Step 6: Build and verify Task 3 tests pass.**

---

### Task 4: Steam Audio SDK Fetch, Dynamic `phonon.dll` Loader & BSP Acoustic Mesh (`cmake/`, `libs/audio`)

**Files:**
- Modify: `cmake/Dependencies.cmake`
- Modify: `cmake/PackagePortable.cmake`
- Modify: `CMakeLists.txt`
- Create: `libs/audio/include/slw/audio/steam_audio_loader.hpp`
- Create: `libs/audio/src/steam_audio_loader.cpp`
- Create: `libs/audio/include/slw/audio/steam_audio_acoustics.hpp`
- Create: `libs/audio/src/steam_audio_acoustics.cpp`
- Modify: `libs/audio/CMakeLists.txt`
- Modify: `tests/test_audio.cpp`

**Interfaces:**
- Consumes: `steamaudio_4.8.1.zip` (`phonon.h` + `phonon.dll`), `formats::BspFile`, `formats::SurfacePropertyTable`, `vfs::FileSystem`.
- Produces:
  - `slw_steamaudio_headers` CMake interface target + post-build copy of `phonon.dll` and Embree companion DLLs (`embree*.dll`, `tbb*.dll` from `lib/windows-x64/`) to runtime exe dirs + portable zip inclusion in `PackagePortable.cmake`.
  - `class SteamAudioApi` (`load(std::optional<std::filesystem::path> explicit_path = {})`, `is_loaded()`, function pointers for Context, `EmbreeDevice`, Scene, StaticMesh, ProbeArray, ProbeBatch, PathBaker, Simulator, Source, DirectEffect, ReflectionEffect, PathEffect, BinauralEffect, HRTF, AmbisonicsDecodeEffect, AudioBuffer).
  - `IPLEmbreeDevice` / `IPL_SCENETYPE_EMBREE` initialization with graceful fallback to `IPL_SCENETYPE_DEFAULT` if Embree creation fails.
  - `to_ipl_vec(glm::vec3 source_units)` (`(-y, z, -x) * 0.0254f`, `det == +1`).
  - `AcousticMaterialPreset -> IPLMaterial` mapping table.
  - `build_bsp_static_mesh(...)` creating `IPLStaticMesh` from `BspFile` `models[0]` + displacements with per-triangle `$surfaceprop` material indices (skipping `nodraw`/`sky`/`clip`/`water`).
  - `load_or_bake_probe_batch(...)` with cancellable `std::atomic<bool>& cancel_flag`, `<cache_dir>/acoustics/<map>_r<rev>_<hash>_v1.iplp` disk caching, and safe fallback on corrupt/missing cache.

- [ ] **Step 1: Verify `steamaudio_4.8.1.zip` download URL + SHA-256 hash + exact `lib/windows-x64/*.dll` list (`phonon.dll`, `embree*.dll`, `tbb*.dll`) and add optional fetch + DLL staging to `cmake/Dependencies.cmake` & `cmake/PackagePortable.cmake`.**
- [ ] **Step 2: Add failing tests in `tests/test_audio.cpp`** for coordinate conversion (`det == +1`), `SteamAudioApi::load("nonexistent.dll")` graceful failure, material preset coefficients, and (when `phonon.dll` is present) `IPLEmbreeDevice` creation + `IPL_SCENETYPE_EMBREE` synthetic enclosed-room `IPLStaticMesh` occlusion, reflection tail, and probe bake/save/load round-trip.
- [ ] **Step 3: Implement `steam_audio_loader.{hpp,cpp}` (dynamic `LoadLibraryW`/`dlopen`, zero hard link to `phonon.lib`, including `iplEmbreeDeviceCreate`/`iplEmbreeDeviceRelease`).**
- [ ] **Step 4: Implement `steam_audio_acoustics.{hpp,cpp}` (material table, Embree device with `IPL_SCENETYPE_DEFAULT` fallback, BSP mesh extractor, cancellable probe baker + disk cache, async `AcousticWorker` `std::jthread`).**
- [ ] **Step 5: Build and verify Task 4 tests pass (with and without `phonon.dll` / Embree DLLs in path).**

---

### Task 5: Upgrade `AudioEngine` with Category Buses, Event Consumption & Steam Audio DSP (`libs/audio`)

**Files:**
- Modify: `libs/audio/include/slw/audio/audio_engine.hpp`
- Modify: `libs/audio/src/audio_engine.cpp`
- Modify: `tests/test_audio.cpp`

**Interfaces:**
- Extends `AudioConfig` with `ambience_volume`, `music_volume`, `sfx_volume`, `dialogue_volume`, `output_mode`, `acoustics_quality`, `cache_dir`.
- Extends `AudioStats` with `steam_audio_active`, `embree_active`, `probe_bake_in_progress`, `probe_count`, `acoustic_sources`.
- Adds `AudioEngine::set_category_volumes(float ambience, float music, float sfx, float dialogue)`, `set_output_mode(AudioOutputMode)`, `set_acoustics_quality(AcousticsQuality)`.
- Extends `prepare_map_audio(...)` with optional `const formats::BspFile* bsp` and `std::filesystem::path cache_dir` (loads `SurfacePropertyTable`, `ScenesImage`, builds `IPLStaticMesh`, starts/loads probe cache asynchronously, never blocks audio callback).
- Consumes `snap.sound_events` exactly once via monotonic `m_last_event_seq`, resolving footsteps through `SurfacePropertyTable` -> `SoundScriptTable` -> VFS asset, and tracking dialogue entity IDs so `is_stop_entity` stops canceled `.vcd` speech immediately.
- Integrates `AcousticWorker` results in `mix_frames_locked`: `IPLDirectEffect` + `IPLBinauralEffect` (Headphones) or equal-power pan (Speakers) + shared Ambisonics `IPLReflectionEffect` & `IPLPathEffect` (when `High` + probes ready), pre-allocating all `IPLAudioBuffer` scratch buffers in `init()`.
- Clean dry-stereo fallback whenever `acoustics_quality == Off` or `!steam_audio.is_loaded()`.

- [ ] **Step 1: Add failing tests to `tests/test_audio.cpp`** for 4-category volume routing, `event_seq` deduplication, footstep surface resolution, `.vcd` `is_stop_entity` cancellation, dry-stereo fallback when Steam Audio is `Off`, and Steam Audio spatial occlusion check when `phonon.dll` is present.
- [ ] **Step 2: Run targeted tests to confirm failure.**
- [ ] **Step 3: Implement category buses, sound event consumption, surface footstep lookup, dialogue cancellation, and `AcousticWorker` DSP pipeline integration in `audio_engine.{hpp,cpp}`.**
- [ ] **Step 4: Build and verify Task 5 tests pass.**

---

### Task 6: Daemon, `slw-ui`, Viewer Integration & Full Verification

**Files:**
- Modify: `apps/daemon/src/main.cpp`
- Modify: `apps/ui/src/main.cpp`
- Modify: `tools/viewer/src/main.cpp`
- Modify: `docs/plans/source_live_wallpaper_implementation_plan.md`

- [ ] **Step 1: Wire new config fields, `BspFile` acoustic mesh & `cache_dir` handoff, `SurfacePropertyTable`, `ScenesImage`, skeleton events, and live `MsgType::SetAudio` updates into `apps/daemon/src/main.cpp`.** (Ensure map swap cancels any running probe bake before freeing map resources.)
- [ ] **Step 2: Upgrade the `"Audio"` tab in `apps/ui/src/main.cpp`** with Master / Ambience / Music / NPC-SFX / Dialogue sliders, Output Mode combo (Headphones HRTF / Speakers), Acoustics Quality combo (Off / Low / High), and live status line (`phonon.dll` active/missing, ray-tracer backend `Embree`/`Default`/`Dry`, probe bake state, voices).
- [ ] **Step 3: Add `--acoustics off|low|high` and `--audio-output headphones|speakers` flags alongside `--enable-audio` in `tools/viewer/src/main.cpp` (silent by default).**
- [ ] **Step 4: Build & test both `win-msvc-debug` and `win-msvc-release` presets + `slw-package` (`ctest` 100% pass, `/W4` clean, `phonon.dll` + Embree companion DLLs present in portable package).**
- [ ] **Step 5: Run live smoke test** (`slw-daemon` `background01 -> background02 -> background01` verifying dynamic `phonon.dll` load with `Embree` backend active, probe bake cache hit on return, `slw-ui --self-test` exit 0, `slw-viewer` screenshot with `VK_LAYER_VALIDATE_SYNC=1` 0 errors) and update `docs/plans/source_live_wallpaper_implementation_plan.md`.
