# Source Map Audio System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore faithful Half-Life 2 map audio (`env_soundscape`, `ambient_generic`, soundscripts, RIFF `.wav` loop points, and `.mp3` streaming) using a portable `miniaudio` mixer, Win32 WASAPI auto-mute, and `slw-ui` / tray controls.

**Architecture:** `libs/formats` parses multi-root Valve KeyValues soundscripts/soundscapes, RIFF `smpl`/`cue ` loop chunks, and extracts `ambient_generic` / `env_soundscape` / `env_soundscape_proxy` entities. `libs/sim` tracks entity audio state and selects the active soundscape (with LOS preference and `position0..7`) in pure EnTT, publishing allocation-free snapshots through `SimSnapshot`. New portable `libs/audio` decodes short clips to `int16_t` PCM and streams large tracks compressed via `miniaudio`, mixing deterministically with Source attenuation, panning, crossfades, and mute ramps, while `libs/host/win32` adds a WASAPI auto-mute watcher and tray mute toggle wired into `slw-daemon`, `slw-ui`, and opt-in `slw-viewer`.

**Tech Stack:** C++23 (`slw_no_exceptions`, `/W4`), CMake + FetchContent (`miniaudio` `0.11.26`), EnTT `v3.14.0`, Win32 WASAPI/COM, Dear ImGui, doctest `v2.4.11`.

**Spec:** [docs/superpowers/specs/2026-12-25-audio-system-design.md](../specs/2026-12-25-audio-system-design.md)

## Global Constraints

- C++23, no exceptions in runtime (`slw_no_exceptions`: `_HAS_EXCEPTIONS=0`, `TOML_EXCEPTIONS=0`, `ENTT_NOEXCEPTION`, `/EHs-c-`), `/W4` warning-free on all project files.
- Portable libraries (`libs/core`, `libs/formats`, `libs/sim`, `libs/ipc`, `libs/audio` core mixer) must contain zero Win32 or Vulkan headers.
- Untrusted input parsers (`audio_scripts.cpp`, `keyvalues.cpp`, `protocol.cpp`) must use `std::span<const std::byte>` / `std::string_view` with overflow-safe bounds checks and recursion depth limits.
- `SimRegistry` (20 Hz Sim thread) and audio/render threads remain strictly isolated; state crosses only via `TripleBuffer<SimSnapshot>`.
- `WorldScene` / `SLWC v4` is unchanged (`k_scene_cache_version` is NOT bumped).
- Never bundle, copy, or commit Valve audio files; always read via `slw::vfs`.
- Follow repository STL-style `snake_case` naming (`PascalCase` types/enum class values, `snake_case` functions/fields, `m_` private members, `k_` constants).
- Always initialize MSVC `vcvars64.bat` and pass `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` when configuring CMake presets.
- `slw-viewer` stays silent by default (opt-in `--enable-audio`).

## Review Focus

1. Malformed/unterminated soundscript or soundscape files and cyclic `playsoundscape` references (`A -> B -> A`) must fail gracefully or cap recursion at depth `8` without crashing or hanging.
2. RIFF `.wav` files with out-of-range `smpl`/`cue ` sample offsets exceeding actual PCM frame count must be safely clamped/ignored in the mixer without out-of-bounds reads.
3. Missing or zero-byte sound assets referenced by `ambient_generic` or `rndwave` lists must log a warning and skip cleanly while all other sounds continue playing.
4. `ambient_generic` referencing a `SourceEntityName` target that is destroyed via `Kill` I/O must fall back safely to its own position without dereferencing a dead EnTT handle.
5. `env_soundscape_proxy` chains/cycles or dangling `MainSoundscapeName` targets must cap at depth `8` and skip unresolved proxies without crashing.

---

### Task 1: Multi-Root KeyValues, Source Audio Script Parsers & Entity Extraction (`libs/formats`)

**Files:**
- Modify: `libs/formats/include/slw/formats/keyvalues.hpp`
- Modify: `libs/formats/src/keyvalues.cpp`
- Create: `libs/formats/include/slw/formats/audio_scripts.hpp`
- Create: `libs/formats/src/audio_scripts.cpp`
- Modify: `libs/formats/include/slw/formats/entity.hpp`
- Modify: `libs/formats/src/entity.cpp`
- Modify: `libs/formats/CMakeLists.txt`
- Create: `tests/test_audio.cpp`
- Modify: `tests/CMakeLists.txt`

**Interfaces:**
- Consumes: `slw::vfs::FileSystem`, `slw::util::read_le_checked`, `slw::util::has_range`, `slw::util::to_lower_ascii`, `slw::util::normalize_slashes_in_place`, `slw::formats::EntityList`.
- Produces:
  - `Result<std::vector<KvNode>> parse_key_values_multi(std::string_view text, uint32_t max_depth = 64);`
  - `Result<std::string> normalize_sound_path(std::string_view raw);`
  - `struct WavLoopInfo { bool has_loop = false; uint64_t loop_start_frame = 0; uint64_t loop_end_frame = 0; };`
  - `WavLoopInfo parse_wav_loop_points(std::span<const std::byte> wav_bytes) noexcept;`
  - `struct SoundScriptEntry { std::string name; std::string channel; float volume_min = 1.0f; float volume_max = 1.0f; float pitch_min = 100.0f; float pitch_max = 100.0f; float soundlevel_db = 75.0f; std::vector<std::string> waves; };`
  - `using SoundScriptTable = std::unordered_map<std::string, SoundScriptEntry, util::TransparentStringHash, std::equal_to<>>;`
  - `VoidResult parse_soundscript_file(std::string_view text, SoundScriptTable& out);`
  - `Result<SoundScriptTable> load_soundscripts_from_vfs(const vfs::FileSystem& vfs);`
  - `struct PlayLoopingRule { std::string wave; float volume_min = 1.0f; float volume_max = 1.0f; float pitch_min = 100.0f; float pitch_max = 100.0f; float soundlevel_db = 75.0f; float attenuation = 0.0f; int32_t position_index = -1; std::optional<glm::vec3> origin; };`
  - `struct PlayRandomRule { float time_min = 1.0f; float time_max = 5.0f; float volume_min = 1.0f; float volume_max = 1.0f; float pitch_min = 100.0f; float pitch_max = 100.0f; float soundlevel_db = 75.0f; int32_t position_index = -1; std::vector<std::string> waves; };`
  - `struct PlaySoundscapeRule { std::string name; float volume = 1.0f; };`
  - `struct SoundscapeDef { std::string name; int32_t dsp = 0; std::vector<PlayLoopingRule> looping; std::vector<PlayRandomRule> random; std::vector<PlaySoundscapeRule> sub_soundscapes; };`
  - `using SoundscapeTable = std::unordered_map<std::string, SoundscapeDef, util::TransparentStringHash, std::equal_to<>>;`
  - `VoidResult parse_soundscape_file(std::string_view text, SoundscapeTable& out);`
  - `Result<SoundscapeTable> load_soundscapes_from_vfs(const vfs::FileSystem& vfs);`
  - `inline constexpr uint32_t k_ambient_sf_play_everywhere = 1u; inline constexpr uint32_t k_ambient_sf_start_silent = 16u; inline constexpr uint32_t k_ambient_sf_is_not_looped = 32u;`
  - `struct AmbientGenericInfo { uint32_t entity_index = 0; std::string target_name; std::string message; std::string source_entity_name; glm::vec3 origin{ 0.0f }; float radius = 1250.0f; float volume = 1.0f; float fade_in_secs = 0.0f; float fade_out_secs = 0.0f; float pitch = 100.0f; float pitch_start = 100.0f; uint32_t spawnflags = 0; };`
  - `struct SoundscapeEntityInfo { uint32_t entity_index = 0; std::string target_name; std::string soundscape_name; std::string main_soundscape_target; bool is_proxy = false; glm::vec3 origin{ 0.0f }; float radius = 128.0f; bool start_disabled = false; std::array<std::string, 8> position_targets{}; };`
  - `std::vector<AmbientGenericInfo> extract_ambient_generics(const EntityList& list);`
  - `std::vector<SoundscapeEntityInfo> extract_soundscapes(const EntityList& list);`

- [ ] **Step 1: Create `tests/test_audio.cpp` with failing Task 1 tests and register it in `tests/CMakeLists.txt`**
  - `normalize_sound_path`: strips `*`, `#`, `@`, `^`, `)`, `(`, `>`, `<`, `!`, `~`, `$`, `?`, `&`; normalizes `\` -> `/`; lowercases; prepends `sound/`; rejects absolute paths (`C:/foo.wav`, `/foo.wav`) and `..` traversal.
  - `parse_wav_loop_points`: verifies synthetic `smpl` chunk (`dwStart=100`, `dwEnd=500`), synthetic `cue ` chunk (`dwSampleOffset=64`, `loop_end_frame=0`), non-looping WAV (`has_loop == false`), and truncated/overflow chunk sizes return `{false, 0, 0}` cleanly.
  - `parse_key_values_multi`: parses two sibling root blocks and duplicate child keys (`precache_file`).
  - `parse_soundscript_file`: parses `wave`, `rndwave`, `"0.4, 0.8"` volume range, `VOL_NORM`, `PITCH_LOW`/`PITCH_HIGH`, `"95, 105"` pitch range, `SNDLVL_NONE` -> `0.0f`, `SNDLVL_85dB` -> `85.0f`, `SNDLVL_NORM` -> `75.0f`, and malformed input returns error.
  - `parse_soundscape_file`: parses `dsp`, `playlooping`, `playrandom` (with `time "2, 6"` and `rndwave`), `playsoundscape` (`name` + `volume`), and `position "0"`.
  - `extract_ambient_generics`: extracts `health` `8` -> `volume = 0.8f`, `spawnflags = 49`, `SourceEntityName`, `fadein`/`fadeout`, `pitch`/`pitchstart`, `radius`.
  - `extract_soundscapes`: dereferences `env_soundscape_proxy` `MainSoundscapeName` (including inheriting unset `position0..7` while keeping proxy overrides), resolves 2-hop proxy chains, caps cycles at depth 8 without hanging, and drops unresolved proxies cleanly.

- [ ] **Step 2: Configure/build and run `slw_tests` to confirm tests fail**
  - Run: `cmake --build --preset win-msvc-debug --target slw_tests` (Expected: FAIL — missing `audio_scripts.hpp` / declarations).

- [ ] **Step 3: Implement `parse_key_values_multi` in `libs/formats/include/slw/formats/keyvalues.hpp` and `src/keyvalues.cpp`**
  - Reuse `KvLexer` and `parse_section_body` to loop over all top-level `key { ... }` sections (skipping UTF-8 BOM, rejecting stray `{`/`}`, enforcing `max_depth`).

- [ ] **Step 4: Implement `libs/formats/include/slw/formats/audio_scripts.hpp` and `src/audio_scripts.cpp`**
  - Add `src/audio_scripts.cpp` to `libs/formats/CMakeLists.txt`.
  - Implement `normalize_sound_path`, bounds-checked RIFF scanner `parse_wav_loop_points`, numeric/constant parsers (`VOL_NORM`, `PITCH_NORM/LOW/HIGH`, `SNDLVL_*`), `parse_soundscript_file`, `load_soundscripts_from_vfs` (reads `scripts/game_sounds_manifest.txt`, iterates all `precache_file`/`preload_file` children), `parse_soundscape_file`, and `load_soundscapes_from_vfs` (reads `scripts/soundscapes_manifest.txt`, iterates all `file` children).
  - Case-insensitive table keys via `util::to_lower_ascii` on insert; later definitions override earlier ones. Missing individual script files log a warning and continue.

- [ ] **Step 5: Implement `extract_ambient_generics` and `extract_soundscapes` in `libs/formats/include/slw/formats/entity.hpp` and `src/entity.cpp`**
  - In `extract_soundscapes`: collect all `env_soundscape` and `env_soundscape_proxy` entries first, build lowercase `target_name -> index` map, then run a second pass resolving `main_soundscape_target` up to depth `8` (breaking on cycles, warning + erasing/skipping unresolved proxies, inheriting empty `position_targets[i]` from the resolved target).
  - For `ambient_generic`: parse `health` (`0..10` -> clamped `0..1`), `radius` (default `1250.0f`), `pitch`/`pitchstart` (default `100.0f`, clamped `0..255`), `fadein`/`fadeout` (default `0.0f`), `spawnflags`, `SourceEntityName`.

- [ ] **Step 6: Build and run `slw_tests` to verify Task 1 passes**
  - Run: `cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && .\build\win-msvc-debug\tests\slw_tests.exe --test-case='*Audio Formats*'"`
  - Expected: PASS (0 failures, 0 `/W4` warnings).

---

### Task 2: Audio Configuration & IPC Protocol (`libs/core`, `libs/ipc`)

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
  - `Config` fields: `bool enable_audio = true; float audio_volume = 0.5f; bool auto_mute_other_audio = true; bool mute_when_paused = true;`
  - `ipc::MsgType::SetAudio = 30`
  - `struct SetAudioPayload { bool enable_audio = true; float audio_volume = 0.5f; bool auto_mute_other_audio = true; bool mute_when_paused = true; bool persist = true; };`
  - `std::vector<std::byte> serialize_set_audio(const SetAudioPayload& p);`
  - `Result<SetAudioPayload> deserialize_set_audio(std::span<const std::byte> bytes);`
  - Backward-compatible `ConfigData` extension (reads the 4 audio fields only when bytes remain, defaulting otherwise).

- [ ] **Step 1: Add failing config & IPC tests in `tests/test_core.cpp` and `tests/test_ipc.cpp`**
  - Config round-trip test for `enable_audio`, `audio_volume`, `auto_mute_other_audio`, `mute_when_paused`.
  - Reject out-of-range `audio_volume` (`-0.1`, `1.5`, `nan`).
  - `SetAudio` serialize/deserialize round-trip + invalid `audio_volume` rejection + truncated payload rejection.
  - Backward-compatible `ConfigData` test verifying a payload serialized without the trailing 4 audio fields still parses cleanly with defaults (`enable_audio=true`, `audio_volume=0.5f`, `auto_mute_other_audio=true`, `mute_when_paused=true`).

- [ ] **Step 2: Run tests to confirm failure**
  - Run: `cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && .\build\win-msvc-debug\tests\slw_tests.exe --test-case='*Config*,*IPC*'"` (Expected: FAIL).

- [ ] **Step 3: Extend `Config` in `libs/core/include/slw/core/config.hpp`, `src/config.cpp`, and `config/slw.example.toml`**
  - Parse & validate `audio_volume` (`std::isfinite(*v) && *v >= 0.0 && *v <= 1.0`).
  - Serialize all 4 fields in `serialize_config`.

- [ ] **Step 4: Extend `libs/ipc/include/slw/ipc/protocol.hpp` and `src/protocol.cpp`**
  - Add `MsgType::SetAudio = 30`, `SetAudioPayload`, `serialize_set_audio`, `deserialize_set_audio`.
  - Append 4 fields to `serialize_config_data`; read optionally in `deserialize_config_data` (checking `reader.remaining() > 0`) and reject invalid `audio_volume` or trailing bytes after the audio block.

- [ ] **Step 5: Build and verify Task 2 tests pass**
  - Run: `cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && .\build\win-msvc-debug\tests\slw_tests.exe --test-case='*Config*,*IPC*'"`
  - Expected: PASS.

---

### Task 3: `SimWorld` Audio Entities, Entity I/O & Soundscape Selection (`libs/sim`)

**Files:**
- Modify: `libs/sim/include/slw/sim/sim_snapshot.hpp`
- Modify: `libs/sim/include/slw/sim/sim_components.hpp`
- Modify: `libs/sim/include/slw/sim/sim_world.hpp`
- Modify: `libs/sim/src/sim_world.cpp`
- Modify: `tests/test_audio.cpp`

**Interfaces:**
- Consumes: `formats::extract_ambient_generics`, `formats::extract_soundscapes`, `NavCollisionBvh::trace_segment`.
- Produces:
  - `SimEntityKind::AmbientGeneric`, `SimEntityKind::EnvSoundscape`
  - `struct AmbientGenericSnapshot { uint32_t entity_id = 0; glm::vec3 pos{ 0.0f }; float volume = 1.0f; float pitch = 100.0f; float fade_in_secs = 0.0f; float fade_out_secs = 0.0f; float radius = 1250.0f; uint32_t play_seq = 0; bool playing = false; bool is_global = false; bool is_looped = true; };`
  - `struct SoundscapeSnapshot { int32_t entity_id = -1; bool active = false; std::array<glm::vec3, 8> positions{}; uint8_t position_valid_mask = 0; };`
  - `SimSnapshot` fields: `std::vector<AmbientGenericSnapshot> ambient_generics; SoundscapeSnapshot soundscape{};`
  - `AmbientGenericComponent` & `SoundscapeComponent` in `sim_components.hpp`.

- [ ] **Step 1: Add failing `SimWorld` audio tests to `tests/test_audio.cpp`**
  - `ambient_generic` starting unmuted (`spawnflags=0`) sets `playing=true`, `play_seq=1`; starting silent (`spawnflags=16`) sets `playing=false`, `play_seq=0`.
  - Entity I/O: `PlaySound` sets `playing=true` and increments `play_seq`; `StopSound` sets `playing=false`; `ToggleSound` toggles and increments `play_seq` on start; `Volume` (`5` -> `0.5f`, clamped `[0, 10]`); `Pitch` (`125` -> `125.0f`, clamped `[0, 255]`); `FadeIn` (`1.5`) starts playing with `fade_in_secs=1.5f`; `FadeOut` (`0.8`) stops with `fade_out_secs=0.8f`.
  - `SourceEntityName` follows target entity position each tick, and if that target is killed via `Kill` I/O, falls back cleanly to the `ambient_generic`'s own position (Review Focus #4).
  - `env_soundscape`: selects closest enabled entity within `radius` (or `radius < 0` infinite); `Disable`/`Enable`/`Toggle` switches active soundscape; resolves `position0..7` world positions and sets `position_valid_mask`; LOS preference picks visible soundscape over closer occluded one when `NavCollisionBvh` is loaded.

- [ ] **Step 2: Run tests to confirm failure**
  - Expected: FAIL (missing `ambient_generics` / `soundscape` on `SimSnapshot`).

- [ ] **Step 3: Add `AmbientGenericSnapshot`, `SoundscapeSnapshot`, `AmbientGenericComponent`, `SoundscapeComponent`, and `SimEntityKind` entries**
  - Update `libs/sim/include/slw/sim/sim_snapshot.hpp`, `sim_components.hpp`, and `sim_world.hpp` (`void run_audio_system();`).

- [ ] **Step 4: Implement loading, Entity I/O, `run_audio_system()`, and `write_snapshot()` in `libs/sim/src/sim_world.cpp`**
  - In `SimWorld::load()`: create `AmbientGenericComponent` and `SoundscapeComponent` from `extract_ambient_generics` and `extract_soundscapes` (resolving `SourceEntityName` and `position_targets[0..7]` to `entt::entity` handles, guarded with `m_registry.valid(...)` on every read).
  - In `SimWorld::apply_input()`: handle `PlaySound`, `StopSound`, `ToggleSound`, `Volume`, `Pitch`, `FadeIn`, `FadeOut` on `AmbientGeneric`; `Enable`, `Disable`, `Toggle` on `EnvSoundscape`.
  - In `SimWorld::run_audio_system()` (called from `step()`): sync `SourceEntityName` positions, determine active listener origin (camera override or active scripted camera), pick closest enabled `env_soundscape` within radius preferring unobstructed LOS via `m_collision_bvh.trace_segment`, and resolve `position0..7`.
  - In `SimWorld::write_snapshot()`: populate `out_snapshot.ambient_generics` and `out_snapshot.soundscape` (reusing vector capacity, zero per-tick strings).

- [ ] **Step 5: Build and verify Task 3 tests pass**
  - Run: `cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && .\build\win-msvc-debug\tests\slw_tests.exe --test-case='*Audio Sim*'"`
  - Expected: PASS.

---

### Task 4: Portable `libs/audio` Engine on `miniaudio` (`cmake/Dependencies.cmake`, `libs/audio`)

**Files:**
- Modify: `cmake/Dependencies.cmake`
- Modify: `CMakeLists.txt`
- Create: `libs/audio/CMakeLists.txt`
- Create: `libs/audio/src/miniaudio_impl.c`
- Create: `libs/audio/include/slw/audio/audio_engine.hpp`
- Create: `libs/audio/src/audio_engine.cpp`
- Modify: `tests/CMakeLists.txt`
- Modify: `tests/test_audio.cpp`

**Interfaces:**
- Consumes: `slw::vfs::FileSystem`, `slw::formats::audio_scripts`, `slw::formats::entity`, `slw::sim::SimSnapshot`, `miniaudio` (`0.11.26`).
- Produces:
  - `struct AudioConfig { bool enabled = true; float volume = 0.5f; uint32_t sample_rate = 48000; size_t lru_budget_bytes = 64u * 1024u * 1024u; size_t pcm_decode_threshold_bytes = 2u * 1024u * 1024u; bool open_device = true; };`
  - `struct ListenerState { glm::vec3 origin{ 0.0f }; glm::vec3 forward{ 1.0f, 0.0f, 0.0f }; glm::vec3 right{ 0.0f, -1.0f, 0.0f }; };`
  - `struct AudioStats { uint32_t active_voices = 0; uint32_t loaded_clips = 0; size_t cache_bytes = 0; uint32_t missing_assets = 0; bool device_open = false; };`
  - `class AudioEngine`:
    - `VoidResult init(const AudioConfig& cfg = {});`
    - `void shutdown();`
    - `void set_game_mount_key(std::string_view key);` (invalidates script tables when `game_dir` changes)
    - `VoidResult load_map_audio(const vfs::FileSystem& vfs, const formats::EntityList& entities);`
    - `void unload_map();`
    - `void sync_snapshot(const sim::SimSnapshot& snap, const ListenerState& listener);`
    - `void set_enabled(bool enabled) noexcept;`
    - `void set_volume(float volume_0_to_1) noexcept;`
    - `void set_paused_mute(bool muted) noexcept;`
    - `void set_external_mute(bool muted) noexcept;`
    - `void mix_frames(float* out_stereo_interleaved, uint32_t frame_count, uint32_t sample_rate);`
    - `[[nodiscard]] AudioStats stats() const noexcept;`
    - `[[nodiscard]] const formats::SoundScriptTable& soundscripts() const noexcept;`
    - `[[nodiscard]] const formats::SoundscapeTable& soundscapes() const noexcept;`

- [ ] **Step 1: Add `miniaudio` (`0.11.26`) FetchContent declaration to `cmake/Dependencies.cmake`**
  - Declare `miniaudio` (`https://github.com/mackron/miniaudio.git`, `GIT_TAG 0.11.26`, `GIT_SHALLOW TRUE`) and expose include directory as `SYSTEM`.

- [ ] **Step 2: Create `libs/audio/CMakeLists.txt` and `libs/audio/src/miniaudio_impl.c`, wire into root `CMakeLists.txt` and `tests/CMakeLists.txt`**
  - In `miniaudio_impl.c`: define `MINIAUDIO_IMPLEMENTATION`, `MA_NO_ENCODING`, `MA_NO_GENERATION`, `MA_NO_RESOURCE_MANAGER`, `MA_NO_NODE_GRAPH`, `MA_NO_ENGINE` before `#include <miniaudio.h>`.
  - Link `slw_no_exceptions`, `slw_core`, `slw_vfs`, `slw_formats`, `slw_sim`. On Linux/macOS, conditionally link `pthread`/`m`/`dl` as needed; on Windows, `miniaudio` loads WASAPI/WinMM dynamically with zero extra DLLs.

- [ ] **Step 3: Add failing headless mixer & real-HL2 tests to `tests/test_audio.cpp`**
  - Hybrid cache test: small synthetic WAV (`<= threshold`) stored as `int16_t` PCM; synthetic WAV exceeding custom small threshold stored as raw bytes and streamed via `ma_decoder_init_memory` — both produce non-zero output through `mix_frames`.
  - Loop wraparound test: looping WAV with `cue ` / `smpl` chunk wraps seamlessly past end back to `loop_start_frame`.
  - Bogus loop end/start exceeding PCM frame count is clamped/ignored safely without crashing (Review Focus #2).
  - Missing or zero-byte WAV increments `missing_assets` and skips cleanly while valid voices still mix (Review Focus #3).
  - Soundscript vs `ambient_generic` precedence: volume multiplies, non-100 entity pitch overrides soundscript pitch, `SNDLVL_NONE` or `k_ambient_sf_play_everywhere` yields equal L/R gain with zero distance falloff.
  - Stereo panning: source directly to listener's right produces higher right channel RMS than left.
  - Soundscape crossfade (`1.5 s`): switching `soundscape.entity_id` fades old voices out and new voices in smoothly; cyclic `playsoundscape` (`A -> B -> A`) stops at depth 8 (Review Focus #1).
  - Mute ramp (`~50 ms`): toggling `set_paused_mute(true)` ramps output smoothly to `0.0f` without step discontinuity.
  - Voice cap: spawning > `64` voices clamps `active_voices <= 64`.
  - Real-HL2 integration test (runs when HL2 auto-detects): loads soundscripts & soundscapes once, inspects `background01..07.bsp`, verifies every `env_soundscape` script name exists in `soundscapes()`, every `ambient_generic` message resolves either as a soundscript or VFS path, and counts any missing assets without crashing.

- [ ] **Step 4: Implement `libs/audio/include/slw/audio/audio_engine.hpp` and `libs/audio/src/audio_engine.cpp`**
  - Thread handoff: control thread holds `std::mutex m_mutex` during `load_map_audio` / `unload_map` / `sync_snapshot`; `ma_device` callback uses `std::unique_lock(m_mutex, std::try_to_lock)` (outputting silence on the rare contended frame so the real-time audio callback NEVER blocks!).
  - Pre-decode active map's referenced `ambient_generic` waves and active/referenced soundscape waves inside `load_map_audio()` off the audio callback, pinning active map keys in the `64 MiB` LRU cache (`evict_lru_unpinned()` after `unload_map()` / `load_map_audio()`).
  - Streaming voices keep their own `ma_decoder` initialized from the pinned raw byte buffer (`ma_decoder_init_memory`) and read chunks into a fixed stack/member scratch buffer (`k_stream_chunk_frames = 512`) inside `mix_frames` — zero heap allocations during callback.
  - Source distance attenuation: `ambient_generic` uses smooth falloff from `0.08 * radius` to `radius`; soundscape `soundlevel_db` uses `pow(10, -(soundlevel_db - 70) / 20)` scaled against camera distance in meters (`units / 39.37f`). Equal-power stereo panning from `dot(dir, listener.right)`.
  - `init()` with `open_device = true` logs a warning and continues with `device_open = false` if `ma_device_init` fails (headless VM/no output device).

- [ ] **Step 5: Build and verify Task 4 tests pass**
  - Run: `cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && .\build\win-msvc-debug\tests\slw_tests.exe --test-case='*Audio Engine*,*Audio HL2*'"`
  - Expected: PASS (verify real-HL2 output logs resolved counts for all 7 maps).

---

### Task 5: Win32 WASAPI Auto-Mute Watcher & Tray Mute Toggle (`libs/host/win32`)

**Files:**
- Create: `libs/host/win32/include/slw/host/audio_mute_watcher.hpp`
- Create: `libs/host/win32/src/audio_mute_watcher.cpp`
- Modify: `libs/host/win32/CMakeLists.txt`
- Modify: `libs/host/win32/include/slw/host/desktop_host.hpp`
- Modify: `libs/host/win32/src/tray_watcher.cpp`
- Modify: `tests/test_audio.cpp`

**Interfaces:**
- Produces:
  - `class AudioMuteWatcher`:
    - `using MuteCallback = std::function<void(bool external_audio_active)>;`
    - `VoidResult start(MuteCallback callback);`
    - `void stop();`
    - `void set_enabled(bool enabled) noexcept;`
    - `[[nodiscard]] bool is_external_audio_active() const noexcept;`
  - `TrayCallbacks::on_audio_mute_toggled` (`std::function<void(bool muted)>`)
  - `TrayWatcherWindow::set_audio_muted_state(bool muted)`
  - Tray menu item `k_cmd_mute_audio = 1005` (`L"Mute Audio"` with `MF_CHECKED` when muted).

- [ ] **Step 1: Add failing lifecycle test for `AudioMuteWatcher` in `tests/test_audio.cpp` (`#ifdef _WIN32`)**
  - Start, toggle `set_enabled(false)` / `set_enabled(true)`, and stop cleanly with zero hang or crash.

- [ ] **Step 2: Implement `libs/host/win32/include/slw/host/audio_mute_watcher.hpp` and `src/audio_mute_watcher.cpp`**
  - Add `src/audio_mute_watcher.cpp` to `libs/host/win32/CMakeLists.txt`.
  - Keep `<windows.h>` separated ahead of `<mmdeviceapi.h>`, `<audiopolicy.h>`, `<endpointvolume.h>`.
  - Dedicated `std::jthread` with `CoInitializeEx(nullptr, COINIT_MULTITHREADED)` waking every `500 ms` on a Win32 event (signaled immediately on `stop()`).
  - Skip polling while `!m_enabled`.
  - Ignore `session_pid == GetCurrentProcessId()`; consider external audio active when any other session is `AudioSessionStateActive` and `IAudioMeterInformation::GetPeakValue(&peak)` returns `peak > 0.001f`.
  - Hysteresis: mute immediately on active detection; clear only after `1.5 s` of continuous silence.
  - Release/re-acquire `IMMDevice` / `IAudioSessionManager2` cleanly on `AUDCLNT_E_DEVICE_INVALIDATED` or any COM error.

- [ ] **Step 3: Add `Mute Audio` item to `TrayWatcherWindow` (`desktop_host.hpp` & `tray_watcher.cpp`)**
  - Add `std::atomic<bool> audio_muted{ false }` inside `TrayWatcherWindow::Impl`, `k_cmd_mute_audio = 1005`, `MF_CHECKED` state, and `on_audio_mute_toggled` callback.

- [ ] **Step 4: Build and verify Task 5 tests pass**
  - Run: `cmd /c "`"$vcvars`" && cmake --build --preset win-msvc-debug --target slw_tests && .\build\win-msvc-debug\tests\slw_tests.exe --test-case='*Audio Mute*'"`
  - Expected: PASS.

---

### Task 6: Daemon, `slw-ui`, and Viewer Integration + Full Verification

**Files:**
- Modify: `apps/daemon/CMakeLists.txt`
- Modify: `apps/daemon/src/main.cpp`
- Modify: `apps/ui/src/main.cpp`
- Modify: `tools/viewer/CMakeLists.txt`
- Modify: `tools/viewer/src/main.cpp`
- Modify: `docs/plans/source_live_wallpaper_implementation_plan.md`

**Interfaces:**
- Consumes: `slw::audio::AudioEngine`, `slw::host::AudioMuteWatcher`, `slw::ipc::MsgType::SetAudio`, `Config` audio fields, `TrayCallbacks::on_audio_mute_toggled`.

- [ ] **Step 1: Wire `AudioEngine` and `AudioMuteWatcher` into `apps/daemon/src/main.cpp` (link `slw_audio`)**
  - Initialize `AudioEngine` (using `cfg.enable_audio`, `cfg.audio_volume`) and `AudioMuteWatcher` (gated by `cfg.auto_mute_other_audio`).
  - Pass `cfg` audio settings and `vfs` + `EntityList` into `audio_engine.load_map_audio(...)` during map load/reload (call `unload_map()` before reloading so `A -> B -> A` stays clean and bounded).
  - Call `audio_engine.sync_snapshot(snap, listener)` on each render/sim update (building `forward` and `right` from `slw::math::qangle_to_basis(cam_angles)`).
  - Update `audio_engine.set_paused_mute(cfg.mute_when_paused && pause_state.is_paused())` both while running and while paused.
  - Wire `callbacks.on_audio_mute_toggled` to toggle `cfg.enable_audio`, update tray checkbox, apply to `AudioEngine`, and save `slw.toml`.
  - Handle `slw::ipc::MsgType::SetAudio`: validate, update `cfg`, apply live to `AudioEngine` & `AudioMuteWatcher` + tray checkbox without reloading the map, and persist if `p.persist`.
  - Cleanly stop `AudioMuteWatcher` and call `audio_engine.shutdown()` on daemon exit.

- [ ] **Step 2: Add Audio tab to `apps/ui/src/main.cpp`**
  - Add fields mirroring `Config` audio settings (`enable_audio`, `audio_volume`, `auto_mute_other_audio`, `mute_when_paused`), populate from `GetConfig` response.
  - Add `"Audio"` tab alongside Maps / Display & Performance / Graphics / Telemetry with:
    - Enable Audio checkbox
    - Master Volume slider (`0%–100%`)
    - Auto-mute when other apps play audio (WASAPI) checkbox
    - Auto-mute when wallpaper is paused checkbox
    - Apply & Save Audio Settings button sending `MsgType::SetAudio`.

- [ ] **Step 3: Add opt-in `--enable-audio` flag to `tools/viewer/src/main.cpp` (link `slw_audio`)**
  - Silent by default so automated screenshots/benchmarks never emit audio.
  - When `--enable-audio` is passed, initialize `AudioEngine`, call `load_map_audio`, sync listener from active camera each frame, and shut down cleanly on exit.

- [ ] **Step 4: Build & test both Debug and Release presets**
  - Run: `cmd /c "`"$vcvars`" && cmake --preset win-msvc-debug -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && cmake --build --preset win-msvc-debug && ctest --preset win-msvc-debug --output-on-failure"`
  - Run: `cmd /c "`"$vcvars`" && cmake --preset win-msvc-release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 && cmake --build --preset win-msvc-release && ctest --preset win-msvc-release --output-on-failure"`
  - Expected: 0 compile errors, 0 `/W4` warnings, 100% `ctest` pass.

- [ ] **Step 5: Run live smoke verification & update plan status**
  - Launch Release `slw-daemon` briefly, verify `background01 -> background02 -> background01` via IPC (`slw.log` shows audio initialized, soundscripts/soundscapes loaded, zero crashes/errors, RAM returns to baseline), verify `slw-ui --self-test` exits 0, verify `slw-viewer --map background01 --width 1280 --height 720 --screenshot bg01.bmp` still runs silently with 0 Vulkan validation errors.
  - Record completed Audio milestone summary in `docs/plans/source_live_wallpaper_implementation_plan.md`.
