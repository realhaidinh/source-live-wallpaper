# Source Map Audio System — Design Document

**Date:** 2026-12-25  
**Scope:** `cmake/Dependencies.cmake`, `libs/formats`, `libs/core`, `libs/sim`, `libs/audio` (new), `libs/host/win32`, `libs/ipc`, `apps/daemon`, `apps/ui`, `tools/viewer`, `tests`

---

## 1. Intent & Why

The wallpaper engine visually recreates Half-Life 2 background maps (`background01..07.bsp`), but currently runs completely silent. The user wants to restore the original game's audio experience.

A direct scan of all 7 HL2 `background01..07.bsp` maps shows how Source 1 actually produces map audio:
- **Every background map uses `env_soundscape`** (1–7 per map: e.g., `d1_trainstation.TerminalSquare`, `d1_canals.redbarn_ambience`, `coast.cliffside`, `prison.larger_cellblock_hvycombat`, `streetwar.general_outdoor_heavy_combat`, `d3_citadel.generic_moody2`).
- **Almost every `ambient_generic` references a soundscript name** rather than a raw `.wav` path (e.g., `d1_trainstation.CourtyardMusic`, `d1_town.TramMotorLoop`, `razortrain_wheels`, `novaprospekt.entrance_music1`, `song16`). Only a few reference raw paths directly (e.g., `ambient/machines/combine_shield_loop3.wav`).
- **HL2 looping `.wav` files store loop points inside RIFF `cue `/`smpl` chunks**, and soundscript/entity paths use Source prefix flags (`*`, `#`, `@`, `^`, `(`, `)`, etc.) that must be stripped before VFS lookup.
- Maps also drive `ambient_generic` dynamically via Entity I/O (e.g., `background05`'s `camera_1..4_relay` triggers `PlaySound`/`StopSound`).

This design adds a portable, `miniaudio`-based Source audio engine plus Win32 WASAPI auto-mute so every background map plays faithful HL2 soundscapes and `ambient_generic` audio straight from the user's local Steam installation.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Parse Source **soundscripts** (`scripts/game_sounds_manifest.txt` + referenced files) and **soundscapes** (`scripts/soundscapes_manifest.txt` + referenced files) from `slw::vfs`.
- Extract and simulate **`env_soundscape` / `env_soundscape_proxy`** and **`ambient_generic`** entities (spawnflags, radius, volume, pitch, fades, `position0..7` references, and Entity I/O inputs).
- Play `.wav` (including HL2 RIFF `smpl`/`cue ` seamless loop points) and `.mp3` assets directly from memory buffers read via `slw::vfs` (no temp files, zero bundled Valve assets).
- Provide accurate Source-style 3D distance attenuation, equal-power stereo panning relative to the active camera, smooth soundscape crossfades, and click-free fade/mute ramps.
- Respect desktop wallpaper etiquette out of the box:
  - Auto-mute when `PauseState` is active (fullscreen/occluded apps, lock screen, display off, sleep, manual pause).
  - Auto-mute via Win32 WASAPI when another application is actively outputting audio, with hysteresis so short pauses don't flicker.
  - Expose mute toggle, master volume, auto-mute toggles in `Config`, Named Pipe IPC, tray menu, and `slw-ui`.
- Keep the audio mixer headlessly testable in `ctest` with zero audio hardware required.

### Non-Goals
- **Source DSP room/reverb presets** (`dsp` field is parsed and stored for future use, but no convolution/reverb filter graph is built in this phase).
- **Model animation sound events** (`AE_CL_PLAYSOUND` footsteps, crow wings/caws from `.mdl` sequences).
- **Choreographed `.vcd` dialogue scenes** (`logic_choreographed_scene`, e.g., `cit_scan_id.vcd` in `background01`).
- **Custom user playlist/music playback** or microphone input.
- **Scene cache format changes** (`WorldScene` / `SLWC v4` stays untouched; `k_scene_cache_version` is not bumped).

### Anti-Goals
- Never bundle, copy, or commit Valve audio files.
- Never block or allocate on the real-time audio device callback thread (other than reading pre-decoded/buffered audio or using bounded lock-free/try-lock coordination).
- Never crash, leak decoders, or pop/click on map reload (`A → B → A`), missing HL2 sound files, audio device disconnect, or daemon exit.
- Never emit sound from `slw-viewer` during automated screenshot/benchmark runs unless explicitly opted in.

---

## 3. Constraints

- **C++23, no exceptions in runtime (`slw_no_exceptions`), `/W4` warning-free** across all project targets.
- **Portable core libraries:** `libs/formats`, `libs/sim`, `libs/ipc`, and the new `libs/audio` core mixer must compile with zero Win32 or Vulkan headers. (`miniaudio`'s platform device backend is compiled inside `libs/audio` with platform libs linked only when runtime playback is initialized.)
- **Untrusted binary/text input:** Soundscript, soundscape, and RIFF `.wav` parsers must use `std::span<const std::byte>` / `std::string_view` with overflow-safe bounds checks and recursion depth limits.
- **Thread isolation:** `SimRegistry` (20 Hz Sim thread) and audio/render threads remain strictly isolated; state crosses only via `TripleBuffer<SimSnapshot>`.
- **IPC compatibility:** Extending `ConfigData` must remain backward-compatible with older frames, and deserialized values must be range-validated.

---

## 4. Approaches Considered

### Approach A: Portable `libs/audio` on `miniaudio` + Source Soundscripts/Soundscapes + WASAPI Auto-Mute *(Selected)*
- Add `miniaudio` via `FetchContent` (matching the existing `AGENTS.md` and technical specification roadmap), compile its C implementation once in `libs/audio`, and drive `ma_device` from a custom deterministic float32 stereo mixer backed by `ma_decoder` in-memory decoding.
- Parse soundscripts, soundscapes, and RIFF `smpl`/`cue ` loop points in `libs/formats`.
- Simulate `ambient_generic` and `env_soundscape` in `libs/sim` and publish immutable snapshots through `SimSnapshot`.
- Add a lightweight Win32 WASAPI session/meter watcher in `libs/host/win32` for auto-muting when other apps play audio.
- *Tradeoff:* Clean, portable, zero external DLLs, exact HL2 `.wav` loop-point support, and headlessly testable mixer; defers reverb DSP, `.vcd` dialogue, and MDL animation events to follow-up work.

### Approach B: Windows-Native XAudio2 + Media Foundation
- Same Source parsers, sim integration, and UI, using XAudio2/X3DAudio + Windows built-in reverb and Media Foundation for `.mp3` decoding.
- *Tradeoff:* Zero new third-party dependency and built-in room reverb, but Windows-only (breaks portability), heavier COM boilerplate, and more complex in-memory `.mp3` decoding.

### Approach C: Full HL2 Audio Parity in One Shot (Approach A + DSP Reverb + `AE_CL_PLAYSOUND` + `.vcd`)
- Adds real-time DSP reverb filtering, MDL animation event sound triggers, and `logic_choreographed_scene` dialogue playback immediately.
- *Tradeoff:* Closest to running HL2 itself, but significantly expands scope and risk (new `.vcd` parser, MDL event decoding, custom DSP filter graph) before the core map audio engine is proven.

**Why Approach A was chosen:** The user selected Approach A. It matches the repository's existing roadmap (`miniaudio` + WASAPI auto-mute), cleanly covers all core map ambience and `ambient_generic` audio across `background01..07`, and keeps future layers (DSP reverb, animation events, `.vcd`) straightforward to add on top.

---

## 5. Detailed Design

### 5.1 Third-Party Dependency (`cmake/Dependencies.cmake`)

- Fetch `miniaudio` (pinned release tag, e.g. `0.11.21` or latest stable `0.11.x` tag verified at plan time) via `FetchContent` with `BUILD_SHARED_LIBS OFF`.
- Compile `miniaudio.h` implementation in a single C translation unit (`libs/audio/src/miniaudio_impl.c`) with `MINIAUDIO_IMPLEMENTATION`, `MA_NO_ENCODING`, `MA_NO_GENERATION`, `MA_NO_RESOURCE_MANAGER`, `MA_NO_NODE_GRAPH`, and `MA_NO_ENGINE` so compile times stay small and warnings are isolated (included as `SYSTEM`).
- Only `ma_decoder` (WAV/MP3/FLAC in-memory decoding) and `ma_device` (playback callback) are used.

### 5.2 Source Audio Formats & Scripts (`libs/formats`)

Add `libs/formats/include/slw/formats/audio_scripts.hpp` and `src/audio_scripts.cpp`:

- **`normalize_sound_path(std::string_view raw)`**
  - Strips leading Source sound prefix/channel control characters (`*`, `#`, `@`, `^`, `)`, `(`, `>`, `<`, `!`, `~`, `$`, `?`, `&`).
  - Converts `\` to `/`, lowercases ASCII, rejects absolute paths or `..` traversal, and prepends `sound/` if not already prefixed.
- **`parse_wav_loop_points(std::span<const std::byte> wav_bytes)`**
  - Returns `WavLoopInfo { bool has_loop; uint64_t loop_start_frame; uint64_t loop_end_frame; }` (`loop_end_frame == 0` means end-of-file).
  - Bounds-checked RIFF/WAVE chunk scanner using `slw::util::read_le_checked` / `has_range`.
  - Reads `smpl` chunk first (first loop entry's `dwStart` / `dwEnd` clamped safely to valid sample range). If absent, reads `cue ` chunk (first cue point's `dwSampleOffset` with `loop_end_frame = 0`, matching Source Engine's convention for looping ambient WAVs).
- **Soundscripts (`SoundScriptEntry`, `SoundScriptTable`)**
  - `SoundScriptEntry`: `name`, `channel`, `volume_min`/`volume_max` (0..1, default `1.0`), `pitch_min`/`pitch_max` (0..255, default `100`), `soundlevel_db` (default `75.0f`, `SNDLVL_NONE = 0` = non-attenuated/global), `waves` (from `wave` or `rndwave`).
  - Handles Source named constants: `VOL_NORM` (`1.0`), `PITCH_NORM` (`100`), `PITCH_LOW` (`95`), `PITCH_HIGH` (`120`), and `SNDLVL_*` (`SNDLVL_NONE`, `SNDLVL_NORM`, `SNDLVL_20dB..SNDLVL_180dB`, `SNDLVL_TALKING`, `SNDLVL_IDLE`, `SNDLVL_STATIC`, `SNDLVL_GUNFIRE`, etc.), plus numeric ranges `"min, max"`.
  - Add a multi-root helper `parse_key_values_multi(std::string_view text, uint32_t max_depth = 64)` in `libs/formats/include/slw/formats/keyvalues.hpp` (because soundscript and soundscape files contain **multiple sibling root sections**, unlike single-root VMT files).
  - `parse_soundscript_file(std::string_view text, SoundScriptTable& out)` iterates `KvNode::children` directly instead of `find_child` because manifest files contain **duplicate** `precache_file` / `preload_file` keys.
  - `load_soundscripts_from_vfs(const vfs::FileSystem& vfs)` reads `scripts/game_sounds_manifest.txt` and merges every listed script file in order (case-insensitive entry lookup; later definitions override earlier ones, matching Source).
- **Soundscapes (`SoundscapeDef`, `SoundscapeTable`)**
  - `PlayLoopingRule`: `waves` (single `wave`), `volume_min`/`volume_max`, `pitch_min`/`pitch_max`, `soundlevel_db`, `attenuation`, `position_index` (`-1` = ambient/2D, `0..7` = `env_soundscape` `position0..7`), optional explicit `origin`.
  - `PlayRandomRule`: `time_min`/`time_max` (seconds), `volume_min`/`volume_max`, `pitch_min`/`pitch_max`, `soundlevel_db`, `position_index`, `waves` (`rndwave` list).
  - `PlaySoundscapeRule`: `name`, `volume` multiplier.
  - `SoundscapeDef`: `name`, `dsp` (`int32_t`, stored for future use), `looping`, `random`, `sub_soundscapes`.
  - `load_soundscapes_from_vfs(const vfs::FileSystem& vfs)` reads `scripts/soundscapes_manifest.txt` and merges all listed `file` scripts.
  - `resolve_soundscape_name(...)` guards recursive `playsoundscape` nesting with a max depth of `8`.

### 5.3 Entity Extraction (`libs/formats/include/slw/formats/entity.hpp` & `.cpp`)

Add structs and extractors (no changes to `SLWC` scene cache):
- **`AmbientGenericInfo`**:
  - `entity_index`, `target_name`, `message` (raw soundscript name or `.wav`/`.mp3` path), `origin`, `source_entity_name` (`SourceEntityName` optional parent/emitter entity), `radius` (default `1250.0f`), `volume` (normalized from Hammer `health` 0..10 → 0..1, default `1.0f`), `fade_in_secs`, `fade_out_secs`, `pitch` (default `100`), `pitch_start` (default `100`), `spawnflags` (`k_ambient_sf_play_everywhere = 1`, `k_ambient_sf_start_silent = 16`, `k_ambient_sf_is_not_looped = 32`).
- **`SoundscapeEntityInfo`**:
  - `entity_index`, `target_name`, `soundscape_name`, `main_soundscape_target` (set only for `env_soundscape_proxy`, holding Hammer `MainSoundscapeName`, which is the **`targetname`** of another `env_soundscape` entity—not a script name), `is_proxy`, `origin`, `radius` (`-1.0f` = infinite, default `128.0f`), `start_disabled`, `position_targets` (`std::array<std::string, 8>` for `position0..7`).
  - During extraction, a second pass dereferences `env_soundscape_proxy::main_soundscape_target` to the target `env_soundscape` entity's `soundscape_name` (guarded against chains/cycles with max depth 8 and skipping unresolved proxies with a warning), inheriting `position_targets[i]` from the main entity whenever slot `i` is empty on the proxy.

### 5.4 Simulation Integration (`libs/sim`)

- Extend `SimEntityKind` with `AmbientGeneric` and `EnvSoundscape`.
- Add sparse components `AmbientGenericComponent` and `SoundscapeComponent` in `sim_components.hpp`.
- **Ambient Generic behavior:**
  - Initial state: `playing = (spawnflags & k_ambient_sf_start_silent) == 0`. If `playing` on load, initialize `play_seq = 1`.
  - Follow `SourceEntityName` world position if set (else entity's own world position / parented position).
  - Entity I/O inputs:
    - `PlaySound`: sets `playing = true`, increments `play_seq`, starts fade-in using `fade_in_secs` (or instant if 0).
    - `StopSound`: sets `playing = false`, triggers fade-out using `fade_out_secs` (or instant if 0).
    - `ToggleSound`: toggles between `PlaySound` and `StopSound`.
    - `Volume`: updates target volume (`param` parsed as 0..10 float, clamped).
    - `Pitch`: updates target pitch (`param` parsed as 0..255 float, clamped).
    - `FadeIn`: fades volume from current to target over `param` seconds (starts playing if stopped).
    - `FadeOut`: fades volume to 0 over `param` seconds and stops when reached.
- **Soundscape selection:**
  - Every sim tick, compute listener position from the active camera (`SimSnapshot::camera.curr_origin`, or `camera_override` when active).
  - Among enabled `env_soundscape` entities whose `radius < 0` or `distance <= radius`, select the closest one (preferring entities with unobstructed line-of-sight via `NavCollisionBvh::trace_segment` if `collision_bvh` is loaded; falling back to nearest within radius when none have LOS, matching Source behavior).
  - Resolve `position0..7` target entity world positions into the `SoundscapeSnapshot`.
  - Entity I/O inputs on `env_soundscape`: `Enable`, `Disable`, `Toggle`.
- **Snapshot additions (`sim_snapshot.hpp`):**
  - `AmbientGenericSnapshot`: `entity_id`, `pos`, `volume`, `pitch`, `fade_in_secs`, `fade_out_secs`, `radius`, `play_seq`, `playing`, `is_global`, `is_looped`, `is_active_source`.
  - `SoundscapeSnapshot`: `entity_id` (`-1` = none), `active`, `positions[8]`, `position_valid_mask`.
  - Static string metadata (`message` per `ambient_generic`, `soundscape_name` per `env_soundscape`) is kept in a small immutable load-time map inside `AudioEngine` keyed by `entity_id`, keeping per-tick `SimSnapshot` allocation-free (zero strings copied per frame).

### 5.5 Portable Audio Engine (`libs/audio`)

New library `slw_audio` (`libs/audio/CMakeLists.txt`, `include/slw/audio/audio_engine.hpp`, `src/audio_engine.cpp`, `src/miniaudio_impl.c`):

- **Device & Mixer:**
  - `ma_device` opened for float32 stereo output at `48000 Hz` (or device native rate).
  - Output callback invokes `mix_frames(float* out_stereo, uint32_t frame_count, uint32_t sample_rate)`.
  - `mix_frames` is pure and deterministic so `ctest` exercises looping, resampling, panning, attenuation, fades, voice caps, and mute ramps headlessly with zero hardware.
  - Hard cap: `k_max_voices = 64` simultaneous active voices. Lowest-priority quietest one-shot is evicted if full.
- **Asset Caching (Hybrid PCM + In-Memory Streaming):**
  - `AudioAssetCache`: parses soundscripts & soundscapes once per `game_dir` mount (invalidated if `game_dir` changes).
  - **Short clips (`<= 2 MiB` decoded as `int16_t`):** pre-decoded into compact `int16_t` PCM off the audio thread (half the memory of `float32`) for instant, allocation-free playback and sample-accurate loop wraparound.
  - **Long / music tracks (`> 2 MiB` decoded, such as HL2 `.mp3` tracks):** kept as compressed bytes in memory (typically 2–5 MiB instead of 60+ MiB decoded) and streamed incrementally per voice via `ma_decoder_init_memory` + `ma_decoder_read_pcm_frames` (zero file I/O, zero heap allocations per read in the callback).
  - Active map assets are pinned while the map is loaded; the **`64 MiB` LRU budget** evicts only inactive assets from previously unloaded maps so repeated map reloads (`A → B → A`) stay bounded without ever evicting a currently playing sound.
  - All VFS reads and decoder initialization happen **outside** the audio callback thread.
- **Soundscript vs. `ambient_generic` Precedence (Source Rules):**
  - **Volume:** multiplies — `effective_volume = entity_volume * sample_uniform(ss.volume_min, ss.volume_max)`.
  - **Pitch:** if the entity has an explicit non-default pitch (`pitch != 100`, or set via `Pitch` Entity I/O), the entity pitch is used; otherwise `sample_uniform(ss.pitch_min, ss.pitch_max)` is used.
  - **Global vs. spatial:** a sound is **global** (non-attenuated) if **either** `k_ambient_sf_play_everywhere` (`spawnflags & 1`) is set **or** the referenced soundscript specifies `SNDLVL_NONE` (`soundlevel_db == 0`). Otherwise it is **spatial**, attenuated using `ambient_generic.radius` when `radius > 0`, falling back to `soundlevel_db` attenuation if `radius <= 0`.
- **Source Attenuation & Spatialization:**
  - Global (`SNDLVL_NONE` or `k_ambient_sf_play_everywhere`): equal gain left/right, no distance falloff.
  - `ambient_generic` spatial: smooth linear/inverse falloff matching Source's `radius` (full volume inside `min_dist = 0.08 * radius`, falling smoothly to `0` at `radius`, clamped cleanly).
  - Soundscape `soundlevel_db` spatial (`position0..7`): Source attenuation factor `attenuation = (soundlevel_db > 0) ? pow(10, (soundlevel_db - 75) / 20) ...` / standard HL2 `dist_mult = (soundlevel_db <= 0) ? 0 : pow(10, -(soundlevel_db - 70) / 20)` scaled against camera distance in Source units (1 meter ≈ 39.37 units), with equal-power stereo panning from `dot(dir_to_source, listener_right)`.
- **Voice Resampling & Loop Points:**
  - Fractional sample cursor advancing by `(src_rate / dst_rate) * (pitch / 100.0)` with linear interpolation.
  - When a looping voice reaches `loop_end_frame` (or `frame_count` if `loop_end_frame == 0`), wrap seamlessly back to `loop_start_frame`.
- **Soundscape Crossfade:**
  - When `active_soundscape_entity_id` changes, existing soundscape voices fade out over `1.5 s` while the new soundscape's `playlooping` voices start with randomized initial phase offsets and fade in over `1.5 s`.
  - `playrandom` rules schedule the next random wave uniformly in `[time_min, time_max]` seconds inside `mix_frames` using a lightweight deterministic PRNG (`xorshift32` / `splitmix64`).
- **Master Mute & Volume Ramp:**
  - Effective target gain = `(enabled && !paused_mute && !external_mute) ? volume : 0.0f`.
  - Smoothed per-sample over `~50 ms` to eliminate pops/clicks when pausing, switching maps, or auto-muting.
- **Lifecycle:**
  - `unload_map()` immediately triggers clean voice teardown and frees per-map entity state.
  - `shutdown()` stops and uninitializes `ma_device` cleanly before destroying decoded buffers.
  - If no audio output device exists (e.g., headless CI/VM), `init()` logs a warning and degrades gracefully to a no-op silent mode rather than failing daemon startup.

### 5.6 Win32 WASAPI Auto-Mute (`libs/host/win32`)

Add `libs/host/win32/include/slw/host/audio_mute_watcher.hpp` and `src/audio_mute_watcher.cpp` (links `ole32`, already in `slw_host_win32`):

- Lightweight background `std::jthread` waking every `500 ms` (stops immediately via `stop_token` / event on `stop()`).
- Initializes COM (`COINIT_MULTITHREADED`) and queries the default render endpoint (`IMMDeviceEnumerator::GetDefaultAudioEndpoint(eRender, eMultimedia, ...)` → `IAudioSessionManager2::GetSessionEnumerator`).
- Scans active sessions: ignores our own process (`session_pid == GetCurrentProcessId()`); for any other session in `AudioSessionStateActive`, reads `IAudioMeterInformation::GetPeakValue`. If any peak exceeds `0.001f`, marks external audio active.
- **Hysteresis:** mute immediately when external audio starts; wait **`1.5 s`** of silence before clearing external mute.
- Re-acquires the endpoint cleanly on device invalidation (`AUDCLNT_E_DEVICE_INVALIDATED`) or default-device changes.
- Only polls when `auto_mute_other_audio` is enabled (zero CPU when disabled).

### 5.7 Config, IPC, Daemon, UI & Viewer

- **`libs/core/include/slw/core/config.hpp` & `.cpp`:**
  - `bool enable_audio = true;`
  - `float audio_volume = 0.5f;` (validated `[0.0, 1.0]`; default 50% so first run isn't startlingly loud)
  - `bool auto_mute_other_audio = true;`
  - `bool mute_when_paused = true;`
- **`libs/ipc/include/slw/ipc/protocol.hpp` & `.cpp`:**
  - Add `MsgType::SetAudio = 30` with `SetAudioPayload { bool enable_audio; float audio_volume; bool auto_mute_other_audio; bool mute_when_paused; bool persist; }`.
  - Append the 4 fields to `ConfigData` serialization/deserialization backward-compatibly (defaulting if absent in older frames).
  - Range-validate `audio_volume` (`std::isfinite` and `[0.0, 1.0]`).
- **`apps/daemon/src/main.cpp`:**
  - Owns `slw::audio::AudioEngine` and `slw::host::AudioMuteWatcher`.
  - On map load/reload: stops active map voices, reloads map audio definitions/waves off the audio callback, resumes once snapshot arrives.
  - On each render/control tick (and while paused!): updates `AudioEngine` mute flags from `PauseState` (`mute_when_paused`), `AudioMuteWatcher` (`auto_mute_other_audio`), and `cfg.enable_audio`.
  - Adds a **Mute Audio** / **Unmute Audio** checkbox item in the tray context menu (`TrayCallbacks::on_audio_mute_toggled`).
  - Handles `MsgType::SetAudio` cleanly without reloading the map or interrupting simulation.
  - Shuts down `AudioMuteWatcher` and `AudioEngine` cleanly before exit.
- **`apps/ui/src/main.cpp`:**
  - Adds an **Audio** tab (matching the dedicated **Graphics** tab pattern) with:
    - Enable Audio checkbox
    - Master Volume slider (`0%–100%`)
    - Auto-mute when other apps play audio (WASAPI) checkbox
    - Auto-mute when wallpaper is paused checkbox
    - Apply button sending `MsgType::SetAudio` (persisted to `slw.toml`)
- **`tools/viewer/src/main.cpp`:**
  - Stays silent by default (for clean automated screenshots & benchmarks).
  - Optional `--enable-audio` flag enables `AudioEngine` during interactive runs.

---

## 6. Verification Plan

1. **Unit tests (`tests/test_audio.cpp`, headless — no audio device needed):**
   - `normalize_sound_path`: prefix stripping, slash/case normalization, traversal rejection.
   - `parse_wav_loop_points`: `smpl` chunk, `cue ` chunk, non-looping WAV, truncated/malformed/overflow bounds safety.
   - `parse_soundscript_file`: duplicate manifest keys, `wave` / `rndwave`, volume/pitch ranges, `SNDLVL_*` constants, malformed input.
   - `parse_soundscape_file`: `playlooping`, `playrandom`, recursive `playsoundscape` + cycle guard, `position0..7`.
   - `AudioEngine::mix_frames`: loop wraparound, pitch resampling, stereo panning, distance attenuation, soundscape crossfade, `play_seq` retrigger, mute fade ramp, voice cap eviction.
   - `SimWorld`: `ambient_generic` spawnflags + `PlaySound`/`StopSound`/`ToggleSound`/`Volume`/`Pitch`/`FadeIn`/`FadeOut`; `env_soundscape` radius selection, `radius = -1`, `Enable`/`Disable`/`Toggle`.
   - Config & IPC round-trip (including out-of-range rejection and backward-compatible `ConfigData`).
2. **Real-HL2 integration test (`tests/test_audio.cpp`, runs when HL2 is installed):**
   - Loads soundscripts & soundscapes from local HL2 VFS.
   - Verifies all `env_soundscape` and `ambient_generic` entries across `background01..07.bsp` parse, resolve to real VFS audio files, and decode cleanly (gracefully reporting any known missing HL2 asset without crashing).
3. **Build & Runtime checks:**
   - Both `win-msvc-debug` and `win-msvc-release` build `/W4`-clean with `slw_no_exceptions` and pass `ctest` 100%.
   - Live Release `slw-daemon` smoke test: loads `background01` → `background02` → `background01`, verifies audio initializes cleanly, pauses/mutes when occluded/paused, returns RAM to baseline, and exits cleanly with 0 crashes.

---

## 7. Left to the Builder

- Exact pinned `miniaudio` release tag (`0.11.x` verified reachable via Git during implementation).
- Exact `AudioEngine` internal mutex/double-buffer handoff between control thread (`sync_snapshot` / wave pre-decode) and `ma_device` callback (lock-free SPSC command queue or `try_lock` snapshot swap).
- Exact `SNDLVL_*` dB-to-attenuation curve coefficients tuned to match Source Engine 1 loudness feel across `background01..07`.
- Exact tray menu placement and Audio tab widget layout matching existing `slw-ui` VGUI2 styling.
