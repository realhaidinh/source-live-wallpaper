# Source Audio System Upgrade — Design Document

**Date:** 2026-12-25  
**Supersedes / Extends:** [2026-12-25-audio-system-design.md](2026-12-25-audio-system-design.md)  
**Scope:** `cmake/`, `libs/formats`, `libs/core`, `libs/ipc`, `libs/sim`, `libs/audio`, `apps/daemon`, `apps/ui`, `tools/viewer`, `tests`

---

## 1. Intent & Why

The initial audio system ([2026-12-25-audio-system-design.md](2026-12-25-audio-system-design.md)) restored `env_soundscape` / `env_soundscape_proxy` and `ambient_generic` playback using `miniaudio`, RIFF `.wav` loop points, `.mp3` streaming, and WASAPI auto-mute. However:

1. **NPCs, creatures, and scripted scenes are silent** — `.mdl` sequence animation events (`AE_CL_PLAYSOUND`, `AE_SV_PLAYSOUND`, footsteps, crow wings/caws), `logic_choreographed_scene` `.vcd` / `scenes.image` dialogue, and interactive desktop-click bird/NPC vocalizations are unimplemented.
2. **Spatial acoustics are flat** — the mixer uses dry equal-power stereo panning with a simple distance falloff curve; there is no occlusion/transmission through BSP walls, no corner diffraction/pathing, no distance air absorption, no room reverb derived from map geometry, and no binaural HRTF.
3. **Mixing controls are coarse** — only a single Master volume slider exists, with no independent balance for Ambience, Music, NPC/SFX, and Dialogue.

This upgrade brings the engine to **full gameplay-like Source Engine 1 audio fidelity** across **Half-Life 2, Episode 1, and Episode 2** maps by adding:
- **Steam Audio (`phonon.dll` v4.8.1, dynamically loaded)** for real-time ray-traced Direct occlusion/transmission/air absorption, Reflections (hybrid/convolution reverb), baked probe Pathing (corner diffraction), and Binaural HRTF (with Headphones/Speakers toggle and clean dry-stereo fallback).
- **MDL animation sound events & surface-aware footsteps** via `$surfaceprop` + `scripts/surfaceproperties.txt`.
- **Choreographed `.vcd` dialogue playback** (audio-only) from both binary `scenes.image` archives and loose `.vcd` files.
- **Interactive bird/NPC audio reactions** driven by `SoundStimulus` / desktop clicks.
- **Per-category mixer controls** (Master, Ambience, Music, NPC/SFX, Dialogue) + Acoustics quality tier + Output mode in `slw.toml`, IPC, and `slw-ui`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Support **HL2 + Episode 1 + Episode 2** maps (`soundscripts`, `soundscapes`, `surfaceproperties`, `scenes.image`, loose `.vcd` files) read exclusively via `slw::vfs`.
- Keep `WorldScene` / `SLWC` disk cache **unchanged** (`k_scene_cache_version = 8` is NOT bumped). Build Steam Audio geometry, surface material maps, and probe caches separately during background map audio prep.
- Dynamically load **`phonon.dll` (Steam Audio C SDK v4.8.1, Apache 2.0)** with **Intel Embree (`IPL_SCENETYPE_EMBREE`)** as the ray-tracing backend at runtime so `slw-daemon`, `slw-ui`, and headless `ctest` run cleanly even if `phonon.dll` is absent (falling back to `IPL_SCENETYPE_DEFAULT` if Embree fails to initialize, or to the dry stereo mixer if `phonon.dll` is missing or Acoustics = `Off`).
- Integrate all four Steam Audio modules:
  - `IPLDirectEffect`: multi-ray volumetric occlusion, frequency-dependent transmission, and air absorption.
  - `IPLReflectionEffect`: real-time ray-traced hybrid/convolution room reverb over BSP static world + displacements mapped to Source `$surfaceprop` materials.
  - `IPLPathEffect`: corner/doorway diffraction via baked `IPLProbeBatch` probes cached to `<cache_dir>/acoustics/<map>_<rev>_<hash>.iplp`.
  - `IPLBinauralEffect`: HRTF spatialization with a Headphones vs Speakers toggle.
- Run Steam Audio ray-tracing/simulation on a **dedicated off-audio-thread worker** so the real-time `ma_device` callback never blocks or allocates.
- Parse `.mdl` sequence event tables (`mstudioevent_t`) for `AE_CL_PLAYSOUND`, `AE_SV_PLAYSOUND`, and footstep events, emitting discrete sound events across `SimSnapshot` with surface-aware footstep lookup.
- Parse `scenes.image` (HL2/EP1/EP2 binary scene archive) and loose `.vcd` files to play `logic_choreographed_scene` `speak` events (audio-only).
- Emit startled crow caw / wing-flap and occasional idle bird/NPC audio reactions when desktop clicks trigger `SoundStimulus`.
- Expose **Master, Ambience, Music, NPC/SFX, Dialogue** volume sliders, **Headphones (HRTF) / Speakers** toggle, and **Acoustics Quality (`Off` / `Low` / `High`)** in `Config`, IPC, and `slw-ui`.

### Non-Goals
- **Facial lip-sync / phoneme flex animation** driven by `.vcd` curves (audio-only `.vcd` playback in this phase).
- **Dynamic brush door/mover acoustic meshes (`IPLInstancedMesh`)** — ray-tracing uses BSP static world + displacements in this phase.
- **Built-in Schroeder/Freeverb fallback** for `scripts/dsp_presets.txt` — when Acoustics = `Off` or `phonon.dll` is missing, fall back cleanly to the existing dry stereo `miniaudio` mixer.
- **Dynamic custom playlist / user audio recording**.

### Anti-Goals
- Never bundle, copy, or commit Valve audio/scene assets.
- Never hard-link `phonon.lib` such that executables fail to launch when `phonon.dll` is missing.
- Never run ray tracing, file I/O, decompression, or heap allocations inside the real-time `ma_device` callback.
- Never break headless `ctest` runs when no audio hardware or `phonon.dll` is present.

---

## 3. Architecture Overview

```text
+--------------------+     +-----------------------------+     +--------------------------+
|  libs/formats      |     |  libs/sim (20 Hz thread)    |     |  libs/audio              |
|  - vmt ($surfprop) |---->|  - SimWorld audio/ambient   |     |  - AudioEngine           |
|  - surface_props   |     |  - MDL anim event crossings |     |  - Category mixer buses  |
|  - ani (events)    |     |  - .vcd scene scheduler     |---->|    (Amb/Music/NPC/Dlg)   |
|  - vcd/scenes.img  |     |  - Surface-aware footsteps  |     |  - SteamAudioBridge      |
|  - bsp acoustic    |     |  - Bird/NPC click reactions |     |    (dynamic phonon.dll)  |
|    mesh builder    |     |  -> SimSoundEvent ring in   |     |  - Async AcousticWorker  |
+--------------------+     |     SimSnapshot             |     |    (Direct/Refl/Path)    |
                           +-----------------------------+     |  - Disk probe cache      |
                                                               +--------------------------+
```

---

## 4. Detailed Design

### 4.1 Steam Audio SDK Packaging & Dynamic Loader (`cmake/`, `libs/audio`)

- **SDK Fetch (`cmake/Dependencies.cmake`):**
  - Fetch prebuilt `steamaudio_4.8.1.zip` from `https://github.com/ValveSoftware/steam-audio/releases/download/v4.8.1/steamaudio_4.8.1.zip` (using `FetchContent` / URL download when `SLW_BUILD_RUNTIME` or `SLW_ENABLE_STEAM_AUDIO` is enabled; SHA-256 verified at implementation time).
  - Expose only the C API header directory (`include/phonon.h`) as a `SYSTEM` interface target (`slw_steamaudio_headers`).
  - Copy `phonon.dll` and the Embree runtime dependencies shipped in `lib/windows-x64/` (e.g., `embree*.dll`, `tbb*.dll` — exact DLL list verified from the extracted `steamaudio_4.8.1.zip`) next to built runtime executables (`slw-daemon`, `slw-viewer`) as a post-build step AND include them in `slw-package` (`cmake/PackagePortable.cmake`).
- **Dynamic Runtime Loader (`libs/audio/include/slw/audio/steam_audio_loader.hpp`, `src/steam_audio_loader.cpp`):**
  - Keeps `libs/audio` core mixer portable: platform `LoadLibraryW` / `dlopen` lives inside a small isolated loader translation unit (guarded by `#ifdef _WIN32` / POSIX).
  - Searches executable directory first (`<exe_dir>/phonon.dll`), then standard OS search path.
  - Resolves every required `ipl*` C function pointer once (`iplContextCreate`, `iplEmbreeDeviceCreate`, `iplEmbreeDeviceRelease`, `iplSceneCreate`, `iplStaticMeshCreate`, `iplProbeBatchCreate`, `iplSimulatorCreate`, `iplSourceCreate`, `iplDirectEffectCreate`, `iplReflectionEffectCreate`, `iplPathEffectCreate`, `iplBinauralEffectCreate`, `iplHRTFCreate`, etc.).
  - **Ray-Tracing Backend (`IPLEmbreeDevice` / `IPL_SCENETYPE_EMBREE`):**
    - Attempts `iplEmbreeDeviceCreate` on initialization and passes `sceneSettings.type = IPL_SCENETYPE_EMBREE` + `sceneSettings.embreeDevice` to `iplSceneCreate` and `iplSimulatorCreate` (significantly accelerating multi-ray occlusion, real-time reflections, and `IPLPathEffect` probe baking).
    - If `iplEmbreeDeviceCreate` fails (e.g., missing `embree*.dll` / `tbb*.dll`), logs a warning and falls back gracefully to `IPL_SCENETYPE_DEFAULT`.
  - If loading `phonon.dll` fails or any required symbol is missing, logs one warning and leaves `is_loaded() == false`; `AudioEngine` stays on the clean dry stereo mixer fallback.
  - Note: coordinate-system conversion between Source Z-up right-handed (`+X` forward, `+Y` left, `+Z` up) and Steam Audio Y-up right-handed (`+X` right, `+Y` up, `-Z` forward) uses a single centralized helper:
    - `to_ipl_vec(x, y, z) = { -y, z, -x }` (maps Source `+X -> -Z`, `+Y -> -X`, `+Z -> +Y`, preserving right-handedness with `det = +1`!).
    - Unit conversion: `k_source_to_meters = 0.0254f` (1 Source unit = 1 inch ≈ 0.0254 m).

### 4.2 Acoustic Geometry, `$surfaceprop` & Material Table (`libs/formats`)

- **VMT `$surfaceprop` (`libs/formats/include/slw/formats/vmt.hpp` & `src/vmt.cpp`):**
  - Add `std::string surface_prop;` (and `surface_prop2` for `WorldVertexTransition` displacements) to `VmtMaterial`, lowercased ASCII during VMT parsing.
- **Surface Properties Parser (`libs/formats/include/slw/formats/surface_properties.hpp` & `src/surface_properties.cpp`):**
  - Loads `scripts/surfaceproperties_manifest.txt` (falling back to `scripts/surfaceproperties.txt` + `scripts/surfaceproperties_hl2.txt` + episode overrides when present).
  - Supports Source inheritance (`"base" "default"` up to depth `8`, cycle-guarded).
  - Extracts:
    - Footstep soundscript names: `stepleft`, `stepright`, `runleft`, `runright` (plus fallback `impacthard`/`impactsoft` or `default` material).
    - Physical/acoustic classification tag mapped to `AcousticMaterialPreset` (`Concrete`, `Brick`, `Metal`, `Wood`, `Glass`, `Plaster`, `Dirt`, `Grass`, `Carpet`, `Gravel`, `Water`, `Generic`).
  - Maps each `AcousticMaterialPreset` to physically grounded Steam Audio `IPLMaterial` `{ absorption[3], scattering, transmission[3] }` (low/mid/high frequency bands, e.g. Concrete absorbs little and blocks almost all transmission; Glass lets high/mid partially transmit; Carpet absorbs highs strongly; Wood transmits low/mid moderately).
- **BSP Acoustic Static Mesh Builder (`libs/audio/src/steam_audio_scene.cpp`):**
  - Extracts worldspawn (`models[0]`) + displacement triangles directly from `formats::BspFile` during `prepare_map_audio()` (skipping `nodraw`, `sky`, `toolstrigger`, `toolsclip`, `water` skip flags; keeping glass as a thin transmissive material).
  - Resolves each face's VMT `$surfaceprop` via `vfs` (lightweight KV lookup, cached per map build) to assign its `IPLMaterial` index.
  - Builds `IPLStaticMesh` in Steam Audio meters/Y-up coordinates. Does NOT touch `WorldScene` / `SLWC`.

### 4.3 Steam Audio Simulation, Probe Baking & Pathing (`libs/audio`)

- **Quality Tiers (`enum class AcousticsQuality : uint8_t { Off = 0, Low = 1, High = 2 }`):**
  - **`Off`:** Steam Audio bypassed; pure dry stereo `miniaudio` mixer.
  - **`Low`:**
    - Direct: volumetric multi-ray occlusion (`samples = 16`, radius `0.35 m`), frequency-dependent transmission, air absorption.
    - Reflections: `duration = 1.0 s`, `rays = 1024`, `bounces = 4`, Ambisonics order `1` (4 channels), update interval `150 ms`.
    - Pathing: disabled (or minimal cached probe pass if already cached — disabled by default on `Low` to save CPU).
  - **`High`:**
    - Direct: volumetric multi-ray occlusion (`samples = 64`, radius `0.5 m`), frequency-dependent transmission, air absorption.
    - Reflections: `duration = 2.0 s`, `rays = 4096`, `bounces = 8`, Ambisonics order `2` (9 channels), hybrid/convolution reverb, update interval `75 ms`.
    - Pathing: enabled (`IPLPathEffect`, `order = 1`, `num_samples = 64`, `num_bounces = 8`, `num_threads = 2`).
- **Disk-Cached Probe Bake (`IPLProbeBatch`):**
  - Cache path: `<cache_dir>/acoustics/<map_stem>_r<map_revision>_<geom_hash>_v1.iplp`.
  - When `High` acoustics is active and cache misses: generate uniform floor probes (`spacing = 3.0 m`, `height_above_floor = 1.5 m`, bounded by `k_max_probes = 512`), call `iplPathBakerBake` on the background audio-prep thread (cancellable via `std::atomic<bool>` on map switch!), serialize via `iplProbeBatchSave` to disk.
  - Cache load uses strict bounds checks and `iplProbeBatchLoad`. Corrupt/stale files log a warning and regenerate cleanly.
- **Dedicated Async `AcousticWorker` (`std::jthread`):**
  - Runs at ~10–20 Hz independently of the `ma_device` callback and `SimThread`.
  - Consumes latest listener pose + active spatial voice positions from a double-buffered snapshot.
  - Calls `iplSimulatorRunDirect`, `iplSimulatorRunReflections`, `iplSimulatorRunPathing` (capped to `k_max_acoustic_sources = 32` highest-audibility spatial voices; remaining quiet voices use direct distance/air-absorption fallback).
  - Writes smoothed per-voice `IPLDirectEffectParams`, `IPLReflectionEffectParams`, and `IPLPathEffectParams` into a lock-free/try-lock-swapped result buffer read by `mix_frames_locked`.
- **Audio Callback DSP Pipeline (per spatial voice, frame size `512`):**
  - Mono-ize source + resample to device rate.
  - Apply `IPLDirectEffect` (distance attenuation + air absorption + multi-ray occlusion + 3-band transmission).
  - Apply `IPLBinauralEffect` (when `output_mode == Headphones`) or equal-power panning (when `output_mode == Speakers`).
  - Feed wet send into shared Ambisonics `IPLReflectionEffect` (hybrid/convolution) and `IPLPathEffect` (when `High` + probe batch valid), then decode Ambisonics to stereo/binaural and sum with dry bus.
  - Apply per-category gain buses (`Ambience`, `Music`, `NpcSfx`, `Dialogue`), Master volume/mute ramp (~50 ms), and finite-sample soft clamp.
  - Pre-allocate all `IPLAudioBuffer` scratch buffers once during `init()` — **zero allocations inside `mix_frames`**.

### 4.4 MDL Animation Sound Events & Surface-Aware Footsteps (`libs/formats`, `libs/sim`)

- **MDL Sequence Events (`libs/formats/include/slw/formats/ani.hpp` & `src/ani.cpp`):**
  - Add `struct SequenceEvent { float cycle = 0.0f; int32_t event = 0; int32_t type = 0; std::string options; std::string event_name; };`
  - Add `std::vector<SequenceEvent> events;` to `SequenceDesc`.
  - Parse `mstudioseqdesc_t::numevents` / `eventindex` (`mstudioevent_t`, bounds-checked against `mdl_bytes` and `k_max_seq_events = 256`). Note: `k_ae_type_new_style = (1 << 10)` selects string `event_name` (e.g. `"AE_CL_PLAYSOUND"`, `"AE_SV_PLAYSOUND"`, `"AE_NPC_LEFTFOOT"`, `"AE_NPC_RIGHTFOOT"`), otherwise numeric event IDs (`5004` = `AE_CL_PLAYSOUND`, `1008` = `AE_CL_PLAYSOUND` legacy, etc.) are normalized.
  - Merge sequence events cleanly across `$includemodel` sequences (preserving `events` when copying included `SequenceDesc`).
- **Event Crossing Detection & Surface Footsteps (`libs/sim`):**
  - Track per-entity `prev_cycle` -> `curr_cycle` (handling wrap-around when looping: `[prev, 1.0)` ∪ `[0.0, curr]`, and non-looping `[prev, curr]`).
  - When an event fires:
    - `AE_CL_PLAYSOUND` / `AE_SV_PLAYSOUND` / `5004`: emit `SimSoundEvent { entity_id, sound_name = ev.options, origin = world_pos, category = NpcSfx, is_footstep = false, is_left = false }`.
    - Footstep event (`AE_NPC_LEFTFOOT`, `AE_NPC_RIGHTFOOT`, `AE_CL_FOOTSTEP`, etc.): emit `is_footstep = true` with the entity's ground surface name (resolved via `m_collision_bvh.trace_ground` returning `surface_prop_index`!).
  - Extend `NavCollisionBvh::Tri` optionally with `uint16_t surface_index` (or pass a parallel surface table via `SimWorld::set_surface_props(...)`) so `trace_ground` returns the ground `$surfaceprop` name with zero extra raycasts.
  - Cap per-tick emitted events (`k_max_sound_events_per_tick = 32`) to prevent event storms when spawning or fast-forwarding.
  - Add a monotonic `uint64_t event_seq` per `SimSoundEvent` in `SimSnapshot::sound_events` so the audio thread consumes each discrete event **exactly once** even when render/audio ticks faster or slower than the 20 Hz sim tick.

### 4.5 Choreographed `.vcd` Dialogue & `scenes.image` (`libs/formats`, `libs/sim`)

- **Binary `scenes.image` + Loose `.vcd` Parser (`libs/formats/include/slw/formats/vcd.hpp` & `src/vcd.cpp`):**
  - `load_scenes_image_from_vfs(const vfs::FileSystem& vfs)`: parses HL2/EP1/EP2 `scenes/scenes.image` (`VCCD` magic, version 2, CRC32-keyed directory entries, string table, LZMA/raw compressed `.bvcd` entries) with strict bounds checking and safe decompression size caps (`k_max_scene_bytes = 4 MiB`).
  - `parse_vcd_text(std::string_view text)` and `parse_bvcd(std::span<const std::byte> bytes)`: extracts **audio-only `speak` events** (`struct VcdSpeakEvent { float start_time = 0.0f; float end_time = 0.0f; std::string actor_name; std::string sound_name; float volume = 1.0f; int32_t pitch = 100; };`).
  - Resolves scene paths case-insensitively: checks `scenes.image` index first (by Valve CRC32 of normalized lowercase path with backslashes), falling back to loose `.vcd` file via `slw::vfs`.
- **`logic_choreographed_scene` in `SimWorld`:**
  - Add `SimEntityKind::ChoreographedScene` + `ChoreographedSceneComponent { std::string scene_file; std::array<std::string, 4> targets; bool playing = false; float elapsed = 0.0f; uint32_t next_event_idx = 0; uint32_t play_seq = 0; }`.
  - Handle Entity I/O inputs: `Start`, `Pause`, `Resume`, `Cancel`, `CancelAtNextInterrupt` (plus auto-start when spawnflags request or triggered by `logic_auto` / relays).
  - Resolve speaker world position from `target1..4` (matching actor name or `target1` fallback), else scene entity origin.
  - Advance `elapsed` each sim tick; emit `SimSoundEvent` with `category = Dialogue` when `elapsed >= ev.start_time` (respecting `Cancel` to stop active dialogue voices for that scene entity). Fire `OnStart` / `OnCompletion` / `OnCanceled` outputs so downstream HL2 map choreography keeps working faithfully.

### 4.6 Interactive Bird / NPC Audio Reactions (`libs/sim`)

- In `SimWorld::emit_sound_stimulus(...)` and `trigger_bird_fly_away(...)`:
  - When a bird (`npc_crow`, `npc_pigeon`, `npc_seagull`) startles and takes flight, emit a `SimSoundEvent` (`NPC_Crow.Pain` / `NPC_Crow.Alert` / `NPC_Pigeon.Fly` or species-appropriate soundscript with graceful fallback to raw HL2 bird `.wav` paths + wing-flap loop/one-shot if soundscript missing).
  - Rate-limit per-entity reaction vocalizations (`>= 1.5 s` cooldown) and flock bursts (`max 3` simultaneous bird caws per click) so clicking near a flock feels lively without clipping.
  - For ambient idle birds/NPCs, allow occasional subtle ambient reaction soundscripts when startled by a click (`NPC_Citizen.*` / bird alert if present in mounted VFS).

### 4.7 Audio Categories, Config, IPC & `slw-ui` (`libs/core`, `libs/ipc`, `apps/daemon`, `apps/ui`, `tools/viewer`)

- **Audio Category Classification (`enum class AudioCategory : uint8_t { Ambience = 0, Music = 1, NpcSfx = 2, Dialogue = 3 }`):**
  - `env_soundscape` looping & random rules -> `Ambience` (unless wave path starts with `sound/music/`, -> `Music`).
  - `ambient_generic` -> `Music` if wave path contains `sound/music/` or soundscript name contains `music`/`song` or channel is `CHAN_STREAM` with music path; otherwise `NpcSfx` (if spatial/entity SFX) or `Ambience` (if global non-music bed).
  - MDL animation events, footsteps, interactive bird/NPC clicks -> `NpcSfx`.
  - `.vcd` `speak` events -> `Dialogue`.
- **Extended `Config` (`libs/core/include/slw/core/config.hpp` & `.cpp`, `config/slw.example.toml`):**
  - Existing: `enable_audio = true`, `audio_volume = 0.5f`, `auto_mute_other_audio = true`, `mute_when_paused = true`.
  - New:
    - `float audio_ambience_volume = 1.0f;` (`[0.0, 1.0]`)
    - `float audio_music_volume = 0.8f;` (`[0.0, 1.0]`)
    - `float audio_sfx_volume = 1.0f;` (`[0.0, 1.0]`)
    - `float audio_dialogue_volume = 1.0f;` (`[0.0, 1.0]`)
    - `AudioOutputMode audio_output_mode = AudioOutputMode::Headphones;` (`headphones` | `speakers`)
    - `AcousticsQuality audio_acoustics_quality = AcousticsQuality::High;` (`off` | `low` | `high`)
- **Backward-Compatible IPC (`libs/ipc/include/slw/ipc/protocol.hpp` & `.cpp`):**
  - Append the 6 new fields to `SetAudioPayload` and `ConfigData` ONLY when `reader.remaining() > 0` (so older clients/frames deserialize seamlessly with defaults), and range-validate every float and enum.
- **`apps/daemon/src/main.cpp`:**
  - Passes `cache_dir` (for `.iplp` probe cache) and `formats::BspFile` reference (during off-thread map load only!) into `AudioEngine::prepare_map_audio(...)`.
  - Updates `AudioEngine` category gains, output mode, and acoustics quality live from `MsgType::SetAudio` without reloading the map (unless toggling into `High` pathing for the first time, which starts probe bake asynchronously on the background worker).
- **`apps/ui/src/main.cpp` (`Audio` tab):**
  - Keep existing toggles (`Enable Audio`, `Auto-mute other apps`, `Mute when paused`).
  - Add sliders: **Master**, **Ambience**, **Music**, **NPC / SFX**, **Dialogue** (`0%–100%`).
  - Add **Output Mode** combo (`Headphones (Binaural HRTF)` / `Speakers (Stereo)`).
  - Add **Acoustics Quality** combo (`Off` / `Low` / `High`), plus a subtle live status readout showing whether `phonon.dll` is active, ray-tracer backend (`Embree` / `Default` / `Dry`), probe bake status, and active voice count.
- **`tools/viewer/src/main.cpp`:**
  - Stays silent by default. `--enable-audio` opts into the full upgraded engine (with optional `--acoustics off|low|high` and `--audio-output headphones|speakers`).

---

## 5. Verification Plan

1. **Unit Tests (`tests/test_audio.cpp`, `tests/test_core.cpp`, `tests/test_ipc.cpp` — headless, no hardware or `phonon.dll` required):**
   - `vmt` `$surfaceprop` parsing & `surface_properties.txt` inheritance/cycle guard.
   - `ani` `mstudioevent_t` parsing (legacy numeric IDs + new-style string names + `$includemodel` preservation + malformed bounds checks).
   - `vcd` text & binary `bvcd` + `scenes.image` archive parsing (bounds checks, LZMA cap, CRC lookup, actor/speak extraction).
   - `SimWorld`: MDL event cycle-crossing (loop wrap + non-loop), surface-aware footstep emission, `logic_choreographed_scene` Start/Pause/Resume/Cancel + `OnCompletion`, bird click vocalization cooldown & burst cap, monotonic `event_seq` delivery.
   - `AudioEngine`: 4-category volume routing, dry-stereo fallback when `phonon.dll` is absent / `Off`, dynamic loader graceful failure on bad path, coordinate conversion sanity (`det == +1`, round-trip).
   - Config & IPC round-trips + backward compatibility + invalid range/enum rejection.
- **Steam Audio Integration Tests (runs when `phonon.dll` is present):**
   - Create context + `IPLEmbreeDevice` (`IPL_SCENETYPE_EMBREE`) + synthetic enclosed box `IPLStaticMesh` -> confirm Embree backend activates (and fallback to `IPL_SCENETYPE_DEFAULT` works when forced), occlusion drops amplitude behind wall, reflections produce non-zero tail after impulse, probe bake + `.iplp` save/load round-trips cleanly.
3. **Real HL2 / EP1 / EP2 Integration Tests (runs when installed):**
   - Inspect background maps: verify `$surfaceprop` resolution, MDL sequence event extraction (e.g. `gman.mdl`, `crow.mdl`, citizen models), `scenes.image` / `.vcd` lookup (e.g. `cit_scan_id.vcd` in `background01`), and `IPLStaticMesh` build + probe bake cleanly with zero crashes.
4. **Build & Runtime Checks:**
   - Both `win-msvc-debug` and `win-msvc-release` build `/W4`-clean with `slw_no_exceptions` and pass `ctest` 100%.
   - `slw-package` includes `phonon.dll` and its Embree companion DLLs in the portable output folder.
   - Live daemon smoke check (`background01 -> background02 -> background01`), verifying dynamic `phonon.dll` load status (`Embree` backend active), clean probe cache reuse, category slider live updates, and zero leaks/crashes on exit.
