# Black Mesa Background Maps Support — Design Specification

**Date:** 2026-12-28  
**Size:** Project (multi-library: `vfs`, `core`, `ipc`, `formats`, `scene`, `sim`, `rhi`, `renderer`, `shaders`, `daemon`, `ui`, `tools`)  
**Status:** Approved

---

## 1. Intent & Why

Source Live Wallpaper Engine currently auto-discovers and mounts Half-Life 2 (Steam AppID `220`) and its bundled 20th Anniversary sibling mods (`hl2`, `episodic`, `ep2`, `lostcoast`). Users who also have **Black Mesa** (Steam AppID `362890`) installed cannot pick or mount Black Mesa's 19 main-menu background maps (`background01`–`background19`) through the UI, because:

1. Steam auto-detection only searches for AppID `220`.
2. Black Mesa packs all of its `.bsp` maps inside `bms_maps_dir.vpk` (zero loose `maps/*.bsp` files), whereas `list_hl2_available_maps()` only scans loose files on disk.
3. Even when `bms/` is mounted directly via CLI, an audit across all 19 Black Mesa background maps revealed four engine-level gaps that degrade visual and simulation fidelity:
   - `LUMP_WORLDLIGHTS_HDR` (lump 54) uses version 1 with 100-byte entries instead of HL2's 88-byte v0, causing all baked worldlights to be skipped.
   - Dynamic lighting relies on Black Mesa's deferred light entities (`newLight_Point`, `newLight_Spot`, `newLight_Dir`, `env_cascade_light`).
   - Terrain, decals, and effects use four shaders not yet implemented (`Lightmapped_4WayBlend` across 7 maps including Xen, `DecalModulate` across 6 maps, plus `LightmappedReflective` and `SolidEnergy` in 1 map each).
   - Black Mesa NPC classnames (`npc_human_scientist`, `npc_human_grunt`, `npc_human_security`, `npc_xort`, etc.) are not mapped into the scene/simulation NPC pipeline.

The goal is to make Black Mesa a first-class selectable game in the Map Selector UI and render all 19 of its background maps faithfully alongside Half-Life 2.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Clean multi-game selection:** Auto-discover installed Source games (Half-Life 2 and Black Mesa, plus any custom `game_dir`), expose a **Game** picker inside the Maps tab, and list maps from both loose `maps/*.bsp` and VPK archives declared in `gameinfo.txt`.
- **Non-disruptive browsing:** Changing the selected game in the UI immediately populates that game's map list without unmounting or interrupting the active wallpaper until the user explicitly loads a map.
- **Portable configuration:** Persist the selected game cleanly (via a portable game ID such as `"hl2"` or `"bms"`, with `game_dir` preserved for custom overrides) and atomically switch game + map on load.
- **Black Mesa visual & simulation parity:**
  - Parse `LUMP_WORLDLIGHTS` v1 (100-byte stride) alongside v0 (88-byte stride).
  - Support `newLight_Point`, `newLight_Spot`, `newLight_Dir`, and `env_cascade_light`.
  - Support `Lightmapped_4WayBlend` (full 4-layer displacement blending via BSP lump 61 `LUMP_DISP_MULTIBLEND`), `DecalModulate`, `LightmappedReflective`, and `SolidEnergy`.
  - Spawn and animate Black Mesa NPCs present in the background maps.
- **Zero regressions:** Existing Half-Life 2, Episode One, Episode Two, and Lost Coast maps continue to load, cache, and render identically with 0 Vulkan validation/sync errors.

### Non-Goals
- **Source 2013 DMX/PCF particle engine (`info_particle_system`):** Explicitly deferred to a dedicated follow-up project.
- **Black Mesa gameplay/campaign progression or combat AI:** Only ambient/background map rendering and idle/patrol/scripted NPC behavior are in scope.
- **Supporting non-Source-1 engines or arbitrary unverified third-party mods automatically:** The game registry should be cleanly extensible, but only Half-Life 2 (220) and Black Mesa (362890) are built-in auto-discovered entries (custom `game_dir` remains supported as before).

### Anti-Goals
- **No mixed flat map list:** Do not dump `bms:background01` into the Half-Life 2 map list; games stay cleanly separated behind the game picker.
- **No machine-specific paths in default config:** Auto-discovered games should be identified by portable game ID (`"hl2"`, `"bms"`), not hardcoded drive letters in `slw.toml`.
- **No bundled game assets:** Never copy or commit Valve or Crowbar Collective assets; always read from the user's local Steam installation via `slw::vfs`.

---

## 3. Constraints

- **C++23, no exceptions in runtime targets** (`slw::Result<T>` / `slw::VoidResult`, `ENTT_NOEXCEPTION`, `/W4` and `-Wall -Wextra -Wpedantic` warning-free).
- **Untrusted binary input safety:** All new BSP lump (`LUMP_WORLDLIGHTS` v1, `LUMP_DISP_MULTIBLEND` lump 61), VPK directory enumeration, and IPC payload parsers must use overflow-safe bounds checks (`std::span<const std::byte>`, `slw::util::read_le_checked`, `has_range`, `has_array_range`).
- **Portability:** Public APIs in `libs/core`, `libs/vfs`, `libs/formats`, `libs/scene`, `libs/sim`, and portable `libs/ipc` protocol must remain free of Win32/Vulkan headers.
- **Scene cache versioning:** Changing `WorldVertex` / `MaterialRecord` / `WorldScene` requires bumping `k_scene_cache_version` in `libs/scene/include/slw/scene/scene_cache.hpp` (v17 → v18).
- **Vulkan 1.3 & Shader layout:** Keep push constants `<= 128` bytes, `static_assert(sizeof(...))` every GPU struct against its HLSL layout, and verify with `VK_LAYER_VALIDATE_SYNC=1` (0 `[ERR]` messages).
- **Thread isolation:** `SimRegistry` (20 Hz) and `RenderRegistry` remain strictly separated via `TripleBuffer<SimSnapshot>`.

---

## 4. Approaches Considered

### Approach A — First-Class Game Registry + Full 4-Way Blend Parity *(Selected)*
- **What it does:** Generalizes Steam discovery into a game registry (`hl2`, `bms`, custom `game_dir`), adds VPK map enumeration, adds a portable `game` config field and multi-game IPC (`ListGames`, per-game `ListMaps`, atomic game+map `LoadMap`), and implements full `Lightmapped_4WayBlend` via BSP lump 61 (`LUMP_DISP_MULTIBLEND`) alongside `LUMP_WORLDLIGHTS` v1, `newLight_*`/`env_cascade_light`, `DecalModulate`, `LightmappedReflective`, `SolidEnergy`, and Black Mesa NPCs.
- **Tradeoffs:** Larger surface area across `WorldVertex`, `GpuMaterial`, `world.hlsl`, and `SLWC` v18, plus new IPC messages. In exchange, Xen and outdoor terrain blends (`background10`, `12`, `13`, `15`–`18`) render faithfully with all 4 layers, config stays portable, and adding future Source games becomes trivial.

### Approach B — `game_dir`-Only Picker + 2-Way Shader Approximation
- **What it does:** Keeps `Config` and IPC minimal by having the UI discover installed games as `{name, game_dir}` pairs and overwrite `game_dir` on map load; approximates `Lightmapped_4WayBlend` using the existing 2-way `WorldVertexTransition` path without touching `WorldVertex`/`GpuMaterial`/`SLWC`.
- **Tradeoffs:** Smaller diff, but persists machine-specific absolute paths in `slw.toml` and drops terrain layers 3–4 on 7 Black Mesa maps.

### Approach C — First-Class Game Registry (A) + 2-Way Shader Approximation (B)
- **What it does:** Clean game registry, portable config, and multi-game IPC, but defers 4-way `LUMP_DISP_MULTIBLEND` support.
- **Tradeoffs:** Lower initial shader/cache churn, but leaves visible 2-layer terrain fallbacks on Xen maps and forces a second `SLWC`/shader pass later.

### Why Approach A Was Chosen
Seven of the 19 Black Mesa background maps—especially the Xen chapters (`background15`–`background18`)—rely heavily on `Lightmapped_4WayBlend`. Because we are already updating the shader/material and BSP/scene pipeline for Black Mesa lighting and decals, implementing `LUMP_DISP_MULTIBLEND` and the portable game registry cleanly in one pass avoids revisiting `SLWC` and `world.hlsl` twice.

---

## 5. Decided Design

### 5.1 Multi-Game Discovery & VPK Map Listing (`libs/vfs`)
- **Known Game Catalog:** Introduce a small static catalog in `libs/vfs/include/slw/vfs/steam.hpp`:
  - `hl2` ("Half-Life 2", AppID `220`, primary mod dir `"hl2"`, bundled sibling mods `{"hl2", "episodic", "ep2", "lostcoast"}`, fallback folder `"Half-Life 2"`).
  - `bms` ("Black Mesa", AppID `362890`, primary mod dir `"bms"`, no bundled sibling mods, fallback folder `"Black Mesa"`).
- **Discovery API:**
  - `discover_installed_games()` scans Steam roots + `libraryfolders.vdf` once and returns `std::vector<InstalledGame>` (`id`, `display_name`, `app_id`, `game_dir`) for every catalog game whose `<game_dir>/gameinfo.txt` exists.
  - `find_game_dir(std::string_view game_id)` resolves a specific game ID (`find_hl2_game_dir()` remains as a convenience wrapper for `"hl2"`).
- **Map Enumeration (Loose + VPK):**
  - Replace/generalize `list_hl2_available_maps(base_game_dir)` with `list_available_maps(base_game_dir)` (preserving `list_hl2_available_maps` as an alias/wrapper if needed by existing tests).
  - For each discovered mod directory (the HL2 sibling dirs if HL2, or `{base_game_dir}` for Black Mesa / standalone mods):
    1. Scan loose `<mod_dir>/maps/*.bsp` (existing behavior).
    2. Parse `<mod_dir>/gameinfo.txt` search paths, find any `.vpk` entries that belong to that mod (e.g. `bms/bms_maps.vpk` → `bms_maps_dir.vpk`), open their VPK directory trees (metadata only, no payload reads), and collect `maps/*.bsp` stems.
    3. Deduplicate stems per mod and preserve `<mod>:<stem>` disambiguation when sibling mods collide (e.g. `lostcoast:background01`).
- **Map Resolution:**
  - `resolve_map_game_dir(base_game_dir, map_name_or_path)` works identically for HL2 bundled siblings and single-mod games like Black Mesa (returning `{bms_dir, bare_map}` when `base_game_dir` is `.../bms`).

### 5.2 Config, IPC, Daemon & CLI Tools (`libs/core`, `libs/ipc`, `apps/daemon`, `tools/`)
- **Config (`libs/core/include/slw/core/config.hpp`):**
  - Add `std::string game;` to `Config` (default `""`, meaning auto-detect default — `"hl2"` if installed, else first discovered game).
  - Precedence: if `game_dir` is non-empty, it acts as an explicit custom directory override (matching existing behavior); otherwise `game` selects the auto-discovered Steam game (`"hl2"`, `"bms"`).
  - Serialize/parse `game = "..."` in `slw.toml` and document it in `config/slw.example.toml`.
- **Per-Game Overrides & Disk Cache Namespacing *(builder-check call)*:**
  - Because both Half-Life 2 and Black Mesa have `background01`–`background07` and `credits`, namespace internal disk caches (`*.slwcache` / `*.enh.slwcache`) by game ID (e.g. `<game>__<map>.slwcache`) so switching games never thrashes caches.
  - Resolve user-facing per-map visual overrides from `overrides/<game>/<map>.toml` (e.g. `overrides/bms/background01.toml`, `overrides/hl2/background01.toml`), keeping flat `overrides/<map>.toml` as an **HL2-only** legacy fallback so existing HL2 overrides never silently apply to Black Mesa maps.
- **IPC (`libs/ipc/include/slw/ipc/protocol.hpp`):**
  - Bump `k_protocol_version` (or extend payloads cleanly with backward-compatible trailing fields — builder's choice; both daemon and UI ship together).
  - Add `ListGames` / `GameList` messages returning `std::vector<GameEntry>` (`id`, `display_name`, `game_dir`, `is_custom`).
  - Extend `ListMaps` request with an optional `game_id` / `game_dir` target so the UI can query maps for any discovered game without changing the active wallpaper.
  - Extend `LoadMapPayload` with optional `game` (game ID) and `game_dir` so loading a map from another game atomically switches the active game + map and persists both in `slw.toml`.
  - Include `current_game` (and `current_game_dir`) in `TelemetryPayload` / `GetStatus` so the UI knows which game is currently active.
- **Daemon (`apps/daemon/src/main.cpp`):**
  - On `ListGames`: return discovered Steam games, plus a `"custom"` entry if `config.game_dir` points to a non-catalog directory.
  - On `ListMaps(target_game)`: enumerate maps for `target_game` without mutating `m_vfs` or interrupting rendering.
  - On `LoadMap(game, map_name)`: resolve the target `game_dir`, update `m_config.game` (clearing `m_config.game_dir` when switching to a catalog game, or keeping it for custom), remount `m_vfs` on the load worker, and load the map.
- **CLI Tools (`tools/viewer`, `tools/mapdump`):**
  - Add `--game <id>` (e.g. `--game bms`, `--game hl2`) alongside `--hl2-dir` / `--game-dir` so CLI verification and screenshots work effortlessly against Black Mesa.

### 5.3 UI Game Picker (`apps/ui/src/main.cpp`)
- In **Tab 1: Maps**, place a **Game** combo box (`ImGui::Combo`) directly above the search filter / map list:
  - Populated from the daemon's `ListGames` response (e.g., `"Half-Life 2"`, `"Black Mesa"`, plus `"Custom (<path>)"` if a custom `game_dir` is configured).
  - Defaults to the currently active game reported by the daemon.
  - Changing the dropdown calls `ListMaps(selected_game)` to refresh the scrollable map list for that game **without** changing the active wallpaper.
  - Clicking **Load Map** or double-clicking a map sends `LoadMap(selected_game, selected_map)` to switch and persist both.
- **Map grouping in the list:**
  - When `"Half-Life 2"` is selected: keep the existing groups (`Background Maps`, `Half-Life 2`, `Episode One`, `Episode Two`, `Lost Coast`).
  - When `"Black Mesa"` (or a custom game) is selected: group `Background Maps` (`background01`–`background19`) first, followed by a single `Maps` / `Black Mesa` group for all other maps.
- Active map badge (`[Active]`) only highlights a map when both `selected_game == active_game` and `map == active_map`.

### 5.4 BSP Format Upgrades (`libs/formats`, `libs/scene`)
- **`LUMP_WORLDLIGHTS` v1 (100-byte stride, lump 54 & lump 15):**
  - Verified against Black Mesa `background01`–`background19`: lump version `1` has a 100-byte `dworldlight_t` layout where `float shadow_cast_offset[3]` (12 bytes) is inserted immediately after `normal` (offset 36..48), shifting `cluster`..`owner` forward by 12 bytes:
    - `0..11`: `origin` (`vec3`)
    - `12..23`: `intensity` (`vec3`)
    - `24..35`: `normal` (`vec3`)
    - `36..47`: `shadow_cast_offset` (`vec3`, v1 only)
    - `48..51`: `cluster` (`int32`)
    - `52..55`: `type` (`int32`)
    - `56..59`: `style` (`int32`)
    - `60..63`: `stopdot` (`float`)
    - `64..67`: `stopdot2` (`float`)
    - `68..71`: `exponent` (`float`)
    - `72..75`: `radius` (`float`)
    - `76..79`: `constant_attn` (`float`)
    - `80..83`: `linear_attn` (`float`)
    - `84..87`: `quadratic_attn` (`float`)
    - `88..91`: `flags` (`int32`)
    - `92..95`: `texinfo` (`int32`)
    - `96..99`: `owner` (`int32`)
  - `bsp.cpp` dispatches on lump version / stride (`version >= 1` and `len % 100 == 0` → v1; `version == 0` and `len % 88 == 0` → v0) with full bounds checking.
- **`LUMP_DISP_MULTIBLEND` (Lump 61, 80-byte stride):**
  - Verified against Black Mesa `background10`, `12`, `13`, `15`–`18`: Lump 61 contains 80-byte `DispMultiBlend` records (`multiblend[4]` weights at `0..15`, `alphablend[4]` at `16..31`, `multiblend_colors[4][3]` at `32..79`).
  - Across all 7 `Lightmapped_4WayBlend` background maps, `multiblend[4]` layers 3–4 are heavily used while `alphablend[4]` and `multiblend_colors[4][3]` have zero non-default values. *(Builder-check call)*: Parse the full 80-byte record in `libs/formats/src/bsp.cpp`, but store only `multiblend[4]` in `WorldVertex` and pack it as `unorm8x4` into the existing blend slot of `WorldVertexGpu` so GPU world vertices remain 32 bytes.
  - Associate each multi-blend displacement's vertices during displacement tessellation in `libs/scene/src/scene_builder.cpp` (builder should verify the exact `DispInfo` flag bit against `background16` where 1072 of 1073 displacements consume lump 61).

### 5.5 Black Mesa Dynamic Lights (`libs/scene`, `libs/sim`, `libs/renderer`)
- Parse Black Mesa's dynamic light entities in `scene_builder.cpp` (and lightstyle animation in `sim` where `style` is non-zero):
  - **`newLight_Point`:** Point light (`origin`, `LightColor`/`_light`, `Range`, `Weight`/`Intensity`, `style`, `Enabled`/`StartDisabled`). Map into the clustered point-light list with smooth range attenuation.
  - **`newLight_Spot`:** Spot light (`origin`, `angles`, `LightColor`, `Range`, `Weight`, inner/outer cone angles, `style`). Map into the clustered spot-light list.
  - **`newLight_Dir` & `env_cascade_light`:** Directional sun/cascade light (`angles`, `color`/`LightColor`, intensity). When `light_environment` is absent or paired with `env_cascade_light`, feed direction/color into the directional lighting and shadow cascade/contact shadow system so outdoor and Xen maps receive crisp directional shading.

### 5.6 Black Mesa Shaders (`libs/formats`, `libs/scene`, `libs/rhi`, `libs/renderer`, `shaders/`)
- **`Lightmapped_4WayBlend`:**
  - Parse VMT parameters: `$basetexture`..`$basetexture4`, `$bumpmap`/`$basenormalmap` + `$bumpmap2`/`$basenormalmap2`..`$bumpmap4`/`$basenormalmap4`, `$texture2_uvscale`..`$texture4_uvscale`, `$texture1_lumstart`/`$texture1_lumend`..`$texture4_*`, `$texture2_blendstart`/`$texture2_blendend`..`$texture4_*`, `$color2`, `$ssbump`.
  - Extend `WorldVertex` to carry 4-way blend weights (e.g. `glm::vec4 blend_weights` replacing or extending `blend_alpha`, where 2-way `WorldVertexTransition` maps cleanly to `(1 - alpha, alpha, 0, 0)`).
  - Extend `MaterialRecord` and `GpuMaterial` (with `static_assert` size checks and `SLWC` v18 bump) with `base_texture3_idx`, `base_texture4_idx`, `bump_map3_idx`, `bump_map4_idx`, and per-layer UV scale / blend parameters.
  - Implement full 4-way albedo + normal/ssbump blending in `shaders/world.hlsl`. *(Builder-check call)*: In `ClosestHitWorld` (`shaders/rt_pipeline.hlsl`), keep `RtGeometryMeta` at 64 bytes and use a 2-way blend approximation (layers 1 & 2 from the decoded `unorm8x4` weights) for secondary RT reflection hits.
- **`DecalModulate`:**
  - Add `ShaderKind::DecalModulate` in `vmt.hpp`/`vmt.cpp`.
  - Add a multiplicative 2× blend pipeline state (`srcFactor = DST_COLOR, dstFactor = SRC_COLOR, blendOp = ADD`, depth write off, matching Source's `DecalModulate` where `0.5` is neutral, `< 0.5` darkens, `> 0.5` brightens) in `libs/rhi/vulkan/src/vk_pipelines.cpp` and route `DecalModulate` world/decal batches to it in `WorldRenderer`.
- **`LightmappedReflective`:**
  - Add `ShaderKind::LightmappedReflective` in `vmt.hpp`/`vmt.cpp`.
  - Parse `$normalmap`, `$envmapmask`, `$reflecttint`, `$reflectamount`, `$fresnelpower`, `$minreflectivity`, `$maxreflectivity`, `$translucent`. Render using the reflective world path (normal-perturbed cubemap/RT reflection + Fresnel tinted by `$reflecttint` and masked by `$envmapmask`), avoiding the unlit/opaque fallback on `background02`'s lab floor.
- **`SolidEnergy`:**
  - Add `ShaderKind::SolidEnergy` in `vmt.hpp`/`vmt.cpp`.
  - Parse `$basetexture`, `$flowmap`, `$flow_color`, `$additive`, `$translucent`, `$nocull`, and `TextureScroll` proxy parameters. Render as an additive/translucent unlit emissive energy surface tinted by `$flow_color` with animated UV scrolling so `background17`'s Xen shield renders cleanly.

### 5.7 Black Mesa NPC Support (`libs/scene`, `libs/sim`)
- Add Black Mesa NPC classnames found in `background01`–`background19` to `default_npc_model()` in `libs/scene/src/scene_builder.cpp` (resolving each classname's actual model path in `bms_models_dir.vpk` and honoring explicit `"model"` keyvalues when set):
  - Humans: `npc_human_scientist`, `npc_human_scientist_female`, `npc_human_security`, `npc_human_grunt`, `npc_human_medic`, `npc_human_commander`, `npc_human_assassin`.
  - Xen / Creatures: `npc_xort`, `npc_alien_slave`, `npc_headcrab`, `npc_bullsquid`, `npc_houndeye`, `npc_protozoan`.
  - Vehicles / Props-as-NPCs (where applicable): `npc_apache`, `npc_abrams`, `npc_furniture`.
- Ensure `libs/sim` recognizes these NPC archetypes for idle/walk sequence selection, head tracking (for human NPCs with eyes/head pose parameters), and path/nodegraph traversal without crashing when a creature lacks human-specific pose parameters.

### 5.8 Verification & Acceptance Criteria
- Unit tests (`ctest`) covering:
  - Multi-game Steam discovery + `game` config serialization/deserialization.
  - VPK map enumeration (`list_available_maps`) with synthetic/fixture VPKs.
  - `LUMP_WORLDLIGHTS` v1 (100-byte) and `LUMP_DISP_MULTIBLEND` (lump 61, 80-byte) bounds-checked parsing.
  - VMT parsing for `Lightmapped_4WayBlend`, `DecalModulate`, `LightmappedReflective`, `SolidEnergy`.
  - IPC round-trips for `ListGames`, per-game `ListMaps`, and `LoadMap` with game ID.
- Real-map verification against local Black Mesa (`--game bms`) and Half-Life 2 (`--game hl2`):
  - All 19 Black Mesa background maps (`background01`–`background19`) load with 0 `[ERR]` messages and 0 `WorldLights` / unsupported-shader warnings on the 4 target shaders.
  - `VK_LAYER_VALIDATE_SYNC=1` screenshot checks on representative Black Mesa maps (`background01`, `background02`, `background10`, `background16`, `background17`) and HL2 `background01` produce 0 validation/sync errors and pass visual inspection.

---

## 6. What's Left to the Builder

- Exact struct field layout and GPU alignment/packing of `WorldVertex` and `GpuMaterial` (subject to `static_assert(sizeof(...))` and `<= 128` B push constants).
- Exact `DispInfo` flag bit / index mapping for `LUMP_DISP_MULTIBLEND` (verify against `background16.bsp` where 1072/1073 displacements consume lump 61).
- Exact attenuation and intensity normalization curves for `newLight_Point`/`newLight_Spot`/`newLight_Dir` (verify keyvalues across `background01`–`background19` and tune visually against screenshots).
- Exact default `.mdl` paths for each Black Mesa `npc_*` class (verify paths inside `bms_models_dir.vpk`) and animation sequence fallback selection.
- Exact `SolidEnergy` shader approximation (scrolling `$basetexture` + `$flow_color` tint vs. full flowmap perturbation).
- Exact IPC wire versioning strategy (`k_protocol_version` bump vs. backward-compatible payload extension) and ImGui layout spacing/styling in the Maps tab.
