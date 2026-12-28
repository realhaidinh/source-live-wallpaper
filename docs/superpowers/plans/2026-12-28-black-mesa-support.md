# Black Mesa Background Maps Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add first-class Black Mesa (Steam AppID `362890`) discovery, VPK map enumeration, a Game picker in the Maps UI, and Black Mesa BSP/shader/lighting/NPC parity so all 19 Black Mesa background maps (`background01`–`background19`) mount and render cleanly alongside Half-Life 2.

**Architecture:** Extend `libs/vfs` from HL2-only discovery to a small static Source game registry (`hl2`, `bms`, plus custom `game_dir`) with VPK-backed map enumeration; propagate a portable `game` ID through `Config`, `libs/ipc`, `slw-daemon`, CLI tools, and `slw-ui`'s Maps tab; and add Black Mesa format/rendering/simulation support (`LUMP_WORLDLIGHTS` v1 100-byte stride, `LUMP_DISP_MULTIBLEND` lump 61, `newLight_*`/`env_cascade_light`, `Lightmapped_4WayBlend`/`DecalModulate`/`LightmappedReflective`/`SolidEnergy`, and Black Mesa `npc_*` classes) with `SLWC` bumped to v18.

**Tech Stack:** C++23, Vulkan 1.3, HLSL (DXC -> SPIR-V), EnTT (`ENTT_NOEXCEPTION`), Dear ImGui, doctest, CMake/Ninja (`win-clang-debug` / `win-clang-release`).

**Spec:** [docs/superpowers/specs/2026-12-28-black-mesa-support-design.md](file:///e:/dev/source-live-wallpaper/docs/superpowers/specs/2026-12-28-black-mesa-support-design.md)

## Global Constraints

- C++23 with no exceptions in runtime targets (`slw::Result<T>` / `slw::VoidResult`, `ENTT_NOEXCEPTION`, `/W4` and `-Wall -Wextra -Wpedantic` warning-free).
- Every binary parser (`libs/formats`, `libs/vfs`, `libs/scene/src/scene_cache.cpp`, `libs/ipc`) must use `std::span<const std::byte>` with overflow-safe bounds checks (`slw::util::read_le_checked`, `has_range`, `has_array_range`, `BinaryReader`).
- Public APIs in `libs/core`, `libs/vfs`, `libs/formats`, `libs/scene`, `libs/sim`, and portable `libs/ipc` must stay free of Win32/Vulkan headers.
- Never bundle, copy, or commit Valve or Crowbar Collective game assets.
- Bump `k_scene_cache_version` in `libs/scene/include/slw/scene/scene_cache.hpp` from `17` to `18`.
- Keep push constants `<= 128` bytes, `static_assert(sizeof(...))` every GPU struct against its HLSL layout, and verify renderer/shader changes with `VK_LAYER_VALIDATE_SYNC=1` (0 `[ERR]` messages).
- Follow `.clang-format` and STL-style `snake_case` naming (`PascalCase` types, `m_` private members, `k_` constants).

## Review Focus

1. **Flat legacy `overrides/background01.toml` bleed across games:** An existing HL2 user with `overrides/background01.toml` who switches to Black Mesa's `background01` must NOT inherit HL2's override; legacy flat `overrides/<map>.toml` applies only when `game_id == "hl2"` (pinned in Task 2).
2. **Truncated or malformed `LUMP_WORLDLIGHTS` v1 (not divisible by 100) or `LUMP_DISP_MULTIBLEND` (fewer entries than flagged displacements):** Must fail safely or skip with a warning without out-of-bounds reads or integer overflow (pinned in Task 6).
3. **Browsing another game in UI without interrupting active wallpaper:** Issuing `ListMaps` for `"bms"` while `"hl2"` is rendering must not clear or remount the daemon's active `m_vfs`, and `[Active]` badge must not highlight Black Mesa's `background01` when HL2's `background01` is active (pinned in Tasks 3, 4, 5).
4. **Black Mesa `Lightmapped_4WayBlend` with missing optional layers 3/4 or unnormalized weights:** A 4-way VMT that omits `$basetexture4` or a vertex whose 4-way weights don't sum to 1 must normalize cleanly without NaN or sampling invalid texture indices (pinned in Tasks 7, 8, 9).
5. **Non-human Black Mesa creature NPCs (`npc_xort`, `npc_headcrab`, `npc_bullsquid`, `npc_houndeye`) lacking human head/eye pose parameters:** Must spawn and animate idle/walk cycles in `SimWorld` without crashing or asserting on missing human bones/pose params (pinned in Task 8).

---

## File Structure Overview

- **VFS & Discovery:** `libs/vfs/include/slw/vfs/steam.hpp`, `libs/vfs/src/steam.cpp`, `tests/test_vfs.cpp`
- **Config & Overrides:** `libs/core/include/slw/core/config.hpp`, `libs/core/src/config.cpp`, `libs/core/include/slw/core/map_override.hpp`, `libs/core/src/map_override.cpp`, `config/slw.example.toml`, `tests/test_core.cpp`, `tests/test_map_override.cpp`
- **IPC:** `libs/ipc/include/slw/ipc/protocol.hpp`, `libs/ipc/src/protocol.cpp`, `tests/test_ipc.cpp`
- **Daemon & CLI:** `apps/daemon/src/main.cpp`, `tools/viewer/src/main.cpp`, `tools/mapdump/src/main.cpp`
- **UI:** `apps/ui/src/main.cpp`
- **Formats (BSP/VMT):** `libs/formats/include/slw/formats/bsp_types.hpp`, `libs/formats/include/slw/formats/bsp.hpp`, `libs/formats/src/bsp.cpp`, `libs/formats/include/slw/formats/vmt.hpp`, `libs/formats/src/vmt.cpp`, `tests/test_bsp.cpp`, `tests/test_materials.cpp`
- **Scene, Cache & Sim:** `libs/scene/include/slw/scene/scene_ir.hpp`, `libs/scene/include/slw/scene/scene_cache.hpp`, `libs/scene/src/scene_cache.cpp`, `libs/scene/src/scene_builder.cpp`, `libs/sim/src/sim_world.cpp`, `libs/sim/src/sim_ai.cpp`, `tests/test_scene.cpp`, `tests/test_sim.cpp`
- **RHI, Renderer & Shaders:** `libs/rhi/interface/include/slw/rhi/types.hpp`, `libs/rhi/vulkan/src/vk_pipelines.cpp`, `libs/renderer/src/world_renderer_internal.hpp`, `libs/renderer/src/world_renderer_scene.cpp`, `libs/renderer/src/world_renderer_frame.cpp`, `libs/renderer/src/rt_scene.cpp`, `shaders/common/types.hlsli`, `shaders/world.hlsl`, `shaders/rt_pipeline.hlsl`, `tests/test_rhi.cpp`, `tests/test_rt_scene.cpp`

---

### Task 1: Multi-Game Steam Registry & VPK Map Listing (`libs/vfs`)

**Files:**
- Modify: `libs/vfs/include/slw/vfs/steam.hpp`
- Modify: `libs/vfs/src/steam.cpp`
- Test: `tests/test_vfs.cpp`

**Interfaces:**
- Produces:
  - `struct slw::vfs::InstalledGame { std::string id; std::string display_name; uint32_t app_id = 0; std::filesystem::path game_dir; };`
  - `inline constexpr uint32_t k_black_mesa_app_id = 362890;`
  - `[[nodiscard]] std::vector<InstalledGame> discover_installed_games();`
  - `[[nodiscard]] std::vector<InstalledGame> discover_installed_games_in_libraries(std::span<const std::filesystem::path> libraries);`
  - `[[nodiscard]] Result<std::filesystem::path> find_game_dir(std::string_view game_id);`
  - `[[nodiscard]] std::vector<std::string> list_available_maps(const std::filesystem::path& base_game_dir);`
  - `[[nodiscard]] ResolvedMapMount resolve_map_game_dir(const std::filesystem::path& base_game_dir, std::string_view map_name_or_path);`
  - Keep `find_hl2_game_dir()`, `list_hl2_available_maps()`, `resolve_hl2_map_game_dir()` as thin delegating wrappers for backward compatibility.

- [ ] **Step 1: Write failing tests in `tests/test_vfs.cpp`**
  - Add `TEST_CASE("discover_installed_games_in_libraries finds HL2 and Black Mesa")`: create a temporary fake Steam library containing `steamapps/appmanifest_220.acf` + `steamapps/common/Half-Life 2/hl2/gameinfo.txt` and `steamapps/appmanifest_362890.acf` + `steamapps/common/Black Mesa/bms/gameinfo.txt`; assert `discover_installed_games_in_libraries` returns both `"hl2"` (`app_id == 220`) and `"bms"` (`app_id == 362890`) in catalog order.
  - Add `TEST_CASE("list_available_maps enumerates VPK-packed maps alongside loose BSPs")`: create a temp mod dir with `gameinfo.txt` referencing `bms/bms_maps.vpk` and write a minimal valid VPK v2 `bms_maps_dir.vpk` containing `maps/background01.bsp` and `maps/background16.bsp` plus one loose `maps/custom_test.bsp`; assert `list_available_maps` returns `{"background01", "background16", "custom_test"}` sorted and deduplicated.

- [ ] **Step 2: Run `test_vfs` to verify failure**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case="*discover_installed_games*,*list_available_maps*"`
  - Expected: FAIL (compile error: symbols not declared).

- [ ] **Step 3: Implement game catalog discovery and VPK map enumeration in `libs/vfs/include/slw/vfs/steam.hpp` and `libs/vfs/src/steam.cpp`**
  - Define static catalog entries for `hl2` (AppID `220`, mod `"hl2"`, fallback `"Half-Life 2"`) and `bms` (AppID `362890`, mod `"bms"`, fallback `"Black Mesa"`).
  - In `list_available_maps(base_game_dir)`: for each mod dir returned by `discover_hl2_episode_dirs(base_game_dir)`, scan loose `<mod_dir>/maps/*.bsp` AND call `load_game_info_search_paths(dir)` to inspect any `.vpk` search paths residing inside `dir` (resolving `foo.vpk` -> `foo_dir.vpk` via `VpkArchive::open` and `for_each_file` for `maps/*.bsp` entries without unpacking payloads). Only scan VPKs under `dir` (skipping inherited `|all_source_engine_paths|hl2/...` VPKs so HL2 maps don't leak into Black Mesa's list).
  - Delegate `find_hl2_game_dir()` -> `find_game_dir("hl2")`, `list_hl2_available_maps` -> `list_available_maps`, `resolve_hl2_map_game_dir` -> `resolve_map_game_dir`.

- [ ] **Step 4: Run `test_vfs` to verify pass**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_vfs*"`
  - Expected: PASS (all VFS tests green).

- [ ] **Step 5: Commit**
  - `git add libs/vfs/include/slw/vfs/steam.hpp libs/vfs/src/steam.cpp tests/test_vfs.cpp`
  - `git commit -m "feat(vfs): add multi-game Steam discovery and VPK map listing"`

---

### Task 2: Portable `game` Config & Per-Game Override Paths (`libs/core`)

**Files:**
- Modify: `libs/core/include/slw/core/config.hpp`
- Modify: `libs/core/src/config.cpp`
- Modify: `libs/core/include/slw/core/map_override.hpp`
- Modify: `libs/core/src/map_override.cpp`
- Modify: `config/slw.example.toml`
- Test: `tests/test_core.cpp`, `tests/test_map_override.cpp`

**Interfaces:**
- Produces:
  - `Config::game` (`std::string`, default `""`, serialized as `game = "..."`).
  - `[[nodiscard]] std::filesystem::path map_override_path_for_game(const std::filesystem::path& overrides_dir, std::string_view game_id, std::string_view map_name);`
  - `[[nodiscard]] std::filesystem::path resolve_map_override_path(const std::filesystem::path& overrides_dir, std::string_view game_id, std::string_view map_name);` (checks `overrides/<game>/<stem>.toml`, falling back to flat `overrides/<stem>.toml` **only** when `game_id.empty()` or `equals_ignore_case(game_id, "hl2")`).

- [ ] **Step 1: Write failing tests in `tests/test_core.cpp` and `tests/test_map_override.cpp`**
  - In `tests/test_core.cpp`: test parsing and round-trip serializing `game = "bms"` (lowercased/trimmed) and omitting/empty `game` defaulting to `""`.
  - In `tests/test_map_override.cpp`: test `resolve_map_override_path` with a temp directory containing flat `overrides/background01.toml` and `overrides/bms/background01.toml`:
    - `("hl2", "background01")` falls back to flat `overrides/background01.toml` when `overrides/hl2/background01.toml` does not exist.
    - `("bms", "background01")` returns `overrides/bms/background01.toml` when present, and returns empty path (NOT flat `overrides/background01.toml`) when absent (Review Focus #1).
    - Traversal in `game_id` (`"../evil"`) is rejected (returns empty path).

- [ ] **Step 2: Run core & override tests to verify failure**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_core*,*test_map_override*"`
  - Expected: FAIL.

- [ ] **Step 3: Implement `Config::game` and per-game override resolution**
  - Update `config.hpp`, `config.cpp`, and `config/slw.example.toml` to parse, serialize, and document `game = ""`.
  - Implement `map_override_path_for_game` and `resolve_map_override_path` in `map_override.cpp` with strict single-segment sanitization on `game_id` (alphanumeric/`_`/`-` only, no slashes or `..`).

- [ ] **Step 4: Run core & override tests to verify pass**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_core*,*test_map_override*"`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add libs/core config/slw.example.toml tests/test_core.cpp tests/test_map_override.cpp`
  - `git commit -m "feat(core): add portable game config field and per-game map override resolution"`

---

### Task 3: Multi-Game IPC Protocol (`libs/ipc`)

**Files:**
- Modify: `libs/ipc/include/slw/ipc/protocol.hpp`
- Modify: `libs/ipc/src/protocol.cpp`
- Test: `tests/test_ipc.cpp`

**Interfaces:**
- Produces:
  - `MessageType::ListGames = 27`, `MessageType::GameList = 28` (next free IDs in `MessageType`).
  - `struct GameEntry { std::string id; std::string display_name; std::string game_dir; bool is_custom = false; };`
  - `struct ListMapsPayload { std::string game; std::string game_dir; };`
  - `LoadMapPayload` gains `std::string game;` and `std::string game_dir;` (trailing fields, default empty).
  - `TelemetryPayload` gains `std::string current_game;` and `std::string current_game_dir;`.
  - `serialize_game_list` / `deserialize_game_list`, `serialize_list_maps` / `deserialize_list_maps`, and updated `LoadMapPayload` / `TelemetryPayload` serializers using bounds-checked `BinaryWriter`/`BinaryReader`.

- [ ] **Step 1: Write failing tests in `tests/test_ipc.cpp`**
  - Add round-trip tests for `GameList` (multiple `GameEntry` items including `is_custom`), `ListMapsPayload` (`game="bms"`, empty `game_dir`), `LoadMapPayload` (`map_name="background16"`, `game="bms"`), and `TelemetryPayload` (`current_game="bms"`), plus truncated-buffer rejection tests.

- [ ] **Step 2: Run `test_ipc` to verify failure**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_ipc*"`
  - Expected: FAIL.

- [ ] **Step 3: Implement multi-game IPC messages and serializers in `libs/ipc`**
  - Bump `k_protocol_version` (or support empty payload for legacy `ListMaps` while accepting `ListMapsPayload`), and implement all new/updated serializers with `BinaryReader`/`BinaryWriter`.

- [ ] **Step 4: Run `test_ipc` to verify pass**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_ipc*"`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add libs/ipc tests/test_ipc.cpp`
  - `git commit -m "feat(ipc): add ListGames, per-game ListMaps, and game-aware LoadMap/Telemetry"`

---

### Task 4: Daemon Multi-Game Mounting, Cache Namespacing & CLI `--game` (`apps/daemon`, `tools/`)

**Files:**
- Modify: `apps/daemon/src/main.cpp`
- Modify: `tools/viewer/src/main.cpp`
- Modify: `tools/mapdump/src/main.cpp`

**Interfaces:**
- Consumes: `slw::vfs::discover_installed_games`, `find_game_dir`, `list_available_maps`, `resolve_map_game_dir` (Task 1); `Config::game`, `resolve_map_override_path` (Task 2); `GameEntry`, `ListMapsPayload`, updated `LoadMapPayload` / `TelemetryPayload` (Task 3).

- [ ] **Step 1: Update daemon game resolution, IPC handlers, cache key, and override lookup in `apps/daemon/src/main.cpp`**
  - Helper `resolve_base_game_dir(cfg)` -> if `!cfg.game_dir.empty()` return `{cfg.game_dir, infer_game_id_or_custom}`; else if `!cfg.game.empty()` call `find_game_dir(cfg.game)`; else discover installed games and pick `"hl2"` if present, else first discovered game.
  - Handle `MessageType::ListGames`: return `discover_installed_games()` as `GameEntry` list, appending `{ "custom", "Custom (" + dir + ")", dir, true }` if `m_config.game_dir` is set and does not match any discovered catalog dir.
  - Handle `MessageType::ListMaps`: parse optional `ListMapsPayload`; resolve target game dir WITHOUT modifying `m_vfs` or interrupting rendering (Review Focus #3), call `list_available_maps(target_dir)`, and reply with `MapList`.
  - Handle `MessageType::LoadMap`: if `payload.game` is non-empty (and not `"custom"`), set `m_config.game = payload.game` and clear `m_config.game_dir`; if `payload.game_dir` is non-empty, set `m_config.game_dir = payload.game_dir` and `m_config.game = "custom"`; update `m_config.map`, persist if requested, and enqueue async load.
  - Namespace disk cache filenames as `<game_id>__<map_stem>.slwcache` (and `.enh.slwcache`) so HL2 and Black Mesa `background01`–`background07` never collide.
  - Replace `map_override_path(...)` with `resolve_map_override_path(ov_dir, active_game_id, loaded.config.map)`.
  - Populate `TelemetryPayload::current_game` and `current_game_dir`.

- [ ] **Step 2: Add `--game <id>` (and `--game-dir <path>` alias for `--hl2-dir`) in `tools/viewer/src/main.cpp` and `tools/mapdump/src/main.cpp`**
  - When `--game <id>` is passed, resolve via `slw::vfs::find_game_dir(id)`.
  - Update `slw-viewer` override lookup and cache key to use `resolve_map_override_path` and `<game_id>__<map_stem>`.

- [ ] **Step 3: Build daemon + tools and smoke-test CLI `--game bms`**
  - Run: `cmake --build --preset win-clang-debug --target slw-daemon slw-viewer slw-mapdump`
  - Run: `.\build\win-clang-debug\tools\mapdump\slw-mapdump.exe --game bms --map background01`
  - Expected: builds cleanly with 0 warnings; `slw-mapdump` auto-discovers Black Mesa and dumps `maps/background01.bsp`.

- [ ] **Step 4: Commit**
  - `git add apps/daemon/src/main.cpp tools/viewer/src/main.cpp tools/mapdump/src/main.cpp`
  - `git commit -m "feat(daemon,tools): wire multi-game mounting, cache namespacing, and --game CLI"`

---

### Task 5: UI Game Picker in Maps Tab (`apps/ui`)

**Files:**
- Modify: `apps/ui/src/main.cpp`

**Interfaces:**
- Consumes: `ListGames`/`GameList`, `ListMaps(ListMapsPayload)`, `LoadMapPayload(game, game_dir, map_name)`, `TelemetryPayload(current_game, current_game_dir)` (Task 3 & 4).

- [ ] **Step 1: Add game picker state and IPC calls in `apps/ui/src/main.cpp`**
  - Add `std::vector<slw::ipc::GameEntry> games;`, `std::string selected_game;`, `std::string selected_game_dir;` to `AppState`.
  - In `refresh_all()`: request `ListGames`; initialize `selected_game` from `telemetry.current_game` if unset; request `ListMaps` for `selected_game`.
  - Add `request_maps_for_game(game_id, game_dir)` that sends `ListMaps` without changing the active wallpaper.
  - Update `send_load_map(map)` to populate `LoadMapPayload{ map, true, selected_game, selected_game_dir }`.

- [ ] **Step 2: Render the Game combo box and game-aware map grouping in Tab 1 (Maps)**
  - Directly above the search bar in Tab 1, render `ImGui::Combo("Game", ...)` listing `app.games` by `display_name`. On change, update `selected_game`/`selected_game_dir`, clear `selected_map`, and call `request_maps_for_game(...)`.
  - Only show `[Active]` highlight when `app.selected_game == app.telemetry.current_game && m == app.telemetry.current_map` (Review Focus #3).
  - When `selected_game == "hl2"`, keep the existing 5 groups (`Background Maps`, `Half-Life 2`, `Episode One`, `Episode Two`, `Lost Coast`); for `"bms"` (or custom), show `Background Maps` (`background*`) followed by `Black Mesa` (or `Maps`).

- [ ] **Step 3: Build `slw-ui`**
  - Run: `cmake --build --preset win-clang-debug --target slw-ui`
  - Expected: builds cleanly with 0 warnings.

- [ ] **Step 4: Commit**
  - `git add apps/ui/src/main.cpp`
  - `git commit -m "feat(ui): add Game picker combo box and per-game map listing in Maps tab"`

---

### Task 6: BSP `LUMP_WORLDLIGHTS` v1 (100-Byte) & `LUMP_DISP_MULTIBLEND` Lump 61 (`libs/formats`)

**Files:**
- Modify: `libs/formats/include/slw/formats/bsp_types.hpp`
- Modify: `libs/formats/include/slw/formats/bsp.hpp`
- Modify: `libs/formats/src/bsp.cpp`
- Test: `tests/test_bsp.cpp`

**Interfaces:**
- Produces:
  - `BspLump::DispMultiBlend = 61` in `bsp_types.hpp`.
  - `BspDispInfo::has_multiblend` (`bool`, set from `(min_tess & 0x40000000u) != 0`).
  - `struct BspDispMultiBlend { glm::vec4 multiblend{ 1.0f, 0.0f, 0.0f, 0.0f }; glm::vec4 alphablend{ 0.0f }; std::array<glm::vec3, 4> multiblend_colors{}; };`
  - `BspMap::disp_multiblends` (`std::vector<BspDispMultiBlend>`).
  - `BspWorldLight` parsed from both v0 (88 B) and v1 (100 B, skipping `shadow_cast_offset` at offset 36..48).

- [ ] **Step 1: Write failing tests in `tests/test_bsp.cpp`**
  - Test synthetic BSP with `LUMP_WORLDLIGHTS_HDR` version `1` and 2 × 100-byte entries (verifying `origin`, `intensity`, `normal`, `cluster`, `type`, `style`, `stopdot`, `radius`, `flags`, `texinfo`, `owner` are read at the +12-byte shifted offsets).
  - Test malformed v1 `LUMP_WORLDLIGHTS_HDR` (e.g. 150 bytes, not a multiple of 100) is rejected cleanly with 0 lights and no UB (Review Focus #2).
  - Test synthetic BSP with `LUMP_DISP_MULTIBLEND` (lump 61, 80-byte entries) and `BspDispInfo` with `minTess = 0xc0000000` vs `0x80000000` (`has_multiblend` true vs false), plus truncated lump 61 (< 80 B) handled safely (Review Focus #2).

- [ ] **Step 2: Run `test_bsp` to verify failure**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_bsp*"`
  - Expected: FAIL.

- [ ] **Step 3: Implement WorldLights v1 and Lump 61 parsing in `libs/formats/src/bsp.cpp`**
  - In WorldLights parser: if `lump.version >= 1 && (lump.bytes.size() % 100 == 0)`, parse 100-byte entries reading `cluster`..`owner` from offset `+48`..`+96`; else if `lump.bytes.size() % 88 == 0`, parse existing 88-byte v0 entries.
  - In DispInfo parser: capture `has_multiblend = (static_cast<uint32_t>(min_tess) & 0x40000000u) != 0u`.
  - Parse `BspLump::DispMultiBlend` (lump 61) with 80-byte stride (`multiblend[4]`, `alphablend[4]`, `multiblend_colors[4][3]`) using `read_le_checked`.

- [ ] **Step 4: Run `test_bsp` and verify against real Black Mesa `background01` & `background16`**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests slw-mapdump && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_bsp*"`
  - Run: `.\build\win-clang-debug\tools\mapdump\slw-mapdump.exe --game bms --map background01`
  - Expected: PASS, and 0 `WorldLights lump 54 byte length ... is not a multiple of 88` warnings!

- [ ] **Step 5: Commit**
  - `git add libs/formats/include/slw/formats/bsp_types.hpp libs/formats/include/slw/formats/bsp.hpp libs/formats/src/bsp.cpp tests/test_bsp.cpp`
  - `git commit -m "feat(formats): parse BSP WorldLights v1 (100B) and LUMP_DISP_MULTIBLEND (lump 61)"`

---

### Task 7: Black Mesa VMT Shaders (`libs/formats`)

**Files:**
- Modify: `libs/formats/include/slw/formats/vmt.hpp`
- Modify: `libs/formats/src/vmt.cpp`
- Test: `tests/test_materials.cpp`

**Interfaces:**
- Produces:
  - `ShaderKind::Lightmapped4WayBlend`, `ShaderKind::DecalModulate`, `ShaderKind::LightmappedReflective`, `ShaderKind::SolidEnergy`.
  - `VmtMaterial` fields:
    - `base_texture3`, `base_texture4`, `bump_map3`, `bump_map4` (normalized texture paths; also accept `$basenormalmap2`/`$basenormalmap3`/`$basenormalmap4` aliases used by Black Mesa).
    - `std::array<glm::vec2, 4> layer_uv_scale{ {1,1}, {1,1}, {1,1}, {1,1} };` (parsed from `$texture2_uvscale`..`$texture4_uvscale`).
    - `float fresnel_power = 2.0f;`, `float min_reflectivity = 0.01f;`, `float max_reflectivity = 0.1f;` (for `LightmappedReflective`).
    - `glm::vec3 flow_color{ 1.0f, 1.0f, 1.0f };`, `std::string flow_map;` (for `SolidEnergy`).

- [ ] **Step 1: Write failing tests in `tests/test_materials.cpp`**
  - Test parsing sample `Lightmapped_4WayBlend` VMT (with `$basetexture`..`$basetexture4`, `$BASENORMALMAP2`..`4`, `$texture2_uvscale`, `$color2`, `$ssbump`, plus a 3-layer VMT omitting `$basetexture4` for Review Focus #4).
  - Test parsing `DecalModulate`, `LightmappedReflective` (`$normalmap`, `$envmapmask`, `$reflecttint`, `$reflectamount`, `$fresnelpower`, `$minreflectivity`, `$maxreflectivity`), and `SolidEnergy` (`$basetexture`, `$flow_color`, `$additive`, `$nocull`, `TextureScroll` proxy) — asserting `used_fallback == false` for all four.

- [ ] **Step 2: Run `test_materials` to verify failure**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_materials*"`
  - Expected: FAIL.

- [ ] **Step 3: Implement shader classification and VMT parameter parsing in `libs/formats/include/slw/formats/vmt.hpp` and `libs/formats/src/vmt.cpp`**
  - Classify `"lightmapped_4wayblend"`, `"decalmodulate"`, `"lightmappedreflective"`, and `"solidenergy"`.
  - Parse all new parameters (supporting both scalar and `[x y]` vector formats for `$texture*_uvscale`, and `$color2` tint).

- [ ] **Step 4: Run `test_materials` to verify pass**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_materials*"`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add libs/formats/include/slw/formats/vmt.hpp libs/formats/src/vmt.cpp tests/test_materials.cpp`
  - `git commit -m "feat(formats): parse Lightmapped_4WayBlend, DecalModulate, LightmappedReflective, and SolidEnergy VMTs"`

---

### Task 8: Scene IR, `SLWC` v18, Dynamic Lights & Black Mesa NPCs (`libs/scene`, `libs/sim`)

**Files:**
- Modify: `libs/scene/include/slw/scene/scene_ir.hpp`
- Modify: `libs/scene/include/slw/scene/scene_cache.hpp`
- Modify: `libs/scene/src/scene_cache.cpp`
- Modify: `libs/scene/src/scene_builder.cpp`
- Modify: `libs/sim/src/sim_world.cpp`
- Modify: `libs/sim/src/sim_ai.cpp`
- Test: `tests/test_scene.cpp`, `tests/test_sim.cpp`

**Interfaces:**
- Consumes: `BspDispMultiBlend`, `BspDispInfo::has_multiblend`, `BspWorldLight` v1 (Task 6); new `ShaderKind` values & `VmtMaterial` fields (Task 7).
- Produces:
  - `WorldVertex::blend_weights` (`glm::vec4`, default `{1, 0, 0, 0}`; for 2-way `WorldVertexTransition`, `{1 - alpha, alpha, 0, 0}`; for 4-way `LUMP_DISP_MULTIBLEND`, normalized `multiblend` with zero-sum fallback to `{1, 0, 0, 0}`).
  - `SceneMaterial`: `base_texture3_idx`, `base_texture4_idx`, `bump_texture2_idx`, `bump_texture3_idx`, `bump_texture4_idx`, `layer_uv_scale`, `fresnel_power`, `min_reflectivity`, `max_reflectivity`, `flow_color`, `reflect_amount`, `reflect_tint`.
  - `k_scene_cache_version = 18` in `scene_cache.hpp` with full round-trip serialization in `scene_cache.cpp`.

- [ ] **Step 1: Write failing tests in `tests/test_scene.cpp` and `tests/test_sim.cpp`**
  - In `tests/test_scene.cpp`:
    - Test `SLWC` v18 round-trip preserves `WorldVertex::blend_weights` and `SceneMaterial` 4-way texture indices & UV scales, and rejects v17 caches.
    - Test `newLight_Point`, `newLight_Spot`, `newLight_Dir`, and `env_cascade_light` entity parsing produces the expected `SceneLight` / sun entries (including `Range`, `Weight`, `LightColor`, `style`).
    - Test 4-way vertex weight normalization when a displacement has zero-sum or unnormalized weights (Review Focus #4).
  - In `tests/test_sim.cpp`:
    - Test Black Mesa NPC entity (`npc_human_scientist` and non-human creature `npc_xort` / `npc_headcrab` with no human head/eye pose parameters) spawns and ticks 10 sim steps cleanly without crashing (Review Focus #5).

- [ ] **Step 2: Run `test_scene` and `test_sim` to verify failure**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_scene*,*test_sim*"`
  - Expected: FAIL.

- [ ] **Step 3: Implement `WorldVertex::blend_weights`, `SLWC` v18, `LUMP_DISP_MULTIBLEND` assembly, Black Mesa lights, and Black Mesa NPCs**
  - Track running lump 61 cursor across `bsp.disp_infos` where `disp.has_multiblend` is true; bounds-check against `bsp.disp_multiblends.size()` before indexing; normalize weights (clamping missing layers 3/4 when `base_texture3_idx`/`base_texture4_idx == k_invalid_index` back into layer 0).
  - In `scene_builder.cpp`:
    - Parse `newLight_Point` (`origin`, `LightColor`/`_light`, `Range`, `Weight`, `style`, `Enabled`), `newLight_Spot` (`origin`, `angles`, `LightColor`, `Range`, `Weight`, inner/outer cone, `style`), `newLight_Dir` and `env_cascade_light` (feeding directional sun/cascade light when present).
    - Map Black Mesa NPC classes in `default_npc_model()` using verified `bms_models_dir.vpk` paths (`models/humans/scientist.mdl`, `models/humans/scientist_female.mdl`, `models/humans/guard.mdl`, `models/humans/marine.mdl` or `models/humans/grunt*.mdl` — verify exact grunt/medic/commander/xort paths in `bms_models_dir.vpk` during implementation — `models/vortigaunt_slave.mdl`, `models/xenians/headcrab.mdl`, `models/xenians/bullsquid.mdl`, `models/xenians/houndeye.mdl`, `models/xenians/protozoan.mdl`, `models/humans/hassassin.mdl`).
  - In `libs/sim/src/sim_world.cpp` & `sim_ai.cpp`: guard human-only head/eye pose tracking on actual pose parameter availability so creature NPCs animate safely.

- [ ] **Step 4: Run `test_scene` and `test_sim` to verify pass**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_scene*,*test_sim*"`
  - Expected: PASS.

- [ ] **Step 5: Commit**
  - `git add libs/scene libs/sim tests/test_scene.cpp tests/test_sim.cpp`
  - `git commit -m "feat(scene,sim): add SLWC v18 4-way blend, Black Mesa dynamic lights, and BMS NPCs"`

---

### Task 9: Vulkan Pipelines, `WorldDrawData` & Shaders (`libs/rhi`, `libs/renderer`, `shaders/`)

**Files:**
- Modify: `libs/rhi/interface/include/slw/rhi/types.hpp`
- Modify: `libs/rhi/vulkan/src/vk_pipelines.cpp`
- Modify: `libs/renderer/src/world_renderer_internal.hpp`
- Modify: `libs/renderer/src/world_renderer_scene.cpp`
- Modify: `libs/renderer/src/world_renderer_frame.cpp`
- Modify: `libs/renderer/src/rt_scene.cpp`
- Modify: `shaders/common/types.hlsli`
- Modify: `shaders/world.hlsl`
- Modify: `shaders/rt_pipeline.hlsl`
- Test: `tests/test_rhi.cpp`, `tests/test_rt_scene.cpp`

**Interfaces:**
- Consumes: `WorldVertex::blend_weights`, `SceneMaterial` 4-way & reflective/energy fields (Task 8).
- Produces:
  - 32-byte `WorldVertexGpu` with `uint32_t packed_blend_weights` (`unorm8x4` RGBA packing of `blend_weights`, keeping `static_assert(sizeof(WorldVertexGpu) == 32u)`).
  - 128-byte `WorldDrawData` / `WorldDrawDataGpu` (`static_assert(sizeof(WorldDrawDataGpu) == 128u)`) adding `baseTex3Index`, `baseTex4Index`, `bumpTex2Index`, `bumpTex3Index`, `bumpTex4Index`, and packed layer 2/3/4 UV scales.
  - `WorldPipelineKind::DecalModulate` (or `BlendMode::Modulate2x`: `src = DST_COLOR, dst = SRC_COLOR, op = ADD`, depth write off) in `vk_pipelines.cpp`.
  - Material flag bits: `SLW_MAT_4WAY_BLEND`, `SLW_MAT_DECAL_MODULATE`, `SLW_MAT_LIGHTMAPPED_REFLECTIVE`, `SLW_MAT_SOLID_ENERGY`.

- [ ] **Step 1: Write failing tests in `tests/test_rhi.cpp` / `tests/test_rt_scene.cpp`**
  - Verify `WorldVertexGpu` `unorm8x4` packing/unpacking preserves 2-way `(1-a, a, 0, 0)` and 4-way `(w0, w1, w2, w3)` weights within `1/255` and keeps `sizeof(WorldVertexGpu) == 32u`.
  - Verify `sizeof(WorldDrawDataGpu) == 128u` and `sizeof(RtGeometryMetaGpu) == 64u`.

- [ ] **Step 2: Run `test_rhi` and `test_rt_scene` to verify failure**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_rhi*,*test_rt_scene*"`
  - Expected: FAIL.

- [ ] **Step 3: Update Vulkan pipeline, renderer upload/draw routing, and HLSL shaders**
  - Add `Modulate2x` blend state in `libs/rhi/vulkan/src/vk_pipelines.cpp` for `DecalModulate` world/decal draws (depth test on, depth write off, `VK_BLEND_FACTOR_DST_COLOR` / `VK_BLEND_FACTOR_SRC_COLOR` / `VK_BLEND_OP_ADD`).
  - Pack `WorldVertex::blend_weights` as `unorm8x4` in `world_renderer_scene.cpp`; populate `WorldDrawDataGpu` 4-way texture/bump/UV-scale fields and material flags.
  - In `shaders/world.hlsl`:
    - Unpack `unorm8x4` blend weights; for `SLW_MAT_4WAY_BLEND`, sample layers 1–4 with their per-layer UV scales, blend albedo and normal/ssbump using normalized weights (Review Focus #4).
    - For `SLW_MAT_LIGHTMAPPED_REFLECTIVE`, evaluate normal-perturbed cubemap/RT reflection with Fresnel (`$fresnelpower`, `$minreflectivity`, `$maxreflectivity`) masked by `$envmapmask` and tinted by `$reflecttint`.
    - For `SLW_MAT_SOLID_ENERGY`, evaluate scrolling `$basetexture` tinted by `$flow_color` as additive/translucent unlit emissive.
    - For `SLW_MAT_DECAL_MODULATE`, output linear-to-mod2x decal color (neutral `0.5` where transparent).
  - In `shaders/rt_pipeline.hlsl` (`ClosestHitWorld`): decode `unorm8x4` weight `y` (layer 2 weight) for 2-way blend approximation while keeping `RtGeometryMeta` at 64 bytes.

- [ ] **Step 4: Build shaders + tests and verify `test_rhi` & `test_rt_scene` pass**
  - Run: `cmake --build --preset win-clang-debug --target slw_tests slw-viewer && .\build\win-clang-debug\tests\slw_tests.exe --test-case-file="*test_rhi*,*test_rt_scene*"`
  - Expected: PASS (all shaders compile cleanly via DXC, all tests green).

- [ ] **Step 5: Commit**
  - `git add libs/rhi libs/renderer shaders tests/test_rhi.cpp tests/test_rt_scene.cpp`
  - `git commit -m "feat(renderer,shaders): implement 4-way blend, DecalModulate, LightmappedReflective, and SolidEnergy"`

---

### Task 10: End-to-End Black Mesa & HL2 Verification

**Files:**
- None (verification & any polish fixes uncovered)

- [x] **Step 1: Full Debug and Release builds + `ctest`**
  - Run `win-clang-debug` and `win-clang-release` full builds and `ctest --output-on-failure`.
  - Expected: 0 compiler warnings, 100% `ctest` pass.

- [x] **Step 2: Audit all 19 Black Mesa background maps via `slw-mapdump`**
  - Run `slw-mapdump --game bms --map background01` .. `background19`.
  - Expected: 0 `[ERR]` messages, 0 `WorldLights` stride warnings, 0 unsupported-shader warnings for `lightmapped_4wayblend`, `decalmodulate`, `lightmappedreflective`, or `solidenergy`.

- [x] **Step 3: `VK_LAYER_VALIDATE_SYNC=1` screenshot verification (Black Mesa + HL2)**
  - Run `slw-viewer` (Debug, `VK_LAYER_VALIDATE_SYNC=1`) on:
    - `--game bms --map background01` (Inbound + scientists + worldlights)
    - `--game bms --map background02` (`LightmappedReflective` lab floor)
    - `--game bms --map background10` (`Lightmapped_4WayBlend` + `DecalModulate`)
    - `--game bms --map background16` (Xen 4-way blend + `newLight_Point`)
    - `--game bms --map background17` (`SolidEnergy` Xen shield + 4-way blend)
    - `--game hl2 --map background01` (HL2 regression check)
  - Expected: 0 `[ERR]` validation/sync messages on every map; visually inspect screenshots to confirm 4-way Xen terrain, blood decals, reflective lab floor, Xen shield, dynamic lights, and NPCs render cleanly.

- [x] **Step 4: Update implementation plan doc if milestone tracking applies, and commit any final polish**
  - Verify `git status` is clean and all commits are atomic.

### Merge verification

Both Clang presets passed both CTest targets. Release mapdump completed all 19
Black Mesa backgrounds. Debug synchronization validation produced no errors on
the six views above or HL2 background02. Visual inspection caught an opaque gray
floor in the Black Mesa lobby. The corrected reflection overlay preserves the
underlying floor texture. On Black Mesa background17, the powered socket skins
now resolve the installed `xen_power_socket_emissive.vtf` when their unprefixed
path is missing. The validated capture uploaded 180 textures without warnings.

### Full viewer audit

All 19 Black Mesa backgrounds rendered at 1280×720 with 4× MSAA. The viewer
reported no missing textures, missing materials or decode failures. Immediate
map-spawn camera selection restored the foreground on background15 and replaced
the blank transition view on background18. Standalone Refract surfaces now
sample opaque scene color on background04 and background16. The other 15 default
views matched the earlier captures byte for byte.

Two runs with implicit Vulkan layers enabled reported intermittent sRGB
swapchain storage usage errors on background01 and background03. With
`VK_LOADER_LAYERS_DISABLE=~implicit~` and `VK_LAYER_VALIDATE_SYNC=1` set for
the viewer process, all 19 captures matched the corresponding post-fix images
and passed validation. Three-frame checks without MSAA also passed on Black Mesa
04, 10 and 16 and HL2 01 and 02.

The UI and daemon use IPC v2 and must be updated together. Interactive switching
in the running desktop host and visual parity with the original game remain
unverified.
