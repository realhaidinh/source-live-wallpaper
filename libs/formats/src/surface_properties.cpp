#include "slw/formats/surface_properties.hpp"

#include "slw/core/string_util.hpp"
#include "slw/formats/keyvalues.hpp"

#include <unordered_set>
#include <vector>

namespace slw::formats {

namespace {

bool contains_ci(std::string_view haystack_lower, std::string_view needle_lower) noexcept {
    return haystack_lower.find(needle_lower) != std::string_view::npos;
}

} // namespace

AcousticMaterialPreset classify_acoustic_preset(std::string_view surface_name) noexcept {
    const std::string lower = util::to_lower_ascii(util::trim_ascii(surface_name));
    if (lower.empty() || lower == "default" || lower == "default_silent") {
        return AcousticMaterialPreset::Generic;
    }
    if (contains_ci(lower, "water") || contains_ci(lower, "slime") || contains_ci(lower, "wade")) {
        return AcousticMaterialPreset::Water;
    }
    if (contains_ci(lower, "glass") || contains_ci(lower, "ice")) {
        return AcousticMaterialPreset::Glass;
    }
    if (contains_ci(lower, "brick") || contains_ci(lower, "tile") || contains_ci(lower, "pottery") ||
        contains_ci(lower, "porcelain")) {
        return AcousticMaterialPreset::Brick;
    }
    if (contains_ci(lower, "concrete") || contains_ci(lower, "rock") || contains_ci(lower, "stone") ||
        contains_ci(lower, "boulder") || contains_ci(lower, "asphalt") || contains_ci(lower, "pavement")) {
        return AcousticMaterialPreset::Concrete;
    }
    if (contains_ci(lower, "metal") || contains_ci(lower, "chainlink") || contains_ci(lower, "grate") ||
        contains_ci(lower, "vent") || contains_ci(lower, "canister") || contains_ci(lower, "computer") ||
        contains_ci(lower, "combine_metal") || contains_ci(lower, "weapon")) {
        return AcousticMaterialPreset::Metal;
    }
    if (contains_ci(lower, "wood") || contains_ci(lower, "plank") || contains_ci(lower, "crate") ||
        contains_ci(lower, "cardboard") || contains_ci(lower, "paper")) {
        return AcousticMaterialPreset::Wood;
    }
    if (contains_ci(lower, "plaster") || contains_ci(lower, "sheetrock") || contains_ci(lower, "drywall") ||
        contains_ci(lower, "ceiling_tile")) {
        return AcousticMaterialPreset::Plaster;
    }
    if (contains_ci(lower, "carpet") || contains_ci(lower, "upholstery") || contains_ci(lower, "rubber") ||
        contains_ci(lower, "flesh") || contains_ci(lower, "cloth") || contains_ci(lower, "snow")) {
        return AcousticMaterialPreset::Carpet;
    }
    if (contains_ci(lower, "gravel") || contains_ci(lower, "sand") || contains_ci(lower, "pebble")) {
        return AcousticMaterialPreset::Gravel;
    }
    if (contains_ci(lower, "grass") || contains_ci(lower, "foliage") || contains_ci(lower, "leaves")) {
        return AcousticMaterialPreset::Grass;
    }
    if (contains_ci(lower, "dirt") || contains_ci(lower, "mud") || contains_ci(lower, "soil")) {
        return AcousticMaterialPreset::Dirt;
    }
    return AcousticMaterialPreset::Generic;
}

void SurfacePropertyTable::insert_or_replace(SurfacePropertyDef def) {
    def.name = util::to_lower_ascii(util::trim_ascii(def.name));
    def.base = util::to_lower_ascii(util::trim_ascii(def.base));
    if (def.name.empty()) return;
    if (def.acoustic_preset == AcousticMaterialPreset::Generic) {
        def.acoustic_preset = classify_acoustic_preset(def.name);
    }
    std::string key = def.name;
    m_entries[std::move(key)] = std::move(def);
}

void SurfacePropertyTable::resolve_inheritance(uint32_t max_depth) {
    // Snapshot keys to iterate stably.
    std::vector<std::string> keys;
    keys.reserve(m_entries.size());
    for (const auto& [k, _] : m_entries) {
        keys.push_back(k);
    }

    for (const std::string& key : keys) {
        auto it = m_entries.find(key);
        if (it == m_entries.end()) continue;
        SurfacePropertyDef& cur = it->second;

        std::unordered_set<std::string> visited;
        visited.insert(key);

        std::string next_base = cur.base;
        for (uint32_t depth = 0; depth < max_depth && !next_base.empty(); ++depth) {
            if (!visited.insert(next_base).second) {
                break; // Cycle guard
            }
            auto bit = m_entries.find(next_base);
            if (bit == m_entries.end()) {
                break;
            }
            const SurfacePropertyDef& parent = bit->second;
            if (cur.step_left.empty()) cur.step_left = parent.step_left;
            if (cur.step_right.empty()) cur.step_right = parent.step_right;
            if (cur.run_left.empty()) cur.run_left = parent.run_left;
            if (cur.run_right.empty()) cur.run_right = parent.run_right;
            if (cur.impact_soft.empty()) cur.impact_soft = parent.impact_soft;
            if (cur.impact_hard.empty()) cur.impact_hard = parent.impact_hard;
            if (cur.acoustic_preset == AcousticMaterialPreset::Generic) {
                cur.acoustic_preset = parent.acoustic_preset;
            }
            next_base = parent.base;
        }
    }
}

const SurfacePropertyDef* SurfacePropertyTable::find(std::string_view name) const noexcept {
    const std::string lower = util::to_lower_ascii(util::trim_ascii(name));
    if (lower.empty()) return nullptr;
    auto it = m_entries.find(lower);
    return (it != m_entries.end()) ? &it->second : nullptr;
}

AcousticMaterialPreset SurfacePropertyTable::resolve_acoustic_preset(std::string_view name) const noexcept {
    if (const auto* def = find(name)) {
        if (def->acoustic_preset != AcousticMaterialPreset::Generic) {
            return def->acoustic_preset;
        }
    }
    return classify_acoustic_preset(name);
}

std::string_view SurfacePropertyTable::resolve_footstep_sound(std::string_view surface_name, bool is_left,
                                                              bool is_running) const noexcept {
    auto pick_from = [&](const SurfacePropertyDef* def) -> std::string_view {
        if (!def) return {};
        if (is_running) {
            if (is_left && !def->run_left.empty()) return def->run_left;
            if (!is_left && !def->run_right.empty()) return def->run_right;
        }
        if (is_left && !def->step_left.empty()) return def->step_left;
        if (!is_left && !def->step_right.empty()) return def->step_right;
        if (!def->step_left.empty()) return def->step_left;
        if (!def->step_right.empty()) return def->step_right;
        if (!def->impact_soft.empty()) return def->impact_soft;
        if (!def->impact_hard.empty()) return def->impact_hard;
        return {};
    };

    if (const auto* def = find(surface_name)) {
        if (auto sv = pick_from(def); !sv.empty()) return sv;
    }
    if (const auto* def = find("default")) {
        return pick_from(def);
    }
    return {};
}

VoidResult parse_surface_properties_file(std::string_view text, SurfacePropertyTable& out) {
    auto roots = parse_key_values_multi(text);
    if (!roots) return std::unexpected(roots.error());

    for (const KvNode& node : *roots) {
        if (!node.is_section) continue;
        SurfacePropertyDef def{};
        def.name = util::to_lower_ascii(util::trim_ascii(node.key));
        if (def.name.empty()) continue;

        if (auto v = node.find_string("base")) def.base = util::to_lower_ascii(util::trim_ascii(*v));
        if (auto v = node.find_string("stepleft")) def.step_left = std::string(util::trim_ascii(*v));
        if (auto v = node.find_string("stepright")) def.step_right = std::string(util::trim_ascii(*v));
        if (auto v = node.find_string("runleft")) def.run_left = std::string(util::trim_ascii(*v));
        if (auto v = node.find_string("runright")) def.run_right = std::string(util::trim_ascii(*v));
        if (auto v = node.find_string("impactsoft")) def.impact_soft = std::string(util::trim_ascii(*v));
        if (auto v = node.find_string("impacthard")) def.impact_hard = std::string(util::trim_ascii(*v));
        def.acoustic_preset = classify_acoustic_preset(def.name);
        out.insert_or_replace(std::move(def));
    }
    return {};
}

Result<SurfacePropertyTable> load_surface_properties_from_vfs(const vfs::FileSystem& vfs) {
    SurfacePropertyTable table;
    std::vector<std::string> files_to_load;

    if (auto manifest = vfs.read_file("scripts/surfaceproperties_manifest.txt")) {
        const std::string_view text(reinterpret_cast<const char*>(manifest->data.data()), manifest->data.size());
        if (auto roots = parse_key_values_multi(text)) {
            for (const KvNode& root : *roots) {
                for (const KvNode& child : root.children) {
                    if (!child.is_section && util::equals_ignore_case(child.key, "file")) {
                        std::string path = util::to_lower_ascii(util::trim_ascii(child.value));
                        util::normalize_slashes_in_place(path);
                        if (!path.empty()) files_to_load.push_back(std::move(path));
                    }
                }
            }
        }
    }

    if (files_to_load.empty()) {
        files_to_load = {
            "scripts/surfaceproperties.txt",
            "scripts/surfaceproperties_hl2.txt",
            "scripts/surfaceproperties_episodic.txt",
            "scripts/surfaceproperties_ep2.txt",
        };
    }

    for (const std::string& path : files_to_load) {
        auto f = vfs.read_file(path);
        if (!f) continue;
        const std::string_view text(reinterpret_cast<const char*>(f->data.data()), f->data.size());
        (void)parse_surface_properties_file(text, table);
    }

    table.resolve_inheritance(8u);
    return table;
}

} // namespace slw::formats
