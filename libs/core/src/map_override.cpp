#include "slw/core/map_override.hpp"
#include "slw/core/file_util.hpp"
#include "slw/core/hash.hpp"
#include "slw/core/string_util.hpp"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#define TOML_HEADER_ONLY 0
#include <toml++/toml.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace slw {

namespace {

constexpr size_t k_max_extra_lights = 64u;
constexpr uint32_t k_max_shadow_lights_cap = 16u;

Result<glm::vec3> parse_finite_vec3(const toml::node* node, std::string_view field_name) {
    const toml::array* arr = node ? node->as_array() : nullptr;
    if (!arr || arr->size() != 3u) {
        return make_error(ErrorCode::ConfigError, "Override field '{}' must be an array of 3 numbers", field_name);
    }
    glm::vec3 out{};
    for (size_t i = 0; i < 3u; ++i) {
        const auto v = (*arr)[i].value<double>();
        if (!v.has_value() || !std::isfinite(*v)) {
            return make_error(ErrorCode::ConfigError, "Override field '{}[{}]' must be a finite number", field_name, i);
        }
        out[static_cast<glm::length_t>(i)] = static_cast<float>(*v);
    }
    return out;
}

Result<float> parse_bounded_float(const toml::node* node, std::string_view field_name, double min_val, double max_val) {
    const auto v = node ? node->value<double>() : std::nullopt;
    if (!v.has_value() || !std::isfinite(*v) || *v < min_val || *v > max_val) {
        return make_error(ErrorCode::ConfigError, "Override field '{}' must be a finite number in [{}, {}]", field_name,
                          min_val, max_val);
    }
    return static_cast<float>(*v);
}

Result<OverrideLightKind> parse_override_light_kind(std::string_view s) {
    if (util::equals_ignore_case(s, "point")) return OverrideLightKind::Point;
    if (util::equals_ignore_case(s, "spot")) return OverrideLightKind::Spot;
    if (util::equals_ignore_case(s, "directional")) return OverrideLightKind::Directional;
    return make_error(ErrorCode::ConfigError, "Invalid extra_lights.kind '{}'", s);
}

uint64_t hash_float(uint64_t h, float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return util::fnv1a_64_update_u64(h, static_cast<uint64_t>(bits));
}

uint64_t hash_vec3(uint64_t h, const glm::vec3& v) noexcept {
    h = hash_float(h, v.x);
    h = hash_float(h, v.y);
    return hash_float(h, v.z);
}

uint64_t hash_opt_vec3(uint64_t h, const std::optional<glm::vec3>& opt) noexcept {
    h = util::fnv1a_64_update_u64(h, opt.has_value() ? 1ull : 0ull);
    return opt.has_value() ? hash_vec3(h, *opt) : h;
}

uint64_t hash_opt_float(uint64_t h, const std::optional<float>& opt) noexcept {
    h = util::fnv1a_64_update_u64(h, opt.has_value() ? 1ull : 0ull);
    return opt.has_value() ? hash_float(h, *opt) : h;
}

} // namespace

std::filesystem::path map_override_path(const std::filesystem::path& overrides_dir, std::string_view map_name) {
    if (overrides_dir.empty() || map_name.empty()) {
        return {};
    }

    std::string normalized = util::to_lower_ascii(map_name);
    util::normalize_slashes_in_place(normalized);

    // Reject traversal, absolute paths, and drive-prefixed paths before stripping "maps/".
    if (normalized.find("..") != std::string::npos || normalized.find(':') != std::string::npos ||
        normalized.front() == '/') {
        return {};
    }

    std::string_view stem = util::strip_map_path_to_stem(normalized);
    if (stem.empty() || stem.find('/') != std::string_view::npos) {
        return {};
    }

    for (char c : stem) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        if (!ok) {
            return {};
        }
    }

    std::string filename(stem);
    filename += ".toml";
    return overrides_dir / filename;
}

std::filesystem::path map_override_path_for_game(const std::filesystem::path& overrides_dir, std::string_view game_id,
                                                 std::string_view map_name) {
    if (overrides_dir.empty() || game_id.empty() || map_name.empty()) {
        return {};
    }

    std::string normalized_game = util::to_lower_ascii(game_id);
    for (char c : normalized_game) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) {
            return {};
        }
    }

    return map_override_path(overrides_dir / normalized_game, map_name);
}

std::filesystem::path resolve_map_override_path(const std::filesystem::path& overrides_dir, std::string_view game_id,
                                                std::string_view map_name) {
    if (overrides_dir.empty() || map_name.empty()) {
        return {};
    }

    if (!game_id.empty()) {
        const auto per_game = map_override_path_for_game(overrides_dir, game_id, map_name);
        if (per_game.empty()) {
            return {};
        }
        if (util::file_exists_nothrow(per_game)) {
            return per_game;
        }
        if (!util::equals_ignore_case(game_id, "hl2")) {
            return {};
        }
    }

    const auto legacy = map_override_path(overrides_dir, map_name);
    if (!legacy.empty() && util::file_exists_nothrow(legacy)) {
        return legacy;
    }
    return {};
}

Result<MapVisualOverride> parse_map_override(std::string_view toml_text) {
    toml::parse_result parsed = toml::parse(toml_text);
    if (!parsed) {
        return make_error(ErrorCode::ConfigError, "Map override TOML parse error: {}", parsed.error().description());
    }

    const toml::table& tbl = parsed.table();
    MapVisualOverride ov{};

    if (const toml::node* sun_node = tbl.get("sun")) {
        const toml::table* sun = sun_node->as_table();
        if (!sun) {
            return make_error(ErrorCode::ConfigError, "Override section 'sun' must be a table");
        }
        if (const toml::node* n = sun->get("dir_to_sun")) {
            auto v = parse_finite_vec3(n, "sun.dir_to_sun");
            if (!v) return std::unexpected(v.error());
            ov.sun_dir_to_sun = *v;
        }
        if (const toml::node* n = sun->get("color_srgb")) {
            auto v = parse_finite_vec3(n, "sun.color_srgb");
            if (!v) return std::unexpected(v.error());
            ov.sun_color_srgb = *v;
        }
        if (const toml::node* n = sun->get("intensity")) {
            auto v = parse_bounded_float(n, "sun.intensity", 0.0, 64.0);
            if (!v) return std::unexpected(v.error());
            ov.sun_intensity = *v;
        }
    }

    if (const toml::node* vol_node = tbl.get("volumetrics")) {
        const toml::table* vol = vol_node->as_table();
        if (!vol) {
            return make_error(ErrorCode::ConfigError, "Override section 'volumetrics' must be a table");
        }
        if (const toml::node* n = vol->get("density")) {
            auto v = parse_bounded_float(n, "volumetrics.density", 0.0, 0.05);
            if (!v) return std::unexpected(v.error());
            ov.volumetric_density = *v;
        }
        if (const toml::node* n = vol->get("anisotropy")) {
            auto v = parse_bounded_float(n, "volumetrics.anisotropy", -0.95, 0.95);
            if (!v) return std::unexpected(v.error());
            ov.volumetric_anisotropy = *v;
        }
        if (const toml::node* n = vol->get("max_distance")) {
            auto v = parse_bounded_float(n, "volumetrics.max_distance", 128.0, 32768.0);
            if (!v) return std::unexpected(v.error());
            ov.volumetric_max_distance = *v;
        }
        if (const toml::node* n = vol->get("godray_strength")) {
            auto v = parse_bounded_float(n, "volumetrics.godray_strength", 0.0, 4.0);
            if (!v) return std::unexpected(v.error());
            ov.godray_strength = *v;
        }
        if (const toml::node* n = vol->get("enable_static_light_volumetrics")) {
            const auto b = n->value_exact<bool>();
            if (!b) {
                return make_error(ErrorCode::ConfigError,
                                  "Override field 'volumetrics.enable_static_light_volumetrics' must be a boolean");
            }
            ov.enable_static_light_volumetrics = *b;
        }
    }

    if (const toml::node* sh_node = tbl.get("shadows")) {
        const toml::table* sh = sh_node->as_table();
        if (!sh) {
            return make_error(ErrorCode::ConfigError, "Override section 'shadows' must be a table");
        }
        if (const toml::node* n = sh->get("bias")) {
            auto v = parse_bounded_float(n, "shadows.bias", 0.0, 0.05);
            if (!v) return std::unexpected(v.error());
            ov.shadow_bias = *v;
        }
        if (const toml::node* n = sh->get("max_shadow_lights")) {
            const auto count = n->value_exact<int64_t>();
            if (!count || *count < 0 || *count > static_cast<int64_t>(k_max_shadow_lights_cap)) {
                return make_error(ErrorCode::ConfigError,
                                  "Override field 'shadows.max_shadow_lights' must be an integer in [0, {}]",
                                  k_max_shadow_lights_cap);
            }
            ov.max_shadow_lights = static_cast<uint32_t>(*count);
        }
        if (const toml::node* n = sh->get("csm_max_distance")) {
            auto v = parse_bounded_float(n, "shadows.csm_max_distance", 256.0, 16384.0);
            if (!v) return std::unexpected(v.error());
            ov.csm_max_distance = *v;
        }
    }

    if (const toml::node* bl_node = tbl.get("bloom")) {
        const toml::table* bl = bl_node->as_table();
        if (!bl) {
            return make_error(ErrorCode::ConfigError, "Override section 'bloom' must be a table");
        }
        if (const toml::node* n = bl->get("scale")) {
            auto v = parse_bounded_float(n, "bloom.scale", 0.0, 2.0);
            if (!v) return std::unexpected(v.error());
            ov.bloom_scale = *v;
        }
    }

    if (const toml::node* lights_node = tbl.get("extra_lights")) {
        const toml::array* arr = lights_node->as_array();
        if (!arr) {
            return make_error(ErrorCode::ConfigError, "Override field 'extra_lights' must be an array of tables");
        }
        if (arr->size() > k_max_extra_lights) {
            return make_error(ErrorCode::ConfigError, "Override 'extra_lights' exceeds maximum of {} entries (got {})",
                              k_max_extra_lights, arr->size());
        }
        ov.extra_lights.reserve(arr->size());
        for (size_t i = 0; i < arr->size(); ++i) {
            const toml::table* lt = (*arr)[i].as_table();
            if (!lt) {
                return make_error(ErrorCode::ConfigError, "Override 'extra_lights[{}]' must be a table", i);
            }
            ExtraLightOverride l{};
            if (const toml::node* n = lt->get("kind")) {
                const auto ks = n->value<std::string_view>();
                if (!ks) {
                    return make_error(ErrorCode::ConfigError, "Override 'extra_lights[{}].kind' must be a string", i);
                }
                auto kind = parse_override_light_kind(*ks);
                if (!kind) return std::unexpected(kind.error());
                l.kind = *kind;
            }
            if (const toml::node* n = lt->get("origin")) {
                auto v = parse_finite_vec3(n, "extra_lights.origin");
                if (!v) return std::unexpected(v.error());
                l.origin = *v;
            }
            if (const toml::node* n = lt->get("direction")) {
                auto v = parse_finite_vec3(n, "extra_lights.direction");
                if (!v) return std::unexpected(v.error());
                l.direction = *v;
            }
            if (const toml::node* n = lt->get("color_srgb")) {
                auto v = parse_finite_vec3(n, "extra_lights.color_srgb");
                if (!v) return std::unexpected(v.error());
                l.color_srgb = *v;
            }
            if (const toml::node* n = lt->get("intensity")) {
                auto v = parse_bounded_float(n, "extra_lights.intensity", 0.0, 256.0);
                if (!v) return std::unexpected(v.error());
                l.intensity = *v;
            }
            if (const toml::node* n = lt->get("radius")) {
                auto v = parse_bounded_float(n, "extra_lights.radius", 0.0, 32768.0);
                if (!v) return std::unexpected(v.error());
                l.radius = *v;
            }
            if (const toml::node* n = lt->get("inner_cone_deg")) {
                auto v = parse_bounded_float(n, "extra_lights.inner_cone_deg", 0.0, 89.0);
                if (!v) return std::unexpected(v.error());
                l.inner_cone_deg = *v;
            }
            if (const toml::node* n = lt->get("outer_cone_deg")) {
                auto v = parse_bounded_float(n, "extra_lights.outer_cone_deg", 0.0, 90.0);
                if (!v) return std::unexpected(v.error());
                l.outer_cone_deg = *v;
            }
            if (const toml::node* n = lt->get("casts_shadow")) {
                const auto b = n->value_exact<bool>();
                if (!b) {
                    return make_error(ErrorCode::ConfigError,
                                      "Override 'extra_lights[{}].casts_shadow' must be a boolean", i);
                }
                l.casts_shadow = *b;
            }
            ov.extra_lights.push_back(l);
        }
    }

    return ov;
}

Result<std::optional<MapVisualOverride>> load_map_override_file(const std::filesystem::path& path) {
    if (path.empty() || !util::file_exists_nothrow(path)) {
        return std::optional<MapVisualOverride>{ std::nullopt };
    }
    auto text = util::read_text_file(path);
    if (!text) {
        return std::unexpected(text.error());
    }
    auto parsed = parse_map_override(*text);
    if (!parsed) {
        return std::unexpected(parsed.error());
    }
    return std::optional<MapVisualOverride>{ std::move(*parsed) };
}

uint64_t hash_map_override(const MapVisualOverride& ov) noexcept {
    uint64_t h = util::k_fnv1a_64_basis;
    h = hash_opt_vec3(h, ov.sun_dir_to_sun);
    h = hash_opt_vec3(h, ov.sun_color_srgb);
    h = hash_opt_float(h, ov.sun_intensity);
    h = hash_float(h, ov.volumetric_density);
    h = hash_float(h, ov.volumetric_anisotropy);
    h = hash_float(h, ov.volumetric_max_distance);
    h = hash_float(h, ov.godray_strength);
    h = hash_float(h, ov.shadow_bias);
    h = util::fnv1a_64_update_u64(h, static_cast<uint64_t>(ov.max_shadow_lights));
    h = hash_float(h, ov.csm_max_distance);
    h = util::fnv1a_64_update_u64(h, ov.enable_static_light_volumetrics ? 1ull : 0ull);
    h = hash_opt_float(h, ov.bloom_scale);
    h = util::fnv1a_64_update_u64(h, static_cast<uint64_t>(ov.extra_lights.size()));
    for (const auto& l : ov.extra_lights) {
        h = util::fnv1a_64_update_u64(h, static_cast<uint64_t>(l.kind));
        h = hash_vec3(h, l.origin);
        h = hash_vec3(h, l.direction);
        h = hash_vec3(h, l.color_srgb);
        h = hash_float(h, l.intensity);
        h = hash_float(h, l.radius);
        h = hash_float(h, l.inner_cone_deg);
        h = hash_float(h, l.outer_cone_deg);
        h = util::fnv1a_64_update_u64(h, l.casts_shadow ? 1ull : 0ull);
    }
    return h;
}

} // namespace slw
