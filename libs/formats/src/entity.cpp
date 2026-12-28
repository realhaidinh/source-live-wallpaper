#include "slw/formats/entity.hpp"

#include "slw/core/hash.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"

#include <glm/geometric.hpp>
#include <glm/trigonometric.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <string>
#include <unordered_map>

namespace slw::formats {

namespace {

std::optional<EntityOutput> try_parse_entity_output(std::string_view key, std::string_view value) {
    char sep = '\0';
    if (value.find('\x1b') != std::string_view::npos) {
        sep = '\x1b';
    } else if ((util::starts_with_ignore_case(key, "on") || util::equals_ignore_case(key, "OutValue")) &&
               value.find(',') != std::string_view::npos) {
        sep = ',';
    } else {
        return std::nullopt;
    }

    std::string_view parts[5]{};
    size_t part_idx = 0;
    size_t start = 0;
    for (size_t i = 0; i <= value.size(); ++i) {
        if (i == value.size() || value[i] == sep) {
            if (part_idx >= 5) {
                return std::nullopt;
            }
            parts[part_idx++] = value.substr(start, i - start);
            start = i + 1;
        }
    }

    if (part_idx != 5) {
        return std::nullopt;
    }

    const auto delay_opt = util::parse_float(parts[3]);
    const auto times_opt = util::parse_int(parts[4]);
    if (!delay_opt || !times_opt) {
        if (sep == ',') {
            return std::nullopt;
        }
    }

    EntityOutput out{};
    out.output_name = std::string(key);
    out.target = std::string(parts[0]);
    out.input = std::string(parts[1]);
    out.parameter = std::string(parts[2]);
    out.delay = delay_opt.value_or(0.0f);
    out.times_to_fire = times_opt.value_or(-1);
    return out;
}

bool is_non_renderable_brush_class(std::string_view cls) noexcept {
    return util::starts_with_ignore_case(cls, "trigger_") || util::starts_with_ignore_case(cls, "func_areaportal") ||
           util::starts_with_ignore_case(cls, "func_occluder") || util::starts_with_ignore_case(cls, "func_clip") ||
           util::starts_with_ignore_case(cls, "func_viscluster") || util::starts_with_ignore_case(cls, "func_ladder") ||
           util::starts_with_ignore_case(cls, "func_useableladder") ||
           util::equals_ignore_case(cls, "func_nav_blocker") || util::equals_ignore_case(cls, "func_precipitation") ||
           util::equals_ignore_case(cls, "func_smokevolume") || util::equals_ignore_case(cls, "func_dustcloud") ||
           util::equals_ignore_case(cls, "func_dustmotes");
}

} // namespace

std::optional<std::string_view> Entity::find_string(std::string_view key) const noexcept {
    for (const auto& prop : properties) {
        if (util::equals_ignore_case(prop.key, key)) {
            return std::string_view(prop.value);
        }
    }
    return std::nullopt;
}

std::optional<int32_t> Entity::find_int(std::string_view key) const noexcept {
    auto s = find_string(key);
    return s ? util::parse_int(*s) : std::nullopt;
}

std::optional<float> Entity::find_float(std::string_view key) const noexcept {
    auto s = find_string(key);
    return s ? util::parse_float(*s) : std::nullopt;
}

std::optional<glm::vec3> Entity::find_vec3(std::string_view key) const noexcept {
    auto s = find_string(key);
    return s ? math::parse_vec3_ascii(*s) : std::nullopt;
}

std::string_view Entity::class_name() const noexcept {
    return find_string("classname").value_or(std::string_view{});
}

std::string_view Entity::target_name() const noexcept {
    return find_string("targetname").value_or(std::string_view{});
}

std::string_view Entity::model() const noexcept {
    return find_string("model").value_or(std::string_view{});
}

glm::vec3 Entity::origin() const noexcept {
    return find_vec3("origin").value_or(glm::vec3(0.0f));
}

glm::vec3 Entity::angles() const noexcept {
    return find_vec3("angles").value_or(glm::vec3(0.0f));
}

std::vector<const Entity*> EntityList::find_by_class_name(std::string_view class_name) const {
    std::vector<const Entity*> out;
    for (const auto& ent : entities) {
        if (util::equals_ignore_case(ent.class_name(), class_name)) {
            out.push_back(&ent);
        }
    }
    return out;
}

const Entity* EntityList::find_by_target_name(std::string_view target_name) const noexcept {
    if (target_name.empty()) return nullptr;
    for (const auto& ent : entities) {
        if (util::equals_ignore_case(ent.target_name(), target_name)) {
            return &ent;
        }
    }
    return nullptr;
}

std::vector<MonitorCamera> resolve_monitor_cameras(const EntityList& list) {
    std::vector<MonitorCamera> result;
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& monitor = list.entities[i];
        if (!util::equals_ignore_case(monitor.class_name(), "func_monitor")) continue;
        const auto target = monitor.find_string("target");
        if (!target || target->empty()) continue;
        for (size_t j = 0; j < list.entities.size(); ++j) {
            const auto& camera = list.entities[j];
            if (!util::equals_ignore_case(camera.class_name(), "point_camera") ||
                !util::equals_ignore_case(camera.target_name(), *target))
                continue;
            const float fov = camera.find_float("fov").value_or(90.0f);
            const int32_t resolution = camera.find_int("resolution").value_or(256);
            MonitorCamera entry{};
            entry.monitor_entity_index = static_cast<uint32_t>(i);
            entry.camera_entity_index = static_cast<uint32_t>(j);
            entry.origin = camera.origin();
            entry.angles = camera.angles();
            entry.fov = std::isfinite(fov) ? std::clamp(fov, 1.0f, 179.0f) : 90.0f;
            entry.resolution = static_cast<uint32_t>(std::clamp(resolution, 16, 2048));
            entry.start_disabled = monitor.find_int("StartDisabled").value_or(0) != 0;
            result.push_back(entry);
            break;
        }
    }
    return result;
}

Result<EntityList> parse_entity_lump(std::string_view entity_text) {
    // Strip trailing NUL bytes common in LUMP_ENTITIES
    while (!entity_text.empty() && entity_text.back() == '\0') {
        entity_text.remove_suffix(1);
    }

    EntityList list{};
    size_t pos = 0;

    auto skip_ws_and_comments = [&]() {
        while (pos < entity_text.size()) {
            const char c = entity_text[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\0') {
                ++pos;
                continue;
            }
            if (c == '/' && pos + 1 < entity_text.size() && entity_text[pos + 1] == '/') {
                pos += 2;
                while (pos < entity_text.size() && entity_text[pos] != '\n')
                    ++pos;
                continue;
            }
            break;
        }
    };

    auto read_quoted = [&](std::string& out) -> bool {
        skip_ws_and_comments();
        if (pos >= entity_text.size() || entity_text[pos] != '"') {
            return false;
        }
        ++pos; // consume opening quote
        const size_t start = pos;
        while (pos < entity_text.size() && entity_text[pos] != '"') {
            ++pos;
        }
        if (pos >= entity_text.size()) {
            return false; // unterminated quote
        }
        out.assign(entity_text.data() + start, pos - start);
        ++pos; // consume closing quote
        return true;
    };

    while (true) {
        skip_ws_and_comments();
        if (pos >= entity_text.size()) {
            break;
        }
        if (entity_text[pos] != '{') {
            return make_error(ErrorCode::InvalidFormat,
                              "Unexpected character '{}' in entity lump at offset {} (expected '{{')", entity_text[pos],
                              pos);
        }
        ++pos; // consume '{'

        Entity ent{};
        while (true) {
            skip_ws_and_comments();
            if (pos >= entity_text.size()) {
                return make_error(ErrorCode::InvalidFormat, "Unterminated entity block '{{' in entity lump");
            }
            if (entity_text[pos] == '}') {
                ++pos;
                break;
            }

            std::string key;
            std::string value;
            if (!read_quoted(key)) {
                return make_error(ErrorCode::InvalidFormat, "Expected quoted entity key at offset {}", pos);
            }
            if (!read_quoted(value)) {
                return make_error(ErrorCode::InvalidFormat, "Expected quoted entity value for key '{}' at offset {}",
                                  key, pos);
            }

            if (auto parsed_out = try_parse_entity_output(key, value)) {
                ent.outputs.push_back(std::move(*parsed_out));
            }
            ent.properties.push_back(EntityProperty{ std::move(key), std::move(value) });
        }

        list.entities.push_back(std::move(ent));
    }

    return list;
}

std::optional<ResolvedCamera> resolve_initial_camera(const EntityList& list) noexcept {
    // A transition camera may precede the actual background camera in the entity lump.
    const Entity* cam_ent = nullptr;
    for (const auto& ent : list.entities) {
        if (!cam_ent && util::equals_ignore_case(ent.class_name(), "point_viewcontrol")) cam_ent = &ent;
        if (!util::equals_ignore_case(ent.class_name(), "logic_auto")) continue;
        for (const auto& out : ent.outputs) {
            if (out.delay != 0.0f || !util::equals_ignore_case(out.output_name, "OnMapSpawn") ||
                !util::equals_ignore_case(out.input, "Enable"))
                continue;
            const auto* target = list.find_by_target_name(out.target);
            if (target && util::equals_ignore_case(target->class_name(), "point_viewcontrol")) cam_ent = target;
        }
    }
    if (!cam_ent) {
        for (const auto& ent : list.entities) {
            if (util::equals_ignore_case(ent.class_name(), "info_player_start")) {
                cam_ent = &ent;
                break;
            }
        }
    }
    if (!cam_ent) {
        return std::nullopt;
    }

    ResolvedCamera cam{};
    cam.origin = cam_ent->origin();
    cam.angles = cam_ent->angles();

    if (auto target_name = cam_ent->find_string("target"); target_name && !target_name->empty()) {
        if (const Entity* target_ent = list.find_by_target_name(*target_name)) {
            const glm::vec3 dir = target_ent->origin() - cam.origin;
            cam.angles = math::direction_to_qangle(dir);
            cam.has_target = true;
        }
    }

    if (auto fov = cam_ent->find_float("fov"); fov && *fov > 1.0f && *fov < 170.0f) {
        cam.fov43 = *fov;
    }

    // Phase 0 S3 finding: HL2 background maps set camera FOV via OnMapSpawn -> env_zoom.Zoom.
    std::string_view zoomed_target;
    for (const auto& ent : list.entities) {
        for (const auto& out : ent.outputs) {
            if (util::equals_ignore_case(out.output_name, "OnMapSpawn") &&
                util::equals_ignore_case(out.input, "Zoom")) {
                zoomed_target = out.target;
                break;
            }
        }
        if (!zoomed_target.empty()) break;
    }

    const Entity* zoom_ent = nullptr;
    if (!zoomed_target.empty()) {
        zoom_ent = list.find_by_target_name(zoomed_target);
    }
    if (!zoom_ent) {
        for (const auto& ent : list.entities) {
            if (util::equals_ignore_case(ent.class_name(), "env_zoom")) {
                zoom_ent = &ent;
                break;
            }
        }
    }

    if (zoom_ent) {
        if (auto zoom_fov = zoom_ent->find_float("FOV"); zoom_fov && *zoom_fov > 1.0f && *zoom_fov < 170.0f) {
            cam.fov43 = *zoom_fov;
            cam.fov_from_env_zoom = true;
        }
    }

    return cam;
}

std::optional<SkyCameraInfo> extract_sky_camera(const EntityList& list) noexcept {
    for (const auto& ent : list.entities) {
        if (!util::equals_ignore_case(ent.class_name(), "sky_camera")) {
            continue;
        }

        SkyCameraInfo sky{};
        sky.origin = ent.origin();
        sky.scale = ent.find_float("scale").value_or(16.0f);
        if (sky.scale <= 0.0f) sky.scale = 16.0f;
        sky.fog_enabled = ent.find_int("fogenable").value_or(0) != 0;
        sky.fog_blend = ent.find_int("fogblend").value_or(0) != 0;
        sky.fog_radial = ent.find_int("fogradial").value_or(0) != 0;
        if (auto col = ent.find_vec3("fogcolor_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
            sky.fog_color = (*col) / 255.0f;
        } else if (auto col2 = ent.find_vec3("fogcolor")) {
            sky.fog_color = (*col2) / 255.0f;
        }
        if (auto col = ent.find_vec3("fogcolor2_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
            sky.fog_color2 = (*col) / 255.0f;
        } else if (auto col2 = ent.find_vec3("fogcolor2")) {
            sky.fog_color2 = (*col2) / 255.0f;
        }
        if (auto d = ent.find_vec3("fogdir")) {
            const float len = glm::length(*d);
            if (len > 1e-4f) sky.fog_dir = (*d) / len;
        }
        sky.fog_start = ent.find_float("fogstart").value_or(0.0f);
        sky.fog_end = ent.find_float("fogend").value_or(0.0f);
        sky.fog_max_density = std::clamp(ent.find_float("fogmaxdensity").value_or(1.0f), 0.0f, 1.0f);
        return sky;
    }
    return std::nullopt;
}

std::optional<FogControllerInfo> extract_fog_controller(const EntityList& list) noexcept {
    for (const auto& ent : list.entities) {
        if (!util::equals_ignore_case(ent.class_name(), "env_fog_controller")) {
            continue;
        }

        FogControllerInfo fog{};
        fog.enabled = ent.find_int("fogenable").value_or(0) != 0;
        fog.blend = ent.find_int("fogblend").value_or(0) != 0;
        fog.radial = ent.find_int("fogradial").value_or(0) != 0;
        if (auto col = ent.find_vec3("fogcolor_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
            fog.color = (*col) / 255.0f;
        } else if (auto col2 = ent.find_vec3("fogcolor")) {
            fog.color = (*col2) / 255.0f;
        }
        if (auto col = ent.find_vec3("fogcolor2_hdr"); col && (col->x > 0.0f || col->y > 0.0f || col->z > 0.0f)) {
            fog.color2 = (*col) / 255.0f;
        } else if (auto col2 = ent.find_vec3("fogcolor2")) {
            fog.color2 = (*col2) / 255.0f;
        }
        if (auto d = ent.find_vec3("fogdir")) {
            const float len = glm::length(*d);
            if (len > 1e-4f) fog.dir = (*d) / len;
        }
        fog.start = ent.find_float("fogstart").value_or(512.0f);
        fog.end = ent.find_float("fogend").value_or(20000.0f);
        fog.max_density = std::clamp(ent.find_float("fogmaxdensity").value_or(1.0f), 0.0f, 1.0f);
        fog.far_z = ent.find_float("farz").value_or(-1.0f);
        return fog;
    }
    return std::nullopt;
}

std::vector<glm::vec3> extract_env_cubemaps(const EntityList& list) {
    std::vector<glm::vec3> out;
    for (const auto& ent : list.entities) {
        if (util::equals_ignore_case(ent.class_name(), "env_cubemap")) {
            out.push_back(ent.origin());
        }
    }
    return out;
}

std::vector<MapLightInfo> extract_map_lights(const EntityList& list) {
    auto parse_light_color_brightness = [](std::string_view text, glm::vec3& out_linear_col, float& out_intensity) {
        float vals[4] = { 255.0f, 255.0f, 255.0f, 200.0f };
        size_t p = 0;
        for (int k = 0; k < 4; ++k) {
            while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == ','))
                ++p;
            if (p >= text.size()) break;
            size_t end = p;
            while (end < text.size() && text[end] != ' ' && text[end] != '\t' && text[end] != ',')
                ++end;
            if (auto parsed = util::parse_float(text.substr(p, end - p))) {
                vals[k] = *parsed;
            }
            p = end;
        }
        out_linear_col = math::srgb_to_linear(glm::vec3(vals[0], vals[1], vals[2]) / 255.0f);
        out_intensity = std::max(0.0f, vals[3] / 255.0f);
    };
    auto compute_light_radius = [](float intensity, float c, float l, float q, float explicit_dist) noexcept {
        if (explicit_dist > 1.0f && std::isfinite(explicit_dist)) {
            return std::clamp(explicit_dist, 64.0f, 4096.0f);
        }
        constexpr float k_cutoff = 0.01f;
        const float target_denom = std::max(intensity / k_cutoff, 1.0f);
        if (q > 1e-6f) {
            const float disc = l * l - 4.0f * q * (c - target_denom);
            if (disc > 0.0f) {
                const float r = (-l + std::sqrt(disc)) / (2.0f * q);
                return std::clamp(r, 64.0f, 4096.0f);
            }
        } else if (l > 1e-6f) {
            const float r = (target_denom - c) / l;
            return std::clamp(r, 64.0f, 4096.0f);
        }
        return 512.0f;
    };

    std::vector<MapLightInfo> out;
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& ent = list.entities[i];
        const std::string_view cls = ent.class_name();
        const bool is_point = util::equals_ignore_case(cls, "light");
        const bool is_spot = util::equals_ignore_case(cls, "light_spot");
        const bool is_dyn = util::equals_ignore_case(cls, "light_dynamic");
        const bool is_point_spot = util::equals_ignore_case(cls, "point_spotlight");
        const bool is_bms_point = util::equals_ignore_case(cls, "newLight_Point");
        const bool is_bms_spot = util::equals_ignore_case(cls, "newLight_Spot");
        if (!is_point && !is_spot && !is_dyn && !is_point_spot && !is_bms_point && !is_bms_spot) {
            continue;
        }

        // Black Mesa newLight_Point / newLight_Spot (never baked into BSP lightmaps).
        if (is_bms_point || is_bms_spot) {
            if (ent.find_int("bNegLight").value_or(0) != 0) {
                continue;
            }
            MapLightInfo info{};
            info.entity_index = static_cast<uint32_t>(i);
            info.class_name = std::string(cls);
            info.target_name = std::string(ent.target_name());
            info.origin = ent.origin();
            info.style_index = ent.find_int("style").value_or(0);
            if (auto pat = ent.find_string("pattern")) {
                info.custom_pattern = std::string(*pat);
            }
            const bool enabled = ent.find_int("Enabled").value_or(1) != 0;
            const bool start_disabled = ent.find_int("StartDisabled").value_or(0) != 0;
            info.starts_on = enabled && !start_disabled;

            float color_scale = 1.0f;
            if (auto lc = ent.find_string("LightColor")) {
                float vals[4] = { 255.0f, 255.0f, 255.0f, 1.0f };
                size_t p = 0;
                int parsed_count = 0;
                for (int k = 0; k < 4; ++k) {
                    while (p < lc->size() && ((*lc)[p] == ' ' || (*lc)[p] == '\t' || (*lc)[p] == ','))
                        ++p;
                    if (p >= lc->size()) break;
                    size_t end = p;
                    while (end < lc->size() && (*lc)[end] != ' ' && (*lc)[end] != '\t' && (*lc)[end] != ',')
                        ++end;
                    if (auto parsed = util::parse_float(lc->substr(p, end - p))) {
                        vals[k] = *parsed;
                        ++parsed_count;
                    }
                    p = end;
                }
                info.linear_color = math::srgb_to_linear(glm::clamp(glm::vec3(vals[0], vals[1], vals[2]) / 255.0f,
                                                                    glm::vec3(0.0f), glm::vec3(1.0f)));
                if (parsed_count >= 4 && std::isfinite(vals[3]) && vals[3] > 0.0f) {
                    color_scale = (vals[3] > 1.0f) ? (vals[3] / 255.0f) : vals[3];
                }
            } else if (auto legacy = ent.find_string("_light")) {
                parse_light_color_brightness(*legacy, info.linear_color, color_scale);
            }

            const bool use_old_falloff = ent.find_int("bUseOldFallOff").value_or(0) != 0;
            if (use_old_falloff) {
                info.constant_attn = std::max(0.0f, ent.find_float("falloffConstant").value_or(0.0f));
                info.linear_attn = std::max(0.0f, ent.find_float("falloffLinear").value_or(0.0f));
                info.quadratic_attn = std::max(0.0f, ent.find_float("falloffQuadratic").value_or(0.0f));
                if (info.constant_attn <= 1e-6f && info.linear_attn <= 1e-6f && info.quadratic_attn <= 1e-6f) {
                    info.quadratic_attn = 1.0f;
                }
            } else {
                // Black Mesa newLight_* with bUseOldFallOff=0 uses inverse-square falloff;
                // Hammer still serializes unused legacy falloffConstant=1/0/0 defaults.
                info.constant_attn = 0.0f;
                info.linear_attn = 0.0f;
                info.quadratic_attn = 1.0f;
            }

            const float weight = std::max(0.0f, ent.find_float("Weight").value_or(1.0f));
            if (auto raw_i = ent.find_float("Intensity"); raw_i && std::isfinite(*raw_i)) {
                info.intensity = std::clamp((*raw_i) * weight * color_scale / 255.0f, 0.0f, 50000.0f);
            } else {
                info.intensity = std::clamp(weight * color_scale, 0.0f, 50000.0f);
            }

            const float range = ent.find_float("Range").value_or(512.0f);
            info.radius = (std::isfinite(range) && range > 1.0f) ? std::clamp(range, 16.0f, 8192.0f) : 512.0f;

            if (is_bms_spot) {
                info.kind = 1; // Spot
                const math::BasisVectors basis = math::qangle_to_basis(ent.angles());
                glm::vec3 fwd = basis.forward;
                if (ent.find_int("ReverseDir").value_or(0) != 0) {
                    fwd = -fwd;
                }
                const float len = glm::length(fwd);
                info.dir = (len > 1e-4f) ? (fwd / len) : glm::vec3(0.0f, 0.0f, -1.0f);

                // Black Mesa newLight_Spot uses full-cone phi (outer) and theta (inner) in degrees.
                float outer_half = 45.0f;
                if (auto phi = ent.find_float("phi"); phi && std::isfinite(*phi) && *phi > 0.0f) {
                    outer_half = (*phi) * 0.5f;
                } else if (auto oa = ent.find_float("OuterAngle"); oa && std::isfinite(*oa) && *oa > 0.0f) {
                    outer_half = (*oa) * 0.5f;
                } else if (auto ang = ent.find_float("Angle"); ang && std::isfinite(*ang) && *ang > 0.0f) {
                    outer_half = (*ang) * 0.5f;
                }
                outer_half = std::clamp(outer_half, 1.0f, 89.0f);

                float inner_half = outer_half * 0.7f;
                if (auto theta = ent.find_float("theta"); theta && std::isfinite(*theta) && *theta > 0.0f) {
                    inner_half = (*theta) * 0.5f;
                } else if (auto ia = ent.find_float("InnerAngle"); ia && std::isfinite(*ia) && *ia > 0.0f) {
                    inner_half = (*ia) * 0.5f;
                }
                inner_half = std::clamp(inner_half, 0.5f, outer_half - 0.1f);

                info.stop_dot = std::cos(glm::radians(inner_half));
                info.stop_dot2 = std::cos(glm::radians(outer_half));
                info.spot_exponent = std::max(0.0f, ent.find_float("angularFallOff").value_or(1.0f));
            } else {
                info.kind = 0; // Point
            }

            info.baked_in_lightmap = false;
            out.push_back(std::move(info));
            continue;
        }

        MapLightInfo info{};
        info.entity_index = static_cast<uint32_t>(i);
        info.class_name = std::string(cls);
        info.target_name = std::string(ent.target_name());
        info.origin = ent.origin();
        info.style_index = ent.find_int("style").value_or(0);
        if (auto pat = ent.find_string("pattern")) {
            info.custom_pattern = std::string(*pat);
        }
        const int32_t spawn_flags = ent.find_int("spawnflags").value_or(0);
        // Source light/light_spot SF_LIGHT_START_OFF = 1; point_spotlight SF_START_ON = 1.
        if (is_point_spot) {
            info.starts_on = (spawn_flags & 1) != 0;
        } else {
            info.starts_on = (spawn_flags & 1) == 0;
        }

        // Color & intensity
        if (auto hdr_light = ent.find_string("_lightHDR");
            hdr_light && !hdr_light->empty() && *hdr_light != "-1 -1 -1 1") {
            parse_light_color_brightness(*hdr_light, info.linear_color, info.intensity);
        } else if (auto light_str = ent.find_string("_light")) {
            parse_light_color_brightness(*light_str, info.linear_color, info.intensity);
        } else if (auto col = ent.find_vec3("rendercolor")) {
            info.linear_color = math::srgb_to_linear((*col) / 255.0f);
            info.intensity = is_dyn ? std::max(0.1f, ent.find_float("brightness").value_or(2.0f)) : 1.0f;
        }

        if (is_dyn) {
            // light_dynamic brightness is an exponent-like scale (default 0..5); 0 means off.
            const float bright = ent.find_float("brightness").value_or(1.0f);
            if (bright > 0.0f && std::isfinite(bright)) {
                info.intensity = std::clamp(std::pow(2.0f, bright * 0.5f), 0.1f, 16.0f);
            } else {
                info.intensity = 0.0f;
            }
        }

        // Attenuation & radius (default quadratic=1 if all zero to prevent division by zero)
        info.constant_attn = std::max(0.0f, ent.find_float("_constant_attn").value_or(0.0f));
        info.linear_attn = std::max(0.0f, ent.find_float("_linear_attn").value_or(0.0f));
        info.quadratic_attn = std::max(0.0f, ent.find_float("_quadratic_attn").value_or(0.0f));
        if (info.constant_attn <= 1e-6f && info.linear_attn <= 1e-6f && info.quadratic_attn <= 1e-6f) {
            info.quadratic_attn = 1.0f;
        }

        float explicit_dist = ent.find_float("_zero_percent_distance").value_or(0.0f);
        if (explicit_dist <= 0.0f) explicit_dist = ent.find_float("distance").value_or(0.0f);
        if (is_point_spot && explicit_dist <= 0.0f) {
            explicit_dist = ent.find_float("spotlightlength").value_or(500.0f);
        }
        info.radius = compute_light_radius(info.intensity, info.constant_attn, info.linear_attn, info.quadratic_attn,
                                           explicit_dist);

        // Direction & cone angles for spotlights
        const float outer_deg = ent.find_float("_cone").value_or(is_spot ? 45.0f : (is_point_spot ? 35.0f : 0.0f));
        if (is_spot || is_point_spot || (is_dyn && outer_deg > 0.0f && outer_deg < 180.0f)) {
            info.kind = 1; // Spot
            glm::vec3 angles = ent.angles();
            if (auto pitch_key = ent.find_float("pitch")) {
                angles.x = -(*pitch_key); // Source light_spot 'pitch' is positive=up, QAngle pitch is positive=down
            }
            const float p_rad = glm::radians(angles.x);
            const float y_rad = glm::radians(angles.y);
            const glm::vec3 fwd(std::cos(p_rad) * std::cos(y_rad), std::cos(p_rad) * std::sin(y_rad), -std::sin(p_rad));
            const float len = glm::length(fwd);
            info.dir = (len > 1e-4f) ? (fwd / len) : glm::vec3(0.0f, 0.0f, -1.0f);

            const float clamped_outer = std::clamp(outer_deg, 1.0f, 89.0f);
            const float raw_inner = ent.find_float("_inner_cone").value_or(clamped_outer * 0.7f);
            const float clamped_inner = std::clamp(raw_inner, 0.5f, clamped_outer - 0.1f);
            info.stop_dot = std::cos(glm::radians(clamped_inner));
            info.stop_dot2 = std::cos(glm::radians(clamped_outer));
            info.spot_exponent = std::max(0.0f, ent.find_float("_exponent").value_or(1.0f));
        } else {
            info.kind = 0; // Point
        }

        // Unnamed style==0 light/light_spot entities are baked into BSP lightmaps & WorldLights.
        info.baked_in_lightmap = (is_point || is_spot) && info.style_index == 0 && info.target_name.empty();
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<StaticBrushEntity> collect_renderable_brush_entities(const EntityList& list) {
    std::vector<StaticBrushEntity> out;
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& ent = list.entities[i];
        const std::string_view cls = ent.class_name();
        if (cls.empty() || util::equals_ignore_case(cls, "worldspawn") || is_non_renderable_brush_class(cls)) {
            continue;
        }

        const std::string_view model = ent.model();
        if (model.size() < 2 || model.front() != '*') {
            continue;
        }
        const auto idx_opt = util::parse_int(model.substr(1));
        if (!idx_opt || *idx_opt <= 0) {
            continue;
        }

        StaticBrushEntity brush{};
        brush.entity_index = static_cast<uint32_t>(i);
        brush.class_name = std::string(cls);
        brush.target_name = std::string(ent.target_name());
        brush.model_index = static_cast<uint32_t>(*idx_opt);
        brush.origin = ent.origin();
        brush.angles = ent.angles();
        brush.start_disabled = ent.find_int("StartDisabled").value_or(0) != 0;
        brush.render_mode = ent.find_int("rendermode").value_or(0);
        brush.render_amt = ent.find_int("renderamt").value_or(255);
        out.push_back(std::move(brush));
    }
    return out;
}

std::vector<AmbientGenericInfo> extract_ambient_generics(const EntityList& list) {
    std::vector<AmbientGenericInfo> out;
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& ent = list.entities[i];
        if (!util::equals_ignore_case(ent.class_name(), "ambient_generic")) {
            continue;
        }
        auto msg = ent.find_string("message");
        if (!msg || util::trim_ascii(*msg).empty()) {
            continue;
        }

        AmbientGenericInfo info{};
        info.entity_index = static_cast<uint32_t>(i);
        info.target_name = std::string(ent.target_name());
        info.message = std::string(util::trim_ascii(*msg));
        if (auto src = ent.find_string("SourceEntityName")) {
            info.source_entity_name = std::string(util::trim_ascii(*src));
        }
        info.origin = ent.origin();
        info.radius = ent.find_float("radius").value_or(1250.0f);
        if (info.radius < 0.0f) info.radius = 0.0f;

        const float health = ent.find_float("health").value_or(10.0f);
        info.volume = std::clamp(health / 10.0f, 0.0f, 1.0f);

        info.fade_in_secs = std::max(0.0f, ent.find_float("fadein").value_or(0.0f));
        info.fade_out_secs = std::max(0.0f, ent.find_float("fadeout").value_or(0.0f));
        info.pitch = std::clamp(ent.find_float("pitch").value_or(100.0f), 1.0f, 255.0f);
        info.pitch_start = std::clamp(ent.find_float("pitchstart").value_or(info.pitch), 1.0f, 255.0f);
        info.spawnflags = static_cast<uint32_t>(std::max(0, ent.find_int("spawnflags").value_or(0)));
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<SoundscapeEntityInfo> extract_soundscapes(const EntityList& list) {
    std::vector<SoundscapeEntityInfo> raw;
    std::unordered_map<std::string, size_t, util::TransparentStringHash, std::equal_to<>> by_target;

    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& ent = list.entities[i];
        const std::string_view cls = ent.class_name();
        const bool is_sc = util::equals_ignore_case(cls, "env_soundscape");
        const bool is_proxy = util::equals_ignore_case(cls, "env_soundscape_proxy");
        if (!is_sc && !is_proxy) {
            continue;
        }

        SoundscapeEntityInfo info{};
        info.entity_index = static_cast<uint32_t>(i);
        info.target_name = std::string(ent.target_name());
        info.is_proxy = is_proxy;
        info.origin = ent.origin();
        info.radius = ent.find_float("radius").value_or(128.0f);
        info.start_disabled = ent.find_int("StartDisabled").value_or(0) != 0;

        if (is_sc) {
            if (auto sc = ent.find_string("soundscape")) {
                info.soundscape_name = std::string(util::trim_ascii(*sc));
            }
        } else {
            if (auto main_sc = ent.find_string("MainSoundscapeName")) {
                info.main_soundscape_target = std::string(util::trim_ascii(*main_sc));
            }
        }

        for (size_t p = 0; p < 8; ++p) {
            char key_buf[16];
            const auto res = std::format_to_n(key_buf, sizeof(key_buf), "position{}", p);
            const std::string_view key(key_buf, static_cast<size_t>(res.out - key_buf));
            if (auto pt = ent.find_string(key)) {
                info.position_targets[p] = std::string(util::trim_ascii(*pt));
            }
        }

        const size_t idx = raw.size();
        if (!info.target_name.empty()) {
            by_target.emplace(util::to_lower_ascii(info.target_name), idx);
        }
        raw.push_back(std::move(info));
    }

    // Second pass: resolve env_soundscape_proxy chains (max depth 8) and inherit unset position0..7.
    constexpr uint32_t k_max_proxy_depth = 8u;
    std::vector<SoundscapeEntityInfo> out;
    out.reserve(raw.size());

    for (size_t i = 0; i < raw.size(); ++i) {
        SoundscapeEntityInfo cur = raw[i];
        if (!cur.is_proxy) {
            if (!cur.soundscape_name.empty()) {
                out.push_back(std::move(cur));
            }
            continue;
        }

        if (cur.main_soundscape_target.empty()) {
            log::warn("Soundscape proxy '{}' has empty MainSoundscapeName; skipping", cur.target_name);
            continue;
        }

        std::string next_target = util::to_lower_ascii(cur.main_soundscape_target);
        bool resolved = false;
        for (uint32_t depth = 0; depth < k_max_proxy_depth; ++depth) {
            auto it = by_target.find(next_target);
            if (it == by_target.end()) {
                break;
            }
            const SoundscapeEntityInfo& tgt = raw[it->second];
            for (size_t p = 0; p < 8; ++p) {
                if (cur.position_targets[p].empty() && !tgt.position_targets[p].empty()) {
                    cur.position_targets[p] = tgt.position_targets[p];
                }
            }
            if (!tgt.is_proxy) {
                if (!tgt.soundscape_name.empty()) {
                    cur.soundscape_name = tgt.soundscape_name;
                    resolved = true;
                }
                break;
            }
            if (tgt.main_soundscape_target.empty()) {
                break;
            }
            next_target = util::to_lower_ascii(tgt.main_soundscape_target);
        }

        if (resolved) {
            out.push_back(std::move(cur));
        } else {
            log::warn("Soundscape proxy '{}' could not resolve MainSoundscapeName '{}'; skipping", cur.target_name,
                      cur.main_soundscape_target);
        }
    }

    return out;
}

std::vector<ColorCorrectionInfo> extract_color_corrections(const EntityList& list) {
    std::vector<ColorCorrectionInfo> out;
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& ent = list.entities[i];
        if (!util::equals_ignore_case(ent.class_name(), "color_correction")) {
            continue;
        }
        ColorCorrectionInfo info{};
        info.entity_index = static_cast<uint32_t>(i);
        info.target_name = std::string(ent.target_name());
        if (auto fn = ent.find_string("filename")) {
            info.filename = std::string(*fn);
        }
        info.origin = ent.origin();
        info.min_falloff = std::max(0.0f, ent.find_float("minfalloff").value_or(0.0f));
        info.max_falloff = ent.find_float("maxfalloff").value_or(-1.0f);
        info.max_weight = std::clamp(ent.find_float("maxweight").value_or(1.0f), 0.0f, 1.0f);
        info.start_disabled = ent.find_int("startdisabled").value_or(0) != 0;
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<ProjectedTextureInfo> extract_projected_textures(const EntityList& list) {
    std::vector<ProjectedTextureInfo> out;
    for (size_t i = 0; i < list.entities.size(); ++i) {
        const auto& ent = list.entities[i];
        if (!util::equals_ignore_case(ent.class_name(), "env_projectedtexture")) {
            continue;
        }
        ProjectedTextureInfo info{};
        info.entity_index = static_cast<uint32_t>(i);
        info.target_name = std::string(ent.target_name());
        info.origin = ent.origin();
        info.angles = ent.angles();
        info.light_fov = std::clamp(ent.find_float("lightfov").value_or(90.0f), 10.0f, 160.0f);
        info.near_z = std::clamp(ent.find_float("nearz").value_or(4.0f), 1.0f, 256.0f);
        info.far_z = std::clamp(ent.find_float("farz").value_or(750.0f), info.near_z + 16.0f, 4096.0f);
        if (auto col_str = ent.find_string("lightcolor")) {
            float vals[4] = { 255.0f, 255.0f, 255.0f, 255.0f };
            size_t p = 0;
            for (int k = 0; k < 4; ++k) {
                while (p < col_str->size() && ((*col_str)[p] == ' ' || (*col_str)[p] == '\t' || (*col_str)[p] == ','))
                    ++p;
                if (p >= col_str->size()) break;
                size_t end = p;
                while (end < col_str->size() && (*col_str)[end] != ' ' && (*col_str)[end] != '\t' &&
                       (*col_str)[end] != ',')
                    ++end;
                if (auto parsed = util::parse_float(col_str->substr(p, end - p))) vals[k] = *parsed;
                p = end;
            }
            info.linear_color = math::srgb_to_linear(glm::vec3(vals[0], vals[1], vals[2]) / 255.0f);
            info.intensity = std::max(0.0f, vals[3] / 255.0f);
        }
        if (auto tex = ent.find_string("texturename")) {
            info.texture_name = std::string(*tex);
        }
        info.enable_shadows = ent.find_int("enableshadows").value_or(1) != 0;
        const int32_t sf = ent.find_int("spawnflags").value_or(0);
        // Source SF_ENVPROJECTEDTEXTURE_STARTON = 1; 'lightworld' only controls world-brush reception.
        info.starts_on = (sf & 1) != 0;
        out.push_back(std::move(info));
    }
    return out;
}

} // namespace slw::formats
