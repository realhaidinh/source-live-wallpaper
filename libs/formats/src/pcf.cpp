#include "slw/formats/pcf.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/keyvalues.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace slw::formats {

namespace {

constexpr uint32_t k_max_header_bytes = 256u;
constexpr uint32_t k_min_enc_ver = 2u;
constexpr uint32_t k_max_enc_ver = 5u;

enum class DmxAttrType : uint8_t {
    Element = 1,
    Int = 2,
    Float = 3,
    Bool = 4,
    String = 5,
    Binary = 6,
    Time = 7,
    Color = 8,
    Vec2 = 9,
    Vec3 = 10,
    Vec4 = 11,
    QAngle = 12,
    Quaternion = 13,
    VMatrix = 14,
};

struct DmxHeader {
    uint32_t enc_ver = 0;
    uint32_t fmt_ver = 0;
    size_t body_offset = 0;
};

// Reads a NUL-terminated string view starting at offset, advancing offset past the NUL byte.
[[nodiscard]] bool read_cstr_view(std::span<const std::byte> data, size_t& offset, std::string_view& out) noexcept {
    if (offset >= data.size()) return false;
    const size_t avail = data.size() - offset;
    const char* start = reinterpret_cast<const char*>(data.data() + offset);
    const void* nul = std::memchr(start, '\0', avail);
    if (!nul) return false;
    const size_t len = static_cast<size_t>(static_cast<const char*>(nul) - start);
    out = std::string_view(start, len);
    offset += len + 1u;
    return true;
}

[[nodiscard]] bool skip_cstr(std::span<const std::byte> data, size_t& offset) noexcept {
    std::string_view dummy;
    return read_cstr_view(data, offset, dummy);
}

[[nodiscard]] bool read_string_index(std::span<const std::byte> data, size_t& offset, uint32_t enc_ver,
                                     uint32_t& out) noexcept {
    if (enc_ver == 2u) {
        uint16_t idx16 = 0;
        if (!slw::util::read_le_checked(data, offset, idx16)) return false;
        out = idx16;
        return true;
    }
    return slw::util::read_le_checked(data, offset, out);
}

[[nodiscard]] bool parse_dmx_header_raw(std::span<const std::byte> data, DmxHeader& out,
                                        ErrorCode* err_code = nullptr) noexcept {
    if (data.empty()) {
        if (err_code) *err_code = ErrorCode::InvalidFormat;
        return false;
    }

    const size_t max_scan = std::min<size_t>(data.size(), k_max_header_bytes);
    const char* start = reinterpret_cast<const char*>(data.data());
    const void* nul = std::memchr(start, '\0', max_scan);
    if (!nul) {
        if (err_code) *err_code = ErrorCode::InvalidFormat;
        return false;
    }

    const size_t header_len = static_cast<size_t>(static_cast<const char*>(nul) - start);
    std::string_view hdr = slw::util::trim_ascii(std::string_view(start, header_len));

    if (!hdr.starts_with("<!--") || !hdr.ends_with("-->")) {
        if (err_code) *err_code = ErrorCode::InvalidFormat;
        return false;
    }

    hdr.remove_prefix(4);
    hdr.remove_suffix(3);
    hdr = slw::util::trim_ascii(hdr);

    // Tokenize whitespace-separated tokens: dmx encoding binary <enc_ver> format <fmt> <fmt_ver>
    std::array<std::string_view, 8> tokens{};
    size_t tok_count = 0;
    size_t i = 0;
    while (i < hdr.size() && tok_count < tokens.size()) {
        while (i < hdr.size() && (hdr[i] == ' ' || hdr[i] == '\t' || hdr[i] == '\r' || hdr[i] == '\n')) {
            ++i;
        }
        if (i >= hdr.size()) break;
        const size_t tok_start = i;
        while (i < hdr.size() && hdr[i] != ' ' && hdr[i] != '\t' && hdr[i] != '\r' && hdr[i] != '\n') {
            ++i;
        }
        tokens[tok_count++] = hdr.substr(tok_start, i - tok_start);
    }

    if (tok_count < 7u || !slw::util::equals_ignore_case(tokens[0], "dmx") ||
        !slw::util::equals_ignore_case(tokens[1], "encoding") || !slw::util::equals_ignore_case(tokens[2], "binary") ||
        !slw::util::equals_ignore_case(tokens[4], "format") || !slw::util::equals_ignore_case(tokens[5], "pcf")) {
        if (err_code) *err_code = ErrorCode::InvalidFormat;
        return false;
    }

    const auto enc_ver = slw::util::parse_uint32(tokens[3]);
    const auto fmt_ver = slw::util::parse_uint32(tokens[6]);
    if (!enc_ver.has_value() || !fmt_ver.has_value()) {
        if (err_code) *err_code = ErrorCode::InvalidFormat;
        return false;
    }
    if (*enc_ver < k_min_enc_ver || *enc_ver > k_max_enc_ver) {
        if (err_code) *err_code = ErrorCode::UnsupportedFeature;
        return false;
    }

    out = DmxHeader{ *enc_ver, *fmt_ver, header_len + 1u };
    return true;
}

[[nodiscard]] Result<DmxHeader> parse_dmx_header(std::span<const std::byte> data) {
    DmxHeader hdr{};
    ErrorCode err_code = ErrorCode::InvalidFormat;
    if (!parse_dmx_header_raw(data, hdr, &err_code)) {
        if (err_code == ErrorCode::UnsupportedFeature) {
            return make_error(ErrorCode::UnsupportedFeature, "Unsupported DMX binary encoding version");
        }
        return make_error(ErrorCode::InvalidFormat, "Unsupported or malformed DMX PCF header");
    }
    return hdr;
}

[[nodiscard]] size_t min_bytes_for_base_type(uint8_t base_type) noexcept {
    switch (static_cast<DmxAttrType>(base_type)) {
    case DmxAttrType::Element:
    case DmxAttrType::Int:
    case DmxAttrType::Float:
    case DmxAttrType::Binary:
    case DmxAttrType::Time:
    case DmxAttrType::Color:
        return 4u;
    case DmxAttrType::Bool:
    case DmxAttrType::String:
        return 1u;
    case DmxAttrType::Vec2:
        return 8u;
    case DmxAttrType::Vec3:
    case DmxAttrType::QAngle:
        return 12u;
    case DmxAttrType::Vec4:
    case DmxAttrType::Quaternion:
        return 16u;
    case DmxAttrType::VMatrix:
        return 64u;
    }
    return 0u;
}

struct DmxAttr {
    std::string_view name;
    uint8_t base_type = 0;
    bool is_array = false;

    int32_t int_val = 0; // also stores scalar Element index
    float float_val = 0.0f;
    bool bool_val = false;
    std::string_view str_val;
    glm::vec3 vec3_val{ 0.0f };
    glm::vec4 vec4_val{ 0.0f }; // also stores Color (normalized RGBA)
    std::vector<int32_t> elem_array;
};

struct DmxElement {
    std::string_view type;
    std::string_view name;
    std::vector<DmxAttr> attrs;

    [[nodiscard]] const DmxAttr* find_attr(std::string_view key) const noexcept {
        for (const auto& a : attrs) {
            if (slw::util::equals_ignore_case(a.name, key)) {
                return &a;
            }
        }
        return nullptr;
    }
};

[[nodiscard]] bool read_single_attr_value(std::span<const std::byte> data, size_t& offset, uint32_t enc_ver,
                                          std::span<const std::string_view> strings, size_t element_count,
                                          uint8_t base_type, bool is_array_elem, DmxAttr* out) noexcept {
    switch (static_cast<DmxAttrType>(base_type)) {
    case DmxAttrType::Element: {
        int32_t idx = -1;
        if (!slw::util::read_le_checked(data, offset, idx)) return false;
        if (idx == -2) {
            if (!skip_cstr(data, offset)) return false;
            idx = -1;
        } else if (idx >= 0 && static_cast<size_t>(idx) >= element_count) {
            return false;
        } else if (idx < -2) {
            return false;
        }
        if (out) {
            if (is_array_elem) {
                out->elem_array.push_back(idx);
            } else {
                out->int_val = idx;
            }
        }
        return true;
    }
    case DmxAttrType::Int: {
        int32_t v = 0;
        if (!slw::util::read_le_checked(data, offset, v)) return false;
        if (out && !is_array_elem) out->int_val = v;
        return true;
    }
    case DmxAttrType::Float: {
        float v = 0.0f;
        if (!slw::util::read_le_checked(data, offset, v)) return false;
        if (out && !is_array_elem) out->float_val = v;
        return true;
    }
    case DmxAttrType::Bool: {
        uint8_t v = 0;
        if (!slw::util::read_le_checked(data, offset, v)) return false;
        if (out && !is_array_elem) out->bool_val = (v != 0u);
        return true;
    }
    case DmxAttrType::String: {
        std::string_view s;
        if (!is_array_elem && enc_ver >= 4u) {
            uint32_t str_idx = 0;
            if (!slw::util::read_le_checked(data, offset, str_idx)) return false;
            if (str_idx >= strings.size()) return false;
            s = strings[str_idx];
        } else {
            if (!read_cstr_view(data, offset, s)) return false;
        }
        if (out && !is_array_elem) out->str_val = s;
        return true;
    }
    case DmxAttrType::Binary: {
        uint32_t len = 0;
        if (!slw::util::read_le_checked(data, offset, len)) return false;
        if (!slw::util::has_range(data.size(), offset, len)) return false;
        offset += len;
        return true;
    }
    case DmxAttrType::Time: {
        int32_t v = 0;
        if (!slw::util::read_le_checked(data, offset, v)) return false;
        if (out && !is_array_elem) out->int_val = v;
        return true;
    }
    case DmxAttrType::Color: {
        std::array<uint8_t, 4> rgba{};
        if (!slw::util::read_le_checked(data, offset, rgba)) return false;
        if (out && !is_array_elem) {
            out->vec4_val = glm::vec4(static_cast<float>(rgba[0]) / 255.0f, static_cast<float>(rgba[1]) / 255.0f,
                                      static_cast<float>(rgba[2]) / 255.0f, static_cast<float>(rgba[3]) / 255.0f);
        }
        return true;
    }
    case DmxAttrType::Vec2: {
        std::array<float, 2> v{};
        if (!slw::util::read_le_checked(data, offset, v)) return false;
        return true;
    }
    case DmxAttrType::Vec3:
    case DmxAttrType::QAngle: {
        std::array<float, 3> v{};
        if (!slw::util::read_le_checked(data, offset, v)) return false;
        if (out && !is_array_elem) out->vec3_val = glm::vec3(v[0], v[1], v[2]);
        return true;
    }
    case DmxAttrType::Vec4:
    case DmxAttrType::Quaternion: {
        std::array<float, 4> v{};
        if (!slw::util::read_le_checked(data, offset, v)) return false;
        if (out && !is_array_elem) out->vec4_val = glm::vec4(v[0], v[1], v[2], v[3]);
        return true;
    }
    case DmxAttrType::VMatrix: {
        if (!slw::util::has_range(data.size(), offset, 64u)) return false;
        offset += 64u;
        return true;
    }
    }
    return false;
}

[[nodiscard]] int32_t attr_int(const DmxElement& el, std::string_view key, int32_t fallback) noexcept {
    const DmxAttr* a = el.find_attr(key);
    if (!a || a->is_array) return fallback;
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Int)) return a->int_val;
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Float)) {
        if (!std::isfinite(a->float_val)) return fallback;
        const double clamped = std::clamp(static_cast<double>(a->float_val),
                                          static_cast<double>(std::numeric_limits<int32_t>::min()),
                                          static_cast<double>(std::numeric_limits<int32_t>::max()));
        return static_cast<int32_t>(clamped);
    }
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Bool)) return a->bool_val ? 1 : 0;
    return fallback;
}

[[nodiscard]] int32_t attr_int_alt(const DmxElement& el, std::string_view key1, std::string_view key2,
                                   int32_t fallback) noexcept {
    if (el.find_attr(key1)) return attr_int(el, key1, fallback);
    return attr_int(el, key2, fallback);
}

[[nodiscard]] float attr_float(const DmxElement& el, std::string_view key, float fallback) noexcept {
    const DmxAttr* a = el.find_attr(key);
    if (!a || a->is_array) return fallback;
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Float)) {
        return std::isfinite(a->float_val) ? a->float_val : fallback;
    }
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Int)) return static_cast<float>(a->int_val);
    return fallback;
}

[[nodiscard]] float attr_float_alt(const DmxElement& el, std::string_view key1, std::string_view key2,
                                   float fallback) noexcept {
    if (el.find_attr(key1)) return attr_float(el, key1, fallback);
    return attr_float(el, key2, fallback);
}

[[nodiscard]] bool attr_bool(const DmxElement& el, std::string_view key, bool fallback) noexcept {
    const DmxAttr* a = el.find_attr(key);
    if (!a || a->is_array) return fallback;
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Bool)) return a->bool_val;
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Int)) return a->int_val != 0;
    return fallback;
}

[[nodiscard]] std::string_view attr_string(const DmxElement& el, std::string_view key,
                                           std::string_view fallback = {}) noexcept {
    const DmxAttr* a = el.find_attr(key);
    if (!a || a->is_array) return fallback;
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::String)) return a->str_val;
    return fallback;
}

[[nodiscard]] glm::vec3 attr_vec3(const DmxElement& el, std::string_view key, glm::vec3 fallback) noexcept {
    const DmxAttr* a = el.find_attr(key);
    if (!a || a->is_array) return fallback;
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Vec3) ||
        a->base_type == static_cast<uint8_t>(DmxAttrType::QAngle)) {
        const glm::vec3 v = a->vec3_val;
        return (std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z)) ? v : fallback;
    }
    return fallback;
}

[[nodiscard]] glm::vec3 attr_vec3_alt(const DmxElement& el, std::string_view key1, std::string_view key2,
                                      glm::vec3 fallback) noexcept {
    if (el.find_attr(key1)) return attr_vec3(el, key1, fallback);
    return attr_vec3(el, key2, fallback);
}

[[nodiscard]] glm::vec4 attr_color(const DmxElement& el, std::string_view key, glm::vec4 fallback) noexcept {
    const DmxAttr* a = el.find_attr(key);
    if (!a || a->is_array) return fallback;
    if (a->base_type == static_cast<uint8_t>(DmxAttrType::Color) ||
        a->base_type == static_cast<uint8_t>(DmxAttrType::Vec4)) {
        const glm::vec4 v = a->vec4_val;
        return (std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w)) ? v : fallback;
    }
    return fallback;
}

[[nodiscard]] std::string_view operator_func_name(const DmxElement& el) noexcept {
    const std::string_view fn = attr_string(el, "functionName");
    return fn.empty() ? el.name : fn;
}

void extract_emitter(const DmxElement& el, std::vector<PcfEmitter>& out) {
    const std::string_view fn = operator_func_name(el);
    PcfEmitter em{};
    if (slw::util::equals_ignore_case(fn, "emit_continuously")) {
        em.kind = PcfEmitterKind::Continuously;
        em.emit_rate = attr_float(el, "emission_rate", 100.0f);
        em.start_time = attr_float(el, "emission_start_time", 0.0f);
        em.duration = attr_float(el, "emission_duration", 0.0f);
        out.push_back(em);
    } else if (slw::util::equals_ignore_case(fn, "emit_instantaneously")) {
        em.kind = PcfEmitterKind::Instantaneously;
        em.num_to_emit = attr_int(el, "num_to_emit", 100);
        em.start_time = attr_float(el, "emission_start_time", 0.0f);
        out.push_back(em);
    }
}

// Black Mesa mixes older underscore identifiers and display names in the same PCF.
std::string normalized_operator_name(const DmxElement& el) {
    std::string name(operator_func_name(el));
    std::replace(name.begin(), name.end(), '_', ' ');
    return name;
}

void extract_initializer(const DmxElement& el, std::vector<PcfInitializer>& out) {
    const auto fn = normalized_operator_name(el);
    PcfInitializer init{};
    if (slw::util::equals_ignore_case(fn, "Lifetime Random")) {
        init.kind = PcfInitKind::LifetimeRandom;
        init.min_f = attr_float(el, "lifetime_min", 1.0f);
        init.max_f = attr_float(el, "lifetime_max", 1.0f);
    } else if (slw::util::equals_ignore_case(fn, "Radius Random")) {
        init.kind = PcfInitKind::RadiusRandom;
        init.min_f = attr_float(el, "radius_min", 1.0f);
        init.max_f = attr_float(el, "radius_max", 1.0f);
    } else if (slw::util::equals_ignore_case(fn, "Alpha Random")) {
        init.kind = PcfInitKind::AlphaRandom;
        init.min_f = attr_float(el, "alpha_min", 255.0f);
        init.max_f = attr_float(el, "alpha_max", 255.0f);
    } else if (slw::util::equals_ignore_case(fn, "Color Random")) {
        init.kind = PcfInitKind::ColorRandom;
        init.color1 = attr_color(el, "color1", glm::vec4(1.0f));
        init.color2 = attr_color(el, "color2", glm::vec4(1.0f));
    } else if (slw::util::equals_ignore_case(fn, "Rotation Random")) {
        init.kind = PcfInitKind::RotationRandom;
        init.min_f = attr_float(el, "rotation_offset_min", 0.0f);
        init.max_f = attr_float(el, "rotation_offset_max", 360.0f);
    } else if (slw::util::equals_ignore_case(fn, "Rotation Speed Random")) {
        init.kind = PcfInitKind::RotationSpeedRandom;
        init.min_f = attr_float(el, "rotation_speed_random_min", 0.0f);
        init.max_f = attr_float(el, "rotation_speed_random_max", 0.0f);
    } else if (slw::util::equals_ignore_case(fn, "Position Within Sphere Random")) {
        init.kind = PcfInitKind::PositionWithinSphere;
        init.min_f = attr_float(el, "distance_min", 0.0f);
        init.max_f = attr_float(el, "distance_max", 0.0f);
        init.min_v = attr_vec3(el, "speed_in_local_coordinate_system_min", glm::vec3(0.0f));
        init.max_v = attr_vec3(el, "speed_in_local_coordinate_system_max", glm::vec3(0.0f));
        init.cp_index = attr_int_alt(el, "control_point_number", "control point number", 0);
    } else if (slw::util::equals_ignore_case(fn, "Position Within Box Random") ||
               slw::util::equals_ignore_case(fn, "Create Within Box")) {
        init.kind = PcfInitKind::PositionWithinBox;
        init.min_v = attr_vec3(el, "min", glm::vec3(0.0f));
        init.max_v = attr_vec3(el, "max", glm::vec3(0.0f));
        init.cp_index = attr_int_alt(el, "control point number", "control_point_number", 0);
    } else if (slw::util::equals_ignore_case(fn, "Position Along Path Random")) {
        init.kind = PcfInitKind::PositionAlongPath;
        init.cp_index = attr_int(el, "start control point number", 0);
        init.end_cp_index = attr_int(el, "end control point number", 1);
    } else if (slw::util::equals_ignore_case(fn, "Position Modify Offset Random")) {
        init.kind = PcfInitKind::PositionOffset;
        init.cp_index = attr_int(el, "control_point_number", 0);
        init.min_v = attr_vec3(el, "offset min", glm::vec3(0.0f));
        init.max_v = attr_vec3(el, "offset max", glm::vec3(0.0f));
        init.local_space = attr_bool(el, "offset in local space 0/1", false);
        init.scale_by_radius = attr_bool(el, "offset proportional to radius 0/1", false);
    } else if (slw::util::equals_ignore_case(fn, "Velocity Random") ||
               slw::util::equals_ignore_case(fn, "Velocity Noise") ||
               slw::util::equals_ignore_case(fn, "Initial Velocity Noise")) {
        init.kind = PcfInitKind::VelocityRandom;
        init.local_space = attr_bool(el, "Apply Velocity in Local Space (0/1)",
                                     !slw::util::equals_ignore_case(fn, "Initial Velocity Noise"));
        init.min_v = attr_vec3_alt(el, "output minimum", "velocity_min",
                                   attr_vec3(el, "speed_in_local_coordinate_system_min", glm::vec3(0.0f)));
        init.max_v = attr_vec3_alt(el, "output maximum", "velocity_max",
                                   attr_vec3(el, "speed_in_local_coordinate_system_max", glm::vec3(0.0f)));
        init.cp_index = attr_int_alt(el, "Control Point Number", "control_point_number", 0);
    } else if (slw::util::equals_ignore_case(fn, "Sequence Random")) {
        init.kind = PcfInitKind::SequenceRandom;
        init.int_min = attr_int(el, "sequence_min", 0);
        init.int_max = attr_int(el, "sequence_max", 0);
    } else {
        return;
    }
    out.push_back(init);
}

void extract_operator(const DmxElement& el, std::vector<PcfOperator>& out) {
    const auto fn = normalized_operator_name(el);
    PcfOperator op{};
    if (slw::util::equals_ignore_case(fn, "Movement Max Velocity")) {
        op.kind = PcfOpKind::MovementMaxVelocity;
        op.max_velocity = attr_float(el, "Maximum Velocity", 0.0f);
    } else if (slw::util::equals_ignore_case(fn, "Movement Basic") ||
               slw::util::equals_ignore_case(fn, "Basic Movement")) {
        op.kind = PcfOpKind::MovementBasic;
        op.gravity = attr_vec3(el, "gravity", glm::vec3(0.0f));
        op.drag = attr_float(el, "drag", 0.0f);
    } else if (slw::util::equals_ignore_case(fn, "Alpha Fade and Decay")) {
        op.kind = PcfOpKind::AlphaFadeAndDecay;
        op.start_time = attr_float(el, "end_fade_in_time", 0.0f);
        op.end_time = attr_float(el, "start_fade_out_time", 0.5f);
        op.start_scale = attr_float(el, "start_alpha", 1.0f);
        op.end_scale = attr_float(el, "end_alpha", 0.0f);
    } else if (slw::util::equals_ignore_case(fn, "Alpha Fade In Simple")) {
        op.kind = PcfOpKind::AlphaFadeInSimple;
        op.end_time = attr_float(el, "fade in time", 0.25f);
    } else if (slw::util::equals_ignore_case(fn, "Alpha Fade Out Simple")) {
        op.kind = PcfOpKind::AlphaFadeOutSimple;
        op.start_time = attr_float(el, "fade out time", 0.25f);
    } else if (slw::util::equals_ignore_case(fn, "Alpha Fade In Random")) {
        op.kind = PcfOpKind::AlphaFadeInRandom;
        op.start_time = attr_float(el, "fade in time min", 0.25f);
        op.end_time = attr_float(el, "fade in time max", 0.25f);
    } else if (slw::util::equals_ignore_case(fn, "Alpha Fade Out Random")) {
        op.kind = PcfOpKind::AlphaFadeOutRandom;
        op.start_time = attr_float(el, "fade out time min", 0.25f);
        op.end_time = attr_float(el, "fade out time max", 0.25f);
    } else if (slw::util::equals_ignore_case(fn, "Radius Scale")) {
        op.kind = PcfOpKind::RadiusScale;
        op.start_time = attr_float(el, "start_time", 0.0f);
        op.end_time = attr_float(el, "end_time", 1.0f);
        op.start_scale = attr_float(el, "radius_start_scale", 1.0f);
        op.end_scale = attr_float(el, "radius_end_scale", 1.0f);
    } else if (slw::util::equals_ignore_case(fn, "Color Fade")) {
        op.kind = PcfOpKind::ColorFade;
        op.color_fade = attr_color(el, "color_fade", glm::vec4(1.0f));
        op.start_time = attr_float(el, "fade_start_time", 0.0f);
        op.end_time = attr_float(el, "fade_end_time", 1.0f);
    } else if (slw::util::equals_ignore_case(fn, "Rotation Basic")) {
        op.kind = PcfOpKind::RotationBasic;
    } else if (slw::util::equals_ignore_case(fn, "Rotation Spin Roll") ||
               slw::util::equals_ignore_case(fn, "Rotation Spin")) {
        op.kind = PcfOpKind::RotationSpinRoll;
        op.spin_rate_deg = attr_float(el, "spin_rate_degrees", 0.0f);
    } else if (slw::util::equals_ignore_case(fn, "Position Lock to Control Point") ||
               slw::util::equals_ignore_case(fn, "Movement Lock to Control Point")) {
        op.kind = PcfOpKind::PositionLockToCp;
        op.cp_index = attr_int_alt(el, "control_point_number", "control point number", 0);
    } else if (slw::util::equals_ignore_case(fn, "Lifespan Decay")) {
        op.kind = PcfOpKind::LifespanDecay;
    } else if (slw::util::equals_ignore_case(fn, "Sequence Life-Time") ||
               slw::util::equals_ignore_case(fn, "Sequence Lifetime")) {
        op.kind = PcfOpKind::SequenceLifetime;
    } else if (slw::util::equals_ignore_case(fn, "Oscillate Scalar")) {
        op.kind = PcfOpKind::OscillateScalar;
        op.field_id = attr_int(el, "oscillation field", 0);
        op.rate_min = attr_float(el, "oscillation rate min", 0.0f);
        op.rate_max = attr_float(el, "oscillation rate max", 0.0f);
        op.freq_min = attr_float(el, "oscillation frequency min", 1.0f);
        op.freq_max = attr_float(el, "oscillation frequency max", 1.0f);
        op.start_time = attr_float(el, "start time min", 0.0f);
        op.end_time = attr_float(el, "end time min", 1.0f);
    } else {
        return;
    }
    out.push_back(op);
}

void extract_force(const DmxElement& el, std::vector<PcfForce>& out) {
    const std::string_view fn = operator_func_name(el);
    PcfForce f{};
    if (slw::util::equals_ignore_case(fn, "Random Force")) {
        f.kind = PcfForceKind::RandomForce;
        f.min_force = attr_vec3(el, "min force", glm::vec3(0.0f));
        f.max_force = attr_vec3(el, "max force", glm::vec3(0.0f));
    } else if (slw::util::equals_ignore_case(fn, "Twist Around Axis")) {
        f.kind = PcfForceKind::TwistAroundAxis;
        f.amount = attr_float(el, "amount of force", 0.0f);
        f.min_force = attr_vec3(el, "twist axis", glm::vec3(0.0f, 0.0f, 1.0f));
    } else if (slw::util::equals_ignore_case(fn, "Pull Towards Control Point")) {
        f.kind = PcfForceKind::PullTowardsCp;
        f.amount = attr_float(el, "amount of force", 0.0f);
        f.cp_index = attr_int_alt(el, "control point number", "control_point_number", 0);
    } else {
        return;
    }
    out.push_back(f);
}

void extract_renderer(const DmxElement& el, std::vector<PcfRenderer>& out) {
    const std::string_view fn = operator_func_name(el);
    PcfRenderer r{};
    if (slw::util::equals_ignore_case(fn, "render_animated_sprites")) {
        r.kind = PcfRendererKind::AnimatedSprites;
        r.orientation_type = attr_int(el, "orientation_type", 0);
        r.animation_rate = attr_float(el, "animation rate", 0.1f);
    } else if (slw::util::equals_ignore_case(fn, "render_sprite_trail") ||
               slw::util::equals_ignore_case(fn, "render_trail")) {
        r.kind = PcfRendererKind::Trail;
        r.max_length = attr_float(el, "max length", 2000.0f);
        r.min_length = attr_float(el, "min length", 0.0f);
        r.animation_rate = attr_float(el, "animation rate", 0.1f);
        r.radius_scale = attr_float_alt(el, "radius_scale", "radius scale", 1.0f);
    } else if (slw::util::equals_ignore_case(fn, "render_rope")) {
        r.kind = PcfRendererKind::Rope;
        r.subdivision_count = attr_int(el, "subdivision_count", 3);
        r.radius_scale = attr_float_alt(el, "radius_scale", "radius scale", 1.0f);
    } else {
        return;
    }
    out.push_back(r);
}

PcfSystemDef extract_system_def(const DmxElement& el, std::span<const DmxElement> all_elems) {
    PcfSystemDef def{};
    def.name = std::string(el.name.empty() ? attr_string(el, "name") : el.name);
    def.material = std::string(attr_string(el, "material"));
    slw::util::normalize_slashes_in_place(def.material);
    def.max_particles = std::clamp(attr_int(el, "max_particles", 1000), 1, 4096);
    def.initial_particles = std::max(attr_int(el, "initial_particles", 0), 0);
    def.base_color = attr_color(el, "color", glm::vec4(1.0f));
    def.base_radius = attr_float(el, "radius", 5.0f);
    def.bbox_min = attr_vec3(el, "bounding_box_min", glm::vec3(-10.0f));
    def.bbox_max = attr_vec3(el, "bounding_box_max", glm::vec3(10.0f));
    def.view_model_effect = attr_bool(el, "view model effect", false);

    if (const DmxAttr* children = el.find_attr("children");
        children && children->is_array && children->base_type == static_cast<uint8_t>(DmxAttrType::Element)) {
        for (int32_t idx : children->elem_array) {
            if (idx < 0 || static_cast<size_t>(idx) >= all_elems.size()) continue;
            const DmxElement& child_el = all_elems[static_cast<size_t>(idx)];
            PcfChildRef ref{};
            if (const DmxAttr* target = child_el.find_attr("child");
                target && !target->is_array && target->base_type == static_cast<uint8_t>(DmxAttrType::Element) &&
                target->int_val >= 0 && static_cast<size_t>(target->int_val) < all_elems.size()) {
                ref.name = std::string(all_elems[static_cast<size_t>(target->int_val)].name);
            } else {
                ref.name = std::string(child_el.name);
            }
            ref.delay = attr_float(child_el, "delay", 0.0f);
            ref.end_cap = attr_bool(child_el, "end_cap", attr_bool(child_el, "EndCap", false));
            if (!ref.name.empty()) {
                def.children.push_back(std::move(ref));
            }
        }
    }

    auto for_each_elem_attr = [&](std::string_view attr_name, auto&& fn) {
        const DmxAttr* a = el.find_attr(attr_name);
        if (!a || !a->is_array || a->base_type != static_cast<uint8_t>(DmxAttrType::Element)) return;
        for (int32_t idx : a->elem_array) {
            if (idx >= 0 && static_cast<size_t>(idx) < all_elems.size()) {
                fn(all_elems[static_cast<size_t>(idx)]);
            }
        }
    };

    for_each_elem_attr("emitters", [&](const DmxElement& op_el) { extract_emitter(op_el, def.emitters); });
    for_each_elem_attr("initializers", [&](const DmxElement& op_el) { extract_initializer(op_el, def.initializers); });
    for_each_elem_attr("operators", [&](const DmxElement& op_el) { extract_operator(op_el, def.operators); });
    for_each_elem_attr("forces", [&](const DmxElement& op_el) { extract_force(op_el, def.forces); });
    for_each_elem_attr("renderers", [&](const DmxElement& op_el) { extract_renderer(op_el, def.renderers); });
    // Note: "constraints" are parsed and bounds-checked at the DMX layer and intentionally skipped in V1.

    return def;
}

[[nodiscard]] bool matches_any_name(std::string_view candidate, std::span<const std::string> names) noexcept {
    for (const auto& target : names) {
        if (slw::util::equals_ignore_case(candidate, target)) {
            return true;
        }
    }
    return false;
}

} // namespace

Result<std::vector<std::string>> parse_particles_manifest(std::string_view text) {
    auto roots = parse_key_values_multi(text);
    if (!roots.has_value()) {
        return std::unexpected(roots.error());
    }

    std::vector<std::string> paths;
    for (const auto& root : *roots) {
        if (!root.is_section) continue;
        for (const auto& child : root.children) {
            if (child.is_section) continue;
            if (!slw::util::equals_ignore_case(child.key, "file")) continue;
            std::string_view v = slw::util::trim_ascii(child.value);
            if (!v.empty() && v.front() == '!') {
                v.remove_prefix(1);
            }
            if (v.empty()) continue;
            std::string normalized(v);
            slw::util::normalize_slashes_in_place(normalized);
            paths.push_back(std::move(normalized));
        }
    }
    return paths;
}

bool pcf_buffer_contains_any_name(std::span<const std::byte> data, std::span<const std::string> names) noexcept {
    if (data.empty() || names.empty()) return false;

    DmxHeader hdr{};
    if (!parse_dmx_header_raw(data, hdr)) return false;

    size_t offset = hdr.body_offset;
    const uint32_t enc_ver = hdr.enc_ver;

    uint32_t string_count = 0;
    if (!read_string_index(data, offset, enc_ver, string_count)) return false;
    if (string_count > data.size() - offset) return false;

    // For enc_ver >= 4, element names are stored in the string table; check directly.
    for (uint32_t i = 0; i < string_count; ++i) {
        std::string_view s;
        if (!read_cstr_view(data, offset, s)) return false;
        if (enc_ver >= 4u && matches_any_name(s, names)) {
            return true;
        }
    }
    if (enc_ver >= 4u) {
        return false;
    }

    // For enc_ver 2..3, element names are inline C strings in the element headers.
    uint32_t element_count = 0;
    if (!slw::util::read_le_checked(data, offset, element_count)) return false;
    const size_t min_elem_bytes = (enc_ver == 2u) ? 19u : 21u; // type_idx + NUL + 16-byte guid
    if (!slw::util::has_array_range(data.size(), offset, element_count, min_elem_bytes)) {
        return false;
    }

    for (uint32_t i = 0; i < element_count; ++i) {
        uint32_t type_idx = 0;
        if (!read_string_index(data, offset, enc_ver, type_idx)) return false;
        if (type_idx >= string_count) return false;

        std::string_view elem_name;
        if (!read_cstr_view(data, offset, elem_name)) return false;
        if (matches_any_name(elem_name, names)) {
            return true;
        }

        if (!slw::util::has_range(data.size(), offset, 16u)) return false;
        offset += 16u;
    }
    return false;
}

Result<ParsedPcfFile> parse_pcf(std::span<const std::byte> data) {
    auto hdr = parse_dmx_header(data);
    if (!hdr.has_value()) {
        return std::unexpected(hdr.error());
    }

    size_t offset = hdr->body_offset;
    const uint32_t enc_ver = hdr->enc_ver;

    // 1. String table
    uint32_t string_count = 0;
    if (!read_string_index(data, offset, enc_ver, string_count)) {
        return make_error(ErrorCode::InvalidFormat, "Truncated DMX string table count");
    }
    if (string_count > data.size() - offset) {
        return make_error(ErrorCode::InvalidFormat, "DMX string table count exceeds remaining bytes");
    }

    std::vector<std::string_view> strings;
    strings.reserve(string_count);
    for (uint32_t i = 0; i < string_count; ++i) {
        std::string_view s;
        if (!read_cstr_view(data, offset, s)) {
            return make_error(ErrorCode::InvalidFormat, "Truncated DMX string table entry");
        }
        strings.push_back(s);
    }

    // 2. Element headers
    uint32_t element_count = 0;
    if (!slw::util::read_le_checked(data, offset, element_count)) {
        return make_error(ErrorCode::InvalidFormat, "Truncated DMX element count");
    }
    // Minimum bytes per element: type_idx (2/4) + name (1/4) + guid (16) + attr_count (4)
    const size_t min_elem_bytes = (enc_ver == 2u) ? 23u : ((enc_ver == 3u) ? 25u : 28u);
    if (!slw::util::has_array_range(data.size(), offset, element_count, min_elem_bytes)) {
        return make_error(ErrorCode::InvalidFormat, "DMX element count exceeds remaining bytes");
    }

    std::vector<DmxElement> elements;
    elements.resize(element_count);
    for (uint32_t i = 0; i < element_count; ++i) {
        uint32_t type_idx = 0;
        if (!read_string_index(data, offset, enc_ver, type_idx)) {
            return make_error(ErrorCode::InvalidFormat, "Truncated DMX element type index");
        }
        if (type_idx >= strings.size()) {
            return make_error(ErrorCode::InvalidFormat, "Out-of-bounds DMX element type index");
        }
        elements[i].type = strings[type_idx];

        if (enc_ver >= 4u) {
            uint32_t name_idx = 0;
            if (!slw::util::read_le_checked(data, offset, name_idx)) {
                return make_error(ErrorCode::InvalidFormat, "Truncated DMX element name index");
            }
            if (name_idx >= strings.size()) {
                return make_error(ErrorCode::InvalidFormat, "Out-of-bounds DMX element name index");
            }
            elements[i].name = strings[name_idx];
        } else {
            if (!read_cstr_view(data, offset, elements[i].name)) {
                return make_error(ErrorCode::InvalidFormat, "Truncated DMX element name");
            }
        }

        if (!slw::util::has_range(data.size(), offset, 16u)) {
            return make_error(ErrorCode::InvalidFormat, "Truncated DMX element GUID");
        }
        offset += 16u;
    }

    // 3. Element attributes
    const size_t min_attr_bytes = (enc_ver == 2u) ? 3u : 5u; // name_idx (2/4) + attr_type (1)
    for (uint32_t i = 0; i < element_count; ++i) {
        uint32_t attr_count = 0;
        if (!slw::util::read_le_checked(data, offset, attr_count)) {
            return make_error(ErrorCode::InvalidFormat, "Truncated DMX attribute count");
        }
        if (!slw::util::has_array_range(data.size(), offset, attr_count, min_attr_bytes)) {
            return make_error(ErrorCode::InvalidFormat, "DMX attribute count exceeds remaining bytes");
        }

        auto& attrs = elements[i].attrs;
        attrs.reserve(attr_count);

        for (uint32_t a = 0; a < attr_count; ++a) {
            uint32_t name_idx = 0;
            if (!read_string_index(data, offset, enc_ver, name_idx)) {
                return make_error(ErrorCode::InvalidFormat, "Truncated DMX attribute name index");
            }
            if (name_idx >= strings.size()) {
                return make_error(ErrorCode::InvalidFormat, "Out-of-bounds DMX attribute name index");
            }

            uint8_t raw_type = 0;
            if (!slw::util::read_le_checked(data, offset, raw_type)) {
                return make_error(ErrorCode::InvalidFormat, "Truncated DMX attribute type");
            }

            if (raw_type < 1u || raw_type > 28u) {
                return make_error(ErrorCode::InvalidFormat, "Invalid DMX attribute type: " + std::to_string(raw_type));
            }

            DmxAttr attr{};
            attr.name = strings[name_idx];
            attr.is_array = (raw_type >= 15u);
            attr.base_type = attr.is_array ? static_cast<uint8_t>(raw_type - 14u) : raw_type;

            if (attr.is_array) {
                uint32_t arr_count = 0;
                if (!slw::util::read_le_checked(data, offset, arr_count)) {
                    return make_error(ErrorCode::InvalidFormat, "Truncated DMX array attribute count");
                }
                const size_t min_elem = min_bytes_for_base_type(attr.base_type);
                if (!slw::util::has_array_range(data.size(), offset, arr_count, min_elem)) {
                    return make_error(ErrorCode::InvalidFormat, "DMX array attribute count exceeds remaining bytes");
                }
                if (attr.base_type == static_cast<uint8_t>(DmxAttrType::Element)) {
                    attr.elem_array.reserve(arr_count);
                }
                for (uint32_t k = 0; k < arr_count; ++k) {
                    if (!read_single_attr_value(data, offset, enc_ver, strings, elements.size(), attr.base_type, true,
                                                &attr)) {
                        return make_error(ErrorCode::InvalidFormat, "Truncated or invalid DMX array attribute value");
                    }
                }
            } else {
                if (!read_single_attr_value(data, offset, enc_ver, strings, elements.size(), attr.base_type, false,
                                            &attr)) {
                    return make_error(ErrorCode::InvalidFormat, "Truncated or invalid DMX scalar attribute value");
                }
            }

            attrs.push_back(std::move(attr));
        }
    }

    // 4. Extract DmeParticleSystemDefinition elements
    ParsedPcfFile parsed{};
    std::vector<uint8_t> visited(elements.size(), 0u);

    auto emit_system = [&](size_t idx) {
        if (idx >= elements.size() || visited[idx]) return;
        if (!slw::util::equals_ignore_case(elements[idx].type, "DmeParticleSystemDefinition")) return;
        visited[idx] = 1u;
        parsed.systems.push_back(extract_system_def(elements[idx], elements));
    };

    if (!elements.empty()) {
        if (const DmxAttr* defs = elements[0].find_attr("particleSystemDefinitions");
            defs && defs->is_array && defs->base_type == static_cast<uint8_t>(DmxAttrType::Element)) {
            for (int32_t idx : defs->elem_array) {
                if (idx >= 0) {
                    emit_system(static_cast<size_t>(idx));
                }
            }
        }
    }

    if (parsed.systems.empty()) {
        for (size_t i = 0; i < elements.size(); ++i) {
            emit_system(i);
        }
    }

    return parsed;
}

} // namespace slw::formats
