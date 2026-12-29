#include "slw/scene/scene_cache.hpp"
#include "slw/core/binary_reader.hpp"
#include "slw/core/hash.hpp"
#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"
#include "slw/scene/roughness_synth.hpp"

#include <lz4.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace slw::scene {

namespace {

constexpr uint64_t k_max_cache_file_bytes = 512ull * 1024ull * 1024ull; // 512 MiB sanity cap
constexpr size_t k_stream_buf_bytes = 64u * 1024u;                      // 64 KiB checksum read buffer
constexpr uint32_t k_lz4_chunk_bytes = 256u * 1024u;                    // 256 KiB independent LZ4 blocks
constexpr uint32_t k_cache_flag_lz4_chunked = 1u << 0u;
static_assert(k_lz4_chunk_bytes > 0u && k_lz4_chunk_bytes <= static_cast<uint32_t>(LZ4_MAX_INPUT_SIZE));

struct CacheFileHeader {
    uint32_t magic = k_scene_cache_magic;
    uint32_t version = k_scene_cache_version;
    uint64_t source_fingerprint = 0;
    uint32_t options_hash = 0;
    uint32_t flags = k_cache_flag_lz4_chunked;
    uint64_t payload_size = 0;      // Compressed on-disk payload size (after header)
    uint64_t uncompressed_size = 0; // Exact uncompressed logical payload size
    uint64_t payload_checksum = 0;  // FNV-1a 64-bit of on-disk compressed payload
};
static_assert(std::is_trivially_copyable_v<CacheFileHeader> && sizeof(CacheFileHeader) == 48);

struct Lz4ChunkHeader {
    uint32_t raw_len = 0;
    uint32_t stored_len = 0; // == raw_len when stored uncompressed, < raw_len when LZ4-compressed
};
static_assert(std::is_trivially_copyable_v<Lz4ChunkHeader> && sizeof(Lz4ChunkHeader) == 8);

// Chunked LZ4 streaming binary writer that computes FNV-1a 64-bit checksum incrementally
// on the emitted compressed stream without holding a full-scene copy in RAM.
class StreamBinaryWriter {
public:
    explicit StreamBinaryWriter(std::ofstream& ofs)
        : m_ofs(ofs), m_raw_buf(k_lz4_chunk_bytes),
          m_comp_buf(static_cast<size_t>(LZ4_compressBound(static_cast<int>(k_lz4_chunk_bytes)))) {}

    void write_bytes(const void* src, size_t size) {
        if (!m_ok || size == 0u) return;
        const auto* ptr = static_cast<const std::byte*>(src);
        size_t rem = size;
        while (rem > 0u && m_ok) {
            const size_t space = m_raw_buf.size() - m_used;
            const size_t take = std::min(space, rem);
            std::memcpy(m_raw_buf.data() + m_used, ptr, take);
            m_used += take;
            ptr += take;
            rem -= take;
            if (m_used == m_raw_buf.size()) {
                (void)flush_chunk();
            }
        }
    }

    template <typename T>
    void write_pod(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        write_bytes(&value, sizeof(T));
    }

    void write_bool(bool value) {
        const uint8_t b = value ? 1u : 0u;
        write_pod(b);
    }

    void write_string(const std::string& str) {
        const uint32_t len = static_cast<uint32_t>(str.size());
        write_pod(len);
        if (len > 0u) {
            write_bytes(str.data(), len);
        }
    }

    template <typename T>
    void write_pod_vector(const std::vector<T>& vec) {
        static_assert(std::is_trivially_copyable_v<T>);
        const uint32_t count = static_cast<uint32_t>(vec.size());
        write_pod(count);
        if (count > 0u) {
            write_bytes(vec.data(), static_cast<size_t>(count) * sizeof(T));
        }
    }

    template <typename T>
    void write_optional_pod(const std::optional<T>& opt) {
        static_assert(std::is_trivially_copyable_v<T>);
        write_bool(opt.has_value());
        if (opt.has_value()) {
            write_pod(*opt);
        }
    }

    bool flush() { return flush_chunk(); }

    [[nodiscard]] bool ok() const noexcept { return m_ok; }
    [[nodiscard]] bool exceeded_cap() const noexcept { return m_exceeded_cap; }
    [[nodiscard]] uint64_t compressed_written() const noexcept { return m_compressed_written; }
    [[nodiscard]] uint64_t uncompressed_written() const noexcept { return m_uncompressed_written; }
    [[nodiscard]] uint64_t checksum() const noexcept { return m_checksum; }

private:
    bool flush_chunk() {
        if (!m_ok) return false;
        if (m_used == 0u) return true;

        const uint32_t raw_len = static_cast<uint32_t>(m_used);
        const int comp_res = LZ4_compress_default(reinterpret_cast<const char*>(m_raw_buf.data()),
                                                  reinterpret_cast<char*>(m_comp_buf.data()), static_cast<int>(raw_len),
                                                  static_cast<int>(m_comp_buf.size()));

        const bool use_comp = (comp_res > 0 && static_cast<uint32_t>(comp_res) < raw_len);
        const uint32_t stored_len = use_comp ? static_cast<uint32_t>(comp_res) : raw_len;
        const std::byte* payload_ptr = use_comp ? m_comp_buf.data() : m_raw_buf.data();

        const Lz4ChunkHeader ch{ raw_len, stored_len };
        const uint64_t next_uncomp = m_uncompressed_written + raw_len;
        const uint64_t next_comp = m_compressed_written + static_cast<uint64_t>(sizeof(ch)) + stored_len;
        if (next_uncomp > k_max_cache_file_bytes || next_comp > k_max_cache_file_bytes - sizeof(CacheFileHeader)) {
            m_used = 0u;
            m_exceeded_cap = true;
            m_ok = false;
            return false;
        }

        m_checksum = util::fnv1a_64_update(
            m_checksum, std::span<const std::byte>(reinterpret_cast<const std::byte*>(&ch), sizeof(ch)));
        m_checksum = util::fnv1a_64_update(m_checksum, std::span<const std::byte>(payload_ptr, stored_len));

        m_ofs.write(reinterpret_cast<const char*>(&ch), static_cast<std::streamsize>(sizeof(ch)));
        m_ofs.write(reinterpret_cast<const char*>(payload_ptr), static_cast<std::streamsize>(stored_len));
        m_used = 0u;
        if (!m_ofs.good()) {
            m_ok = false;
            return false;
        }
        m_compressed_written = next_comp;
        m_uncompressed_written = next_uncomp;
        return true;
    }

    std::ofstream& m_ofs;
    std::vector<std::byte> m_raw_buf;
    std::vector<std::byte> m_comp_buf;
    size_t m_used = 0u;
    uint64_t m_compressed_written = 0u;
    uint64_t m_uncompressed_written = 0u;
    uint64_t m_checksum = util::k_fnv1a_64_basis;
    bool m_ok = true;
    bool m_exceeded_cap = false;
};

// Bounds-checked chunked LZ4 streaming binary reader.
// Deserializes directly from disk through a 256 KiB chunk buffer without allocating the full file.
class StreamBinaryReader {
public:
    static constexpr uint32_t k_default_max_string_bytes = 1u * 1024u * 1024u;
    static constexpr uint32_t k_default_max_vector_elements = 32u * 1024u * 1024u;

    StreamBinaryReader(std::ifstream& ifs, uint64_t compressed_size, uint64_t uncompressed_size)
        : m_ifs(ifs), m_raw_buf(k_lz4_chunk_bytes), m_comp_buf(k_lz4_chunk_bytes), m_compressed_size(compressed_size),
          m_uncompressed_size(uncompressed_size) {}

    [[nodiscard]] uint64_t remaining() const noexcept { return m_uncompressed_size - m_uncompressed_consumed; }
    [[nodiscard]] bool at_end() const noexcept {
        return m_buf_pos == m_buf_len && m_uncompressed_consumed == m_uncompressed_size &&
               m_compressed_consumed == m_compressed_size;
    }

    [[nodiscard]] bool read_bytes(void* dst, size_t size) {
        if (size == 0u) return true;
        if (size > remaining()) return false;

        auto* out = static_cast<std::byte*>(dst);
        size_t need = size;
        while (need > 0u) {
            if (m_buf_pos == m_buf_len) {
                if (!refill_chunk()) return false;
            }
            const size_t avail = m_buf_len - m_buf_pos;
            const size_t take = std::min(avail, need);
            std::memcpy(out, m_raw_buf.data() + m_buf_pos, take);
            m_buf_pos += take;
            out += take;
            need -= take;
            m_uncompressed_consumed += take;
        }
        return true;
    }

    template <typename T>
    [[nodiscard]] bool read_pod(T& out) {
        static_assert(std::is_trivially_copyable_v<T>);
        return read_bytes(&out, sizeof(T));
    }

    [[nodiscard]] bool read_bool(bool& out) {
        uint8_t b = 0;
        if (!read_pod(b) || b > 1u) return false;
        out = (b != 0u);
        return true;
    }

    [[nodiscard]] bool read_string(std::string& out, uint32_t max_bytes = k_default_max_string_bytes) {
        uint32_t len = 0;
        if (!read_pod(len) || len > max_bytes || len > remaining()) return false;
        out.resize(len);
        return (len == 0u) || read_bytes(out.data(), len);
    }

    template <typename T>
    [[nodiscard]] bool read_pod_vector(std::vector<T>& out, uint32_t max_elements = k_default_max_vector_elements) {
        static_assert(std::is_trivially_copyable_v<T>);
        uint32_t count = 0;
        if (!read_pod(count) || count > max_elements) return false;
        if (count > 0u && static_cast<uint64_t>(count) > remaining() / sizeof(T)) return false;
        const size_t total_bytes = static_cast<size_t>(count) * sizeof(T);
        out.resize(count);
        return (total_bytes == 0u) || read_bytes(out.data(), total_bytes);
    }

    template <typename T>
    [[nodiscard]] bool read_optional_pod(std::optional<T>& out) {
        static_assert(std::is_trivially_copyable_v<T>);
        bool has_val = false;
        if (!read_bool(has_val)) return false;
        if (!has_val) {
            out.reset();
            return true;
        }
        T val{};
        if (!read_pod(val)) return false;
        out = val;
        return true;
    }

private:
    bool refill_chunk() {
        const uint64_t comp_rem = m_compressed_size - m_compressed_consumed;
        if (comp_rem < sizeof(Lz4ChunkHeader)) return false;

        Lz4ChunkHeader ch{};
        m_ifs.read(reinterpret_cast<char*>(&ch), static_cast<std::streamsize>(sizeof(ch)));
        if (m_ifs.gcount() != static_cast<std::streamsize>(sizeof(ch))) return false;

        if (ch.raw_len == 0u || ch.raw_len > k_lz4_chunk_bytes) return false;
        if (ch.stored_len == 0u || ch.stored_len > ch.raw_len) return false;
        if (ch.stored_len > comp_rem - sizeof(ch)) return false;
        if (ch.raw_len > remaining()) return false;

        if (ch.stored_len == ch.raw_len) {
            m_ifs.read(reinterpret_cast<char*>(m_raw_buf.data()), static_cast<std::streamsize>(ch.raw_len));
            if (m_ifs.gcount() != static_cast<std::streamsize>(ch.raw_len)) return false;
        } else {
            m_ifs.read(reinterpret_cast<char*>(m_comp_buf.data()), static_cast<std::streamsize>(ch.stored_len));
            if (m_ifs.gcount() != static_cast<std::streamsize>(ch.stored_len)) return false;
            const int dec = LZ4_decompress_safe(reinterpret_cast<const char*>(m_comp_buf.data()),
                                                reinterpret_cast<char*>(m_raw_buf.data()),
                                                static_cast<int>(ch.stored_len), static_cast<int>(ch.raw_len));
            if (dec != static_cast<int>(ch.raw_len)) return false;
        }

        m_compressed_consumed += static_cast<uint64_t>(sizeof(ch)) + ch.stored_len;
        m_buf_pos = 0u;
        m_buf_len = ch.raw_len;
        return true;
    }

    std::ifstream& m_ifs;
    std::vector<std::byte> m_raw_buf;
    std::vector<std::byte> m_comp_buf;
    size_t m_buf_pos = 0u;
    size_t m_buf_len = 0u;
    uint64_t m_compressed_size = 0u;
    uint64_t m_compressed_consumed = 0u;
    uint64_t m_uncompressed_size = 0u;
    uint64_t m_uncompressed_consumed = 0u;
};

std::string sanitize_map_cache_key(std::string_view map_name) {
    std::string s = util::to_lower_ascii(map_name);
    util::normalize_slashes_in_place(s);
    const std::string_view stem = util::strip_map_path_to_stem(s);
    std::string out;
    out.reserve(stem.size());
    for (char c : stem) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "unnamed";
    return out;
}

void write_material(StreamBinaryWriter& w, const SceneMaterial& m) {
    w.write_string(m.vmt_path);
    w.write_pod(m.shader);
    w.write_pod(m.pass_kind);
    w.write_bool(m.used_fallback);
    w.write_pod(m.base_texture_idx);
    w.write_pod(m.base_texture2_idx);
    w.write_pod(m.base_texture3_idx);
    w.write_pod(m.base_texture4_idx);
    w.write_pod(m.bump_texture_idx);
    w.write_pod(m.bump_texture2_idx);
    w.write_pod(m.bump_texture3_idx);
    w.write_pod(m.bump_texture4_idx);
    w.write_pod(m.normal_texture_idx);
    w.write_pod(m.env_map_cubemap_idx);
    w.write_pod(m.env_map_mask_idx);
    w.write_pod(m.blend_modulate_idx);
    w.write_pod(m.phong_exponent_idx);
    w.write_pod(m.detail_texture_idx);
    w.write_pod(m.iris_texture_idx);
    w.write_pod(m.cornea_texture_idx);
    w.write_pod(m.ambient_occl_texture_idx);
    w.write_pod(m.roughness_texture_idx);
    w.write_bool(m.alpha_test);
    w.write_pod(m.alpha_test_reference);
    w.write_bool(m.translucent);
    w.write_bool(m.additive);
    w.write_bool(m.no_cull);
    w.write_bool(m.self_illum);
    w.write_bool(m.self_illum_fresnel);
    w.write_bool(m.mod2x);
    w.write_bool(m.monitor_slate);
    w.write_bool(m.no_srgb);
    w.write_bool(m.no_fog);
    w.write_bool(m.base_alpha_env_map_mask);
    w.write_bool(m.normal_map_alpha_env_map_mask);
    w.write_bool(m.ss_bump);
    w.write_bool(m.phong);
    w.write_bool(m.phong_albedo_tint);
    w.write_bool(m.rim_light);
    w.write_bool(m.half_lambert);
    w.write_bool(m.env_map_fresnel);
    w.write_bool(m.wants_nearest_cubemap);
    w.write_pod(m.alpha);
    w.write_pod(m.base_roughness);
    w.write_pod(m.seamless_scale);
    w.write_pod(m.env_map_contrast);
    w.write_pod(m.env_map_saturation);
    w.write_pod(m.detail_scale);
    w.write_pod(m.detail_blend_factor);
    w.write_pod(m.detail_blend_mode);
    w.write_pod(m.phong_exponent);
    w.write_pod(m.phong_boost);
    w.write_pod(m.rim_light_exponent);
    w.write_pod(m.rim_light_boost);
    w.write_pod(m.color);
    w.write_pod(m.env_map_tint);
    w.write_pod(m.env_map_fresnel_minmax_exp);
    w.write_pod(m.self_illum_tint);
    w.write_pod(m.self_illum_fresnel_minmax_exp);
    w.write_pod(m.phong_fresnel_ranges);
    w.write_pod(m.phong_tint);
    w.write_pod(m.ambient_occl_color);
    w.write_pod(m.eyeball_radius);
    w.write_pod(m.dilation);
    w.write_pod(m.parallax_strength);
    w.write_pod(m.cornea_bump_strength);
    w.write_bool(m.raytrace_sphere);
    w.write_bool(m.sphere_texkill);
    w.write_bool(m.is_water_above);
    w.write_bool(m.water_fog_enable);
    w.write_bool(m.is_chemical_water);
    w.write_pod(m.water_refract_amount);
    w.write_pod(m.water_reflect_amount);
    w.write_pod(m.water_fog_start);
    w.write_pod(m.water_fog_end);
    w.write_pod(m.water_fog_color);
    w.write_pod(m.water_refract_tint);
    w.write_pod(m.water_reflect_tint);
    w.write_pod(m.water_scroll1);
    w.write_pod(m.water_scroll2);
    w.write_pod(m.water_normal_fps);
    w.write_pod(m.base_tex_scroll);
    w.write_pod(m.tex2_scroll);
    w.write_pod(m.bump_tex_scroll);
    w.write_pod(m.base_tex_fps);
    w.write_pod(m.layer_uv_scale);
    w.write_pod(m.fresnel_power);
    w.write_pod(m.min_reflectivity);
    w.write_pod(m.max_reflectivity);
    w.write_pod(m.reflect_amount);
    w.write_pod(m.reflect_tint);
    w.write_pod(m.flow_color);
    w.write_pod(m.overbright_factor);
    w.write_pod(m.add_self);
    w.write_pod_vector(m.source_ids);
}

bool read_material(StreamBinaryReader& r, SceneMaterial& m) {
    const bool ok = r.read_string(m.vmt_path) && r.read_pod(m.shader) && r.read_pod(m.pass_kind) &&
           r.read_bool(m.used_fallback) && r.read_pod(m.base_texture_idx) && r.read_pod(m.base_texture2_idx) &&
           r.read_pod(m.base_texture3_idx) && r.read_pod(m.base_texture4_idx) && r.read_pod(m.bump_texture_idx) &&
           r.read_pod(m.bump_texture2_idx) && r.read_pod(m.bump_texture3_idx) && r.read_pod(m.bump_texture4_idx) &&
           r.read_pod(m.normal_texture_idx) && r.read_pod(m.env_map_cubemap_idx) &&
           r.read_pod(m.env_map_mask_idx) && r.read_pod(m.blend_modulate_idx) && r.read_pod(m.phong_exponent_idx) &&
           r.read_pod(m.detail_texture_idx) && r.read_pod(m.iris_texture_idx) && r.read_pod(m.cornea_texture_idx) &&
           r.read_pod(m.ambient_occl_texture_idx) && r.read_pod(m.roughness_texture_idx) &&
           r.read_bool(m.alpha_test) && r.read_pod(m.alpha_test_reference) && r.read_bool(m.translucent) &&
           r.read_bool(m.additive) && r.read_bool(m.no_cull) && r.read_bool(m.self_illum) &&
           r.read_bool(m.self_illum_fresnel) && r.read_bool(m.mod2x) && r.read_bool(m.monitor_slate) &&
           r.read_bool(m.no_srgb) &&
           r.read_bool(m.no_fog) && r.read_bool(m.base_alpha_env_map_mask) &&
           r.read_bool(m.normal_map_alpha_env_map_mask) && r.read_bool(m.ss_bump) && r.read_bool(m.phong) &&
           r.read_bool(m.phong_albedo_tint) && r.read_bool(m.rim_light) && r.read_bool(m.half_lambert) &&
           r.read_bool(m.env_map_fresnel) && r.read_bool(m.wants_nearest_cubemap) &&
           r.read_pod(m.alpha) && r.read_pod(m.base_roughness) && r.read_pod(m.seamless_scale) && r.read_pod(m.env_map_contrast) &&
           r.read_pod(m.env_map_saturation) && r.read_pod(m.detail_scale) && r.read_pod(m.detail_blend_factor) &&
           r.read_pod(m.detail_blend_mode) && r.read_pod(m.phong_exponent) && r.read_pod(m.phong_boost) &&
           r.read_pod(m.rim_light_exponent) && r.read_pod(m.rim_light_boost) && r.read_pod(m.color) &&
           r.read_pod(m.env_map_tint) && r.read_pod(m.env_map_fresnel_minmax_exp) && r.read_pod(m.self_illum_tint) && r.read_pod(m.self_illum_fresnel_minmax_exp) &&
           r.read_pod(m.phong_fresnel_ranges) && r.read_pod(m.phong_tint) && r.read_pod(m.ambient_occl_color) &&
           r.read_pod(m.eyeball_radius) && r.read_pod(m.dilation) && r.read_pod(m.parallax_strength) &&
           r.read_pod(m.cornea_bump_strength) && r.read_bool(m.raytrace_sphere) && r.read_bool(m.sphere_texkill) &&
           r.read_bool(m.is_water_above) &&
           r.read_bool(m.water_fog_enable) && r.read_bool(m.is_chemical_water) &&
           r.read_pod(m.water_refract_amount) &&
           r.read_pod(m.water_reflect_amount) && r.read_pod(m.water_fog_start) && r.read_pod(m.water_fog_end) &&
           r.read_pod(m.water_fog_color) && r.read_pod(m.water_refract_tint) && r.read_pod(m.water_reflect_tint);
    if (!ok || !r.read_pod(m.water_scroll1) || !r.read_pod(m.water_scroll2) || !r.read_pod(m.water_normal_fps)) {
        return false;
    }
    if (!std::isfinite(m.water_normal_fps) || m.water_normal_fps < 0.0f) {
        m.water_normal_fps = 0.0f;
    } else if (m.water_normal_fps > 120.0f) {
        m.water_normal_fps = 120.0f;
    }
    if (!r.read_pod(m.base_tex_scroll) || !r.read_pod(m.tex2_scroll) || !r.read_pod(m.bump_tex_scroll) ||
        !r.read_pod(m.base_tex_fps)) {
        return false;
    }
    if (!std::isfinite(m.base_tex_fps) || m.base_tex_fps < 0.0f) {
        m.base_tex_fps = 0.0f;
    } else if (m.base_tex_fps > 120.0f) {
        m.base_tex_fps = 120.0f;
    }
    if (!r.read_pod(m.layer_uv_scale) || !r.read_pod(m.fresnel_power) || !r.read_pod(m.min_reflectivity) ||
        !r.read_pod(m.max_reflectivity) || !r.read_pod(m.reflect_amount) || !r.read_pod(m.reflect_tint) ||
        !r.read_pod(m.flow_color) || !r.read_pod(m.overbright_factor) || !r.read_pod(m.add_self) ||
        !r.read_pod_vector(m.source_ids)) {
        return false;
    }
    if (!std::isfinite(m.base_roughness)) {
        m.base_roughness = 0.45f;
    } else {
        m.base_roughness = std::clamp(m.base_roughness, 0.0f, 1.0f);
    }
    if (!std::isfinite(m.overbright_factor) || m.overbright_factor < 0.0f) {
        m.overbright_factor = 1.0f;
    } else if (m.overbright_factor > 16.0f) {
        m.overbright_factor = 16.0f;
    }
    if (!std::isfinite(m.add_self) || m.add_self < 0.0f) {
        m.add_self = 0.0f;
    } else if (m.add_self > 1.0f) {
        m.add_self = 1.0f;
    }
    return true;
}

void write_texture(StreamBinaryWriter& w, const SceneTexture& t) {
    w.write_string(t.vtf_path);
    w.write_bool(t.is_srgb);
    w.write_bool(t.is_cubemap);
    w.write_bool(t.decoded);
    w.write_pod(t.source_id);
    w.write_pod(t.texture.header);
    w.write_pod(t.texture.gpu_format);
    w.write_bool(t.texture.is_hdr_linear);
    w.write_pod_vector(t.texture.slices);
    w.write_pod_vector(t.texture.pixel_data);
    const uint32_t seq_count = static_cast<uint32_t>(t.sheet_sequences.size());
    w.write_pod(seq_count);
    for (const auto& seq : t.sheet_sequences) {
        w.write_pod(seq.sequence_id);
        w.write_bool(seq.clamp);
        w.write_pod_vector(seq.frames);
    }
}

bool is_valid_gpu_texture_format(formats::GpuTextureFormat fmt) noexcept {
    switch (fmt) {
    case formats::GpuTextureFormat::Rgba8:
    case formats::GpuTextureFormat::Rg8Snorm:
    case formats::GpuTextureFormat::Rgba16Float:
    case formats::GpuTextureFormat::Bc1Rgb:
    case formats::GpuTextureFormat::Bc1Rgba:
    case formats::GpuTextureFormat::Bc2:
    case formats::GpuTextureFormat::Bc3:
    case formats::GpuTextureFormat::Bc4:
    case formats::GpuTextureFormat::Bc5:
    case formats::GpuTextureFormat::R8Unorm:
        return true;
    }
    return false;
}

// Generated R8 maps are single-layer, tightly packed, complete 2D mip chains.
// A slice can be in bounds yet too short for the image extent copied by Vulkan.
bool read_roughness_data(StreamBinaryReader& r, SceneTexture& t) {
    const auto& h = t.texture.header;
    uint32_t width = h.width;
    uint32_t height = h.height;
    if (!t.decoded || t.is_cubemap || t.is_srgb || t.texture.is_hdr_linear || h.faces != 1u || h.frames != 1u ||
        h.depth != 1u || width == 0u || height == 0u || std::max(width, height) > k_max_roughness_dimension ||
        h.mipmap_count != std::bit_width(std::max(width, height)) ||
        !r.read_pod_vector(t.texture.slices, h.mipmap_count) || t.texture.slices.size() != h.mipmap_count) {
        return false;
    }
    // Both dimensions are capped at 512. The complete R8 chain fits in 349525 bytes.
    uint32_t offset = 0;
    for (uint32_t level = 0; level < h.mipmap_count; ++level) {
        const auto& slice = t.texture.slices[level];
        const uint32_t bytes = width * height;
        if (slice.mip_level != level || slice.frame != 0u || slice.face != 0u || slice.depth != 1u ||
            slice.width != width || slice.height != height || slice.data_offset != offset || slice.data_size != bytes) {
            return false;
        }
        offset += bytes;
        width = std::max(1u, width / 2u);
        height = std::max(1u, height / 2u);
    }
    return r.read_pod_vector(t.texture.pixel_data, offset) && offset == t.texture.pixel_data.size();
}

bool read_texture(StreamBinaryReader& r, SceneTexture& t) {
    if (!r.read_string(t.vtf_path) || !r.read_bool(t.is_srgb) || !r.read_bool(t.is_cubemap) ||
        !r.read_bool(t.decoded) || !r.read_pod(t.source_id) || !r.read_pod(t.texture.header) ||
        !r.read_pod(t.texture.gpu_format) || !is_valid_gpu_texture_format(t.texture.gpu_format) ||
        !r.read_bool(t.texture.is_hdr_linear)) {
        return false;
    }
    if (t.texture.gpu_format == formats::GpuTextureFormat::R8Unorm) {
        if (!read_roughness_data(r, t)) return false;
    } else if (!r.read_pod_vector(t.texture.slices) || !r.read_pod_vector(t.texture.pixel_data, 128u * 1024u * 1024u)) {
        return false;
    }
    // Validate slice offsets against pixel_data size to defend against malformed cache files.
    for (const auto& s : t.texture.slices) {
        if (s.data_offset > t.texture.pixel_data.size() || s.data_size > t.texture.pixel_data.size() - s.data_offset) {
            return false;
        }
    }
    uint32_t seq_count = 0;
    if (!r.read_pod(seq_count) || seq_count > 1024u || seq_count > r.remaining() / (sizeof(uint32_t) * 2u + 1u)) {
        return false;
    }
    t.sheet_sequences.resize(seq_count);
    for (auto& seq : t.sheet_sequences) {
        if (!r.read_pod(seq.sequence_id) || !r.read_bool(seq.clamp) || !r.read_pod_vector(seq.frames, 4096u)) {
            return false;
        }
        for (auto& f : seq.frames) {
            if (!std::isfinite(f.uv_min_max.x) || !std::isfinite(f.uv_min_max.y) || !std::isfinite(f.uv_min_max.z) ||
                !std::isfinite(f.uv_min_max.w)) {
                f.uv_min_max = glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
            }
            if (!std::isfinite(f.duration) || f.duration < 0.0f) {
                f.duration = 0.0f;
            }
        }
    }
    return true;
}

float sanitize_float(float v, float fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}

glm::vec3 sanitize_vec3(const glm::vec3& v, const glm::vec3& fallback) noexcept {
    return glm::vec3(sanitize_float(v.x, fallback.x), sanitize_float(v.y, fallback.y),
                     sanitize_float(v.z, fallback.z));
}

glm::vec4 sanitize_vec4(const glm::vec4& v, const glm::vec4& fallback) noexcept {
    return glm::vec4(sanitize_float(v.x, fallback.x), sanitize_float(v.y, fallback.y),
                     sanitize_float(v.z, fallback.z), sanitize_float(v.w, fallback.w));
}

void write_particle_system(StreamBinaryWriter& w, const SceneParticleSystem& ps) {
    w.write_pod(ps.material_index);
    w.write_pod(ps.frame_count);
    w.write_string(ps.def.name);
    w.write_string(ps.def.material);
    w.write_pod(ps.def.max_particles);
    w.write_pod(ps.def.initial_particles);
    w.write_pod(ps.def.base_color);
    w.write_pod(ps.def.base_radius);
    w.write_pod(ps.def.bbox_min);
    w.write_pod(ps.def.bbox_max);
    w.write_bool(ps.def.view_model_effect);

    const uint32_t child_count = static_cast<uint32_t>(ps.def.children.size());
    w.write_pod(child_count);
    for (const auto& c : ps.def.children) {
        w.write_string(c.name);
        w.write_pod(c.delay);
        w.write_bool(c.end_cap);
    }

    w.write_pod_vector(ps.def.emitters);
    w.write_pod_vector(ps.def.initializers);
    w.write_pod_vector(ps.def.operators);
    w.write_pod_vector(ps.def.forces);
    w.write_pod_vector(ps.def.renderers);
}

bool read_particle_system(StreamBinaryReader& r, SceneParticleSystem& ps) {
    if (!r.read_pod(ps.material_index) || !r.read_pod(ps.frame_count) || !r.read_string(ps.def.name) ||
        !r.read_string(ps.def.material) || !r.read_pod(ps.def.max_particles) ||
        !r.read_pod(ps.def.initial_particles) || !r.read_pod(ps.def.base_color) || !r.read_pod(ps.def.base_radius) ||
        !r.read_pod(ps.def.bbox_min) || !r.read_pod(ps.def.bbox_max) || !r.read_bool(ps.def.view_model_effect)) {
        return false;
    }

    ps.frame_count = std::max(1u, ps.frame_count);
    ps.def.max_particles = std::clamp(ps.def.max_particles, 1, 4096);
    ps.def.initial_particles = std::clamp(ps.def.initial_particles, 0, 4096);
    ps.def.base_color = sanitize_vec4(ps.def.base_color, glm::vec4(1.0f));
    ps.def.base_radius = std::max(0.0f, sanitize_float(ps.def.base_radius, 5.0f));
    ps.def.bbox_min = sanitize_vec3(ps.def.bbox_min, glm::vec3(-10.0f));
    ps.def.bbox_max = sanitize_vec3(ps.def.bbox_max, glm::vec3(10.0f));

    uint32_t child_count = 0;
    if (!r.read_pod(child_count) || child_count > 1024u ||
        child_count > r.remaining() / (sizeof(uint32_t) + sizeof(float) + 1u)) {
        return false;
    }
    ps.def.children.resize(child_count);
    for (auto& c : ps.def.children) {
        if (!r.read_string(c.name) || !r.read_pod(c.delay) || !r.read_bool(c.end_cap)) {
            return false;
        }
        c.delay = std::max(0.0f, sanitize_float(c.delay, 0.0f));
    }

    if (!r.read_pod_vector(ps.def.emitters, 256u) || !r.read_pod_vector(ps.def.initializers, 256u) ||
        !r.read_pod_vector(ps.def.operators, 256u) || !r.read_pod_vector(ps.def.forces, 256u) ||
        !r.read_pod_vector(ps.def.renderers, 64u)) {
        return false;
    }

    for (auto& em : ps.def.emitters) {
        em.emit_rate = std::max(0.0f, sanitize_float(em.emit_rate, 0.0f));
        em.start_time = std::max(0.0f, sanitize_float(em.start_time, 0.0f));
        em.duration = std::max(0.0f, sanitize_float(em.duration, 0.0f));
    }
    for (auto& init : ps.def.initializers) {
        if (init.local_space > 1u || init.scale_by_radius > 1u) return false;
        init.min_f = sanitize_float(init.min_f, 0.0f);
        init.max_f = sanitize_float(init.max_f, 0.0f);
        init.min_v = sanitize_vec3(init.min_v, glm::vec3(0.0f));
        init.max_v = sanitize_vec3(init.max_v, glm::vec3(0.0f));
        init.color1 = sanitize_vec4(init.color1, glm::vec4(1.0f));
        init.color2 = sanitize_vec4(init.color2, glm::vec4(1.0f));
    }
    for (auto& op : ps.def.operators) {
        op.gravity = sanitize_vec3(op.gravity, glm::vec3(0.0f));
        op.drag = sanitize_float(op.drag, 0.0f);
        op.start_time = sanitize_float(op.start_time, 0.0f);
        op.end_time = sanitize_float(op.end_time, 1.0f);
        op.start_scale = sanitize_float(op.start_scale, 1.0f);
        op.end_scale = sanitize_float(op.end_scale, 1.0f);
        op.color_fade = sanitize_vec4(op.color_fade, glm::vec4(1.0f));
        op.spin_rate_deg = sanitize_float(op.spin_rate_deg, 0.0f);
        op.rate_min = sanitize_float(op.rate_min, 0.0f);
        op.rate_max = sanitize_float(op.rate_max, 0.0f);
        op.freq_min = sanitize_float(op.freq_min, 0.0f);
        op.freq_max = sanitize_float(op.freq_max, 0.0f);
        op.max_velocity = sanitize_float(op.max_velocity, 0.0f);
    }
    for (auto& f : ps.def.forces) {
        f.min_force = sanitize_vec3(f.min_force, glm::vec3(0.0f));
        f.max_force = sanitize_vec3(f.max_force, glm::vec3(0.0f));
        f.amount = sanitize_float(f.amount, 0.0f);
    }
    for (auto& rd : ps.def.renderers) {
        rd.animation_rate = sanitize_float(rd.animation_rate, 0.1f);
        rd.max_length = sanitize_float(rd.max_length, 2000.0f);
        rd.min_length = sanitize_float(rd.min_length, 0.0f);
        rd.radius_scale = sanitize_float(rd.radius_scale, 1.0f);
    }
    return true;
}

void write_scene_light(StreamBinaryWriter& w, const SceneLight& l) {
    w.write_pod(l.entity_id);
    w.write_pod(l.kind);
    w.write_pod(l.origin);
    w.write_pod(l.dir);
    w.write_pod(l.linear_color);
    w.write_pod(l.intensity);
    w.write_pod(l.radius);
    w.write_pod(l.constant_attn);
    w.write_pod(l.linear_attn);
    w.write_pod(l.quadratic_attn);
    w.write_pod(l.stop_dot);
    w.write_pod(l.stop_dot2);
    w.write_pod(l.spot_exponent);
    w.write_pod(l.style_index);
    w.write_string(l.custom_pattern);
    w.write_pod(l.flags);
    w.write_bool(l.starts_on);
}

bool read_scene_light(StreamBinaryReader& r, SceneLight& l) {
    return r.read_pod(l.entity_id) && r.read_pod(l.kind) && r.read_pod(l.origin) && r.read_pod(l.dir) &&
           r.read_pod(l.linear_color) && r.read_pod(l.intensity) && r.read_pod(l.radius) &&
           r.read_pod(l.constant_attn) && r.read_pod(l.linear_attn) && r.read_pod(l.quadratic_attn) &&
           r.read_pod(l.stop_dot) && r.read_pod(l.stop_dot2) && r.read_pod(l.spot_exponent) &&
           r.read_pod(l.style_index) && r.read_string(l.custom_pattern) && r.read_pod(l.flags) &&
           r.read_bool(l.starts_on);
}

void write_entity_list(StreamBinaryWriter& w, const formats::EntityList& list) {
    const uint32_t count = static_cast<uint32_t>(list.entities.size());
    w.write_pod(count);
    for (const auto& ent : list.entities) {
        const uint32_t prop_count = static_cast<uint32_t>(ent.properties.size());
        w.write_pod(prop_count);
        for (const auto& p : ent.properties) {
            w.write_string(p.key);
            w.write_string(p.value);
        }
        const uint32_t out_count = static_cast<uint32_t>(ent.outputs.size());
        w.write_pod(out_count);
        for (const auto& o : ent.outputs) {
            w.write_string(o.output_name);
            w.write_string(o.target);
            w.write_string(o.input);
            w.write_string(o.parameter);
            w.write_pod(o.delay);
            w.write_pod(o.times_to_fire);
        }
    }
}

bool read_entity_list(StreamBinaryReader& r, formats::EntityList& list) {
    uint32_t count = 0;
    if (!r.read_pod(count) || count > 262144u || count > r.remaining() / (sizeof(uint32_t) * 2u)) return false;
    list.entities.resize(count);
    for (auto& ent : list.entities) {
        uint32_t prop_count = 0;
        if (!r.read_pod(prop_count) || prop_count > 4096u || prop_count > r.remaining() / (sizeof(uint32_t) * 2u)) {
            return false;
        }
        ent.properties.resize(prop_count);
        for (auto& p : ent.properties) {
            if (!r.read_string(p.key) || !r.read_string(p.value)) return false;
        }
        uint32_t out_count = 0;
        if (!r.read_pod(out_count) || out_count > 4096u ||
            out_count > r.remaining() / (sizeof(uint32_t) * 4u + sizeof(float) + sizeof(int32_t))) {
            return false;
        }
        ent.outputs.resize(out_count);
        for (auto& o : ent.outputs) {
            if (!r.read_string(o.output_name) || !r.read_string(o.target) || !r.read_string(o.input) ||
                !r.read_string(o.parameter) || !r.read_pod(o.delay) || !r.read_pod(o.times_to_fire)) {
                return false;
            }
        }
    }
    return true;
}

void write_track_bank(StreamBinaryWriter& w, const formats::AnimTrackBank& bank) {
    w.write_string(bank.source_path);
    w.write_pod_vector(bank.tracks);
    w.write_pod_vector(bank.positions);
    w.write_pod_vector(bank.rotations);
}

bool read_track_bank(StreamBinaryReader& r, formats::AnimTrackBank& bank) {
    return r.read_string(bank.source_path) && r.read_pod_vector(bank.tracks, 1048576u) &&
           r.read_pod_vector(bank.positions, 16777216u) && r.read_pod_vector(bank.rotations, 33554432u);
}

void write_skeleton(StreamBinaryWriter& w, const formats::ParsedSkeleton& s,
                    const std::unordered_map<const formats::AnimTrackBank*, uint32_t>& bank_to_id) {
    w.write_string(s.model_path);
    w.write_pod(s.version);
    w.write_pod(s.checksum);
    w.write_string(s.anim_block_file_name);

    const uint32_t bone_count = static_cast<uint32_t>(s.bones.size());
    w.write_pod(bone_count);
    for (const auto& b : s.bones) {
        w.write_string(b.name);
        w.write_pod(b.parent);
        w.write_pod(b.pos);
        w.write_pod(b.quat);
        w.write_pod(b.rot);
        w.write_pod(b.pos_scale);
        w.write_pod(b.rot_scale);
        w.write_pod(b.pose_to_bone);
        w.write_pod(b.flags);
    }

    const uint32_t att_count = static_cast<uint32_t>(s.attachments.size());
    w.write_pod(att_count);
    for (const auto& a : s.attachments) {
        w.write_string(a.name);
        w.write_pod(a.bone);
        w.write_pod(a.local_pos);
        w.write_pod(a.local_rot);
        w.write_bool(a.world_align);
    }

    const uint32_t pp_count = static_cast<uint32_t>(s.pose_params.size());
    w.write_pod(pp_count);
    for (const auto& p : s.pose_params) {
        w.write_string(p.name);
        w.write_pod(p.flags);
        w.write_pod(p.start);
        w.write_pod(p.end);
        w.write_pod(p.loop);
    }

    const uint32_t binding_count = static_cast<uint32_t>(s.track_banks.size());
    w.write_pod(binding_count);
    for (const auto& tb : s.track_banks) {
        uint32_t bank_id = UINT32_MAX;
        if (tb.bank) {
            if (auto it = bank_to_id.find(tb.bank.get()); it != bank_to_id.end()) {
                bank_id = it->second;
            }
        }
        w.write_pod(bank_id);
        w.write_pod_vector(tb.bone_remap);
    }

    const uint32_t anim_count = static_cast<uint32_t>(s.anims.size());
    w.write_pod(anim_count);
    for (const auto& a : s.anims) {
        w.write_string(a.name);
        w.write_pod(a.fps);
        w.write_pod(a.flags);
        w.write_pod(a.num_frames);
        w.write_pod(a.bank_index);
        w.write_pod(a.first_track);
        w.write_pod(a.track_count);
    }

    const uint32_t seq_count = static_cast<uint32_t>(s.sequences.size());
    w.write_pod(seq_count);
    for (const auto& seq : s.sequences) {
        w.write_string(seq.name);
        w.write_string(seq.activity_name);
        w.write_pod(seq.flags);
        w.write_pod(seq.activity);
        w.write_pod(seq.act_weight);
        w.write_pod(seq.bb_min);
        w.write_pod(seq.bb_max);
        w.write_pod(seq.group_size);
        w.write_pod(seq.param_index);
        w.write_pod(seq.param_start);
        w.write_pod(seq.param_end);
        w.write_pod(seq.fade_in_time);
        w.write_pod(seq.fade_out_time);
        w.write_pod(seq.cycle_pose_index);
        w.write_pod_vector(seq.anim_indices);
        w.write_pod_vector(seq.bone_weights);
        w.write_pod_vector(seq.pose_keys);
        w.write_pod_vector(seq.auto_layers);
        w.write_string(seq.source_model);
    }

    w.write_pod(s.local_anim_count);
    w.write_pod(s.local_seq_count);
    w.write_pod(s.included_model_count);
    w.write_pod(s.anim_block_count);
    w.write_pod(s.section_anim_count);
    w.write_pod(s.frame_anim_count);
}

bool read_skeleton(StreamBinaryReader& r, formats::ParsedSkeleton& s,
                   const std::vector<std::shared_ptr<const formats::AnimTrackBank>>& shared_banks) {
    if (!r.read_string(s.model_path) || !r.read_pod(s.version) || !r.read_pod(s.checksum) ||
        !r.read_string(s.anim_block_file_name)) {
        return false;
    }

    uint32_t bone_count = 0;
    if (!r.read_pod(bone_count) || bone_count > 1024u || bone_count > r.remaining() / 64u) return false;
    s.bones.resize(bone_count);
    for (auto& b : s.bones) {
        if (!r.read_string(b.name) || !r.read_pod(b.parent) || !r.read_pod(b.pos) || !r.read_pod(b.quat) ||
            !r.read_pod(b.rot) || !r.read_pod(b.pos_scale) || !r.read_pod(b.rot_scale) || !r.read_pod(b.pose_to_bone) ||
            !r.read_pod(b.flags)) {
            return false;
        }
    }

    uint32_t att_count = 0;
    constexpr size_t k_min_attachment_bytes =
        sizeof(uint32_t) + sizeof(int32_t) + sizeof(glm::vec3) + sizeof(glm::quat) + sizeof(uint8_t);
    if (!r.read_pod(att_count) || att_count > formats::k_max_model_attachments ||
        att_count > r.remaining() / k_min_attachment_bytes)
        return false;
    s.attachments.resize(att_count);
    for (auto& a : s.attachments) {
        if (!r.read_string(a.name) || !r.read_pod(a.bone) || !r.read_pod(a.local_pos) || !r.read_pod(a.local_rot) ||
            !r.read_bool(a.world_align)) {
            return false;
        }
        if (a.bone < -1 || a.bone >= static_cast<int32_t>(s.bones.size())) a.bone = -1;
    }

    uint32_t pp_count = 0;
    if (!r.read_pod(pp_count) || pp_count > 256u || pp_count > r.remaining() / 20u) return false;
    s.pose_params.resize(pp_count);
    for (auto& p : s.pose_params) {
        if (!r.read_string(p.name) || !r.read_pod(p.flags) || !r.read_pod(p.start) || !r.read_pod(p.end) ||
            !r.read_pod(p.loop)) {
            return false;
        }
    }

    uint32_t binding_count = 0;
    if (!r.read_pod(binding_count) || binding_count > 256u || binding_count > r.remaining() / 8u) return false;
    s.track_banks.resize(binding_count);
    for (auto& tb : s.track_banks) {
        uint32_t bank_id = UINT32_MAX;
        if (!r.read_pod(bank_id) || !r.read_pod_vector(tb.bone_remap, 1024u)) return false;
        for (int16_t mapped : tb.bone_remap) {
            if (mapped < -1 || mapped >= static_cast<int32_t>(s.bones.size())) return false;
        }
        if (bank_id != UINT32_MAX) {
            if (bank_id >= shared_banks.size()) return false;
            tb.bank = shared_banks[bank_id];
        }
    }

    uint32_t anim_count = 0;
    if (!r.read_pod(anim_count) || anim_count > 16384u || anim_count > r.remaining() / 24u) return false;
    s.anims.resize(anim_count);
    for (auto& a : s.anims) {
        if (!r.read_string(a.name) || !r.read_pod(a.fps) || !r.read_pod(a.flags) || !r.read_pod(a.num_frames) ||
            !r.read_pod(a.bank_index) || !r.read_pod(a.first_track) || !r.read_pod(a.track_count)) {
            return false;
        }
        if (a.num_frames == 0u) return false;
        if (a.track_count > 0u) {
            if (a.bank_index >= s.track_banks.size() || !s.track_banks[a.bank_index].bank) return false;
            const auto& bank = *s.track_banks[a.bank_index].bank;
            if (a.first_track > bank.tracks.size() || a.track_count > bank.tracks.size() - a.first_track) return false;
            const uint32_t end_t = a.first_track + a.track_count;
            for (uint32_t ti = a.first_track; ti < end_t; ++ti) {
                const auto& tr = bank.tracks[ti];
                if (tr.has_const_pos() && tr.pos_offset >= bank.positions.size()) return false;
                if (tr.has_anim_pos() &&
                    (tr.pos_offset > bank.positions.size() || a.num_frames > bank.positions.size() - tr.pos_offset)) {
                    return false;
                }
                if (tr.has_const_rot() && tr.rot_offset >= bank.rotations.size()) return false;
                if (tr.has_anim_rot() &&
                    (tr.rot_offset > bank.rotations.size() || a.num_frames > bank.rotations.size() - tr.rot_offset)) {
                    return false;
                }
            }
        }
    }

    uint32_t seq_count = 0;
    if (!r.read_pod(seq_count) || seq_count > 16384u || seq_count > r.remaining() / 64u) return false;
    s.sequences.resize(seq_count);
    for (auto& seq : s.sequences) {
        if (!r.read_string(seq.name) || !r.read_string(seq.activity_name) || !r.read_pod(seq.flags) ||
            !r.read_pod(seq.activity) || !r.read_pod(seq.act_weight) || !r.read_pod(seq.bb_min) ||
            !r.read_pod(seq.bb_max) || !r.read_pod(seq.group_size) || !r.read_pod(seq.param_index) ||
            !r.read_pod(seq.param_start) || !r.read_pod(seq.param_end) || !r.read_pod(seq.fade_in_time) ||
            !r.read_pod(seq.fade_out_time) || !r.read_pod(seq.cycle_pose_index) ||
            !r.read_pod_vector(seq.anim_indices, 4096u) || !r.read_pod_vector(seq.bone_weights, 1024u) ||
            !r.read_pod_vector(seq.pose_keys, 512u) || !r.read_pod_vector(seq.auto_layers, 256u) ||
            !r.read_string(seq.source_model)) {
            return false;
        }
    }

    const bool ok = r.read_pod(s.local_anim_count) && r.read_pod(s.local_seq_count) &&
                    r.read_pod(s.included_model_count) && r.read_pod(s.anim_block_count) &&
                    r.read_pod(s.section_anim_count) && r.read_pod(s.frame_anim_count);
    if (ok) {
        s.rebuild_autoplay_delta_cache();
    }
    return ok;
}

} // namespace

uint32_t hash_build_options(const SceneBuildOptions& options) noexcept {
    uint32_t h = util::k_fnv1a_32_basis;
    // Rebuild older v24 scenes whose capped normal maps lost Toksvig variance.
    constexpr uint32_t k_scene_builder_revision = 5u;
    h = util::fnv1a_32_update(h, k_scene_builder_revision);
    h = util::fnv1a_32_update(h, options.decode_textures ? 1u : 0u);
    h = util::fnv1a_32_update(h, options.initial_lightmap_atlas_size);
    h = util::fnv1a_32_update(h, options.max_lightmap_atlas_size);
    h = util::fnv1a_32_update(h, options.hide_window_imposter ? 1u : 0u);
    return h;
}

std::filesystem::path scene_cache_path_for_map(const std::filesystem::path& cache_dir, std::string_view map_name) {
    return cache_dir / (sanitize_map_cache_key(map_name) + ".slwcache");
}

std::filesystem::path enhancement_cache_path_for_map(const std::filesystem::path& cache_dir,
                                                     std::string_view map_name) {
    return cache_dir / (sanitize_map_cache_key(map_name) + ".enh.slwcache");
}

VoidResult save_scene_cache(const std::filesystem::path& cache_path, const WorldScene& scene,
                            uint64_t source_fingerprint, const SceneBuildOptions& options) {
    std::error_code ec;
    if (cache_path.has_parent_path()) {
        std::filesystem::create_directories(cache_path.parent_path(), ec);
        if (ec) {
            return make_error(ErrorCode::IoError, "Unable to create cache dir '{}': {}",
                              cache_path.parent_path().string(), ec.message());
        }
    }

    const std::filesystem::path tmp_path = cache_path.string() + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return make_error(ErrorCode::IoError, "Unable to open temp cache file: {}", tmp_path.string());
        }

        // Write placeholder header; finalized after streaming payload completes.
        CacheFileHeader hdr{};
        hdr.magic = k_scene_cache_magic;
        hdr.version = k_scene_cache_version;
        hdr.source_fingerprint = source_fingerprint;
        hdr.options_hash = hash_build_options(options);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return make_error(ErrorCode::IoError, "Failed writing cache header: {}", tmp_path.string());
        }

        StreamBinaryWriter w(ofs);

        w.write_string(scene.map_name);
        w.write_bool(scene.using_hdr);

        w.write_pod_vector(scene.vertices);
        w.write_pod_vector(scene.indices);
        w.write_pod_vector(scene.batches);
        w.write_pod_vector(scene.prop_vertices);
        w.write_pod_vector(scene.prop_indices);
        w.write_pod_vector(scene.skinned_vertices);
        w.write_pod_vector(scene.skinned_indices);
        w.write_pod_vector(scene.prop_batches);

        // Deduplicate shared AnimTrackBank instances across all skeletons before writing.
        std::vector<const formats::AnimTrackBank*> unique_banks;
        std::unordered_map<const formats::AnimTrackBank*, uint32_t> bank_to_id;
        for (const auto& sk : scene.skeletons) {
            for (const auto& tb : sk.track_banks) {
                if (tb.bank && bank_to_id.find(tb.bank.get()) == bank_to_id.end()) {
                    const uint32_t id = static_cast<uint32_t>(unique_banks.size());
                    bank_to_id.emplace(tb.bank.get(), id);
                    unique_banks.push_back(tb.bank.get());
                }
            }
        }
        const uint32_t bank_count = static_cast<uint32_t>(unique_banks.size());
        w.write_pod(bank_count);
        for (const formats::AnimTrackBank* bank : unique_banks) {
            write_track_bank(w, *bank);
        }

        const uint32_t skel_count = static_cast<uint32_t>(scene.skeletons.size());
        w.write_pod(skel_count);
        for (const auto& sk : scene.skeletons) {
            write_skeleton(w, sk, bank_to_id);
        }

        const uint32_t mat_count = static_cast<uint32_t>(scene.materials.size());
        w.write_pod(mat_count);
        for (const auto& m : scene.materials) {
            write_material(w, m);
        }

        const uint32_t tex_count = static_cast<uint32_t>(scene.textures.size());
        w.write_pod(tex_count);
        for (const auto& t : scene.textures) {
            write_texture(w, t);
        }

        w.write_pod(scene.lightmap_atlas.width);
        w.write_pod(scene.lightmap_atlas.height);
        w.write_pod(scene.lightmap_atlas.default_u);
        w.write_pod(scene.lightmap_atlas.default_v);
        w.write_pod(scene.lightmap_atlas.packed_face_count);
        w.write_pod_vector(scene.lightmap_atlas.rgba16f_data);

        w.write_string(scene.skybox_2d.sky_name);
        w.write_pod(scene.skybox_2d.face_texture_indices);
        w.write_bool(scene.skybox_2d.is_hdr);

        w.write_optional_pod(scene.skybox_3d);
        w.write_optional_pod(scene.fog_controller);
        w.write_optional_pod(scene.initial_camera);
        w.write_pod_vector(scene.cubemap_origins);
        w.write_pod_vector(scene.cubemap_probes);
        w.write_pod_vector(scene.sprites);
        w.write_optional_pod(scene.sun_light);

        const uint32_t static_light_count = static_cast<uint32_t>(scene.static_lights.size());
        w.write_pod(static_light_count);
        for (const auto& l : scene.static_lights)
            write_scene_light(w, l);

        const uint32_t dyn_light_count = static_cast<uint32_t>(scene.dynamic_lights.size());
        w.write_pod(dyn_light_count);
        for (const auto& l : scene.dynamic_lights)
            write_scene_light(w, l);

        const uint32_t cc_count = static_cast<uint32_t>(scene.color_corrections.size());
        w.write_pod(cc_count);
        for (const auto& cc : scene.color_corrections) {
            w.write_pod(cc.entity_index);
            w.write_string(cc.target_name);
            w.write_string(cc.filename);
            w.write_pod(cc.origin);
            w.write_pod(cc.min_falloff);
            w.write_pod(cc.max_falloff);
            w.write_pod(cc.max_weight);
            w.write_bool(cc.start_disabled);
        }

        const uint32_t pt_count = static_cast<uint32_t>(scene.projected_textures.size());
        w.write_pod(pt_count);
        for (const auto& pt : scene.projected_textures) {
            w.write_pod(pt.info.entity_index);
            w.write_string(pt.info.target_name);
            w.write_pod(pt.info.origin);
            w.write_pod(pt.info.angles);
            w.write_pod(pt.info.light_fov);
            w.write_pod(pt.info.near_z);
            w.write_pod(pt.info.far_z);
            w.write_pod(pt.info.linear_color);
            w.write_pod(pt.info.intensity);
            w.write_string(pt.info.texture_name);
            w.write_bool(pt.info.enable_shadows);
            w.write_bool(pt.info.starts_on);
            w.write_pod(pt.cookie_texture_idx);
        }

        const uint32_t ps_count = static_cast<uint32_t>(scene.particle_systems.size());
        w.write_pod(ps_count);
        for (const auto& ps : scene.particle_systems) {
            write_particle_system(w, ps);
        }
        w.write_pod(scene.effect_defaults);
        w.write_pod_vector(scene.effect_ambients);
        w.write_pod_vector(scene.tesla_entity_materials);

        w.write_bool(scene.has_water);
        w.write_bool(scene.has_refract);
        w.write_pod_vector(scene.color_correction_raw_lut);

        write_entity_list(w, scene.entities);
        w.write_pod_vector(scene.dynamic_entities);
        w.write_pod_vector(scene.collision.points);
        w.write_pod_vector(scene.collision.hulls);
        w.write_pod_vector(scene.collision.bodies);
        w.write_pod_vector(scene.collision.triangles);

        w.write_pod(scene.nav_graph.version);
        w.write_pod(scene.nav_graph.map_version);
        w.write_pod_vector(scene.nav_graph.nodes);
        w.write_pod_vector(scene.nav_graph.links);

        w.write_pod_vector(scene.bsp_planes);
        w.write_pod_vector(scene.bsp_nodes);
        w.write_pod_vector(scene.leaf_clusters);
        w.write_pod(scene.world_head_node);
        w.write_pod(scene.visibility.num_clusters);
        w.write_pod(scene.visibility.row_bytes);
        w.write_pod_vector(scene.visibility.pvs_bits);

        w.write_pod(scene.world_face_count);
        w.write_pod(scene.displacement_count);
        w.write_pod(scene.static_brush_entity_count);
        w.write_pod(scene.dynamic_brush_entity_count);
        w.write_pod(scene.skipped_disabled_brush_count);
        w.write_pod(scene.skipped_tool_face_count);
        w.write_pod(scene.static_prop_count);
        w.write_pod(scene.static_prop_vhv_count);
        w.write_pod(scene.dynamic_prop_count);
        w.write_pod(scene.skinned_prop_count);
        w.write_pod(scene.npc_count);
        w.write_pod(scene.bumped_lightmap_face_count);
        w.write_pod(scene.cubemap_count);
        w.write_pod(scene.water_batch_count);
        w.write_pod(scene.sprite_count);

        const bool flushed = w.flush();
        if (flushed && w.ok()) {
            hdr.flags = k_cache_flag_lz4_chunked;
            hdr.payload_size = w.compressed_written();
            hdr.uncompressed_size = w.uncompressed_written();
            hdr.payload_checksum = w.checksum();
            ofs.seekp(0, std::ios::beg);
            ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
            ofs.flush();
        }
        if (!flushed || !w.ok() || !ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            if (w.exceeded_cap()) {
                return make_error(ErrorCode::OutOfBounds, "Scene cache exceeds safety cap ({} bytes)",
                                  k_max_cache_file_bytes);
            }
            return make_error(ErrorCode::IoError, "Failed while writing cache file: {}", tmp_path.string());
        }
    }

    std::filesystem::rename(tmp_path, cache_path, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::copy_file(tmp_path, cache_path, std::filesystem::copy_options::overwrite_existing, ec2);
        std::filesystem::remove(tmp_path, ec);
        if (ec2) {
            return make_error(ErrorCode::IoError, "Failed to commit cache file '{}': {}", cache_path.string(),
                              ec2.message());
        }
    }
    return {};
}

Result<WorldScene> load_scene_cache(const std::filesystem::path& cache_path, uint64_t expected_fingerprint,
                                    const SceneBuildOptions& expected_options) {
    std::ifstream ifs(cache_path, std::ios::in | std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Cache file not found: {}", cache_path.string());
    }
    const std::streamoff total_size = ifs.tellg();
    if (total_size < static_cast<std::streamoff>(sizeof(CacheFileHeader)) ||
        static_cast<uint64_t>(total_size) > k_max_cache_file_bytes) {
        return make_error(ErrorCode::OutOfBounds, "Invalid cache file size ({})", total_size);
    }

    ifs.seekg(0, std::ios::beg);
    CacheFileHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed reading cache header");
    }

    if (hdr.magic != k_scene_cache_magic) {
        return make_error(ErrorCode::InvalidFormat, "Invalid cache magic");
    }
    if (hdr.version != k_scene_cache_version) {
        return make_error(ErrorCode::InvalidFormat, "Cache version mismatch (got {}, expected {})", hdr.version,
                          k_scene_cache_version);
    }
    if (hdr.source_fingerprint != expected_fingerprint) {
        return make_error(ErrorCode::InvalidFormat, "Cache source fingerprint mismatch");
    }
    if (hdr.options_hash != hash_build_options(expected_options)) {
        return make_error(ErrorCode::InvalidFormat, "Cache build options mismatch");
    }
    if (hdr.flags != k_cache_flag_lz4_chunked) {
        return make_error(ErrorCode::InvalidFormat, "Unsupported cache compression flags (0x{:X})", hdr.flags);
    }
    if (hdr.payload_size != static_cast<uint64_t>(total_size) - sizeof(CacheFileHeader)) {
        return make_error(ErrorCode::OutOfBounds, "Cache payload size mismatch");
    }
    if (hdr.payload_size == 0u || hdr.uncompressed_size == 0u) {
        return make_error(ErrorCode::InvalidFormat, "Empty cache payload");
    }
    if (hdr.uncompressed_size > k_max_cache_file_bytes) {
        return make_error(ErrorCode::OutOfBounds, "Cache uncompressed size ({}) exceeds safety cap",
                          hdr.uncompressed_size);
    }

    // Pass 1: Verify compressed payload checksum via 64 KiB streaming chunks (no full-file allocation).
    {
        std::vector<std::byte> chunk(k_stream_buf_bytes);
        uint64_t hash = util::k_fnv1a_64_basis;
        uint64_t rem = hdr.payload_size;
        while (rem > 0u) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk.size(), rem));
            ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(n));
            if (ifs.gcount() != static_cast<std::streamsize>(n)) {
                return make_error(ErrorCode::IoError, "Failed reading cache payload for checksum");
            }
            hash = util::fnv1a_64_update(hash, std::span<const std::byte>(chunk.data(), n));
            rem -= n;
        }
        if (hash != hdr.payload_checksum) {
            return make_error(ErrorCode::InvalidFormat, "Cache checksum mismatch (corrupted file)");
        }
    }

    // Pass 2: Stream-decompress & deserialize directly into WorldScene.
    ifs.clear();
    ifs.seekg(static_cast<std::streamoff>(sizeof(CacheFileHeader)), std::ios::beg);
    if (!ifs.good()) {
        return make_error(ErrorCode::IoError, "Failed seeking cache stream");
    }

    StreamBinaryReader r(ifs, hdr.payload_size, hdr.uncompressed_size);
    WorldScene scene{};

    if (!r.read_string(scene.map_name) || !r.read_bool(scene.using_hdr) || !r.read_pod_vector(scene.vertices) ||
        !r.read_pod_vector(scene.indices) || !r.read_pod_vector(scene.batches) ||
        !r.read_pod_vector(scene.prop_vertices) || !r.read_pod_vector(scene.prop_indices) ||
        !r.read_pod_vector(scene.skinned_vertices) || !r.read_pod_vector(scene.skinned_indices) ||
        !r.read_pod_vector(scene.prop_batches)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt geometry section in cache");
    }

    uint32_t bank_count = 0;
    if (!r.read_pod(bank_count) || bank_count > 4096u || bank_count > r.remaining() / 16u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid animation track bank count in cache");
    }
    std::vector<std::shared_ptr<const formats::AnimTrackBank>> shared_banks;
    shared_banks.reserve(bank_count);
    for (uint32_t bi = 0; bi < bank_count; ++bi) {
        auto bank = std::make_shared<formats::AnimTrackBank>();
        if (!read_track_bank(r, *bank)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt animation track bank in cache");
        }
        shared_banks.push_back(std::move(bank));
    }

    uint32_t skel_count = 0;
    if (!r.read_pod(skel_count) || skel_count > 4096u || skel_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid skeleton count in cache");
    }
    scene.skeletons.resize(skel_count);
    for (auto& sk : scene.skeletons) {
        if (!read_skeleton(r, sk, shared_banks)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt skeleton entry in cache");
        }
    }

    uint32_t mat_count = 0;
    if (!r.read_pod(mat_count) || mat_count > 65536u || mat_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid material count in cache");
    }
    scene.materials.resize(mat_count);
    for (auto& m : scene.materials) {
        if (!read_material(r, m)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt material entry in cache");
        }
    }

    uint32_t tex_count = 0;
    if (!r.read_pod(tex_count) || tex_count > 65536u || tex_count > r.remaining() / 16u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid texture count in cache");
    }
    scene.textures.resize(tex_count);
    for (auto& t : scene.textures) {
        if (!read_texture(r, t)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt texture entry in cache");
        }
    }
    for (const auto& m : scene.materials) {
        const auto idx = m.roughness_texture_idx;
        if (idx != k_invalid_index && (idx >= scene.textures.size() ||
                                       scene.textures[idx].texture.gpu_format != formats::GpuTextureFormat::R8Unorm)) {
            return make_error(ErrorCode::InvalidFormat, "Invalid roughness texture reference in cache");
        }
    }

    if (!r.read_pod(scene.lightmap_atlas.width) || !r.read_pod(scene.lightmap_atlas.height) ||
        !r.read_pod(scene.lightmap_atlas.default_u) || !r.read_pod(scene.lightmap_atlas.default_v) ||
        !r.read_pod(scene.lightmap_atlas.packed_face_count) ||
        !r.read_pod_vector(scene.lightmap_atlas.rgba16f_data, 64u * 1024u * 1024u)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt lightmap atlas in cache");
    }

    if (!r.read_string(scene.skybox_2d.sky_name) || !r.read_pod(scene.skybox_2d.face_texture_indices) ||
        !r.read_bool(scene.skybox_2d.is_hdr) || !r.read_optional_pod(scene.skybox_3d) ||
        !r.read_optional_pod(scene.fog_controller) || !r.read_optional_pod(scene.initial_camera) ||
        !r.read_pod_vector(scene.cubemap_origins) || !r.read_pod_vector(scene.cubemap_probes, 65535u) ||
        !r.read_pod_vector(scene.sprites) || !r.read_optional_pod(scene.sun_light)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt atmosphere/skybox section in cache");
    }

    uint32_t static_light_count = 0;
    if (!r.read_pod(static_light_count) || static_light_count > 65536u || static_light_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid static light count in cache");
    }
    scene.static_lights.resize(static_light_count);
    for (auto& l : scene.static_lights) {
        if (!read_scene_light(r, l)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt static light in cache");
        }
    }

    uint32_t dyn_light_count = 0;
    if (!r.read_pod(dyn_light_count) || dyn_light_count > 65536u || dyn_light_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid dynamic light count in cache");
    }
    scene.dynamic_lights.resize(dyn_light_count);
    for (auto& l : scene.dynamic_lights) {
        if (!read_scene_light(r, l)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt dynamic light in cache");
        }
    }

    uint32_t cc_count = 0;
    if (!r.read_pod(cc_count) || cc_count > 1024u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid color_correction count in cache");
    }
    scene.color_corrections.resize(cc_count);
    for (auto& cc : scene.color_corrections) {
        if (!r.read_pod(cc.entity_index) || !r.read_string(cc.target_name) || !r.read_string(cc.filename) ||
            !r.read_pod(cc.origin) || !r.read_pod(cc.min_falloff) || !r.read_pod(cc.max_falloff) ||
            !r.read_pod(cc.max_weight) || !r.read_bool(cc.start_disabled)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt color_correction in cache");
        }
    }

    uint32_t pt_count = 0;
    if (!r.read_pod(pt_count) || pt_count > 1024u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid projected_texture count in cache");
    }
    scene.projected_textures.resize(pt_count);
    for (auto& pt : scene.projected_textures) {
        if (!r.read_pod(pt.info.entity_index) || !r.read_string(pt.info.target_name) || !r.read_pod(pt.info.origin) ||
            !r.read_pod(pt.info.angles) || !r.read_pod(pt.info.light_fov) || !r.read_pod(pt.info.near_z) ||
            !r.read_pod(pt.info.far_z) || !r.read_pod(pt.info.linear_color) || !r.read_pod(pt.info.intensity) ||
            !r.read_string(pt.info.texture_name) || !r.read_bool(pt.info.enable_shadows) ||
            !r.read_bool(pt.info.starts_on) || !r.read_pod(pt.cookie_texture_idx)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt projected_texture in cache");
        }
    }

    uint32_t ps_count = 0;
    if (!r.read_pod(ps_count) || ps_count > 4096u || ps_count > r.remaining() / 32u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid particle_system count in cache");
    }
    scene.particle_systems.resize(ps_count);
    for (auto& ps : scene.particle_systems) {
        if (!read_particle_system(r, ps)) {
            return make_error(ErrorCode::InvalidFormat, "Corrupt particle_system in cache");
        }
    }
    if (!r.read_pod(scene.effect_defaults) || !r.read_pod_vector(scene.effect_ambients, 65536u) ||
        !r.read_pod_vector(scene.tesla_entity_materials, 65536u)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt effect metadata in cache");
    }
    for (auto& amb : scene.effect_ambients) {
        amb.ambient_rgb = glm::clamp(sanitize_vec3(amb.ambient_rgb, glm::vec3(0.5f)), glm::vec3(0.08f),
                                     glm::vec3(2.0f));
    }

    if (!r.read_bool(scene.has_water) || !r.read_bool(scene.has_refract) ||
        !r.read_pod_vector(scene.color_correction_raw_lut, 32u * 32u * 32u * 3u) ||
        !read_entity_list(r, scene.entities) ||
        !r.read_pod_vector(scene.dynamic_entities) || !r.read_pod_vector(scene.collision.points, 4000000u) ||
        !r.read_pod_vector(scene.collision.hulls, 1000000u) || !r.read_pod_vector(scene.collision.bodies, 65536u) ||
        !r.read_pod_vector(scene.collision.triangles, 12000000u) || !r.read_pod(scene.nav_graph.version) ||
        !r.read_pod(scene.nav_graph.map_version) ||
        !r.read_pod_vector(scene.nav_graph.nodes, formats::k_max_ain_nodes) ||
        !r.read_pod_vector(scene.nav_graph.links, formats::k_max_ain_links) || !r.read_pod_vector(scene.bsp_planes) ||
        !r.read_pod_vector(scene.bsp_nodes) || !r.read_pod_vector(scene.leaf_clusters) ||
        !r.read_pod(scene.world_head_node) || !r.read_pod(scene.visibility.num_clusters) ||
        !r.read_pod(scene.visibility.row_bytes) || !r.read_pod_vector(scene.visibility.pvs_bits, 64u * 1024u * 1024u)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt entity/visibility section in cache");
    }

    if (scene.collision.triangles.size() % 3 != 0)
        return make_error(ErrorCode::InvalidFormat, "Incomplete physics triangle in cache");
    for (const auto& hull : scene.collision.hulls) {
        if (hull.count < 4 || !util::has_range(scene.collision.points.size(), hull.first, hull.count))
            return make_error(ErrorCode::InvalidFormat, "Invalid physics hull in cache");
    }
    for (const auto& body : scene.collision.bodies) {
        if ((body.entity_id != k_invalid_index && body.entity_id >= scene.entities.entities.size()) ||
            !util::has_range(scene.collision.hulls.size(), body.solid.first, body.solid.count))
            return make_error(ErrorCode::InvalidFormat, "Invalid physics body in cache");
    }

    if (!r.read_pod(scene.world_face_count) || !r.read_pod(scene.displacement_count) ||
        !r.read_pod(scene.static_brush_entity_count) || !r.read_pod(scene.dynamic_brush_entity_count) ||
        !r.read_pod(scene.skipped_disabled_brush_count) || !r.read_pod(scene.skipped_tool_face_count) ||
        !r.read_pod(scene.static_prop_count) || !r.read_pod(scene.static_prop_vhv_count) ||
        !r.read_pod(scene.dynamic_prop_count) || !r.read_pod(scene.skinned_prop_count) ||
        !r.read_pod(scene.npc_count) || !r.read_pod(scene.bumped_lightmap_face_count) ||
        !r.read_pod(scene.cubemap_count) || !r.read_pod(scene.water_batch_count) || !r.read_pod(scene.sprite_count)) {
        return make_error(ErrorCode::InvalidFormat, "Corrupt stats section in cache");
    }

    if (!r.at_end()) {
        return make_error(ErrorCode::InvalidFormat, "Unexpected trailing bytes in cache");
    }

    if (expected_options.solid_world_bvh) build_solid_world_bvh(scene, *expected_options.solid_world_bvh);
    return scene;
}

Result<WorldScene> load_world_scene_cached(vfs::FileSystem& vfs, std::string_view map_name_or_path,
                                           const std::filesystem::path& cache_dir, const SceneBuildOptions& options,
                                           SceneCacheStats* out_stats, std::string_view cache_key, bool write_on_miss) {
    if (out_stats) *out_stats = SceneCacheStats{};

    const std::string virtual_path = util::normalize_map_virtual_path(map_name_or_path);
    const uint64_t fingerprint = vfs.compute_mount_fingerprint(virtual_path);
    if (out_stats) out_stats->source_fingerprint = fingerprint;

    const std::string_view effective_key = cache_key.empty() ? map_name_or_path : cache_key;
    const std::filesystem::path cache_path = scene_cache_path_for_map(cache_dir, effective_key);

    if (!cache_dir.empty()) {
        auto cached = load_scene_cache(cache_path, fingerprint, options);
        if (cached) {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(cache_path, ec);
            if (out_stats) {
                out_stats->cache_hit = true;
                out_stats->cache_bytes = ec ? 0u : static_cast<uint64_t>(sz);
            }
            log::info("Scene cache HIT for '{}' ({:.1f} MB)", cached->map_name,
                      static_cast<double>(ec ? 0u : sz) / (1024.0 * 1024.0));
            return cached;
        }
        log::info("Scene cache MISS for '{}' ({}); building from BSP", map_name_or_path, cached.error().message);
    }

    auto built = load_world_scene_from_vfs(vfs, map_name_or_path, options);
    if (!built) {
        return built;
    }

    if (write_on_miss && !cache_dir.empty()) {
        if (auto save_res = save_scene_cache(cache_path, *built, fingerprint, options); !save_res) {
            log::warn("Failed to save scene cache '{}': {}", cache_path.string(), save_res.error().message);
        } else {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(cache_path, ec);
            if (out_stats) out_stats->cache_bytes = ec ? 0u : static_cast<uint64_t>(sz);
            log::info("Saved scene cache '{}' ({:.1f} MB)", cache_path.string(),
                      static_cast<double>(ec ? 0u : sz) / (1024.0 * 1024.0));
        }
    }

    return built;
}

Result<uint32_t> clear_disk_cache(const std::filesystem::path& cache_dir) {
    if (cache_dir.empty()) return 0u;
    std::error_code ec;
    if (!std::filesystem::is_directory(cache_dir, ec)) {
        return 0u;
    }
    uint32_t removed = 0;
    for (std::filesystem::directory_iterator it(cache_dir, ec), end; it != end && !ec; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string ext = it->path().extension().string();
        const std::string name = it->path().filename().string();
        if (ext == ".slwcache" || ext == ".tmp" || name == "vk_pipeline_cache.bin") {
            std::error_code rm_ec;
            if (std::filesystem::remove(it->path(), rm_ec) && !rm_ec) {
                ++removed;
            }
        }
    }
    return removed;
}

} // namespace slw::scene
