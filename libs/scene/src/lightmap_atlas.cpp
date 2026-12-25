#include "slw/scene/lightmap_atlas.hpp"
#include "slw/core/simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace slw::scene {

uint16_t float_to_half(float value) noexcept {
    if (!std::isfinite(value)) {
        return std::isnan(value) ? 0x0000u : (value < 0.0f ? 0xFBFFu : 0x7BFFu);
    }

    // Clamp to finite IEEE-754 binary16 range [-65504, 65504]
    value = std::clamp(value, -65504.0f, 65504.0f);

    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_mant = mant >> shift;
        // Round to nearest
        if ((mant >> (shift - 1u)) & 1u) {
            half_mant += 1u;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }

    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }

    uint32_t half_mant = mant >> 13u;
    if ((mant & 0x00001000u) != 0u) {
        half_mant += 1u;
        if (half_mant == 0x0400u) {
            half_mant = 0;
            const int32_t next_exp = exp + 1;
            if (next_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(next_exp) << 10u));
        }
    }

    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | half_mant);
}

// Precomputed table mapping int8 exponent [-128..127] -> ldexp(1.0f / 255.0f, exp)
const std::array<float, 256>& get_exp_scale_table() noexcept {
    static const std::array<float, 256> k_table = []() noexcept {
        std::array<float, 256> t{};
        for (int e = -128; e <= 127; ++e) {
            t[static_cast<size_t>(e + 128)] = std::ldexp(1.0f / 255.0f, e);
        }
        return t;
    }();
    return k_table;
}

void convert_rgb_exp32_block_scalar(std::span<const formats::ColorRGBExp32> src, uint16_t* dst_rgba16f,
                                    size_t count) noexcept {

    const auto& exp_table = get_exp_scale_table();
    const uint16_t one_half = float_to_half(1.0f);
    for (size_t i = 0; i < count; ++i) {
        const auto& c = src[i];
        const float scale = exp_table[static_cast<size_t>(static_cast<int>(c.exponent) + 128)];
        dst_rgba16f[i * 4u + 0u] = float_to_half(static_cast<float>(c.r) * scale);
        dst_rgba16f[i * 4u + 1u] = float_to_half(static_cast<float>(c.g) * scale);
        dst_rgba16f[i * 4u + 2u] = float_to_half(static_cast<float>(c.b) * scale);
        dst_rgba16f[i * 4u + 3u] = one_half;
    }
}

#if SLW_ARCH_X86_64
SLW_SIMD_TARGET("avx,f16c")
void convert_rgb_exp32_block_f16c(std::span<const formats::ColorRGBExp32> src, uint16_t* dst_rgba16f,
                                  size_t count) noexcept {

    const auto& exp_table = get_exp_scale_table();
    const __m256 v_max_half8 = _mm256_set1_ps(65504.0f);
    const __m256 v_zero8 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 1u < count; i += 2u) {
        const auto& c0 = src[i + 0u];
        const auto& c1 = src[i + 1u];
        const float s0 = exp_table[static_cast<size_t>(static_cast<int>(c0.exponent) + 128)];
        const float s1 = exp_table[static_cast<size_t>(static_cast<int>(c1.exponent) + 128)];

        __m256 v = _mm256_setr_ps(static_cast<float>(c0.r) * s0, static_cast<float>(c0.g) * s0,
                                  static_cast<float>(c0.b) * s0, 1.0f, static_cast<float>(c1.r) * s1,
                                  static_cast<float>(c1.g) * s1, static_cast<float>(c1.b) * s1, 1.0f);
        v = _mm256_min_ps(_mm256_max_ps(v, v_zero8), v_max_half8);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgba16f + i * 4u), h);
    }
    if (i < count) {
        const auto& c0 = src[i];
        const float s0 = exp_table[static_cast<size_t>(static_cast<int>(c0.exponent) + 128)];
        __m128 v = _mm_setr_ps(static_cast<float>(c0.r) * s0, static_cast<float>(c0.g) * s0,
                               static_cast<float>(c0.b) * s0, 1.0f);
        v = _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), _mm_set1_ps(65504.0f));
        const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_rgba16f + i * 4u), h);
    }
}
#endif

void convert_rgb_exp32_block(std::span<const formats::ColorRGBExp32> src, uint16_t* dst_rgba16f,
                             size_t count) noexcept {
    count = std::min(count, src.size());
#if SLW_ARCH_X86_64
    if (simd::get_cpu_features().f16c) {
        convert_rgb_exp32_block_f16c(src, dst_rgba16f, count);
        return;
    }
#endif
    convert_rgb_exp32_block_scalar(src, dst_rgba16f, count);
}

float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            f_bits = sign;
        } else {
            // Subnormal
            float f = std::ldexp(static_cast<float>(mant), -24);
            return (sign != 0u) ? -f : f;
        }
    } else if (exp == 31) {
        f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        f_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }

    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

LightmapAtlasPacker::LightmapAtlasPacker(uint32_t initial_dimension, uint32_t max_dimension)
    : m_width(std::max(initial_dimension, 64u)), m_height(std::max(initial_dimension, 64u)),
      m_max_dimension(std::max(max_dimension, m_width)) {
    // Reserve a 3x3 padded block at (0, 0) for the 1x1 default white lightmap texel at (1, 1).
    m_cursor_x = 3;
    m_cursor_y = 0;
    m_shelf_height = 3;
}

bool LightmapAtlasPacker::try_place(uint32_t padded_w, uint32_t padded_h, uint32_t& out_padded_x,
                                    uint32_t& out_padded_y) noexcept {

    if (padded_w > m_width || padded_h > m_height) {
        return false;
    }

    if (m_cursor_x + padded_w <= m_width && m_cursor_y + padded_h <= m_height) {
        out_padded_x = m_cursor_x;
        out_padded_y = m_cursor_y;
        m_cursor_x += padded_w;
        m_shelf_height = std::max(m_shelf_height, padded_h);
        return true;
    }

    // Start new shelf
    const uint32_t next_y = m_cursor_y + m_shelf_height;
    if (next_y + padded_h <= m_height) {
        out_padded_x = 0;
        out_padded_y = next_y;
        m_cursor_x = padded_w;
        m_cursor_y = next_y;
        m_shelf_height = padded_h;
        return true;
    }

    return false;
}

bool LightmapAtlasPacker::repack_with_larger_size() {
    uint32_t next_w = m_width;
    uint32_t next_h = m_height;
    const bool can_grow_w = (next_w * 2u <= m_max_dimension);
    const bool can_grow_h = (next_h * 2u <= m_max_dimension);
    if (!can_grow_w && !can_grow_h) {
        return false;
    }
    if (can_grow_w && (!can_grow_h || next_w <= next_h)) {
        next_w *= 2u;
    } else {
        next_h *= 2u;
    }

    // Atomically compute new placements into temporaries; commit only if all entries fit.
    uint32_t temp_cursor_x = 3;
    uint32_t temp_cursor_y = 0;
    uint32_t temp_shelf_h = 3;
    std::vector<std::pair<uint32_t, uint32_t>> placed;
    placed.reserve(m_entries.size());

    for (const auto& entry : m_entries) {
        const uint32_t padded_w = entry.block_count * (entry.w + 2u);
        const uint32_t padded_h = entry.h + 2u;
        if (padded_w > next_w || padded_h > next_h) {
            return false;
        }
        uint32_t px = 0, py = 0;
        if (temp_cursor_x + padded_w <= next_w && temp_cursor_y + padded_h <= next_h) {
            px = temp_cursor_x;
            py = temp_cursor_y;
            temp_cursor_x += padded_w;
            temp_shelf_h = std::max(temp_shelf_h, padded_h);
        } else {
            const uint32_t next_y = temp_cursor_y + temp_shelf_h;
            if (next_y + padded_h > next_h) {
                return false;
            }
            px = 0;
            py = next_y;
            temp_cursor_x = padded_w;
            temp_cursor_y = next_y;
            temp_shelf_h = padded_h;
        }
        placed.emplace_back(px + 1u, py + 1u);
    }

    m_width = next_w;
    m_height = next_h;
    m_cursor_x = temp_cursor_x;
    m_cursor_y = temp_cursor_y;
    m_shelf_height = temp_shelf_h;
    for (size_t i = 0; i < m_entries.size(); ++i) {
        m_entries[i].x = placed[i].first;
        m_entries[i].y = placed[i].second;
    }
    return true;
}

Result<uint32_t> LightmapAtlasPacker::add_lightmap(uint32_t w, uint32_t h,
                                                   std::span<const formats::ColorRGBExp32> flat_samples) {

    if (w == 0 || h == 0) {
        return make_error(ErrorCode::InvalidFormat, "Lightmap dimensions cannot be 0 ({}x{})", w, h);
    }
    const size_t expected_samples = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (flat_samples.size() < expected_samples) {
        return make_error(ErrorCode::OutOfBounds, "Lightmap sample count {} smaller than {}x{}", flat_samples.size(), w,
                          h);
    }

    const uint32_t padded_w = w + 2u;
    const uint32_t padded_h = h + 2u;
    uint32_t px = 0, py = 0;

    while (!try_place(padded_w, padded_h, px, py)) {
        if (!repack_with_larger_size()) {
            return make_error(ErrorCode::OutOfBounds, "Lightmap atlas exceeded maximum dimension ({}x{})",
                              m_max_dimension, m_max_dimension);
        }
    }

    PendingEntry entry{};
    entry.x = px + 1u;
    entry.y = py + 1u;
    entry.w = w;
    entry.h = h;
    entry.block_count = 1u;
    entry.rgba16f.resize(expected_samples * 4u);
    convert_rgb_exp32_block(flat_samples, entry.rgba16f.data(), expected_samples);

    const uint32_t idx = static_cast<uint32_t>(m_entries.size());
    m_entries.push_back(std::move(entry));
    return idx;
}

Result<uint32_t> LightmapAtlasPacker::add_bumped_lightmap(uint32_t w, uint32_t h,
                                                          std::span<const formats::ColorRGBExp32> flat_samples,
                                                          std::span<const formats::ColorRGBExp32> bump1_samples,
                                                          std::span<const formats::ColorRGBExp32> bump2_samples,
                                                          std::span<const formats::ColorRGBExp32> bump3_samples) {

    if (w == 0 || h == 0) {
        return make_error(ErrorCode::InvalidFormat, "Bumped lightmap dimensions cannot be 0 ({}x{})", w, h);
    }
    const size_t block_samples = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (flat_samples.size() < block_samples || bump1_samples.size() < block_samples ||
        bump2_samples.size() < block_samples || bump3_samples.size() < block_samples) {
        return make_error(ErrorCode::OutOfBounds, "Bumped lightmap block smaller than {}x{}", w, h);
    }

    const uint32_t padded_w = 4u * (w + 2u);
    const uint32_t padded_h = h + 2u;
    uint32_t px = 0, py = 0;

    while (!try_place(padded_w, padded_h, px, py)) {
        if (!repack_with_larger_size()) {
            return make_error(ErrorCode::OutOfBounds, "Lightmap atlas exceeded maximum dimension ({}x{})",
                              m_max_dimension, m_max_dimension);
        }
    }

    PendingEntry entry{};
    entry.x = px + 1u;
    entry.y = py + 1u;
    entry.w = w;
    entry.h = h;
    entry.block_count = 4u;
    entry.rgba16f.resize(4u * block_samples * 4u);

    const std::span<const formats::ColorRGBExp32> blocks[4] = { flat_samples, bump1_samples, bump2_samples,
                                                                bump3_samples };
    for (size_t b = 0; b < 4u; ++b) {
        const size_t dst_base = b * block_samples * 4u;
        convert_rgb_exp32_block(blocks[b], entry.rgba16f.data() + dst_base, block_samples);
    }

    const uint32_t idx = static_cast<uint32_t>(m_entries.size());
    m_entries.push_back(std::move(entry));
    return idx;
}

LightmapRect LightmapAtlasPacker::final_rect(uint32_t entry_index) const noexcept {
    if (entry_index >= m_entries.size()) return LightmapRect{};
    const auto& e = m_entries[entry_index];
    return LightmapRect{ e.x, e.y, e.w, e.h };
}

void LightmapAtlasPacker::init_atlas_buffer(LightmapAtlas& atlas, uint32_t width, uint32_t height,
                                            uint32_t packed_face_count) {
    atlas = LightmapAtlas{};
    atlas.width = width;
    atlas.height = height;
    atlas.packed_face_count = packed_face_count;
    atlas.rgba16f_data.assign(static_cast<size_t>(width) * static_cast<size_t>(height) * 4u, 0u);

    // Fill reserved 3x3 block at (0..2, 0..2) with linear 1.0 white for unlit fallback texel at (1, 1).
    const uint16_t one_half = float_to_half(1.0f);
    for (uint32_t y = 0; y < 3u; ++y) {
        for (uint32_t x = 0; x < 3u; ++x) {
            const size_t dst = (static_cast<size_t>(y) * width + x) * 4u;
            atlas.rgba16f_data[dst + 0u] = one_half;
            atlas.rgba16f_data[dst + 1u] = one_half;
            atlas.rgba16f_data[dst + 2u] = one_half;
            atlas.rgba16f_data[dst + 3u] = one_half;
        }
    }
    atlas.default_u = 1.5f / static_cast<float>(width);
    atlas.default_v = 1.5f / static_cast<float>(height);
}

void LightmapAtlasPacker::blit_entry_to_atlas(LightmapAtlas& atlas, const PendingEntry& entry) noexcept {
    const size_t block_elems = static_cast<size_t>(entry.w) * static_cast<size_t>(entry.h) * 4u;
    const uint32_t block_stride = entry.w + 2u;

    for (uint32_t b = 0; b < entry.block_count; ++b) {
        const uint32_t origin_x = entry.x + b * block_stride;
        const size_t src_base = static_cast<size_t>(b) * block_elems;

        for (int32_t dy = -1; dy <= static_cast<int32_t>(entry.h); ++dy) {
            const uint32_t sy = static_cast<uint32_t>(std::clamp(dy, 0, static_cast<int32_t>(entry.h) - 1));
            const uint32_t dst_y = static_cast<uint32_t>(static_cast<int32_t>(entry.y) + dy);
            for (int32_t dx = -1; dx <= static_cast<int32_t>(entry.w); ++dx) {
                const uint32_t sx = static_cast<uint32_t>(std::clamp(dx, 0, static_cast<int32_t>(entry.w) - 1));
                const uint32_t dst_x = static_cast<uint32_t>(static_cast<int32_t>(origin_x) + dx);
                const uint16_t* px = &entry.rgba16f[src_base + (static_cast<size_t>(sy) * entry.w + sx) * 4u];
                const size_t dst = (static_cast<size_t>(dst_y) * atlas.width + dst_x) * 4u;
                atlas.rgba16f_data[dst + 0u] = px[0];
                atlas.rgba16f_data[dst + 1u] = px[1];
                atlas.rgba16f_data[dst + 2u] = px[2];
                atlas.rgba16f_data[dst + 3u] = px[3];
            }
        }
    }
}

LightmapAtlas LightmapAtlasPacker::finalize() const {
    LightmapAtlas atlas{};
    init_atlas_buffer(atlas, m_width, m_height, static_cast<uint32_t>(m_entries.size()));

    // Copy each entry (1 block for flat, 4 side-by-side blocks for bumped RNM) + 1-texel clamped borders.
    for (const auto& e : m_entries) {
        blit_entry_to_atlas(atlas, e);
    }

    return atlas;
}

LightmapAtlas LightmapAtlasPacker::finalize_and_release_pixels() {
    LightmapAtlas atlas{};
    init_atlas_buffer(atlas, m_width, m_height, static_cast<uint32_t>(m_entries.size()));

    for (auto& e : m_entries) {
        if (e.rgba16f.empty()) continue;
        blit_entry_to_atlas(atlas, e);
        std::vector<uint16_t>().swap(e.rgba16f);
    }

    return atlas;
}

} // namespace slw::scene
