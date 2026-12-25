#include "slw/scene/lightmap_atlas.hpp"
#include "slw/core/simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace slw::scene {

uint16_t FloatToHalf(float value) noexcept {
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
        uint32_t halfMant = mant >> shift;
        // Round to nearest
        if ((mant >> (shift - 1u)) & 1u) {
            halfMant += 1u;
        }
        return static_cast<uint16_t>(sign | halfMant);
    }

    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }

    uint32_t halfMant = mant >> 13u;
    if ((mant & 0x00001000u) != 0u) {
        halfMant += 1u;
        if (halfMant == 0x0400u) {
            halfMant = 0;
            const int32_t nextExp = exp + 1;
            if (nextExp >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(nextExp) << 10u));
        }
    }

    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | halfMant);
}

// Precomputed table mapping int8 exponent [-128..127] -> ldexp(1.0f / 255.0f, exp)
const std::array<float, 256>& GetExpScaleTable() noexcept {
    static const std::array<float, 256> kTable = []() noexcept {
        std::array<float, 256> t{};
        for (int e = -128; e <= 127; ++e) {
            t[static_cast<size_t>(e + 128)] = std::ldexp(1.0f / 255.0f, e);
        }
        return t;
    }();
    return kTable;
}

void ConvertRgbExp32BlockScalar(
    std::span<const formats::ColorRGBExp32> src,
    uint16_t* dstRgba16f,
    size_t count) noexcept {

    const auto& expTable = GetExpScaleTable();
    const uint16_t oneHalf = FloatToHalf(1.0f);
    for (size_t i = 0; i < count; ++i) {
        const auto& c = src[i];
        const float scale = expTable[static_cast<size_t>(static_cast<int>(c.exponent) + 128)];
        dstRgba16f[i * 4u + 0u] = FloatToHalf(static_cast<float>(c.r) * scale);
        dstRgba16f[i * 4u + 1u] = FloatToHalf(static_cast<float>(c.g) * scale);
        dstRgba16f[i * 4u + 2u] = FloatToHalf(static_cast<float>(c.b) * scale);
        dstRgba16f[i * 4u + 3u] = oneHalf;
    }
}

#if SLW_ARCH_X86_64
SLW_SIMD_TARGET("avx,f16c")
void ConvertRgbExp32BlockF16c(
    std::span<const formats::ColorRGBExp32> src,
    uint16_t* dstRgba16f,
    size_t count) noexcept {

    const auto& expTable = GetExpScaleTable();
    const __m256 vMaxHalf8 = _mm256_set1_ps(65504.0f);
    const __m256 vZero8 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 1u < count; i += 2u) {
        const auto& c0 = src[i + 0u];
        const auto& c1 = src[i + 1u];
        const float s0 = expTable[static_cast<size_t>(static_cast<int>(c0.exponent) + 128)];
        const float s1 = expTable[static_cast<size_t>(static_cast<int>(c1.exponent) + 128)];

        __m256 v = _mm256_setr_ps(
            static_cast<float>(c0.r) * s0,
            static_cast<float>(c0.g) * s0,
            static_cast<float>(c0.b) * s0,
            1.0f,
            static_cast<float>(c1.r) * s1,
            static_cast<float>(c1.g) * s1,
            static_cast<float>(c1.b) * s1,
            1.0f);
        v = _mm256_min_ps(_mm256_max_ps(v, vZero8), vMaxHalf8);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dstRgba16f + i * 4u), h);
    }
    if (i < count) {
        const auto& c0 = src[i];
        const float s0 = expTable[static_cast<size_t>(static_cast<int>(c0.exponent) + 128)];
        __m128 v = _mm_setr_ps(
            static_cast<float>(c0.r) * s0,
            static_cast<float>(c0.g) * s0,
            static_cast<float>(c0.b) * s0,
            1.0f);
        v = _mm_min_ps(_mm_max_ps(v, _mm_setzero_ps()), _mm_set1_ps(65504.0f));
        const __m128i h = _mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dstRgba16f + i * 4u), h);
    }
}
#endif

void ConvertRgbExp32Block(
    std::span<const formats::ColorRGBExp32> src,
    uint16_t* dstRgba16f,
    size_t count) noexcept {
    count = std::min(count, src.size());
#if SLW_ARCH_X86_64
    if (simd::GetCpuFeatures().f16c) {
        ConvertRgbExp32BlockF16c(src, dstRgba16f, count);
        return;
    }
#endif
    ConvertRgbExp32BlockScalar(src, dstRgba16f, count);
}

float HalfToFloat(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t fBits = 0;
    if (exp == 0) {
        if (mant == 0) {
            fBits = sign;
        } else {
            // Subnormal
            float f = std::ldexp(static_cast<float>(mant), -24);
            return (sign != 0u) ? -f : f;
        }
    } else if (exp == 31) {
        fBits = sign | 0x7F800000u | (mant << 13u);
    } else {
        fBits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }

    float out = 0.0f;
    std::memcpy(&out, &fBits, sizeof(out));
    return out;
}

LightmapAtlasPacker::LightmapAtlasPacker(uint32_t initialDimension, uint32_t maxDimension)
    : m_width(std::max(initialDimension, 64u)),
      m_height(std::max(initialDimension, 64u)),
      m_maxDimension(std::max(maxDimension, m_width)) {
    // Reserve a 3x3 padded block at (0, 0) for the 1x1 default white lightmap texel at (1, 1).
    m_cursorX = 3;
    m_cursorY = 0;
    m_shelfHeight = 3;
}

bool LightmapAtlasPacker::TryPlace(
    uint32_t paddedW,
    uint32_t paddedH,
    uint32_t& outPaddedX,
    uint32_t& outPaddedY) noexcept {

    if (paddedW > m_width || paddedH > m_height) {
        return false;
    }

    if (m_cursorX + paddedW <= m_width && m_cursorY + paddedH <= m_height) {
        outPaddedX = m_cursorX;
        outPaddedY = m_cursorY;
        m_cursorX += paddedW;
        m_shelfHeight = std::max(m_shelfHeight, paddedH);
        return true;
    }

    // Start new shelf
    const uint32_t nextY = m_cursorY + m_shelfHeight;
    if (nextY + paddedH <= m_height) {
        outPaddedX = 0;
        outPaddedY = nextY;
        m_cursorX = paddedW;
        m_cursorY = nextY;
        m_shelfHeight = paddedH;
        return true;
    }

    return false;
}

bool LightmapAtlasPacker::RepackWithLargerSize() {
    uint32_t nextW = m_width;
    uint32_t nextH = m_height;
    const bool canGrowW = (nextW * 2u <= m_maxDimension);
    const bool canGrowH = (nextH * 2u <= m_maxDimension);
    if (!canGrowW && !canGrowH) {
        return false;
    }
    if (canGrowW && (!canGrowH || nextW <= nextH)) {
        nextW *= 2u;
    } else {
        nextH *= 2u;
    }

    // Atomically compute new placements into temporaries; commit only if all entries fit.
    uint32_t tempCursorX = 3;
    uint32_t tempCursorY = 0;
    uint32_t tempShelfH = 3;
    std::vector<std::pair<uint32_t, uint32_t>> placed;
    placed.reserve(m_entries.size());

    for (const auto& entry : m_entries) {
        const uint32_t paddedW = entry.blockCount * (entry.w + 2u);
        const uint32_t paddedH = entry.h + 2u;
        if (paddedW > nextW || paddedH > nextH) {
            return false;
        }
        uint32_t px = 0, py = 0;
        if (tempCursorX + paddedW <= nextW && tempCursorY + paddedH <= nextH) {
            px = tempCursorX;
            py = tempCursorY;
            tempCursorX += paddedW;
            tempShelfH = std::max(tempShelfH, paddedH);
        } else {
            const uint32_t nextY = tempCursorY + tempShelfH;
            if (nextY + paddedH > nextH) {
                return false;
            }
            px = 0;
            py = nextY;
            tempCursorX = paddedW;
            tempCursorY = nextY;
            tempShelfH = paddedH;
        }
        placed.emplace_back(px + 1u, py + 1u);
    }

    m_width = nextW;
    m_height = nextH;
    m_cursorX = tempCursorX;
    m_cursorY = tempCursorY;
    m_shelfHeight = tempShelfH;
    for (size_t i = 0; i < m_entries.size(); ++i) {
        m_entries[i].x = placed[i].first;
        m_entries[i].y = placed[i].second;
    }
    return true;
}

Result<uint32_t> LightmapAtlasPacker::AddLightmap(
    uint32_t w,
    uint32_t h,
    std::span<const formats::ColorRGBExp32> flatSamples) {

    if (w == 0 || h == 0) {
        return MakeError(ErrorCode::InvalidFormat, "Lightmap dimensions cannot be 0 ({}x{})", w, h);
    }
    const size_t expectedSamples = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (flatSamples.size() < expectedSamples) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "Lightmap sample count {} smaller than {}x{}",
            flatSamples.size(),
            w,
            h);
    }

    const uint32_t paddedW = w + 2u;
    const uint32_t paddedH = h + 2u;
    uint32_t px = 0, py = 0;

    while (!TryPlace(paddedW, paddedH, px, py)) {
        if (!RepackWithLargerSize()) {
            return MakeError(
                ErrorCode::OutOfBounds,
                "Lightmap atlas exceeded maximum dimension ({}x{})",
                m_maxDimension,
                m_maxDimension);
        }
    }

    PendingEntry entry{};
    entry.x = px + 1u;
    entry.y = py + 1u;
    entry.w = w;
    entry.h = h;
    entry.blockCount = 1u;
    entry.rgba16f.resize(expectedSamples * 4u);
    ConvertRgbExp32Block(flatSamples, entry.rgba16f.data(), expectedSamples);

    const uint32_t idx = static_cast<uint32_t>(m_entries.size());
    m_entries.push_back(std::move(entry));
    return idx;
}

Result<uint32_t> LightmapAtlasPacker::AddBumpedLightmap(
    uint32_t w,
    uint32_t h,
    std::span<const formats::ColorRGBExp32> flatSamples,
    std::span<const formats::ColorRGBExp32> bump1Samples,
    std::span<const formats::ColorRGBExp32> bump2Samples,
    std::span<const formats::ColorRGBExp32> bump3Samples) {

    if (w == 0 || h == 0) {
        return MakeError(ErrorCode::InvalidFormat, "Bumped lightmap dimensions cannot be 0 ({}x{})", w, h);
    }
    const size_t blockSamples = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (flatSamples.size() < blockSamples || bump1Samples.size() < blockSamples ||
        bump2Samples.size() < blockSamples || bump3Samples.size() < blockSamples) {
        return MakeError(ErrorCode::OutOfBounds, "Bumped lightmap block smaller than {}x{}", w, h);
    }

    const uint32_t paddedW = 4u * (w + 2u);
    const uint32_t paddedH = h + 2u;
    uint32_t px = 0, py = 0;

    while (!TryPlace(paddedW, paddedH, px, py)) {
        if (!RepackWithLargerSize()) {
            return MakeError(
                ErrorCode::OutOfBounds,
                "Lightmap atlas exceeded maximum dimension ({}x{})",
                m_maxDimension,
                m_maxDimension);
        }
    }

    PendingEntry entry{};
    entry.x = px + 1u;
    entry.y = py + 1u;
    entry.w = w;
    entry.h = h;
    entry.blockCount = 4u;
    entry.rgba16f.resize(4u * blockSamples * 4u);

    const std::span<const formats::ColorRGBExp32> blocks[4] = {
        flatSamples, bump1Samples, bump2Samples, bump3Samples
    };
    for (size_t b = 0; b < 4u; ++b) {
        const size_t dstBase = b * blockSamples * 4u;
        ConvertRgbExp32Block(blocks[b], entry.rgba16f.data() + dstBase, blockSamples);
    }

    const uint32_t idx = static_cast<uint32_t>(m_entries.size());
    m_entries.push_back(std::move(entry));
    return idx;
}

LightmapRect LightmapAtlasPacker::FinalRect(uint32_t entryIndex) const noexcept {
    if (entryIndex >= m_entries.size()) return LightmapRect{};
    const auto& e = m_entries[entryIndex];
    return LightmapRect{ e.x, e.y, e.w, e.h };
}

LightmapAtlas LightmapAtlasPacker::Finalize() const {
    LightmapAtlas atlas{};
    atlas.width = m_width;
    atlas.height = m_height;
    atlas.packedFaceCount = static_cast<uint32_t>(m_entries.size());
    atlas.rgba16fData.assign(static_cast<size_t>(m_width) * static_cast<size_t>(m_height) * 4u, 0u);

    auto writePixel = [&](uint32_t x, uint32_t y, uint16_t r, uint16_t g, uint16_t b, uint16_t a) {
        const size_t dst = (static_cast<size_t>(y) * m_width + x) * 4u;
        atlas.rgba16fData[dst + 0u] = r;
        atlas.rgba16fData[dst + 1u] = g;
        atlas.rgba16fData[dst + 2u] = b;
        atlas.rgba16fData[dst + 3u] = a;
    };

    // Fill reserved 3x3 block at (0..2, 0..2) with linear 1.0 white for unlit fallback texel at (1, 1).
    const uint16_t oneHalf = FloatToHalf(1.0f);
    for (uint32_t y = 0; y < 3u; ++y) {
        for (uint32_t x = 0; x < 3u; ++x) {
            writePixel(x, y, oneHalf, oneHalf, oneHalf, oneHalf);
        }
    }
    atlas.defaultU = 1.5f / static_cast<float>(m_width);
    atlas.defaultV = 1.5f / static_cast<float>(m_height);

    // Copy each entry (1 block for flat, 4 side-by-side blocks for bumped RNM) + 1-texel clamped borders.
    for (const auto& e : m_entries) {
        const size_t blockElems = static_cast<size_t>(e.w) * static_cast<size_t>(e.h) * 4u;
        const uint32_t blockStride = e.w + 2u;

        for (uint32_t b = 0; b < e.blockCount; ++b) {
            const uint32_t originX = e.x + b * blockStride;
            const size_t srcBase = static_cast<size_t>(b) * blockElems;

            for (int32_t dy = -1; dy <= static_cast<int32_t>(e.h); ++dy) {
                const uint32_t sy = static_cast<uint32_t>(std::clamp(dy, 0, static_cast<int32_t>(e.h) - 1));
                const uint32_t dstY = static_cast<uint32_t>(static_cast<int32_t>(e.y) + dy);
                for (int32_t dx = -1; dx <= static_cast<int32_t>(e.w); ++dx) {
                    const uint32_t sx = static_cast<uint32_t>(std::clamp(dx, 0, static_cast<int32_t>(e.w) - 1));
                    const uint32_t dstX = static_cast<uint32_t>(static_cast<int32_t>(originX) + dx);
                    const uint16_t* px = &e.rgba16f[srcBase + (static_cast<size_t>(sy) * e.w + sx) * 4u];
                    writePixel(dstX, dstY, px[0], px[1], px[2], px[3]);
                }
            }
        }
    }

    return atlas;
}

LightmapAtlas LightmapAtlasPacker::FinalizeAndReleasePixels() {
    LightmapAtlas atlas{};
    atlas.width = m_width;
    atlas.height = m_height;
    atlas.packedFaceCount = static_cast<uint32_t>(m_entries.size());
    atlas.rgba16fData.assign(static_cast<size_t>(m_width) * static_cast<size_t>(m_height) * 4u, 0u);

    auto writePixel = [&](uint32_t x, uint32_t y, uint16_t r, uint16_t g, uint16_t b, uint16_t a) {
        const size_t dst = (static_cast<size_t>(y) * m_width + x) * 4u;
        atlas.rgba16fData[dst + 0u] = r;
        atlas.rgba16fData[dst + 1u] = g;
        atlas.rgba16fData[dst + 2u] = b;
        atlas.rgba16fData[dst + 3u] = a;
    };

    const uint16_t oneHalf = FloatToHalf(1.0f);
    for (uint32_t y = 0; y < 3u; ++y) {
        for (uint32_t x = 0; x < 3u; ++x) {
            writePixel(x, y, oneHalf, oneHalf, oneHalf, oneHalf);
        }
    }
    atlas.defaultU = 1.5f / static_cast<float>(m_width);
    atlas.defaultV = 1.5f / static_cast<float>(m_height);

    for (auto& e : m_entries) {
        if (e.rgba16f.empty()) continue;
        const size_t blockElems = static_cast<size_t>(e.w) * static_cast<size_t>(e.h) * 4u;
        const uint32_t blockStride = e.w + 2u;

        for (uint32_t b = 0; b < e.blockCount; ++b) {
            const uint32_t originX = e.x + b * blockStride;
            const size_t srcBase = static_cast<size_t>(b) * blockElems;

            for (int32_t dy = -1; dy <= static_cast<int32_t>(e.h); ++dy) {
                const uint32_t sy = static_cast<uint32_t>(std::clamp(dy, 0, static_cast<int32_t>(e.h) - 1));
                const uint32_t dstY = static_cast<uint32_t>(static_cast<int32_t>(e.y) + dy);
                for (int32_t dx = -1; dx <= static_cast<int32_t>(e.w); ++dx) {
                    const uint32_t sx = static_cast<uint32_t>(std::clamp(dx, 0, static_cast<int32_t>(e.w) - 1));
                    const uint32_t dstX = static_cast<uint32_t>(static_cast<int32_t>(originX) + dx);
                    const uint16_t* px = &e.rgba16f[srcBase + (static_cast<size_t>(sy) * e.w + sx) * 4u];
                    writePixel(dstX, dstY, px[0], px[1], px[2], px[3]);
                }
            }
        }
        std::vector<uint16_t>().swap(e.rgba16f);
    }

    return atlas;
}

} // namespace slw::scene
