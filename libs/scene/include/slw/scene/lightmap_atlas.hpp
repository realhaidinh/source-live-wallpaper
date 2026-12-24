#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/bsp_types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace slw::scene {

struct LightmapRect {
    uint32_t x = 0; // Inner rect X in atlas texels (excluding 1-px clamped border)
    uint32_t y = 0; // Inner rect Y in atlas texels (excluding 1-px clamped border)
    uint32_t w = 0;
    uint32_t h = 0;
};

// Packed HDR lightmap atlas in IEEE-754 binary16 RGBA (R16G16B16A16_SFLOAT), ready for GPU upload.
struct LightmapAtlas {
    uint32_t width = 0;
    uint32_t height = 0;
    // 4 uint16_t (R, G, B, A=1.0) per texel, row-major.
    std::vector<uint16_t> rgba16fData;
    // Normalized UV of the fallback 1x1 white texel used by unlit faces.
    float defaultU = 0.0f;
    float defaultV = 0.0f;
    uint32_t packedFaceCount = 0;
};

// Converts an IEEE-754 float32 value to binary16 (half-float), clamped to finite half range.
[[nodiscard]] uint16_t FloatToHalf(float value) noexcept;

// Converts an IEEE-754 binary16 (half-float) back to float32 (primarily for testing/inspection).
[[nodiscard]] float HalfToFloat(uint16_t h) noexcept;

// Shelf-based 2D rectangle packer with 1-texel clamped border padding to prevent bilinear bleeding.
// Automatically doubles dimensions up to maxDimension (default 4096) if needed.
class LightmapAtlasPacker {
public:
    explicit LightmapAtlasPacker(uint32_t initialDimension = 1024, uint32_t maxDimension = 4096);

    // Allocates a w x h inner region (plus 1-texel border on all 4 sides) and copies the flat
    // lightmap samples (ColorRGBExp32 -> linear HDR float16).
    // Returns an index into the packer's entry list; query FinalRect(idx) AFTER all lightmaps
    // have been added (so dynamic atlas repacking updates all coordinates cleanly).
    [[nodiscard]] Result<uint32_t> AddLightmap(
        uint32_t w,
        uint32_t h,
        std::span<const formats::ColorRGBExp32> flatSamples);

    // Allocates 4 side-by-side w x h blocks ([flat][b1][b2][b3]), each with its own 1-px clamped
    // border, so bumped lightmap normal mapping (HL2 RNM) can step horizontally by (w + 2) / atlasW.
    [[nodiscard]] Result<uint32_t> AddBumpedLightmap(
        uint32_t w,
        uint32_t h,
        std::span<const formats::ColorRGBExp32> flatSamples,
        std::span<const formats::ColorRGBExp32> bump1Samples,
        std::span<const formats::ColorRGBExp32> bump2Samples,
        std::span<const formats::ColorRGBExp32> bump3Samples);

    [[nodiscard]] LightmapRect FinalRect(uint32_t entryIndex) const noexcept;

    // Finalizes and returns the packed atlas.
    [[nodiscard]] LightmapAtlas Finalize() const;

    // Finalizes the atlas and releases per-entry pixel buffers immediately after copy to reduce
    // transient peak RAM. FinalRect() remains valid after this call.
    [[nodiscard]] LightmapAtlas FinalizeAndReleasePixels();

    [[nodiscard]] uint32_t Width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t Height() const noexcept { return m_height; }

private:
    struct PendingEntry {
        uint32_t x = 0; // Inner rect X of block 0 (excluding 1-px border)
        uint32_t y = 0; // Inner rect Y of block 0 (excluding 1-px border)
        uint32_t w = 0; // Width of a single sub-block
        uint32_t h = 0; // Height of a single sub-block
        uint32_t blockCount = 1; // 1 for flat lightmap, 4 for bumped RNM ([flat][b1][b2][b3])
        std::vector<uint16_t> rgba16f; // blockCount * w * h * 4
    };

    bool TryPlace(uint32_t paddedW, uint32_t paddedH, uint32_t& outPaddedX, uint32_t& outPaddedY) noexcept;
    bool RepackWithLargerSize();

    uint32_t m_width = 1024;
    uint32_t m_height = 1024;
    uint32_t m_maxDimension = 4096;

    // Shelf state
    uint32_t m_cursorX = 0;
    uint32_t m_cursorY = 0;
    uint32_t m_shelfHeight = 0;

    std::vector<PendingEntry> m_entries;
};

} // namespace slw::scene
