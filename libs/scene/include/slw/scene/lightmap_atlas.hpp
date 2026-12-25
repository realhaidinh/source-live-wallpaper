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
    std::vector<uint16_t> rgba16f_data;
    // Normalized UV of the fallback 1x1 white texel used by unlit faces.
    float default_u = 0.0f;
    float default_v = 0.0f;
    uint32_t packed_face_count = 0;
};

// Converts an IEEE-754 float32 value to binary16 (half-float), clamped to finite half range.
[[nodiscard]] uint16_t float_to_half(float value) noexcept;

// Converts an IEEE-754 binary16 (half-float) back to float32 (primarily for testing/inspection).
[[nodiscard]] float half_to_float(uint16_t h) noexcept;

// Shelf-based 2D rectangle packer with 1-texel clamped border padding to prevent bilinear bleeding.
// Automatically doubles dimensions up to max_dimension (default 4096) if needed.
class LightmapAtlasPacker {
public:
    explicit LightmapAtlasPacker(uint32_t initial_dimension = 1024, uint32_t max_dimension = 4096);

    // Allocates a w x h inner region (plus 1-texel border on all 4 sides) and copies the flat
    // lightmap samples (ColorRGBExp32 -> linear HDR float16).
    // Returns an index into the packer's entry list; query final_rect(idx) AFTER all lightmaps
    // have been added (so dynamic atlas repacking updates all coordinates cleanly).
    [[nodiscard]] Result<uint32_t> add_lightmap(uint32_t w, uint32_t h,
                                                std::span<const formats::ColorRGBExp32> flat_samples);

    // Allocates 4 side-by-side w x h blocks ([flat][b1][b2][b3]), each with its own 1-px clamped
    // border, so bumped lightmap normal mapping (HL2 RNM) can step horizontally by (w + 2) / atlasW.
    [[nodiscard]] Result<uint32_t> add_bumped_lightmap(uint32_t w, uint32_t h,
                                                       std::span<const formats::ColorRGBExp32> flat_samples,
                                                       std::span<const formats::ColorRGBExp32> bump1_samples,
                                                       std::span<const formats::ColorRGBExp32> bump2_samples,
                                                       std::span<const formats::ColorRGBExp32> bump3_samples);

    [[nodiscard]] LightmapRect final_rect(uint32_t entry_index) const noexcept;

    // Finalizes and returns the packed atlas.
    [[nodiscard]] LightmapAtlas finalize() const;

    // Finalizes the atlas and releases per-entry pixel buffers immediately after copy to reduce
    // transient peak RAM. final_rect() remains valid after this call.
    [[nodiscard]] LightmapAtlas finalize_and_release_pixels();

    [[nodiscard]] uint32_t width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t height() const noexcept { return m_height; }

private:
    struct PendingEntry {
        uint32_t x = 0; // Inner rect X of block 0 (excluding 1-px border)
        uint32_t y = 0; // Inner rect Y of block 0 (excluding 1-px border)
        uint32_t w = 0; // Width of a single sub-block
        uint32_t h = 0; // Height of a single sub-block
        uint32_t block_count = 1; // 1 for flat lightmap, 4 for bumped RNM ([flat][b1][b2][b3])
        std::vector<uint16_t> rgba16f; // block_count * w * h * 4
    };

    static void init_atlas_buffer(LightmapAtlas& atlas, uint32_t width, uint32_t height, uint32_t packed_face_count);
    static void blit_entry_to_atlas(LightmapAtlas& atlas, const PendingEntry& entry) noexcept;

    bool try_place(uint32_t padded_w, uint32_t padded_h, uint32_t& out_padded_x, uint32_t& out_padded_y) noexcept;
    bool repack_with_larger_size();

    uint32_t m_width = 1024;
    uint32_t m_height = 1024;
    uint32_t m_max_dimension = 4096;

    // Shelf state
    uint32_t m_cursor_x = 0;
    uint32_t m_cursor_y = 0;
    uint32_t m_shelf_height = 0;

    std::vector<PendingEntry> m_entries;
};

} // namespace slw::scene
