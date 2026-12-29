#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace slw::formats {

enum class VtfImageFormat : int32_t {
    None = -1,
    Rgba8888 = 0,
    Abgr8888 = 1,
    Rgb888 = 2,
    Bgr888 = 3,
    Rgb565 = 4,
    I8 = 5,
    Ia88 = 6,
    P8 = 7,
    A8 = 8,
    Rgb888Bluescreen = 9,
    Bgr888Bluescreen = 10,
    Argb8888 = 11,
    Bgra8888 = 12,
    Dxt1 = 13,
    Dxt3 = 14,
    Dxt5 = 15,
    Bgrx8888 = 16,
    Bgr565 = 17,
    Bgrx5551 = 18,
    Bgra4444 = 19,
    Dxt1OneBitAlpha = 20,
    Bgra5551 = 21,
    Uv88 = 22,
    Uvwq8888 = 23,
    Rgba16161616F = 24,
    Rgba16161616 = 25,
    Uvlx8888 = 26,
    R32F = 27,
    Rgb323232F = 28,
    Rgba32323232F = 29,
    Ati2N = 30,
    Ati1N = 31,
};

enum VtfFlags : uint32_t {
    k_vtf_point_sample = 0x00000001u,
    k_vtf_trilinear = 0x00000002u,
    k_vtf_clamp_s = 0x00000004u,
    k_vtf_clamp_t = 0x00000008u,
    k_vtf_anisotropic = 0x00000010u,
    k_vtf_normal = 0x00000080u,
    k_vtf_no_mip = 0x00000100u,
    k_vtf_no_lod = 0x00000200u,
    k_vtf_all_mips = 0x00000400u,
    k_vtf_one_bit_alpha = 0x00001000u,
    k_vtf_eight_bit_alpha = 0x00002000u,
    k_vtf_env_map = 0x00004000u,
    k_vtf_srgb = 0x00400000u,
    k_vtf_clamp_u = 0x02000000u,
};

// GPU-ready target format after VTF decode (Spec v3.1 Section 6.3).
enum class GpuTextureFormat : uint8_t {
    Rgba8,       // Uncompressed RGBA8 (converted from BGRA8888/BGR888/RGB888/etc. or pass-through RGBA8888)
    Rg8Snorm,    // Pass-through UV88 (signed water normal map)
    Rgba16Float, // Pass-through RGBA16161616F (linear HDR cubemaps/textures)
    Bc1Rgb,      // Pass-through DXT1
    Bc1Rgba,     // Pass-through DXT1_ONEBITALPHA
    Bc2,         // Pass-through DXT3
    Bc3,         // Pass-through DXT5
    Bc4,         // Pass-through ATI1N
    Bc5,         // Pass-through ATI2N (normal maps)
    R8Unorm,     // Single-channel 8-bit unsigned normalized (e.g. synthesized roughness maps)
};

[[nodiscard]] std::string_view vtf_image_format_name(VtfImageFormat fmt) noexcept;
[[nodiscard]] std::string_view gpu_texture_format_name(GpuTextureFormat fmt) noexcept;

struct VtfHeader {
    uint32_t version_major = 0;
    uint32_t version_minor = 0;
    uint32_t header_size = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    uint16_t depth = 1;
    uint32_t flags = 0;
    uint16_t frames = 1;
    uint16_t first_frame = 0;
    uint16_t faces = 1;
    glm::vec3 reflectivity{ 1.0f };
    float bumpmap_scale = 1.0f;
    VtfImageFormat high_res_format = VtfImageFormat::None;
    uint8_t mipmap_count = 1;
    VtfImageFormat low_res_format = VtfImageFormat::None;
    uint8_t low_res_width = 0;
    uint8_t low_res_height = 0;
    uint64_t high_res_data_offset = 0;

    [[nodiscard]] bool is_cubemap() const noexcept { return (flags & k_vtf_env_map) != 0u; }
    [[nodiscard]] bool is_normal_map() const noexcept { return (flags & k_vtf_normal) != 0u; }
    [[nodiscard]] bool has_srgb_flag() const noexcept { return (flags & k_vtf_srgb) != 0u; }
};

struct VtfMipSlice {
    uint32_t mip_level = 0; // 0 = largest (full resolution)
    uint32_t frame = 0;
    uint32_t face = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    size_t data_offset = 0;
    size_t data_size = 0;
};

struct VtfSheetFrame {
    glm::vec4 uv_min_max{ 0.0f, 0.0f, 1.0f, 1.0f };
    float duration = 0.0f;
};

struct VtfSheetSequence {
    uint32_t sequence_id = 0;
    bool clamp = false;
    std::vector<VtfSheetFrame> frames;
};

struct VtfTexture {
    VtfHeader header{};
    GpuTextureFormat gpu_format = GpuTextureFormat::Rgba8;
    bool is_hdr_linear = false; // True for RGBA16F (must never be sampled as sRGB)

    // Subresource slices ordered by mip_level (0 = largest -> mipmap_count - 1), then frame, then face.
    std::vector<VtfMipSlice> slices;
    std::vector<std::byte> pixel_data;
    std::vector<VtfSheetSequence> sheet_sequences;

    [[nodiscard]] std::span<const std::byte> slice_data(uint32_t mip_level, uint32_t frame = 0,
                                                        uint32_t face = 0) const noexcept;
};

struct VtfDecodeOptions {
    bool decode_all_frames = false; // If false, decodes only frame 0 (saves memory for static v0.1 textures)
    size_t max_decoded_bytes = 128ull * 1024ull * 1024ull;
};

// Fast header-only inspection with strict bounds verification.
[[nodiscard]] Result<VtfHeader> inspect_vtf_header(std::span<const std::byte> vtf_bytes);

// Decodes VTF v7.1-v7.5 into GPU-ready mip chain (DXT1/3/5/ATI2N/UV88/RGBA16F pass-through;
// BGRA8888/BGR888/RGB888/etc. converted to RGBA8 on load).
[[nodiscard]] Result<VtfTexture> parse_vtf(std::span<const std::byte> vtf_bytes, const VtfDecodeOptions& options = {});

} // namespace slw::formats
