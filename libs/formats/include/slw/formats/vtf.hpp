#pragma once

#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace slw::formats {

enum class VtfImageFormat : int32_t {
    None            = -1,
    Rgba8888        = 0,
    Abgr8888        = 1,
    Rgb888          = 2,
    Bgr888          = 3,
    Rgb565          = 4,
    I8              = 5,
    Ia88            = 6,
    P8              = 7,
    A8              = 8,
    Rgb888Bluescreen = 9,
    Bgr888Bluescreen = 10,
    Argb8888        = 11,
    Bgra8888        = 12,
    Dxt1            = 13,
    Dxt3            = 14,
    Dxt5            = 15,
    Bgrx8888        = 16,
    Bgr565          = 17,
    Bgrx5551        = 18,
    Bgra4444        = 19,
    Dxt1OneBitAlpha = 20,
    Bgra5551        = 21,
    Uv88            = 22,
    Uvwq8888        = 23,
    Rgba16161616F   = 24,
    Rgba16161616    = 25,
    Uvlx8888        = 26,
    R32F            = 27,
    Rgb323232F      = 28,
    Rgba32323232F   = 29,
    Ati2N           = 30,
    Ati1N           = 31,
};

enum VtfFlags : uint32_t {
    kVtfPointSample = 0x00000001u,
    kVtfTrilinear   = 0x00000002u,
    kVtfClampS      = 0x00000004u,
    kVtfClampT      = 0x00000008u,
    kVtfAnisotropic = 0x00000010u,
    kVtfNormal      = 0x00000080u,
    kVtfNoMip       = 0x00000100u,
    kVtfNoLod       = 0x00000200u,
    kVtfAllMips     = 0x00000400u,
    kVtfOneBitAlpha = 0x00001000u,
    kVtfEightBitAlpha = 0x00002000u,
    kVtfEnvMap      = 0x00004000u,
    kVtfSrgb        = 0x00400000u,
    kVtfClampU      = 0x02000000u,
};

// GPU-ready target format after VTF decode (Spec v3.1 Section 6.3).
enum class GpuTextureFormat : uint8_t {
    Rgba8,          // Uncompressed RGBA8 (converted from BGRA8888/BGR888/RGB888/etc. or pass-through RGBA8888)
    Rg8Snorm,       // Pass-through UV88 (signed water normal map)
    Rgba16Float,    // Pass-through RGBA16161616F (linear HDR cubemaps/textures)
    Bc1Rgb,         // Pass-through DXT1
    Bc1Rgba,        // Pass-through DXT1_ONEBITALPHA
    Bc2,            // Pass-through DXT3
    Bc3,            // Pass-through DXT5
    Bc4,            // Pass-through ATI1N
    Bc5,            // Pass-through ATI2N (normal maps)
};

[[nodiscard]] std::string_view VtfImageFormatName(VtfImageFormat fmt) noexcept;
[[nodiscard]] std::string_view GpuTextureFormatName(GpuTextureFormat fmt) noexcept;

struct VtfHeader {
    uint32_t versionMajor = 0;
    uint32_t versionMinor = 0;
    uint32_t headerSize = 0;
    uint16_t width = 0;
    uint16_t height = 0;
    uint16_t depth = 1;
    uint32_t flags = 0;
    uint16_t frames = 1;
    uint16_t firstFrame = 0;
    uint16_t faces = 1;
    glm::vec3 reflectivity{ 1.0f };
    float bumpmapScale = 1.0f;
    VtfImageFormat highResFormat = VtfImageFormat::None;
    uint8_t mipmapCount = 1;
    VtfImageFormat lowResFormat = VtfImageFormat::None;
    uint8_t lowResWidth = 0;
    uint8_t lowResHeight = 0;
    uint64_t highResDataOffset = 0;

    [[nodiscard]] bool IsCubemap() const noexcept { return (flags & kVtfEnvMap) != 0u; }
    [[nodiscard]] bool IsNormalMap() const noexcept { return (flags & kVtfNormal) != 0u; }
    [[nodiscard]] bool HasSrgbFlag() const noexcept { return (flags & kVtfSrgb) != 0u; }
};

struct VtfMipSlice {
    uint32_t mipLevel = 0; // 0 = largest (full resolution)
    uint32_t frame = 0;
    uint32_t face = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    size_t dataOffset = 0;
    size_t dataSize = 0;
};

struct VtfTexture {
    VtfHeader header{};
    GpuTextureFormat gpuFormat = GpuTextureFormat::Rgba8;
    bool isHdrLinear = false; // True for RGBA16F (must never be sampled as sRGB)

    // Subresource slices ordered by mipLevel (0 = largest -> mipmapCount - 1), then frame, then face.
    std::vector<VtfMipSlice> slices;
    std::vector<std::byte> pixelData;

    [[nodiscard]] std::span<const std::byte> SliceData(uint32_t mipLevel, uint32_t frame = 0, uint32_t face = 0) const noexcept;
};

struct VtfDecodeOptions {
    bool decodeAllFrames = false; // If false, decodes only frame 0 (saves memory for static v0.1 textures)
    size_t maxDecodedBytes = 128ull * 1024ull * 1024ull;
};

// Fast header-only inspection with strict bounds verification.
[[nodiscard]] Result<VtfHeader> InspectVtfHeader(std::span<const std::byte> vtfBytes);

// Decodes VTF v7.1-v7.5 into GPU-ready mip chain (DXT1/3/5/ATI2N/UV88/RGBA16F pass-through;
// BGRA8888/BGR888/RGB888/etc. converted to RGBA8 on load).
[[nodiscard]] Result<VtfTexture> ParseVtf(
    std::span<const std::byte> vtfBytes,
    const VtfDecodeOptions& options = {});

} // namespace slw::formats
