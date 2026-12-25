#include "slw/formats/vtf.hpp"
#include "slw/core/simd.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace slw::formats {

namespace {

constexpr uint32_t kMaxVtfDimension = 16384u;
constexpr uint32_t kMaxVtfMipLevels = 16u;
constexpr uint32_t kMaxVtfResources = 64u;

template <typename T>
T ReadLE(std::span<const std::byte> s, size_t offset) noexcept {
    T val{};
    std::memcpy(&val, s.data() + offset, sizeof(T));
    return val;
}

uint32_t MipDim(uint32_t base, uint32_t mip) noexcept {
    const uint32_t d = base >> mip;
    return d > 0u ? d : 1u;
}

// Computes exact byte size for a single 2D slice (width x height) in a given VTF image format.
// Returns 0 if format is unknown/unsupported.
uint64_t ComputeVtfSliceBytes(VtfImageFormat fmt, uint32_t w, uint32_t h) noexcept {
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t blocks = static_cast<uint64_t>((w + 3u) / 4u) * static_cast<uint64_t>((h + 3u) / 4u);

    switch (fmt) {
    case VtfImageFormat::None:             return 0;
    case VtfImageFormat::I8:
    case VtfImageFormat::P8:
    case VtfImageFormat::A8:               return pixels * 1ull;
    case VtfImageFormat::Rgb565:
    case VtfImageFormat::Ia88:
    case VtfImageFormat::Bgr565:
    case VtfImageFormat::Bgrx5551:
    case VtfImageFormat::Bgra4444:
    case VtfImageFormat::Bgra5551:
    case VtfImageFormat::Uv88:             return pixels * 2ull;
    case VtfImageFormat::Rgb888:
    case VtfImageFormat::Bgr888:
    case VtfImageFormat::Rgb888Bluescreen:
    case VtfImageFormat::Bgr888Bluescreen: return pixels * 3ull;
    case VtfImageFormat::Rgba8888:
    case VtfImageFormat::Abgr8888:
    case VtfImageFormat::Argb8888:
    case VtfImageFormat::Bgra8888:
    case VtfImageFormat::Bgrx8888:
    case VtfImageFormat::Uvwq8888:
    case VtfImageFormat::Uvlx8888:
    case VtfImageFormat::R32F:             return pixels * 4ull;
    case VtfImageFormat::Rgba16161616F:
    case VtfImageFormat::Rgba16161616:     return pixels * 8ull;
    case VtfImageFormat::Rgb323232F:       return pixels * 12ull;
    case VtfImageFormat::Rgba32323232F:    return pixels * 16ull;
    case VtfImageFormat::Dxt1:
    case VtfImageFormat::Dxt1OneBitAlpha:
    case VtfImageFormat::Ati1N:            return blocks * 8ull;
    case VtfImageFormat::Dxt3:
    case VtfImageFormat::Dxt5:
    case VtfImageFormat::Ati2N:            return blocks * 16ull;
    }
    return 0;
}

Result<GpuTextureFormat> MapToGpuFormat(VtfImageFormat fmt) {
    switch (fmt) {
    case VtfImageFormat::Dxt1:            return GpuTextureFormat::Bc1Rgb;
    case VtfImageFormat::Dxt1OneBitAlpha: return GpuTextureFormat::Bc1Rgba;
    case VtfImageFormat::Dxt3:            return GpuTextureFormat::Bc2;
    case VtfImageFormat::Dxt5:            return GpuTextureFormat::Bc3;
    case VtfImageFormat::Ati1N:           return GpuTextureFormat::Bc4;
    case VtfImageFormat::Ati2N:           return GpuTextureFormat::Bc5;
    case VtfImageFormat::Uv88:            return GpuTextureFormat::Rg8Snorm;
    case VtfImageFormat::Rgba16161616F:   return GpuTextureFormat::Rgba16Float;

    case VtfImageFormat::Rgba8888:
    case VtfImageFormat::Abgr8888:
    case VtfImageFormat::Argb8888:
    case VtfImageFormat::Bgra8888:
    case VtfImageFormat::Bgrx8888:
    case VtfImageFormat::Rgb888:
    case VtfImageFormat::Bgr888:
    case VtfImageFormat::I8:
    case VtfImageFormat::Ia88:
    case VtfImageFormat::A8:
        return GpuTextureFormat::Rgba8;

    default:
        return MakeError(
            ErrorCode::UnsupportedFeature,
            "Unsupported VTF image format '{}' ({})",
            VtfImageFormatName(fmt),
            static_cast<int32_t>(fmt));
    }
}

uint64_t ComputeGpuSliceBytes(GpuTextureFormat fmt, uint32_t w, uint32_t h) noexcept {
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t blocks = static_cast<uint64_t>((w + 3u) / 4u) * static_cast<uint64_t>((h + 3u) / 4u);
    switch (fmt) {
    case GpuTextureFormat::Rgba8:       return pixels * 4ull;
    case GpuTextureFormat::Rg8Snorm:    return pixels * 2ull;
    case GpuTextureFormat::Rgba16Float: return pixels * 8ull;
    case GpuTextureFormat::Bc1Rgb:
    case GpuTextureFormat::Bc1Rgba:
    case GpuTextureFormat::Bc4:         return blocks * 8ull;
    case GpuTextureFormat::Bc2:
    case GpuTextureFormat::Bc3:
    case GpuTextureFormat::Bc5:         return blocks * 16ull;
    }
    return 0;
}

#if SLW_ARCH_X86_64
SLW_SIMD_TARGET("avx2")
void Swizzle4x8Avx2(
    const uint8_t* s,
    uint8_t* d,
    uint32_t pixelCount,
    int8_t m0, int8_t m1, int8_t m2, int8_t m3,
    bool forceAlpha255) noexcept {

    const auto c8 = [](int v) noexcept -> char { return static_cast<char>(v); };
    const __m256i mask = _mm256_setr_epi8(
        c8(m0), c8(m1), c8(m2), c8(m3), c8(m0 + 4), c8(m1 + 4), c8(m2 + 4), c8(m3 + 4),
        c8(m0 + 8), c8(m1 + 8), c8(m2 + 8), c8(m3 + 8), c8(m0 + 12), c8(m1 + 12), c8(m2 + 12), c8(m3 + 12),
        c8(m0), c8(m1), c8(m2), c8(m3), c8(m0 + 4), c8(m1 + 4), c8(m2 + 4), c8(m3 + 4),
        c8(m0 + 8), c8(m1 + 8), c8(m2 + 8), c8(m3 + 8), c8(m0 + 12), c8(m1 + 12), c8(m2 + 12), c8(m3 + 12));
    const __m256i alphaOr = forceAlpha255 ? _mm256_set1_epi32(static_cast<int>(0xFF000000u)) : _mm256_setzero_si256();

    size_t i = 0;
    const size_t n = pixelCount;
    for (; i + 8u <= n; i += 8u) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i * 4u));
        v = _mm256_shuffle_epi8(v, mask);
        if (forceAlpha255) v = _mm256_or_si256(v, alphaOr);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i * 4u), v);
    }
    for (; i < n; ++i) {
        d[i * 4u + 0u] = s[i * 4u + static_cast<size_t>(m0)];
        d[i * 4u + 1u] = s[i * 4u + static_cast<size_t>(m1)];
        d[i * 4u + 2u] = s[i * 4u + static_cast<size_t>(m2)];
        d[i * 4u + 3u] = forceAlpha255 ? 255u : s[i * 4u + static_cast<size_t>(m3)];
    }
}

SLW_SIMD_TARGET("ssse3")
void Swizzle4x8Ssse3(
    const uint8_t* s,
    uint8_t* d,
    uint32_t pixelCount,
    int8_t m0, int8_t m1, int8_t m2, int8_t m3,
    bool forceAlpha255) noexcept {

    const auto c8 = [](int v) noexcept -> char { return static_cast<char>(v); };
    const __m128i mask = _mm_setr_epi8(
        c8(m0), c8(m1), c8(m2), c8(m3), c8(m0 + 4), c8(m1 + 4), c8(m2 + 4), c8(m3 + 4),
        c8(m0 + 8), c8(m1 + 8), c8(m2 + 8), c8(m3 + 8), c8(m0 + 12), c8(m1 + 12), c8(m2 + 12), c8(m3 + 12));
    const __m128i alphaOr = forceAlpha255 ? _mm_set1_epi32(static_cast<int>(0xFF000000u)) : _mm_setzero_si128();

    size_t i = 0;
    const size_t n = pixelCount;
    for (; i + 4u <= n; i += 4u) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i * 4u));
        v = _mm_shuffle_epi8(v, mask);
        if (forceAlpha255) v = _mm_or_si128(v, alphaOr);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i * 4u), v);
    }
    for (; i < n; ++i) {
        d[i * 4u + 0u] = s[i * 4u + static_cast<size_t>(m0)];
        d[i * 4u + 1u] = s[i * 4u + static_cast<size_t>(m1)];
        d[i * 4u + 2u] = s[i * 4u + static_cast<size_t>(m2)];
        d[i * 4u + 3u] = forceAlpha255 ? 255u : s[i * 4u + static_cast<size_t>(m3)];
    }
}

SLW_SIMD_TARGET("ssse3")
void Expand3to4Ssse3(
    const uint8_t* s,
    uint8_t* d,
    uint32_t pixelCount,
    bool swapRB) noexcept {

    const __m128i mask = swapRB
        ? _mm_setr_epi8(2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1)
        : _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    const __m128i alphaOr = _mm_set1_epi32(static_cast<int>(0xFF000000u));

    // Safe 16-byte load guard: i*3 + 16 <= pixelCount*3  <=>  i + 6 <= pixelCount
    size_t i = 0;
    const size_t n = pixelCount;
    for (; i + 6u <= n; i += 4u) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i * 3u));
        v = _mm_or_si128(_mm_shuffle_epi8(v, mask), alphaOr);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i * 4u), v);
    }
    for (; i < n; ++i) {
        d[i * 4u + 0u] = s[i * 3u + (swapRB ? 2u : 0u)];
        d[i * 4u + 1u] = s[i * 3u + 1u];
        d[i * 4u + 2u] = s[i * 3u + (swapRB ? 0u : 2u)];
        d[i * 4u + 3u] = 255u;
    }
}
#endif

void Swizzle4x8(
    const uint8_t* s,
    uint8_t* d,
    uint32_t pixelCount,
    int8_t m0, int8_t m1, int8_t m2, int8_t m3,
    bool forceAlpha255) noexcept {
#if SLW_ARCH_X86_64
    const auto& cpu = simd::GetCpuFeatures();
    if (cpu.avx2 && pixelCount >= 8u) {
        Swizzle4x8Avx2(s, d, pixelCount, m0, m1, m2, m3, forceAlpha255);
        return;
    }
    if (cpu.ssse3 && pixelCount >= 4u) {
        Swizzle4x8Ssse3(s, d, pixelCount, m0, m1, m2, m3, forceAlpha255);
        return;
    }
#endif
    for (uint32_t i = 0; i < pixelCount; ++i) {
        d[i * 4u + 0u] = s[i * 4u + static_cast<uint32_t>(m0)];
        d[i * 4u + 1u] = s[i * 4u + static_cast<uint32_t>(m1)];
        d[i * 4u + 2u] = s[i * 4u + static_cast<uint32_t>(m2)];
        d[i * 4u + 3u] = forceAlpha255 ? 255u : s[i * 4u + static_cast<uint32_t>(m3)];
    }
}

void Expand3to4(
    const uint8_t* s,
    uint8_t* d,
    uint32_t pixelCount,
    bool swapRB) noexcept {
#if SLW_ARCH_X86_64
    if (simd::GetCpuFeatures().ssse3 && pixelCount >= 6u) {
        Expand3to4Ssse3(s, d, pixelCount, swapRB);
        return;
    }
#endif
    for (uint32_t i = 0; i < pixelCount; ++i) {
        d[i * 4u + 0u] = s[i * 3u + (swapRB ? 2u : 0u)];
        d[i * 4u + 1u] = s[i * 3u + 1u];
        d[i * 4u + 2u] = s[i * 3u + (swapRB ? 0u : 2u)];
        d[i * 4u + 3u] = 255u;
    }
}

void ConvertSliceToGpu(
    VtfImageFormat srcFmt,
    std::span<const std::byte> src,
    std::span<std::byte> dst,
    uint32_t pixelCount) noexcept {

    const auto* s = reinterpret_cast<const uint8_t*>(src.data());
    auto* d = reinterpret_cast<uint8_t*>(dst.data());

    switch (srcFmt) {
    case VtfImageFormat::Dxt1:
    case VtfImageFormat::Dxt1OneBitAlpha:
    case VtfImageFormat::Dxt3:
    case VtfImageFormat::Dxt5:
    case VtfImageFormat::Ati1N:
    case VtfImageFormat::Ati2N:
    case VtfImageFormat::Uv88:
    case VtfImageFormat::Rgba16161616F:
    case VtfImageFormat::Rgba8888:
        std::memcpy(d, s, src.size());
        return;

    case VtfImageFormat::Bgra8888:
        Swizzle4x8(s, d, pixelCount, 2, 1, 0, 3, false);
        return;

    case VtfImageFormat::Bgrx8888:
        Swizzle4x8(s, d, pixelCount, 2, 1, 0, 3, true);
        return;

    case VtfImageFormat::Abgr8888:
        Swizzle4x8(s, d, pixelCount, 3, 2, 1, 0, false);
        return;

    case VtfImageFormat::Argb8888:
        Swizzle4x8(s, d, pixelCount, 1, 2, 3, 0, false);
        return;

    case VtfImageFormat::Rgb888:
        Expand3to4(s, d, pixelCount, false);
        return;

    case VtfImageFormat::Bgr888:
        Expand3to4(s, d, pixelCount, true);
        return;

    case VtfImageFormat::I8:
        for (uint32_t i = 0; i < pixelCount; ++i) {
            d[i * 4 + 0] = s[i];
            d[i * 4 + 1] = s[i];
            d[i * 4 + 2] = s[i];
            d[i * 4 + 3] = 255u;
        }
        return;

    case VtfImageFormat::Ia88:
        for (uint32_t i = 0; i < pixelCount; ++i) {
            d[i * 4 + 0] = s[i * 2 + 0];
            d[i * 4 + 1] = s[i * 2 + 0];
            d[i * 4 + 2] = s[i * 2 + 0];
            d[i * 4 + 3] = s[i * 2 + 1];
        }
        return;

    case VtfImageFormat::A8:
        for (uint32_t i = 0; i < pixelCount; ++i) {
            d[i * 4 + 0] = 255u;
            d[i * 4 + 1] = 255u;
            d[i * 4 + 2] = 255u;
            d[i * 4 + 3] = s[i];
        }
        return;

    default:
        break;
    }
}

uint64_t ComputeTotalHighResBytes(
    const VtfHeader& h,
    uint16_t faceCount) noexcept {

    uint64_t total = 0;
    for (uint32_t mip = 0; mip < h.mipmapCount; ++mip) {
        const uint32_t w = MipDim(h.width, mip);
        const uint32_t hh = MipDim(h.height, mip);
        const uint32_t d = MipDim(h.depth, mip);
        const uint64_t sliceBytes = ComputeVtfSliceBytes(h.highResFormat, w, hh);
        if (sliceBytes == 0) return 0;
        total += sliceBytes * static_cast<uint64_t>(d) *
                 static_cast<uint64_t>(faceCount) *
                 static_cast<uint64_t>(h.frames);
    }
    return total;
}

} // namespace

std::string_view VtfImageFormatName(VtfImageFormat fmt) noexcept {
    switch (fmt) {
    case VtfImageFormat::None:             return "NONE";
    case VtfImageFormat::Rgba8888:         return "RGBA8888";
    case VtfImageFormat::Abgr8888:         return "ABGR8888";
    case VtfImageFormat::Rgb888:           return "RGB888";
    case VtfImageFormat::Bgr888:           return "BGR888";
    case VtfImageFormat::Rgb565:           return "RGB565";
    case VtfImageFormat::I8:               return "I8";
    case VtfImageFormat::Ia88:             return "IA88";
    case VtfImageFormat::P8:               return "P8";
    case VtfImageFormat::A8:               return "A8";
    case VtfImageFormat::Rgb888Bluescreen: return "RGB888_BLUESCREEN";
    case VtfImageFormat::Bgr888Bluescreen: return "BGR888_BLUESCREEN";
    case VtfImageFormat::Argb8888:         return "ARGB8888";
    case VtfImageFormat::Bgra8888:         return "BGRA8888";
    case VtfImageFormat::Dxt1:             return "DXT1";
    case VtfImageFormat::Dxt3:             return "DXT3";
    case VtfImageFormat::Dxt5:             return "DXT5";
    case VtfImageFormat::Bgrx8888:         return "BGRX8888";
    case VtfImageFormat::Bgr565:           return "BGR565";
    case VtfImageFormat::Bgrx5551:         return "BGRX5551";
    case VtfImageFormat::Bgra4444:         return "BGRA4444";
    case VtfImageFormat::Dxt1OneBitAlpha:  return "DXT1_ONEBITALPHA";
    case VtfImageFormat::Bgra5551:         return "BGRA5551";
    case VtfImageFormat::Uv88:             return "UV88";
    case VtfImageFormat::Uvwq8888:         return "UVWQ8888";
    case VtfImageFormat::Rgba16161616F:    return "RGBA16161616F";
    case VtfImageFormat::Rgba16161616:     return "RGBA16161616";
    case VtfImageFormat::Uvlx8888:         return "UVLX8888";
    case VtfImageFormat::R32F:             return "R32F";
    case VtfImageFormat::Rgb323232F:       return "RGB323232F";
    case VtfImageFormat::Rgba32323232F:    return "RGBA32323232F";
    case VtfImageFormat::Ati2N:            return "ATI2N";
    case VtfImageFormat::Ati1N:            return "ATI1N";
    }
    return "UNKNOWN";
}

std::string_view GpuTextureFormatName(GpuTextureFormat fmt) noexcept {
    switch (fmt) {
    case GpuTextureFormat::Rgba8:       return "RGBA8";
    case GpuTextureFormat::Rg8Snorm:    return "RG8_SNORM";
    case GpuTextureFormat::Rgba16Float: return "RGBA16_SFLOAT";
    case GpuTextureFormat::Bc1Rgb:      return "BC1_RGB";
    case GpuTextureFormat::Bc1Rgba:     return "BC1_RGBA";
    case GpuTextureFormat::Bc2:         return "BC2";
    case GpuTextureFormat::Bc3:         return "BC3";
    case GpuTextureFormat::Bc4:         return "BC4";
    case GpuTextureFormat::Bc5:         return "BC5";
    }
    return "UNKNOWN";
}

std::span<const std::byte> VtfTexture::SliceData(uint32_t mipLevel, uint32_t frame, uint32_t face) const noexcept {
    for (const auto& s : slices) {
        if (s.mipLevel == mipLevel && s.frame == frame && s.face == face) {
            if (s.dataOffset <= pixelData.size() && s.dataSize <= pixelData.size() - s.dataOffset) {
                return std::span<const std::byte>(pixelData.data() + s.dataOffset, s.dataSize);
            }
            return {};
        }
    }
    return {};
}

Result<VtfHeader> InspectVtfHeader(std::span<const std::byte> vtfBytes) {
    constexpr size_t kMinVtfHeaderSize = 64;
    if (vtfBytes.size() < kMinVtfHeaderSize) {
        return MakeError(ErrorCode::OutOfBounds, "VTF buffer smaller than 64-byte header ({} bytes)", vtfBytes.size());
    }
    if (std::memcmp(vtfBytes.data(), "VTF\0", 4) != 0) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid VTF signature");
    }

    VtfHeader h{};
    h.versionMajor = ReadLE<uint32_t>(vtfBytes, 4);
    h.versionMinor = ReadLE<uint32_t>(vtfBytes, 8);
    h.headerSize   = ReadLE<uint32_t>(vtfBytes, 12);

    if (h.versionMajor != 7u || h.versionMinor > 5u) {
        return MakeError(
            ErrorCode::UnsupportedFeature,
            "Unsupported VTF version {}.{}",
            h.versionMajor,
            h.versionMinor);
    }
    if (h.headerSize < kMinVtfHeaderSize || h.headerSize > vtfBytes.size()) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "VTF headerSize {} invalid for buffer of {} bytes",
            h.headerSize,
            vtfBytes.size());
    }

    h.width        = ReadLE<uint16_t>(vtfBytes, 16);
    h.height       = ReadLE<uint16_t>(vtfBytes, 18);
    h.flags        = ReadLE<uint32_t>(vtfBytes, 20);
    h.frames       = ReadLE<uint16_t>(vtfBytes, 24);
    h.firstFrame   = ReadLE<uint16_t>(vtfBytes, 26);
    // 4 bytes padding at 28..31
    h.reflectivity = glm::vec3(
        ReadLE<float>(vtfBytes, 32),
        ReadLE<float>(vtfBytes, 36),
        ReadLE<float>(vtfBytes, 40));
    // 4 bytes padding at 44..47
    h.bumpmapScale  = ReadLE<float>(vtfBytes, 48);
    h.highResFormat = static_cast<VtfImageFormat>(ReadLE<int32_t>(vtfBytes, 52));
    h.mipmapCount   = std::to_integer<uint8_t>(vtfBytes[56]);
    h.lowResFormat  = static_cast<VtfImageFormat>(ReadLE<int32_t>(vtfBytes, 57));
    h.lowResWidth   = std::to_integer<uint8_t>(vtfBytes[61]);
    h.lowResHeight  = std::to_integer<uint8_t>(vtfBytes[62]);

    if (h.width == 0 || h.height == 0 || h.width > kMaxVtfDimension || h.height > kMaxVtfDimension) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid VTF dimensions {}x{}", h.width, h.height);
    }
    if (h.frames == 0) {
        return MakeError(ErrorCode::InvalidFormat, "VTF frame count cannot be 0");
    }
    if (h.mipmapCount == 0 || h.mipmapCount > kMaxVtfMipLevels) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid VTF mipmap count {}", h.mipmapCount);
    }

    h.depth = 1;
    if (h.versionMinor >= 2u) {
        if (vtfBytes.size() < 65 || h.headerSize < 65) {
            return MakeError(ErrorCode::OutOfBounds, "VTF v7.2+ truncated before depth field");
        }
        h.depth = ReadLE<uint16_t>(vtfBytes, 63);
        if (h.depth == 0) h.depth = 1;
    }

    // Locate high-res image payload offset
    bool foundHighResResource = false;
    if (h.versionMinor >= 3u) {
        if (h.headerSize < 80 || vtfBytes.size() < 80) {
            return MakeError(ErrorCode::OutOfBounds, "VTF v7.3+ header smaller than 80 bytes");
        }
        const uint32_t numResources = ReadLE<uint32_t>(vtfBytes, 76);
        if (numResources > kMaxVtfResources) {
            return MakeError(ErrorCode::InvalidFormat, "VTF resource count {} exceeds safety cap", numResources);
        }
        const size_t dirEnd = 80u + static_cast<size_t>(numResources) * 8u;
        if (dirEnd > h.headerSize || dirEnd > vtfBytes.size()) {
            return MakeError(ErrorCode::OutOfBounds, "VTF v7.3+ resource directory exceeds header bounds");
        }

        for (uint32_t i = 0; i < numResources; ++i) {
            const size_t entryOfs = 80u + static_cast<size_t>(i) * 8u;
            const uint8_t t0 = std::to_integer<uint8_t>(vtfBytes[entryOfs + 0]);
            const uint8_t t1 = std::to_integer<uint8_t>(vtfBytes[entryOfs + 1]);
            const uint8_t t2 = std::to_integer<uint8_t>(vtfBytes[entryOfs + 2]);
            const uint32_t resOfs = ReadLE<uint32_t>(vtfBytes, entryOfs + 4);
            // Tag 0x30 0x00 0x00 = High-res image data resource
            if (t0 == 0x30u && t1 == 0x00u && t2 == 0x00u) {
                h.highResDataOffset = resOfs;
                foundHighResResource = true;
                break;
            }
        }
    }

    if (!foundHighResResource) {
        uint64_t lowResBytes = 0;
        if (h.lowResFormat != VtfImageFormat::None && h.lowResWidth > 0 && h.lowResHeight > 0) {
            lowResBytes = ComputeVtfSliceBytes(h.lowResFormat, h.lowResWidth, h.lowResHeight);
        }
        h.highResDataOffset = static_cast<uint64_t>(h.headerSize) + lowResBytes;
    }

    if (h.highResDataOffset > vtfBytes.size()) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "VTF high-res data offset {} exceeds file size {}",
            h.highResDataOffset,
            vtfBytes.size());
    }

    // Determine cubemap face count (6 normally, or 7 with legacy spheremap on v7.1-7.4 if exact size matches)
    if (h.IsCubemap()) {
        h.faces = 6;
        if (h.versionMinor < 5u && h.firstFrame != 0xFFFFu) {
            const uint64_t avail = vtfBytes.size() - h.highResDataOffset;
            const uint64_t bytes7 = ComputeTotalHighResBytes(h, 7);
            if (bytes7 > 0 && bytes7 == avail) {
                h.faces = 7;
            }
        }
    } else {
        h.faces = 1;
    }

    return h;
}

Result<VtfTexture> ParseVtf(std::span<const std::byte> vtfBytes, const VtfDecodeOptions& options) {
    auto hdrRes = InspectVtfHeader(vtfBytes);
    if (!hdrRes) return std::unexpected(hdrRes.error());
    const VtfHeader& h = *hdrRes;

    auto gpuFmtRes = MapToGpuFormat(h.highResFormat);
    if (!gpuFmtRes) return std::unexpected(gpuFmtRes.error());

    const uint64_t totalSrcBytes = ComputeTotalHighResBytes(h, h.faces);
    if (totalSrcBytes == 0) {
        return MakeError(ErrorCode::InvalidFormat, "VTF high-res image size evaluated to 0");
    }
    if (totalSrcBytes > vtfBytes.size() - h.highResDataOffset) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "VTF high-res image data ({} bytes at offset {}) exceeds file size {}",
            totalSrcBytes,
            h.highResDataOffset,
            vtfBytes.size());
    }

    const uint32_t framesToDecode = options.decodeAllFrames ? h.frames : 1u;
    const uint32_t facesToDecode = h.IsCubemap() ? 6u : 1u;

    // Precompute source offsets (VTF stores smallest mip first: mipmapCount - 1 down to 0)
    // and output offsets (GPU order: mip 0 largest -> mipmapCount - 1 smallest).
    struct SrcSliceLoc {
        uint32_t mip = 0;
        uint32_t frame = 0;
        uint32_t face = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t d = 1;
        size_t srcOffset = 0;
        size_t srcBytes = 0;
        size_t dstBytes = 0;
    };

    std::vector<SrcSliceLoc> plan;
    plan.reserve(static_cast<size_t>(h.mipmapCount) * framesToDecode * facesToDecode);

    size_t cursor = static_cast<size_t>(h.highResDataOffset);
    uint64_t totalDstBytes = 0;

    for (int32_t mipIdx = static_cast<int32_t>(h.mipmapCount) - 1; mipIdx >= 0; --mipIdx) {
        const uint32_t mip = static_cast<uint32_t>(mipIdx);
        const uint32_t w = MipDim(h.width, mip);
        const uint32_t hh = MipDim(h.height, mip);
        const uint32_t d = MipDim(h.depth, mip);

        const uint64_t srcPerSlice = ComputeVtfSliceBytes(h.highResFormat, w, hh) * static_cast<uint64_t>(d);
        const uint64_t dstPerSlice = ComputeGpuSliceBytes(*gpuFmtRes, w, hh) * static_cast<uint64_t>(d);

        for (uint32_t frame = 0; frame < h.frames; ++frame) {
            for (uint32_t face = 0; face < h.faces; ++face) {
                if (srcPerSlice > vtfBytes.size() - cursor) {
                    return MakeError(ErrorCode::OutOfBounds, "VTF mip {} frame {} face {} truncated", mip, frame, face);
                }

                if (frame < framesToDecode && face < facesToDecode) {
                    if (dstPerSlice > options.maxDecodedBytes || totalDstBytes > options.maxDecodedBytes - dstPerSlice) {
                        return MakeError(
                            ErrorCode::OutOfBounds,
                            "Decoded VTF exceeds safety cap ({} bytes)",
                            options.maxDecodedBytes);
                    }
                    plan.push_back(SrcSliceLoc{
                        mip, frame, face, w, hh, d,
                        cursor,
                        static_cast<size_t>(srcPerSlice),
                        static_cast<size_t>(dstPerSlice)
                    });
                    totalDstBytes += dstPerSlice;
                }
                cursor += static_cast<size_t>(srcPerSlice);
            }
        }
    }

    // Sort plan into standard GPU order: mip 0 -> mipmapCount - 1, then frame, then face.
    std::sort(plan.begin(), plan.end(), [](const SrcSliceLoc& a, const SrcSliceLoc& b) {
        if (a.mip != b.mip) return a.mip < b.mip;
        if (a.frame != b.frame) return a.frame < b.frame;
        return a.face < b.face;
    });

    VtfTexture tex{};
    tex.header = h;
    tex.gpuFormat = *gpuFmtRes;
    tex.isHdrLinear = (*gpuFmtRes == GpuTextureFormat::Rgba16Float);
    tex.pixelData.resize(static_cast<size_t>(totalDstBytes));
    tex.slices.reserve(plan.size());

    size_t dstCursor = 0;
    for (const auto& item : plan) {
        const auto srcSpan = vtfBytes.subspan(item.srcOffset, item.srcBytes);
        const auto dstSpan = std::span<std::byte>(tex.pixelData.data() + dstCursor, item.dstBytes);
        ConvertSliceToGpu(h.highResFormat, srcSpan, dstSpan, item.w * item.h * item.d);

        tex.slices.push_back(VtfMipSlice{
            item.mip,
            item.frame,
            item.face,
            item.w,
            item.h,
            item.d,
            dstCursor,
            item.dstBytes
        });
        dstCursor += item.dstBytes;
    }

    return tex;
}

} // namespace slw::formats
