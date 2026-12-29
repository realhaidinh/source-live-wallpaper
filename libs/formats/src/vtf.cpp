#include "slw/formats/vtf.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace slw::formats {

namespace {

constexpr uint32_t k_max_vtf_dimension = 16384u;
constexpr uint32_t k_max_vtf_mip_levels = 16u;
constexpr uint32_t k_max_vtf_resources = 64u;
constexpr uint32_t k_max_sheet_sequences = 256u;
constexpr uint32_t k_max_sheet_frames = 4096u;

uint32_t mip_dim(uint32_t base, uint32_t mip) noexcept {
    const uint32_t d = base >> mip;
    return d > 0u ? d : 1u;
}

// Computes exact byte size for a single 2D slice (width x height) in a given VTF image format.
// Returns 0 if format is unknown/unsupported.
uint64_t compute_vtf_slice_bytes(VtfImageFormat fmt, uint32_t w, uint32_t h) noexcept {
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t blocks = static_cast<uint64_t>((w + 3u) / 4u) * static_cast<uint64_t>((h + 3u) / 4u);

    switch (fmt) {
    case VtfImageFormat::None:
        return 0;
    case VtfImageFormat::I8:
    case VtfImageFormat::P8:
    case VtfImageFormat::A8:
        return pixels * 1ull;
    case VtfImageFormat::Rgb565:
    case VtfImageFormat::Ia88:
    case VtfImageFormat::Bgr565:
    case VtfImageFormat::Bgrx5551:
    case VtfImageFormat::Bgra4444:
    case VtfImageFormat::Bgra5551:
    case VtfImageFormat::Uv88:
        return pixels * 2ull;
    case VtfImageFormat::Rgb888:
    case VtfImageFormat::Bgr888:
    case VtfImageFormat::Rgb888Bluescreen:
    case VtfImageFormat::Bgr888Bluescreen:
        return pixels * 3ull;
    case VtfImageFormat::Rgba8888:
    case VtfImageFormat::Abgr8888:
    case VtfImageFormat::Argb8888:
    case VtfImageFormat::Bgra8888:
    case VtfImageFormat::Bgrx8888:
    case VtfImageFormat::Uvwq8888:
    case VtfImageFormat::Uvlx8888:
    case VtfImageFormat::R32F:
        return pixels * 4ull;
    case VtfImageFormat::Rgba16161616F:
    case VtfImageFormat::Rgba16161616:
        return pixels * 8ull;
    case VtfImageFormat::Rgb323232F:
        return pixels * 12ull;
    case VtfImageFormat::Rgba32323232F:
        return pixels * 16ull;
    case VtfImageFormat::Dxt1:
    case VtfImageFormat::Dxt1OneBitAlpha:
    case VtfImageFormat::Ati1N:
        return blocks * 8ull;
    case VtfImageFormat::Dxt3:
    case VtfImageFormat::Dxt5:
    case VtfImageFormat::Ati2N:
        return blocks * 16ull;
    }
    return 0;
}

Result<GpuTextureFormat> map_to_gpu_format(VtfImageFormat fmt) {
    switch (fmt) {
    case VtfImageFormat::Dxt1:
        return GpuTextureFormat::Bc1Rgb;
    case VtfImageFormat::Dxt1OneBitAlpha:
        return GpuTextureFormat::Bc1Rgba;
    case VtfImageFormat::Dxt3:
        return GpuTextureFormat::Bc2;
    case VtfImageFormat::Dxt5:
        return GpuTextureFormat::Bc3;
    case VtfImageFormat::Ati1N:
        return GpuTextureFormat::Bc4;
    case VtfImageFormat::Ati2N:
        return GpuTextureFormat::Bc5;
    case VtfImageFormat::Uv88:
        return GpuTextureFormat::Rg8Snorm;
    case VtfImageFormat::Rgba16161616F:
        return GpuTextureFormat::Rgba16Float;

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
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VTF image format '{}' ({})",
                          vtf_image_format_name(fmt), static_cast<int32_t>(fmt));
    }
}

uint64_t compute_gpu_slice_bytes(GpuTextureFormat fmt, uint32_t w, uint32_t h) noexcept {
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t blocks = static_cast<uint64_t>((w + 3u) / 4u) * static_cast<uint64_t>((h + 3u) / 4u);
    switch (fmt) {
    case GpuTextureFormat::Rgba8:
        return pixels * 4ull;
    case GpuTextureFormat::R8Unorm:
        return pixels;
    case GpuTextureFormat::Rg8Snorm:
        return pixels * 2ull;
    case GpuTextureFormat::Rgba16Float:
        return pixels * 8ull;
    case GpuTextureFormat::Bc1Rgb:
    case GpuTextureFormat::Bc1Rgba:
    case GpuTextureFormat::Bc4:
        return blocks * 8ull;
    case GpuTextureFormat::Bc2:
    case GpuTextureFormat::Bc3:
    case GpuTextureFormat::Bc5:
        return blocks * 16ull;
    }
    return 0;
}

#if SLW_ARCH_X86_64
SLW_SIMD_TARGET("avx2")
void swizzle4x8_avx2(const uint8_t* s, uint8_t* d, uint32_t pixel_count, int8_t m0, int8_t m1, int8_t m2, int8_t m3,
                     bool force_alpha_255) noexcept {

    const auto c8 = [](int v) noexcept -> char {
        return static_cast<char>(v);
    };
    const __m256i mask =
        _mm256_setr_epi8(c8(m0), c8(m1), c8(m2), c8(m3), c8(m0 + 4), c8(m1 + 4), c8(m2 + 4), c8(m3 + 4), c8(m0 + 8),
                         c8(m1 + 8), c8(m2 + 8), c8(m3 + 8), c8(m0 + 12), c8(m1 + 12), c8(m2 + 12), c8(m3 + 12), c8(m0),
                         c8(m1), c8(m2), c8(m3), c8(m0 + 4), c8(m1 + 4), c8(m2 + 4), c8(m3 + 4), c8(m0 + 8), c8(m1 + 8),
                         c8(m2 + 8), c8(m3 + 8), c8(m0 + 12), c8(m1 + 12), c8(m2 + 12), c8(m3 + 12));
    const __m256i alpha_or =
        force_alpha_255 ? _mm256_set1_epi32(static_cast<int>(0xFF000000u)) : _mm256_setzero_si256();

    size_t i = 0;
    const size_t n = pixel_count;
    for (; i + 8u <= n; i += 8u) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + i * 4u));
        v = _mm256_shuffle_epi8(v, mask);
        if (force_alpha_255) v = _mm256_or_si256(v, alpha_or);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + i * 4u), v);
    }
    for (; i < n; ++i) {
        d[i * 4u + 0u] = s[i * 4u + static_cast<size_t>(m0)];
        d[i * 4u + 1u] = s[i * 4u + static_cast<size_t>(m1)];
        d[i * 4u + 2u] = s[i * 4u + static_cast<size_t>(m2)];
        d[i * 4u + 3u] = force_alpha_255 ? 255u : s[i * 4u + static_cast<size_t>(m3)];
    }
}

SLW_SIMD_TARGET("ssse3")
void swizzle4x8_ssse3(const uint8_t* s, uint8_t* d, uint32_t pixel_count, int8_t m0, int8_t m1, int8_t m2, int8_t m3,
                      bool force_alpha_255) noexcept {

    const auto c8 = [](int v) noexcept -> char {
        return static_cast<char>(v);
    };
    const __m128i mask =
        _mm_setr_epi8(c8(m0), c8(m1), c8(m2), c8(m3), c8(m0 + 4), c8(m1 + 4), c8(m2 + 4), c8(m3 + 4), c8(m0 + 8),
                      c8(m1 + 8), c8(m2 + 8), c8(m3 + 8), c8(m0 + 12), c8(m1 + 12), c8(m2 + 12), c8(m3 + 12));
    const __m128i alpha_or = force_alpha_255 ? _mm_set1_epi32(static_cast<int>(0xFF000000u)) : _mm_setzero_si128();

    size_t i = 0;
    const size_t n = pixel_count;
    for (; i + 4u <= n; i += 4u) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i * 4u));
        v = _mm_shuffle_epi8(v, mask);
        if (force_alpha_255) v = _mm_or_si128(v, alpha_or);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i * 4u), v);
    }
    for (; i < n; ++i) {
        d[i * 4u + 0u] = s[i * 4u + static_cast<size_t>(m0)];
        d[i * 4u + 1u] = s[i * 4u + static_cast<size_t>(m1)];
        d[i * 4u + 2u] = s[i * 4u + static_cast<size_t>(m2)];
        d[i * 4u + 3u] = force_alpha_255 ? 255u : s[i * 4u + static_cast<size_t>(m3)];
    }
}

SLW_SIMD_TARGET("ssse3")
void expand3_to_4_ssse3(const uint8_t* s, uint8_t* d, uint32_t pixel_count, bool swap_rb) noexcept {

    const __m128i mask = swap_rb ? _mm_setr_epi8(2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1)
                                 : _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    const __m128i alpha_or = _mm_set1_epi32(static_cast<int>(0xFF000000u));

    // Safe 16-byte load guard: i*3 + 16 <= pixel_count*3  <=>  i + 6 <= pixel_count
    size_t i = 0;
    const size_t n = pixel_count;
    for (; i + 6u <= n; i += 4u) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i * 3u));
        v = _mm_or_si128(_mm_shuffle_epi8(v, mask), alpha_or);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + i * 4u), v);
    }
    for (; i < n; ++i) {
        d[i * 4u + 0u] = s[i * 3u + (swap_rb ? 2u : 0u)];
        d[i * 4u + 1u] = s[i * 3u + 1u];
        d[i * 4u + 2u] = s[i * 3u + (swap_rb ? 0u : 2u)];
        d[i * 4u + 3u] = 255u;
    }
}
#endif

void swizzle4x8(const uint8_t* s, uint8_t* d, uint32_t pixel_count, int8_t m0, int8_t m1, int8_t m2, int8_t m3,
                bool force_alpha_255) noexcept {
#if SLW_ARCH_X86_64
    const auto& cpu = simd::get_cpu_features();
    if (cpu.avx2 && pixel_count >= 8u) {
        swizzle4x8_avx2(s, d, pixel_count, m0, m1, m2, m3, force_alpha_255);
        return;
    }
    if (cpu.ssse3 && pixel_count >= 4u) {
        swizzle4x8_ssse3(s, d, pixel_count, m0, m1, m2, m3, force_alpha_255);
        return;
    }
#endif
    for (uint32_t i = 0; i < pixel_count; ++i) {
        d[i * 4u + 0u] = s[i * 4u + static_cast<uint32_t>(m0)];
        d[i * 4u + 1u] = s[i * 4u + static_cast<uint32_t>(m1)];
        d[i * 4u + 2u] = s[i * 4u + static_cast<uint32_t>(m2)];
        d[i * 4u + 3u] = force_alpha_255 ? 255u : s[i * 4u + static_cast<uint32_t>(m3)];
    }
}

void expand3_to_4(const uint8_t* s, uint8_t* d, uint32_t pixel_count, bool swap_rb) noexcept {
#if SLW_ARCH_X86_64
    if (simd::get_cpu_features().ssse3 && pixel_count >= 6u) {
        expand3_to_4_ssse3(s, d, pixel_count, swap_rb);
        return;
    }
#endif
    for (uint32_t i = 0; i < pixel_count; ++i) {
        d[i * 4u + 0u] = s[i * 3u + (swap_rb ? 2u : 0u)];
        d[i * 4u + 1u] = s[i * 3u + 1u];
        d[i * 4u + 2u] = s[i * 3u + (swap_rb ? 0u : 2u)];
        d[i * 4u + 3u] = 255u;
    }
}

void convert_slice_to_gpu(VtfImageFormat src_fmt, std::span<const std::byte> src, std::span<std::byte> dst,
                          uint32_t pixel_count) noexcept {

    const auto* s = reinterpret_cast<const uint8_t*>(src.data());
    auto* d = reinterpret_cast<uint8_t*>(dst.data());

    switch (src_fmt) {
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
        swizzle4x8(s, d, pixel_count, 2, 1, 0, 3, false);
        return;

    case VtfImageFormat::Bgrx8888:
        swizzle4x8(s, d, pixel_count, 2, 1, 0, 3, true);
        return;

    case VtfImageFormat::Abgr8888:
        swizzle4x8(s, d, pixel_count, 3, 2, 1, 0, false);
        return;

    case VtfImageFormat::Argb8888:
        swizzle4x8(s, d, pixel_count, 1, 2, 3, 0, false);
        return;

    case VtfImageFormat::Rgb888:
        expand3_to_4(s, d, pixel_count, false);
        return;

    case VtfImageFormat::Bgr888:
        expand3_to_4(s, d, pixel_count, true);
        return;

    case VtfImageFormat::I8:
        for (uint32_t i = 0; i < pixel_count; ++i) {
            d[i * 4 + 0] = s[i];
            d[i * 4 + 1] = s[i];
            d[i * 4 + 2] = s[i];
            d[i * 4 + 3] = 255u;
        }
        return;

    case VtfImageFormat::Ia88:
        for (uint32_t i = 0; i < pixel_count; ++i) {
            d[i * 4 + 0] = s[i * 2 + 0];
            d[i * 4 + 1] = s[i * 2 + 0];
            d[i * 4 + 2] = s[i * 2 + 0];
            d[i * 4 + 3] = s[i * 2 + 1];
        }
        return;

    case VtfImageFormat::A8:
        for (uint32_t i = 0; i < pixel_count; ++i) {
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

uint64_t compute_total_high_res_bytes(const VtfHeader& h, uint16_t face_count) noexcept {

    uint64_t total = 0;
    for (uint32_t mip = 0; mip < h.mipmap_count; ++mip) {
        const uint32_t w = mip_dim(h.width, mip);
        const uint32_t hh = mip_dim(h.height, mip);
        const uint32_t d = mip_dim(h.depth, mip);
        const uint64_t slice_bytes = compute_vtf_slice_bytes(h.high_res_format, w, hh);
        if (slice_bytes == 0) return 0;
        total += slice_bytes * static_cast<uint64_t>(d) * static_cast<uint64_t>(face_count) *
                 static_cast<uint64_t>(h.frames);
    }
    return total;
}

std::vector<VtfSheetSequence> parse_vtf_sheet_resource(std::span<const std::byte> vtf_bytes, const VtfHeader& h) {
    if (h.version_minor < 3u || h.header_size < 80u || vtf_bytes.size() < 80u) {
        return {};
    }

    const uint32_t num_resources = util::read_le<uint32_t>(vtf_bytes, 68u);
    if (num_resources > k_max_vtf_resources || !util::has_array_range(h.header_size, 80u, num_resources, 8u) ||
        !util::has_array_range(vtf_bytes, 80u, num_resources, 8u)) {
        return {};
    }

    for (uint32_t i = 0; i < num_resources; ++i) {
        const size_t entry_ofs = 80u + static_cast<size_t>(i) * 8u;
        const uint8_t t0 = std::to_integer<uint8_t>(vtf_bytes[entry_ofs + 0u]);
        const uint8_t t1 = std::to_integer<uint8_t>(vtf_bytes[entry_ofs + 1u]);
        const uint8_t t2 = std::to_integer<uint8_t>(vtf_bytes[entry_ofs + 2u]);
        const uint8_t res_flags = std::to_integer<uint8_t>(vtf_bytes[entry_ofs + 3u]);

        // Tag 0x10 0x00 0x00 = VTF_RSRC_SHEET
        if (t0 != 0x10u || t1 != 0x00u || t2 != 0x00u) {
            continue;
        }
        // Flag bit 0x02 (RSRCF_HAS_NO_DATA_CHUNK) means no external payload chunk
        if ((res_flags & 0x02u) != 0u) {
            return {};
        }

        const uint32_t res_ofs = util::read_le<uint32_t>(vtf_bytes, entry_ofs + 4u);
        if (!util::has_range(vtf_bytes, res_ofs, sizeof(uint32_t))) {
            return {};
        }
        const uint32_t chunk_size = util::read_le<uint32_t>(vtf_bytes, res_ofs);
        const size_t payload_ofs = static_cast<size_t>(res_ofs) + sizeof(uint32_t);
        if (!util::has_range(vtf_bytes, payload_ofs, chunk_size)) {
            return {};
        }

        util::BinaryReader reader(vtf_bytes.subspan(payload_ofs, chunk_size));
        int32_t version = -1;
        int32_t num_sequences = 0;
        if (!reader.read_pod(version) || !reader.read_pod(num_sequences)) {
            return {};
        }
        if ((version != 0 && version != 1) || num_sequences <= 0 ||
            static_cast<uint32_t>(num_sequences) > k_max_sheet_sequences) {
            return {};
        }

        const size_t seq_count = static_cast<size_t>(num_sequences);
        if (!util::has_array_range(reader.remaining(), 0u, seq_count, 16u)) {
            return {};
        }

        const size_t frame_bytes = (version == 0) ? (5u * sizeof(float)) : (17u * sizeof(float));
        std::vector<VtfSheetSequence> sequences;
        sequences.reserve(seq_count);

        for (size_t s = 0; s < seq_count; ++s) {
            uint32_t seq_id = 0;
            uint32_t clamp_raw = 0;
            uint32_t num_frames = 0;
            float total_time = 0.0f;
            if (!reader.read_pod(seq_id) || !reader.read_pod(clamp_raw) || !reader.read_pod(num_frames) ||
                !reader.read_pod(total_time) || !std::isfinite(total_time)) {
                return {};
            }
            if (num_frames > k_max_sheet_frames || !util::has_array_range(reader.remaining(), 0u, num_frames, frame_bytes)) {
                return {};
            }

            VtfSheetSequence seq{};
            seq.sequence_id = seq_id;
            seq.clamp = (clamp_raw != 0u);
            seq.frames.reserve(num_frames);

            for (uint32_t f = 0; f < num_frames; ++f) {
                float duration = 0.0f;
                float uv[4] = {};
                if (!reader.read_pod(duration) || !reader.read_pod(uv)) {
                    return {};
                }
                if (version == 1) {
                    float extra_uv[12] = {};
                    if (!reader.read_pod(extra_uv)) {
                        return {};
                    }
                }
                if (!std::isfinite(duration) || !std::isfinite(uv[0]) || !std::isfinite(uv[1]) ||
                    !std::isfinite(uv[2]) || !std::isfinite(uv[3])) {
                    return {};
                }
                seq.frames.push_back(
                    VtfSheetFrame{ glm::vec4(uv[0], uv[1], uv[2], uv[3]), std::max(0.0f, duration) });
            }

            sequences.push_back(std::move(seq));
        }

        return sequences;
    }

    return {};
}

} // namespace

std::string_view vtf_image_format_name(VtfImageFormat fmt) noexcept {
    switch (fmt) {
    case VtfImageFormat::None:
        return "NONE";
    case VtfImageFormat::Rgba8888:
        return "RGBA8888";
    case VtfImageFormat::Abgr8888:
        return "ABGR8888";
    case VtfImageFormat::Rgb888:
        return "RGB888";
    case VtfImageFormat::Bgr888:
        return "BGR888";
    case VtfImageFormat::Rgb565:
        return "RGB565";
    case VtfImageFormat::I8:
        return "I8";
    case VtfImageFormat::Ia88:
        return "IA88";
    case VtfImageFormat::P8:
        return "P8";
    case VtfImageFormat::A8:
        return "A8";
    case VtfImageFormat::Rgb888Bluescreen:
        return "RGB888_BLUESCREEN";
    case VtfImageFormat::Bgr888Bluescreen:
        return "BGR888_BLUESCREEN";
    case VtfImageFormat::Argb8888:
        return "ARGB8888";
    case VtfImageFormat::Bgra8888:
        return "BGRA8888";
    case VtfImageFormat::Dxt1:
        return "DXT1";
    case VtfImageFormat::Dxt3:
        return "DXT3";
    case VtfImageFormat::Dxt5:
        return "DXT5";
    case VtfImageFormat::Bgrx8888:
        return "BGRX8888";
    case VtfImageFormat::Bgr565:
        return "BGR565";
    case VtfImageFormat::Bgrx5551:
        return "BGRX5551";
    case VtfImageFormat::Bgra4444:
        return "BGRA4444";
    case VtfImageFormat::Dxt1OneBitAlpha:
        return "DXT1_ONEBITALPHA";
    case VtfImageFormat::Bgra5551:
        return "BGRA5551";
    case VtfImageFormat::Uv88:
        return "UV88";
    case VtfImageFormat::Uvwq8888:
        return "UVWQ8888";
    case VtfImageFormat::Rgba16161616F:
        return "RGBA16161616F";
    case VtfImageFormat::Rgba16161616:
        return "RGBA16161616";
    case VtfImageFormat::Uvlx8888:
        return "UVLX8888";
    case VtfImageFormat::R32F:
        return "R32F";
    case VtfImageFormat::Rgb323232F:
        return "RGB323232F";
    case VtfImageFormat::Rgba32323232F:
        return "RGBA32323232F";
    case VtfImageFormat::Ati2N:
        return "ATI2N";
    case VtfImageFormat::Ati1N:
        return "ATI1N";
    }
    return "UNKNOWN";
}

std::string_view gpu_texture_format_name(GpuTextureFormat fmt) noexcept {
    switch (fmt) {
    case GpuTextureFormat::Rgba8:
        return "RGBA8";
    case GpuTextureFormat::Rg8Snorm:
        return "RG8_SNORM";
    case GpuTextureFormat::Rgba16Float:
        return "RGBA16_SFLOAT";
    case GpuTextureFormat::Bc1Rgb:
        return "BC1_RGB";
    case GpuTextureFormat::Bc1Rgba:
        return "BC1_RGBA";
    case GpuTextureFormat::Bc2:
        return "BC2";
    case GpuTextureFormat::Bc3:
        return "BC3";
    case GpuTextureFormat::Bc4:
        return "BC4";
    case GpuTextureFormat::Bc5:
        return "BC5";
    case GpuTextureFormat::R8Unorm:
        return "R8_UNORM";
    }
    return "UNKNOWN";
}

std::span<const std::byte> VtfTexture::slice_data(uint32_t mip_level, uint32_t frame, uint32_t face) const noexcept {
    for (const auto& s : slices) {
        if (s.mip_level == mip_level && s.frame == frame && s.face == face) {
            if (s.data_offset <= pixel_data.size() && s.data_size <= pixel_data.size() - s.data_offset) {
                return std::span<const std::byte>(pixel_data.data() + s.data_offset, s.data_size);
            }
            return {};
        }
    }
    return {};
}

Result<VtfHeader> inspect_vtf_header(std::span<const std::byte> vtf_bytes) {
    constexpr size_t k_min_vtf_header_size = 64;
    if (vtf_bytes.size() < k_min_vtf_header_size) {
        return make_error(ErrorCode::OutOfBounds, "VTF buffer smaller than 64-byte header ({} bytes)",
                          vtf_bytes.size());
    }
    if (std::memcmp(vtf_bytes.data(), "VTF\0", 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid VTF signature");
    }

    VtfHeader h{};
    h.version_major = util::read_le<uint32_t>(vtf_bytes, 4);
    h.version_minor = util::read_le<uint32_t>(vtf_bytes, 8);
    h.header_size = util::read_le<uint32_t>(vtf_bytes, 12);

    if (h.version_major != 7u || h.version_minor > 5u) {
        return make_error(ErrorCode::UnsupportedFeature, "Unsupported VTF version {}.{}", h.version_major,
                          h.version_minor);
    }
    if (h.header_size < k_min_vtf_header_size || h.header_size > vtf_bytes.size()) {
        return make_error(ErrorCode::OutOfBounds, "VTF headerSize {} invalid for buffer of {} bytes", h.header_size,
                          vtf_bytes.size());
    }

    h.width = util::read_le<uint16_t>(vtf_bytes, 16);
    h.height = util::read_le<uint16_t>(vtf_bytes, 18);
    h.flags = util::read_le<uint32_t>(vtf_bytes, 20);
    h.frames = util::read_le<uint16_t>(vtf_bytes, 24);
    h.first_frame = util::read_le<uint16_t>(vtf_bytes, 26);
    // 4 bytes padding at 28..31
    h.reflectivity = glm::vec3(util::read_le<float>(vtf_bytes, 32), util::read_le<float>(vtf_bytes, 36),
                               util::read_le<float>(vtf_bytes, 40));
    // 4 bytes padding at 44..47
    h.bumpmap_scale = util::read_le<float>(vtf_bytes, 48);
    h.high_res_format = static_cast<VtfImageFormat>(util::read_le<int32_t>(vtf_bytes, 52));
    h.mipmap_count = std::to_integer<uint8_t>(vtf_bytes[56]);
    h.low_res_format = static_cast<VtfImageFormat>(util::read_le<int32_t>(vtf_bytes, 57));
    h.low_res_width = std::to_integer<uint8_t>(vtf_bytes[61]);
    h.low_res_height = std::to_integer<uint8_t>(vtf_bytes[62]);

    if (h.width == 0 || h.height == 0 || h.width > k_max_vtf_dimension || h.height > k_max_vtf_dimension) {
        return make_error(ErrorCode::InvalidFormat, "Invalid VTF dimensions {}x{}", h.width, h.height);
    }
    if (h.frames == 0) {
        return make_error(ErrorCode::InvalidFormat, "VTF frame count cannot be 0");
    }
    if (h.mipmap_count == 0 || h.mipmap_count > k_max_vtf_mip_levels) {
        return make_error(ErrorCode::InvalidFormat, "Invalid VTF mipmap count {}", h.mipmap_count);
    }

    h.depth = 1;
    if (h.version_minor >= 2u) {
        if (vtf_bytes.size() < 65 || h.header_size < 65) {
            return make_error(ErrorCode::OutOfBounds, "VTF v7.2+ truncated before depth field");
        }
        h.depth = util::read_le<uint16_t>(vtf_bytes, 63);
        if (h.depth == 0) h.depth = 1;
    }

    // Locate high-res image payload offset
    bool found_high_res_resource = false;
    if (h.version_minor >= 3u) {
        if (h.header_size < 80 || vtf_bytes.size() < 80) {
            return make_error(ErrorCode::OutOfBounds, "VTF v7.3+ header smaller than 80 bytes");
        }
        const uint32_t num_resources = util::read_le<uint32_t>(vtf_bytes, 68);
        if (num_resources > k_max_vtf_resources) {
            return make_error(ErrorCode::InvalidFormat, "VTF resource count {} exceeds safety cap", num_resources);
        }
        const size_t dir_end = 80u + static_cast<size_t>(num_resources) * 8u;
        if (dir_end > h.header_size || dir_end > vtf_bytes.size()) {
            return make_error(ErrorCode::OutOfBounds, "VTF v7.3+ resource directory exceeds header bounds");
        }

        for (uint32_t i = 0; i < num_resources; ++i) {
            const size_t entry_ofs = 80u + static_cast<size_t>(i) * 8u;
            const uint8_t t0 = std::to_integer<uint8_t>(vtf_bytes[entry_ofs + 0]);
            const uint8_t t1 = std::to_integer<uint8_t>(vtf_bytes[entry_ofs + 1]);
            const uint8_t t2 = std::to_integer<uint8_t>(vtf_bytes[entry_ofs + 2]);
            const uint32_t res_ofs = util::read_le<uint32_t>(vtf_bytes, entry_ofs + 4);
            // Tag 0x30 0x00 0x00 = High-res image data resource
            if (t0 == 0x30u && t1 == 0x00u && t2 == 0x00u) {
                h.high_res_data_offset = res_ofs;
                found_high_res_resource = true;
                break;
            }
        }
    }

    if (!found_high_res_resource) {
        uint64_t low_res_bytes = 0;
        if (h.low_res_format != VtfImageFormat::None && h.low_res_width > 0 && h.low_res_height > 0) {
            low_res_bytes = compute_vtf_slice_bytes(h.low_res_format, h.low_res_width, h.low_res_height);
        }
        h.high_res_data_offset = static_cast<uint64_t>(h.header_size) + low_res_bytes;
    }

    if (h.high_res_data_offset > vtf_bytes.size()) {
        return make_error(ErrorCode::OutOfBounds, "VTF high-res data offset {} exceeds file size {}",
                          h.high_res_data_offset, vtf_bytes.size());
    }

    // Determine cubemap face count (6 normally, or 7 with legacy spheremap on v7.1-7.4 if exact size matches)
    if (h.is_cubemap()) {
        h.faces = 6;
        if (h.version_minor < 5u && h.first_frame != 0xFFFFu) {
            const uint64_t avail = vtf_bytes.size() - h.high_res_data_offset;
            const uint64_t bytes7 = compute_total_high_res_bytes(h, 7);
            if (bytes7 > 0 && bytes7 == avail) {
                h.faces = 7;
            }
        }
    } else {
        h.faces = 1;
    }

    return h;
}

Result<VtfTexture> parse_vtf(std::span<const std::byte> vtf_bytes, const VtfDecodeOptions& options) {
    auto hdr_res = inspect_vtf_header(vtf_bytes);
    if (!hdr_res) return std::unexpected(hdr_res.error());
    const VtfHeader& h = *hdr_res;

    auto gpu_fmt_res = map_to_gpu_format(h.high_res_format);
    if (!gpu_fmt_res) return std::unexpected(gpu_fmt_res.error());

    const uint64_t total_src_bytes = compute_total_high_res_bytes(h, h.faces);
    if (total_src_bytes == 0) {
        return make_error(ErrorCode::InvalidFormat, "VTF high-res image size evaluated to 0");
    }
    if (total_src_bytes > vtf_bytes.size() - h.high_res_data_offset) {
        return make_error(ErrorCode::OutOfBounds,
                          "VTF high-res image data ({} bytes at offset {}) exceeds file size {}", total_src_bytes,
                          h.high_res_data_offset, vtf_bytes.size());
    }

    const uint32_t frames_to_decode = options.decode_all_frames ? h.frames : 1u;
    const uint32_t faces_to_decode = h.is_cubemap() ? 6u : 1u;

    // Precompute source offsets (VTF stores smallest mip first: mipmap_count - 1 down to 0)
    // and output offsets (GPU order: mip 0 largest -> mipmap_count - 1 smallest).
    struct SrcSliceLoc {
        uint32_t mip = 0;
        uint32_t frame = 0;
        uint32_t face = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t d = 1;
        size_t src_offset = 0;
        size_t src_bytes = 0;
        size_t dst_bytes = 0;
    };

    std::vector<SrcSliceLoc> plan;
    plan.reserve(static_cast<size_t>(h.mipmap_count) * frames_to_decode * faces_to_decode);

    size_t cursor = static_cast<size_t>(h.high_res_data_offset);
    uint64_t total_dst_bytes = 0;

    for (int32_t mip_idx = static_cast<int32_t>(h.mipmap_count) - 1; mip_idx >= 0; --mip_idx) {
        const uint32_t mip = static_cast<uint32_t>(mip_idx);
        const uint32_t w = mip_dim(h.width, mip);
        const uint32_t hh = mip_dim(h.height, mip);
        const uint32_t d = mip_dim(h.depth, mip);

        const uint64_t src_per_slice = compute_vtf_slice_bytes(h.high_res_format, w, hh) * static_cast<uint64_t>(d);
        const uint64_t dst_per_slice = compute_gpu_slice_bytes(*gpu_fmt_res, w, hh) * static_cast<uint64_t>(d);

        for (uint32_t frame = 0; frame < h.frames; ++frame) {
            for (uint32_t face = 0; face < h.faces; ++face) {
                if (src_per_slice > vtf_bytes.size() - cursor) {
                    return make_error(ErrorCode::OutOfBounds, "VTF mip {} frame {} face {} truncated", mip, frame,
                                      face);
                }

                if (frame < frames_to_decode && face < faces_to_decode) {
                    if (dst_per_slice > options.max_decoded_bytes ||
                        total_dst_bytes > options.max_decoded_bytes - dst_per_slice) {
                        return make_error(ErrorCode::OutOfBounds, "Decoded VTF exceeds safety cap ({} bytes)",
                                          options.max_decoded_bytes);
                    }
                    plan.push_back(SrcSliceLoc{ mip, frame, face, w, hh, d, cursor, static_cast<size_t>(src_per_slice),
                                                static_cast<size_t>(dst_per_slice) });
                    total_dst_bytes += dst_per_slice;
                }
                cursor += static_cast<size_t>(src_per_slice);
            }
        }
    }

    // Sort plan into standard GPU order: mip 0 -> mipmap_count - 1, then frame, then face.
    std::sort(plan.begin(), plan.end(), [](const SrcSliceLoc& a, const SrcSliceLoc& b) {
        if (a.mip != b.mip) return a.mip < b.mip;
        if (a.frame != b.frame) return a.frame < b.frame;
        return a.face < b.face;
    });

    VtfTexture tex{};
    tex.header = h;
    tex.gpu_format = *gpu_fmt_res;
    tex.is_hdr_linear = (*gpu_fmt_res == GpuTextureFormat::Rgba16Float);
    tex.pixel_data.resize(static_cast<size_t>(total_dst_bytes));
    tex.slices.reserve(plan.size());

    size_t dst_cursor = 0;
    for (const auto& item : plan) {
        const auto src_span = vtf_bytes.subspan(item.src_offset, item.src_bytes);
        const auto dst_span = std::span<std::byte>(tex.pixel_data.data() + dst_cursor, item.dst_bytes);
        convert_slice_to_gpu(h.high_res_format, src_span, dst_span, item.w * item.h * item.d);

        tex.slices.push_back(
            VtfMipSlice{ item.mip, item.frame, item.face, item.w, item.h, item.d, dst_cursor, item.dst_bytes });
        dst_cursor += item.dst_bytes;
    }

    tex.sheet_sequences = parse_vtf_sheet_resource(vtf_bytes, h);
    return tex;
}

} // namespace slw::formats
