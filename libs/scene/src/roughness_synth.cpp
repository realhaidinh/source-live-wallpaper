#include "slw/scene/roughness_synth.hpp"

#include "slw/core/binary_reader.hpp"
#include "slw/core/string_util.hpp"

#include <glm/geometric.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace slw::scene {
namespace {

constexpr float k_min_roughness = 0.04f;
constexpr float k_max_roughness = 0.95f;

struct DecodedImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<glm::vec4> pixels;

    [[nodiscard]] bool valid() const noexcept {
        return width > 0u && height > 0u && pixels.size() == static_cast<size_t>(width) * height;
    }
};

[[nodiscard]] float lookup_surfaceprop_roughness(std::string_view prop) noexcept {
    using util::equals_ignore_case;

    if (equals_ignore_case(prop, "glass") || equals_ignore_case(prop, "ice") ||
        equals_ignore_case(prop, "combine_glass")) {
        return 0.08f;
    }
    if (equals_ignore_case(prop, "tile") || equals_ignore_case(prop, "porcelain") ||
        equals_ignore_case(prop, "water")) {
        return 0.22f;
    }
    if (equals_ignore_case(prop, "metal") || equals_ignore_case(prop, "combine_metal") ||
        equals_ignore_case(prop, "solidmetal") || equals_ignore_case(prop, "metalpanel") ||
        equals_ignore_case(prop, "metalvent") || equals_ignore_case(prop, "metalgrate") ||
        equals_ignore_case(prop, "metal_box")) {
        return 0.30f;
    }
    if (equals_ignore_case(prop, "plastic") || equals_ignore_case(prop, "rubber") ||
        equals_ignore_case(prop, "plastic_box") || equals_ignore_case(prop, "plastic_barrel")) {
        return 0.42f;
    }
    if (equals_ignore_case(prop, "wood") || equals_ignore_case(prop, "plaster") ||
        equals_ignore_case(prop, "wood_plank") || equals_ignore_case(prop, "wood_box") ||
        equals_ignore_case(prop, "wood_crate") || equals_ignore_case(prop, "wood_panel") ||
        equals_ignore_case(prop, "wood_solid")) {
        return 0.58f;
    }
    if (equals_ignore_case(prop, "concrete") || equals_ignore_case(prop, "rock") || equals_ignore_case(prop, "brick") ||
        equals_ignore_case(prop, "asphalt") || equals_ignore_case(prop, "dirt") || equals_ignore_case(prop, "gravel") ||
        equals_ignore_case(prop, "sand") || equals_ignore_case(prop, "mud")) {
        return 0.68f;
    }
    return 0.45f;
}

[[nodiscard]] glm::vec3 unpack_rgb565(uint16_t c) noexcept {
    const float r = static_cast<float>((c >> 11u) & 0x1Fu) / 31.0f;
    const float g = static_cast<float>((c >> 5u) & 0x3Fu) / 63.0f;
    const float b = static_cast<float>(c & 0x1Fu) / 31.0f;
    return glm::vec3(r, g, b);
}

void decode_bc1_block(std::span<const std::byte> data, size_t offset, bool force_4color, bool transparent_black,
                      std::array<glm::vec4, 16>& out_texels) noexcept {
    const uint16_t c0_raw = util::read_u16_le(data, offset);
    const uint16_t c1_raw = util::read_u16_le(data, offset + 2u);
    const uint32_t indices = util::read_u32_le(data, offset + 4u);

    const glm::vec3 c0 = unpack_rgb565(c0_raw);
    const glm::vec3 c1 = unpack_rgb565(c1_raw);

    std::array<glm::vec4, 4> palette{};
    palette[0] = glm::vec4(c0, 1.0f);
    palette[1] = glm::vec4(c1, 1.0f);
    if (force_4color || c0_raw > c1_raw) {
        palette[2] = glm::vec4((2.0f * c0 + c1) / 3.0f, 1.0f);
        palette[3] = glm::vec4((c0 + 2.0f * c1) / 3.0f, 1.0f);
    } else {
        palette[2] = glm::vec4(0.5f * (c0 + c1), 1.0f);
        palette[3] = glm::vec4(0.0f, 0.0f, 0.0f, transparent_black ? 0.0f : 1.0f);
    }

    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t code = (indices >> (i * 2u)) & 0x3u;
        out_texels[i] = palette[code];
    }
}

void decode_bc4_block(std::span<const std::byte> data, size_t offset, std::array<float, 16>& out_values) noexcept {
    const uint8_t a0 = std::to_integer<uint8_t>(data[offset]);
    const uint8_t a1 = std::to_integer<uint8_t>(data[offset + 1u]);

    std::array<float, 8> palette{};
    palette[0] = static_cast<float>(a0) / 255.0f;
    palette[1] = static_cast<float>(a1) / 255.0f;
    if (a0 > a1) {
        for (uint32_t i = 1u; i <= 6u; ++i) {
            const float v =
                (static_cast<float>(7u - i) * static_cast<float>(a0) + static_cast<float>(i) * static_cast<float>(a1)) /
                (7.0f * 255.0f);
            palette[i + 1u] = v;
        }
    } else {
        for (uint32_t i = 1u; i <= 4u; ++i) {
            const float v =
                (static_cast<float>(5u - i) * static_cast<float>(a0) + static_cast<float>(i) * static_cast<float>(a1)) /
                (5.0f * 255.0f);
            palette[i + 1u] = v;
        }
        palette[6] = 0.0f;
        palette[7] = 1.0f;
    }

    uint64_t idx_bits = 0u;
    for (uint32_t b = 0u; b < 6u; ++b) {
        idx_bits |= static_cast<uint64_t>(std::to_integer<uint8_t>(data[offset + 2u + b])) << (8u * b);
    }

    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t code = static_cast<uint32_t>((idx_bits >> (i * 3u)) & 0x7u);
        out_values[i] = palette[code];
    }
}

[[nodiscard]] DecodedImage decode_vtf_mip0(const formats::VtfTexture* tex, bool normals = false) {
    if (!tex) return {};
    const auto slice = tex->slice_data(0u, 0u, 0u);
    if (slice.empty()) return {};
    const auto mip = std::find_if(tex->slices.begin(), tex->slices.end(),
                                  [](const auto& s) { return s.mip_level == 0u && s.frame == 0u && s.face == 0u; });
    if (mip == tex->slices.end() || !mip->width || !mip->height || mip->width > 16384u || mip->height > 16384u) {
        return {};
    }

    using formats::GpuTextureFormat;
    const auto format = tex->gpu_format;
    uint32_t block_dim = 1;
    size_t stride = 0;
    switch (format) {
    case GpuTextureFormat::Rgba8:
        stride = 4u;
        break;
    case GpuTextureFormat::Rg8Snorm:
        stride = 2u;
        break;
    case GpuTextureFormat::R8Unorm:
        stride = 1u;
        break;
    case GpuTextureFormat::Bc1Rgb:
    case GpuTextureFormat::Bc1Rgba:
    case GpuTextureFormat::Bc4:
        block_dim = 4u;
        stride = 8u;
        break;
    case GpuTextureFormat::Bc3:
    case GpuTextureFormat::Bc5:
        block_dim = 4u;
        stride = 16u;
        break;
    default:
        return {};
    }

    const uint32_t w = mip->width;
    const uint32_t h = mip->height;
    const uint32_t blocks_x = (w + block_dim - 1u) / block_dim;
    const uint32_t blocks_y = (h + block_dim - 1u) / block_dim;
    if (!util::has_array_range(slice, 0u, static_cast<size_t>(blocks_x) * blocks_y, stride)) return {};

    // Stream texels directly into a capped box filter. Even a 16K input uses at most
    // 512 x 512 float4s plus one BC block. Normalize source normals before averaging,
    // retaining the mean length for Toksvig and alpha for $normalmapalphaenvmapmask.
    DecodedImage img{};
    img.width = std::min(w, k_max_roughness_dimension);
    img.height = std::min(h, k_max_roughness_dimension);
    img.pixels.resize(static_cast<size_t>(img.width) * img.height, glm::vec4(0.0f));
    const bool reduce = w != img.width || h != img.height;
    const auto store = [&](uint32_t x, uint32_t y, glm::vec4 c) {
        if (normals) {
            const glm::vec3 n = glm::vec3(c) * 2.0f - 1.0f;
            const float len = glm::length(n);
            c = glm::vec4(len > 1e-4f ? n / len : glm::vec3(0.0f, 0.0f, 1.0f), c.a);
        }
        if (reduce) {
            img.pixels[static_cast<size_t>(y * img.height / h) * img.width + x * img.width / w] += c;
        } else {
            img.pixels[static_cast<size_t>(y) * w + x] = c;
        }
    };
    const auto normal_z = [](float x, float y) {
        return std::sqrt(std::max(0.0f, 1.0f - x * x - y * y));
    };
    if (block_dim == 1u) {
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t off = (static_cast<size_t>(y) * w + x) * stride;
                const auto channel = [&](size_t i) {
                    return std::to_integer<uint8_t>(slice[off + i]) / 255.0f;
                };
                if (format == GpuTextureFormat::Rgba8) {
                    store(x, y, { channel(0), channel(1), channel(2), channel(3) });
                } else if (format == GpuTextureFormat::Rg8Snorm) {
                    const float nx = std::max(-1.0f, std::to_integer<int8_t>(slice[off]) / 127.0f);
                    const float ny = std::max(-1.0f, std::to_integer<int8_t>(slice[off + 1]) / 127.0f);
                    store(x, y, { nx * 0.5f + 0.5f, ny * 0.5f + 0.5f, normal_z(nx, ny) * 0.5f + 0.5f, 1.0f });
                } else {
                    store(x, y, glm::vec4(glm::vec3(channel(0)), 1.0f));
                }
            }
        }
    } else {
        std::array<glm::vec4, 16> colors{};
        std::array<float, 16> first{}, second{};
        for (uint32_t by = 0; by < blocks_y; ++by) {
            for (uint32_t bx = 0; bx < blocks_x; ++bx) {
                const size_t off = (static_cast<size_t>(by) * blocks_x + bx) * stride;
                if (format == GpuTextureFormat::Bc1Rgb || format == GpuTextureFormat::Bc1Rgba) {
                    decode_bc1_block(slice, off, false, format == GpuTextureFormat::Bc1Rgba, colors);
                } else {
                    decode_bc4_block(slice, off, first);
                    if (format == GpuTextureFormat::Bc3) decode_bc1_block(slice, off + 8u, true, false, colors);
                    if (format == GpuTextureFormat::Bc5) decode_bc4_block(slice, off + 8u, second);
                }
                for (uint32_t py = 0; py < 4u && by * 4u + py < h; ++py) {
                    for (uint32_t px = 0; px < 4u && bx * 4u + px < w; ++px) {
                        const size_t i = py * 4u + px;
                        glm::vec4 c;
                        if (format == GpuTextureFormat::Bc4) {
                            c = glm::vec4(glm::vec3(first[i]), 1.0f);
                        } else if (format == GpuTextureFormat::Bc5) {
                            const float nz = normal_z(first[i] * 2.0f - 1.0f, second[i] * 2.0f - 1.0f);
                            c = glm::vec4(first[i], second[i], nz * 0.5f + 0.5f, 1.0f);
                        } else {
                            c = colors[i];
                            if (format == GpuTextureFormat::Bc3) c.a = first[i];
                        }
                        store(bx * 4u + px, by * 4u + py, c);
                    }
                }
            }
        }
    }

    if (reduce) {
        // Bin i contains source indices [ceil(i * src/dst), ceil((i+1) * src/dst)).
        const auto count = [](uint32_t i, uint32_t src, uint32_t dst) {
            return ((i + 1u) * src + dst - 1u) / dst - (i * src + dst - 1u) / dst;
        };
        for (uint32_t y = 0; y < img.height; ++y) {
            const uint32_t rows = count(y, h, img.height);
            for (uint32_t x = 0; x < img.width; ++x) {
                img.pixels[static_cast<size_t>(y) * img.width + x] /= static_cast<float>(rows * count(x, w, img.width));
            }
        }
    }
    return img;
}

[[nodiscard]] float toksvig_variance(glm::vec3 mean) noexcept {
    const float len = std::min(glm::length(mean), 1.0f);
    return (1.0f - len) / std::max(len, 1e-4f);
}

[[nodiscard]] uint32_t wrap_index(int32_t i, uint32_t dim) noexcept {
    const int32_t d = static_cast<int32_t>(dim);
    int32_t m = i % d;
    if (m < 0) m += d;
    return static_cast<uint32_t>(m);
}

[[nodiscard]] glm::vec4 sample_bilinear(const DecodedImage& img, float u, float v) noexcept {
    const float fx = u * static_cast<float>(img.width) - 0.5f;
    const float fy = v * static_cast<float>(img.height) - 0.5f;
    const int32_t x0 = static_cast<int32_t>(std::floor(fx));
    const int32_t y0 = static_cast<int32_t>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const uint32_t ux0 = wrap_index(x0, img.width);
    const uint32_t ux1 = wrap_index(x0 + 1, img.width);
    const uint32_t uy0 = wrap_index(y0, img.height);
    const uint32_t uy1 = wrap_index(y0 + 1, img.height);

    const glm::vec4 c00 = img.pixels[static_cast<size_t>(uy0) * img.width + ux0];
    const glm::vec4 c10 = img.pixels[static_cast<size_t>(uy0) * img.width + ux1];
    const glm::vec4 c01 = img.pixels[static_cast<size_t>(uy1) * img.width + ux0];
    const glm::vec4 c11 = img.pixels[static_cast<size_t>(uy1) * img.width + ux1];

    const glm::vec4 c0 = c00 + (c10 - c00) * tx;
    const glm::vec4 c1 = c01 + (c11 - c01) * tx;
    return c0 + (c1 - c0) * ty;
}

[[nodiscard]] std::byte quantize_roughness(float r) noexcept {
    const float clamped = std::clamp(r, 0.0f, 1.0f);
    const auto q = static_cast<uint8_t>(std::clamp(static_cast<int32_t>(std::lround(clamped * 255.0f)), 0, 255));
    return static_cast<std::byte>(q);
}

} // namespace

float derive_base_roughness(const formats::VmtMaterial& vmt) noexcept {
    float roughness = lookup_surfaceprop_roughness(vmt.surface_prop);

    if (vmt.phong) {
        const float exp = std::max(vmt.phong_exponent, 0.1f);
        roughness = std::clamp(std::sqrt(2.0f / (exp + 2.0f)), k_min_roughness, k_max_roughness);
    }

    // Higher $envmapcontrast indicates a sharper, smoother reflection response.
    const float contrast = std::clamp(vmt.env_map_contrast, 0.0f, 1.0f);
    roughness *= (1.0f - 0.25f * contrast);

    // Very dark $envmaptint nudges the surface slightly rougher.
    const float tint_lum = std::clamp(
        0.2126f * vmt.env_map_tint.r + 0.7152f * vmt.env_map_tint.g + 0.0722f * vmt.env_map_tint.b, 0.0f, 1.0f);
    if (tint_lum < 0.25f) {
        const float dark_t = (0.25f - tint_lum) / 0.25f;
        roughness = std::lerp(roughness, 0.90f, 0.25f * dark_t);
    }

    return std::clamp(roughness, k_min_roughness, k_max_roughness);
}

bool material_needs_roughness_map(const RoughnessSynthInputs& in) noexcept {
    return in.phong_exp_tex != nullptr || in.env_mask_tex != nullptr || in.bump_tex != nullptr ||
           (in.base_tex != nullptr && in.base_alpha_env_map_mask);
}

formats::VtfTexture synthesize_roughness_map(const RoughnessSynthInputs& in) {
    const DecodedImage base_img = in.base_alpha_env_map_mask ? decode_vtf_mip0(in.base_tex) : DecodedImage{};
    const DecodedImage bump_img = decode_vtf_mip0(in.bump_tex, !in.bump_is_ssbump);
    const DecodedImage env_mask_img = decode_vtf_mip0(in.env_mask_tex);
    const DecodedImage phong_exp_img = decode_vtf_mip0(in.phong_exp_tex);

    uint32_t max_w = 0u;
    uint32_t max_h = 0u;
    for (const DecodedImage* img : { &base_img, &bump_img, &env_mask_img, &phong_exp_img }) {
        if (img->valid()) {
            max_w = std::max(max_w, img->width);
            max_h = std::max(max_h, img->height);
        }
    }

    if (max_w == 0u || max_h == 0u) return {};
    const uint32_t out_w = max_w;
    const uint32_t out_h = max_h;

    const bool has_toksvig_normals = bump_img.valid() && !in.bump_is_ssbump;
    const size_t mip0_count = static_cast<size_t>(out_w) * out_h;

    std::vector<float> cur_r_sq(mip0_count);
    std::vector<glm::vec3> cur_normals;
    if (has_toksvig_normals) {
        cur_normals.resize(mip0_count);
    }

    const float clamped_base = std::clamp(in.base_roughness, k_min_roughness, k_max_roughness);
    for (uint32_t y = 0u; y < out_h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(out_h);
        for (uint32_t x = 0u; x < out_w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(out_w);
            const size_t idx = static_cast<size_t>(y) * out_w + x;

            float r = clamped_base;
            if (phong_exp_img.valid()) {
                const glm::vec4 pe = sample_bilinear(phong_exp_img, u, v);
                const float exp = std::max(pe.r * 150.0f, 0.1f);
                r = std::clamp(std::sqrt(2.0f / (exp + 2.0f)), k_min_roughness, k_max_roughness);
            }

            std::optional<float> mask;
            if (env_mask_img.valid()) {
                mask = std::clamp(sample_bilinear(env_mask_img, u, v).r, 0.0f, 1.0f);
            } else if (in.normal_map_alpha_env_map_mask && bump_img.valid()) {
                mask = std::clamp(sample_bilinear(bump_img, u, v).a, 0.0f, 1.0f);
            } else if (in.base_alpha_env_map_mask && base_img.valid()) {
                mask = std::clamp(1.0f - sample_bilinear(base_img, u, v).a, 0.0f, 1.0f);
            }

            if (mask.has_value()) {
                const float m = *mask;
                const float r_smooth = r * 0.55f;
                const float r_rough = std::lerp(r, 0.90f, 1.0f - m);
                r = std::clamp(std::lerp(r_rough, r_smooth, m), k_min_roughness, k_max_roughness);
            }

            cur_r_sq[idx] = r * r;

            if (has_toksvig_normals) {
                cur_normals[idx] = glm::vec3(sample_bilinear(bump_img, u, v));
            }
        }
    }

    formats::VtfTexture out{};
    out.header.version_major = 7u;
    out.header.version_minor = 3u;
    out.header.width = static_cast<uint16_t>(out_w);
    out.header.height = static_cast<uint16_t>(out_h);
    out.header.depth = 1u;
    out.header.frames = 1u;
    out.header.faces = 1u;
    out.gpu_format = formats::GpuTextureFormat::R8Unorm;
    out.is_hdr_linear = false;

    // Reserve roughly 1.35x mip0 size for the full mip chain.
    out.pixel_data.reserve(mip0_count + mip0_count / 2u + 16u);

    uint32_t cur_w = out_w;
    uint32_t cur_h = out_h;
    uint32_t mip_level = 0u;

    // Emit mip 0
    {
        const size_t offset = out.pixel_data.size();
        out.pixel_data.resize(offset + mip0_count);
        for (size_t i = 0u; i < mip0_count; ++i) {
            // Add variance only on emission. Coarser levels filter the underlying
            // roughness and mean normals separately to avoid counting it twice.
            const float variance = has_toksvig_normals ? toksvig_variance(cur_normals[i]) : 0.0f;
            out.pixel_data[offset + i] = quantize_roughness(std::sqrt(std::clamp(cur_r_sq[i] + variance, 0.0f, 1.0f)));
        }
        out.slices.push_back(formats::VtfMipSlice{
            .mip_level = mip_level,
            .frame = 0u,
            .face = 0u,
            .width = cur_w,
            .height = cur_h,
            .depth = 1u,
            .data_offset = offset,
            .data_size = mip0_count,
        });
    }

    // Downsample mip chain with Toksvig normal variance folding
    while (cur_w > 1u || cur_h > 1u) {
        ++mip_level;
        const uint32_t next_w = std::max(1u, cur_w / 2u);
        const uint32_t next_h = std::max(1u, cur_h / 2u);
        const size_t next_count = static_cast<size_t>(next_w) * next_h;

        std::vector<float> next_r_sq(next_count);
        std::vector<glm::vec3> next_normals;
        if (has_toksvig_normals) {
            next_normals.resize(next_count);
        }

        const size_t offset = out.pixel_data.size();
        out.pixel_data.resize(offset + next_count);

        for (uint32_t y = 0u; y < next_h; ++y) {
            const uint32_t sy0 = y * 2u;
            const uint32_t sy1 = std::min(sy0 + 1u, cur_h - 1u);
            for (uint32_t x = 0u; x < next_w; ++x) {
                const uint32_t sx0 = x * 2u;
                const uint32_t sx1 = std::min(sx0 + 1u, cur_w - 1u);

                const size_t i00 = static_cast<size_t>(sy0) * cur_w + sx0;
                const size_t i10 = static_cast<size_t>(sy0) * cur_w + sx1;
                const size_t i01 = static_cast<size_t>(sy1) * cur_w + sx0;
                const size_t i11 = static_cast<size_t>(sy1) * cur_w + sx1;

                const float r_avg_sq = 0.25f * (cur_r_sq[i00] + cur_r_sq[i10] + cur_r_sq[i01] + cur_r_sq[i11]);
                const size_t dst_idx = static_cast<size_t>(y) * next_w + x;
                next_r_sq[dst_idx] = r_avg_sq;

                float r_mip_sq = r_avg_sq;
                if (has_toksvig_normals) {
                    const glm::vec3 n_avg =
                        0.25f * (cur_normals[i00] + cur_normals[i10] + cur_normals[i01] + cur_normals[i11]);
                    next_normals[dst_idx] = n_avg;
                    r_mip_sq += toksvig_variance(n_avg);
                }

                const float r_mip = std::sqrt(std::clamp(r_mip_sq, 0.0f, 1.0f));
                out.pixel_data[offset + dst_idx] = quantize_roughness(r_mip);
            }
        }

        out.slices.push_back(formats::VtfMipSlice{
            .mip_level = mip_level,
            .frame = 0u,
            .face = 0u,
            .width = next_w,
            .height = next_h,
            .depth = 1u,
            .data_offset = offset,
            .data_size = next_count,
        });

        cur_r_sq = std::move(next_r_sq);
        cur_normals = std::move(next_normals);
        cur_w = next_w;
        cur_h = next_h;
    }

    out.header.mipmap_count = static_cast<uint8_t>(out.slices.size());
    return out;
}

} // namespace slw::scene
