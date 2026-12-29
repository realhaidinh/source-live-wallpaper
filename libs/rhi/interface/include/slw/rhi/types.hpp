#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace slw::rhi {

enum class TextureFormat : uint8_t {
    Unknown = 0,
    Rgba8Unorm,
    Rgba8Srgb,
    Bgra8Unorm,
    Bgra8Srgb,
    R8Unorm,
    Rg8Snorm,
    B10G11R11Float,
    Rgba16Float,
    Rg16Float,
    R16Float,
    R32Float,
    Bc1RgbUnorm,
    Bc1RgbSrgb,
    Bc1RgbaUnorm,
    Bc1RgbaSrgb,
    Bc2Unorm,
    Bc2Srgb,
    Bc3Unorm,
    Bc3Srgb,
    Bc4Unorm,
    Bc5Unorm,
    D32Float,
};

enum BufferUsageFlags : uint32_t {
    k_buffer_usage_vertex = 1u << 0u,
    k_buffer_usage_index = 1u << 1u,
    k_buffer_usage_uniform = 1u << 2u,
    k_buffer_usage_storage = 1u << 3u,
    k_buffer_usage_transfer_src = 1u << 4u,
    k_buffer_usage_transfer_dst = 1u << 5u,
    k_buffer_usage_indirect = 1u << 6u,
    k_buffer_usage_device_address = 1u << 7u,
    k_buffer_usage_accel_input = 1u << 8u,
    k_buffer_usage_accel_storage = 1u << 9u,
    k_buffer_usage_shader_binding_table = 1u << 10u,
};

enum TextureUsageFlags : uint32_t {
    k_texture_usage_sampled = 1u << 0u,
    k_texture_usage_color_attachment = 1u << 1u,
    k_texture_usage_depth_attachment = 1u << 2u,
    k_texture_usage_transfer_dst = 1u << 3u,
    k_texture_usage_transfer_src = 1u << 4u,
    k_texture_usage_storage = 1u << 5u,
};

enum class SampleCount : uint8_t {
    Count1 = 1,
    Count2 = 2,
    Count4 = 4,
};

enum class TextureFilter : uint8_t {
    Bilinear = 0,
    Trilinear = 1,
    Aniso4x = 2,
    Aniso8x = 3,
    Aniso16x = 4,
};

enum class CullMode : uint8_t {
    None = 0,
    Back,
    Front,
};

enum class BlendMode : uint8_t {
    Opaque = 0,
    AlphaBlend,
    Additive,
    PremultVolumetric, // dst = src.rgb * 1 + dst.rgb * src.a (in-scatter + Beer-Lambert transmittance)
    Modulate2x,        // dst = src.rgb * dst.rgb + dst.rgb * src.rgb = 2 * src * dst (Source DecalModulate, 0.5 neutral)
    PremultAlpha,      // dst = src.rgb * 1 + dst.rgb * (1 - src.a) (premultiplied alpha + dual-blend $addself)
};

enum class DepthCompare : uint8_t {
    Always = 0,
    Less,
    LessEqual,
};

enum class VertexFormat : uint8_t {
    Float1 = 0,
    Float2,
    Float3,
    Float4,
    Uint4,
    Snorm16x2,
    Unorm16x2,
    Unorm16x1,
    Float16x1,
    Float16x2,
    Unorm8x4,
    Uint8x4,
    Snorm8x2,
    Uint1,
};

enum class SamplerSlot : uint32_t {
    LinearWrapAniso = 0,
    LinearClamp = 1,
    PointClamp = 2,
    ShadowCompare = 3,
};

struct BufferDesc {
    uint64_t size_bytes = 0;
    uint32_t usage = k_buffer_usage_vertex;
    bool host_visible = false; // True for dynamic/staging buffers; false for GPU-local
    std::string_view debug_name;
};

struct TextureDesc {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    TextureFormat format = TextureFormat::Rgba8Unorm;
    SampleCount samples = SampleCount::Count1;
    uint32_t usage = k_texture_usage_sampled | k_texture_usage_transfer_dst;
    bool register_bindless = true;
    bool is_cubemap = false; // When true, array_layers must be 6
    bool is_3d = false;      // When true, creates VK_IMAGE_TYPE_3D / VK_IMAGE_VIEW_TYPE_3D
    std::string_view debug_name;
};

struct TextureSubresourceUpload {
    uint32_t mip_level = 0;
    uint32_t array_layer = 0;
    uint32_t width = 1;
    uint32_t height = 1;
    std::span<const std::byte> data;
};

struct VertexAttributeDesc {
    uint32_t location = 0;
    uint32_t binding = 0;
    uint32_t offset = 0;
    VertexFormat format = VertexFormat::Float3;
};

struct VertexBindingDesc {
    uint32_t binding = 0;
    uint32_t stride = 0;
    bool per_instance = false;
};

struct GraphicsPipelineDesc {
    std::span<const std::byte> vertex_spirv;
    std::span<const std::byte> fragment_spirv;
    std::vector<VertexBindingDesc> vertex_bindings;
    std::vector<VertexAttributeDesc> vertex_attributes;

    TextureFormat color_format = TextureFormat::Bgra8Srgb;
    TextureFormat depth_format = TextureFormat::Unknown; // Unknown = no depth attachment
    SampleCount samples = SampleCount::Count1;

    CullMode cull_mode = CullMode::Back;
    bool front_face_ccw = true;
    bool depth_test_enable = false;
    bool depth_write_enable = false;
    DepthCompare depth_compare = DepthCompare::LessEqual;
    bool depth_bias_enable = false;
    float depth_bias_constant = 0.0f;
    float depth_bias_slope = 0.0f;
    BlendMode blend_mode = BlendMode::Opaque;
    bool alpha_to_coverage = false;
    std::string_view debug_name;
};

struct ComputePipelineDesc {
    std::span<const std::byte> compute_spirv;
    std::string_view debug_name;
};

enum class RtShaderStageKind : uint8_t {
    RayGen = 0,
    Miss = 1,
    ClosestHit = 2,
    AnyHit = 3,
};

enum class RtShaderGroupKind : uint8_t {
    General = 0,
    TrianglesHitGroup = 1,
};

struct RtShaderStageDesc {
    RtShaderStageKind kind = RtShaderStageKind::RayGen;
    std::string_view entry_name;
};

struct RtShaderGroupDesc {
    RtShaderGroupKind kind = RtShaderGroupKind::General;
    uint32_t general_shader = UINT32_MAX;
    uint32_t closest_hit_shader = UINT32_MAX;
    uint32_t any_hit_shader = UINT32_MAX;
};

struct RayTracingPipelineDesc {
    std::span<const std::byte> library_spirv;
    std::vector<RtShaderStageDesc> stages;
    std::vector<RtShaderGroupDesc> groups;
    uint32_t max_pipeline_ray_recursion_depth = 1u;
    std::string_view debug_name;
};

struct RtPipelineProperties {
    uint32_t shader_group_handle_size = 32u;
    uint32_t shader_group_handle_alignment = 32u;
    uint32_t shader_group_base_alignment = 64u;
    uint32_t max_ray_recursion_depth = 1u;
};

struct SbtLayout {
    uint32_t handle_size = 0u;
    uint32_t handle_stride = 0u;
    uint32_t raygen_entry_stride = 0u;
    uint32_t raygen_region_offset = 0u;
    uint32_t miss_region_offset = 0u;
    uint32_t miss_region_size = 0u;
    uint32_t hit_region_offset = 0u;
    uint32_t hit_region_size = 0u;
    uint32_t total_size = 0u;
};

[[nodiscard]] inline constexpr SbtLayout compute_sbt_layout(const RtPipelineProperties& props, uint32_t raygen_count,
                                                            uint32_t miss_count, uint32_t hit_count) noexcept {
    auto align_up_u32 = [](uint32_t v, uint32_t a) noexcept -> uint32_t {
        if (a <= 1u) return v;
        return (v + a - 1u) & ~(a - 1u);
    };
    const uint32_t handle_size = props.shader_group_handle_size;
    const uint32_t handle_stride = align_up_u32(handle_size, props.shader_group_handle_alignment);
    const uint32_t base_align = props.shader_group_base_alignment > 0u ? props.shader_group_base_alignment : 1u;
    // Align each RayGen entry to shaderGroupBaseAlignment so each RayGen can be dispatched by offset.
    const uint32_t raygen_entry_stride = align_up_u32(handle_stride, base_align);

    SbtLayout out{};
    out.handle_size = handle_size;
    out.handle_stride = handle_stride;
    out.raygen_entry_stride = raygen_entry_stride;
    out.raygen_region_offset = 0u;
    const uint32_t raygen_total = raygen_count * raygen_entry_stride;
    out.miss_region_offset = align_up_u32(raygen_total, base_align);
    out.miss_region_size = miss_count * handle_stride;
    out.hit_region_offset = align_up_u32(out.miss_region_offset + out.miss_region_size, base_align);
    out.hit_region_size = hit_count * handle_stride;
    out.total_size = align_up_u32(out.hit_region_offset + out.hit_region_size, base_align);
    return out;
}

[[nodiscard]] inline constexpr uint32_t compute_sbt_base_padding(uint64_t raw_device_address,
                                                                 uint32_t base_alignment) noexcept {
    if (base_alignment <= 1u) return 0u;
    const uint64_t rem = raw_device_address % static_cast<uint64_t>(base_alignment);
    return rem == 0u ? 0u : static_cast<uint32_t>(static_cast<uint64_t>(base_alignment) - rem);
}

} // namespace slw::rhi
