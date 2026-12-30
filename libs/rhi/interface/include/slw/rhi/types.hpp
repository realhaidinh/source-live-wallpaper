#pragma once

#include "slw/rhi/handles.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace slw::rhi {

inline constexpr uint32_t k_frames_in_flight = 2u;
inline constexpr uint32_t k_rt_ring_slots = 3u;
inline constexpr uint32_t k_rt_tlas_slots = 4u;       // 0..2 main world ring, 3 static 3D skybox
inline constexpr uint32_t k_rt_geo_buffer_count = 6u; // world_vb, world_ib, prop_vb, prop_ib, skinned_vb, skinned_rt_ib
inline constexpr uint32_t k_rw_tex2d_slots = 24u;     // Set 0 binding 21 RWTexture2D<float4> slots
inline constexpr uint32_t k_rw_tex2d_float_slots = 8u; // Set 0 binding 23 RWTexture2D<float> slots
inline constexpr uint32_t k_max_bindless_textures = 2048u;
inline constexpr uint32_t k_max_bindless_cubemaps = 256u;
inline constexpr uint32_t k_max_push_constant_bytes = 128u;

enum class BackendApi : uint8_t {
    Vulkan = 0,
    DirectX12 = 1,
};

using DeviceAddress = uint64_t;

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
    const char* semantic_name = "TEXCOORD";
    uint32_t semantic_index = 0;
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

enum class ImageLayout : uint8_t {
    Undefined = 0,
    General,
    ColorAttachment,
    DepthAttachment,
    DepthReadOnly,
    ShaderReadOnly,
    TransferSrc,
    TransferDst,
    PresentSrc,
};

enum ImageAspectFlags : uint32_t {
    k_image_aspect_color = 1u << 0u,
    k_image_aspect_depth = 1u << 1u,
};

enum PipelineStageFlags : uint64_t {
    k_stage_none = 0ull,
    k_stage_top_of_pipe = 1ull << 0u,
    k_stage_draw_indirect = 1ull << 1u,
    k_stage_vertex_input = 1ull << 2u,
    k_stage_vertex_shader = 1ull << 3u,
    k_stage_fragment_shader = 1ull << 4u,
    k_stage_early_fragment_tests = 1ull << 5u,
    k_stage_late_fragment_tests = 1ull << 6u,
    k_stage_color_attachment_output = 1ull << 7u,
    k_stage_compute_shader = 1ull << 8u,
    k_stage_transfer = 1ull << 9u,
    k_stage_copy = 1ull << 10u,
    k_stage_clear = 1ull << 11u,
    k_stage_bottom_of_pipe = 1ull << 12u,
    k_stage_accel_struct_build = 1ull << 13u,
    k_stage_ray_tracing_shader = 1ull << 14u,
    k_stage_all_commands = 1ull << 15u,
};

enum AccessFlags : uint64_t {
    k_access_none = 0ull,
    k_access_indirect_command_read = 1ull << 0u,
    k_access_index_read = 1ull << 1u,
    k_access_vertex_attribute_read = 1ull << 2u,
    k_access_uniform_read = 1ull << 3u,
    k_access_shader_read = 1ull << 4u,
    k_access_shader_sampled_read = 1ull << 5u,
    k_access_shader_storage_read = 1ull << 6u,
    k_access_shader_storage_write = 1ull << 7u,
    k_access_color_attachment_read = 1ull << 8u,
    k_access_color_attachment_write = 1ull << 9u,
    k_access_depth_stencil_attachment_read = 1ull << 10u,
    k_access_depth_stencil_attachment_write = 1ull << 11u,
    k_access_transfer_read = 1ull << 12u,
    k_access_transfer_write = 1ull << 13u,
    k_access_accel_struct_read = 1ull << 14u,
    k_access_accel_struct_write = 1ull << 15u,
};

enum ShaderStageFlags : uint32_t {
    k_shader_stage_vertex = 1u << 0u,
    k_shader_stage_fragment = 1u << 1u,
    k_shader_stage_compute = 1u << 2u,
    k_shader_stage_raygen = 1u << 3u,
    k_shader_stage_miss = 1u << 4u,
    k_shader_stage_closest_hit = 1u << 5u,
    k_shader_stage_any_hit = 1u << 6u,
    k_shader_stage_all_graphics = k_shader_stage_vertex | k_shader_stage_fragment,
    k_shader_stage_all_ray_tracing =
        k_shader_stage_raygen | k_shader_stage_miss | k_shader_stage_closest_hit | k_shader_stage_any_hit,
};

enum class IndexType : uint8_t {
    Uint16 = 0,
    Uint32,
};

enum class PipelineBindPoint : uint8_t {
    Graphics = 0,
    Compute,
    RayTracing,
};

enum class LoadOp : uint8_t {
    Load = 0,
    Clear,
    DontCare,
};

enum class StoreOp : uint8_t {
    Store = 0,
    DontCare,
    None,
};

enum class ResolveMode : uint8_t {
    None = 0,
    Average,
    SampleZero,
};

enum class QueryType : uint8_t {
    Timestamp = 0,
    PipelineStatistics,
};

struct QueryPoolDesc {
    QueryType type = QueryType::Timestamp;
    uint32_t count = 1u;
    std::string_view debug_name;
};

struct TextureInfo {
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t mip_levels = 1u;
    TextureFormat format = TextureFormat::Unknown;
    uint32_t bindless_index = k_invalid_bindless_index;
};

struct Viewport {
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float min_depth = 0.0f;
    float max_depth = 1.0f;
};

struct Rect2D {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0u;
    uint32_t height = 0u;
};

struct ClearColorValue {
    std::array<float, 4> f32{ 0.0f, 0.0f, 0.0f, 1.0f };
};

// Matches VkDrawIndexedIndirectCommand / D3D12_DRAW_INDEXED_ARGUMENTS (20 bytes).
struct DrawIndexedIndirectCommand {
    uint32_t index_count = 0u;
    uint32_t instance_count = 0u;
    uint32_t first_index = 0u;
    int32_t vertex_offset = 0;
    uint32_t first_instance = 0u;
};
static_assert(sizeof(DrawIndexedIndirectCommand) == 20);

struct ImageCopyRegion {
    uint32_t src_mip = 0u;
    uint32_t src_layer = 0u;
    int32_t src_x = 0;
    int32_t src_y = 0;
    int32_t src_z = 0;
    uint32_t dst_mip = 0u;
    uint32_t dst_layer = 0u;
    int32_t dst_x = 0;
    int32_t dst_y = 0;
    int32_t dst_z = 0;
    uint32_t width = 1u;
    uint32_t height = 1u;
    uint32_t depth = 1u;
    uint32_t layer_count = 1u;
    uint32_t aspect = k_image_aspect_color;
};

struct GlobalMemoryBarrier {
    uint64_t src_stage = k_stage_none;
    uint64_t src_access = k_access_none;
    uint64_t dst_stage = k_stage_none;
    uint64_t dst_access = k_access_none;
};

struct BufferBarrier {
    BufferHandle buffer{};
    uint64_t offset = 0u;
    uint64_t size = UINT64_MAX; // UINT64_MAX = whole buffer
    uint64_t src_stage = k_stage_none;
    uint64_t src_access = k_access_none;
    uint64_t dst_stage = k_stage_none;
    uint64_t dst_access = k_access_none;
};

struct ImageBarrier {
    TextureHandle texture{};
    uint32_t aspect = k_image_aspect_color;
    ImageLayout old_layout = ImageLayout::Undefined;
    ImageLayout new_layout = ImageLayout::Undefined;
    uint64_t src_stage = k_stage_none;
    uint64_t src_access = k_access_none;
    uint64_t dst_stage = k_stage_none;
    uint64_t dst_access = k_access_none;
    uint32_t base_mip = 0u;
    uint32_t mip_count = 1u;
    uint32_t base_layer = 0u;
    uint32_t layer_count = 1u;
};

struct BarrierBatch {
    std::span<const GlobalMemoryBarrier> memory_barriers{};
    std::span<const BufferBarrier> buffer_barriers{};
    std::span<const ImageBarrier> image_barriers{};
};

struct RenderingAttachment {
    TextureHandle texture{};
    ImageLayout layout = ImageLayout::ColorAttachment;
    LoadOp load_op = LoadOp::Clear;
    StoreOp store_op = StoreOp::Store;
    ClearColorValue clear_color{};
    float clear_depth = 1.0f;
    TextureHandle resolve_texture{};
    ImageLayout resolve_layout = ImageLayout::ColorAttachment;
    ResolveMode resolve_mode = ResolveMode::None;
};

struct RenderingInfo {
    Rect2D render_area{};
    std::span<const RenderingAttachment> color_attachments{};
    const RenderingAttachment* depth_attachment = nullptr;
};

enum class AccelerationStructureType : uint8_t {
    TopLevel = 0,
    BottomLevel,
};

enum class AccelerationStructureBuildMode : uint8_t {
    Build = 0,
    Update,
};

enum AccelerationStructureBuildFlags : uint32_t {
    k_as_build_none = 0u,
    k_as_build_allow_update = 1u << 0u,
    k_as_build_prefer_fast_trace = 1u << 1u,
    k_as_build_prefer_fast_build = 1u << 2u,
};

enum AccelerationStructureGeometryFlags : uint32_t {
    k_as_geom_none = 0u,
    k_as_geom_opaque = 1u << 0u,
};

enum AccelerationStructureInstanceFlags : uint32_t {
    k_as_inst_none = 0u,
    k_as_inst_triangle_facing_cull_disable = 1u << 0u,
};

// Row-major 3x4 affine transform matrix (matches VkTransformMatrixKHR / D3D12).
struct TransformMatrix3x4 {
    float matrix[3][4]{};
};
static_assert(sizeof(TransformMatrix3x4) == 48);

// Standard 64-byte hardware ray-tracing TLAS instance descriptor
// (binary-compatible with VkAccelerationStructureInstanceKHR and D3D12_RAYTRACING_INSTANCE_DESC).
struct AccelerationStructureInstance {
    TransformMatrix3x4 transform{};
    uint32_t instance_custom_index : 24 = 0u;
    uint32_t mask : 8 = 0xFFu;
    uint32_t instance_sbt_record_offset : 24 = 0u;
    uint32_t flags : 8 = 0u;
    DeviceAddress acceleration_structure_reference = 0u;
};
static_assert(sizeof(AccelerationStructureInstance) == 64);

struct AccelerationStructureTrianglesDesc {
    DeviceAddress vertex_data = 0u;
    uint32_t vertex_stride = 0u;
    uint32_t max_vertex = 0u;
    IndexType index_type = IndexType::Uint32;
    DeviceAddress index_data = 0u;
};

struct AccelerationStructureInstancesDesc {
    DeviceAddress data = 0u;
    bool array_of_pointers = false;
};

struct AccelerationStructureGeometryDesc {
    bool is_instances = false;
    uint32_t flags = k_as_geom_none;
    AccelerationStructureTrianglesDesc triangles{};
    AccelerationStructureInstancesDesc instances{};
};

struct AccelerationStructureBuildRange {
    uint32_t primitive_count = 0u;
    uint32_t primitive_offset = 0u;
    uint32_t first_vertex = 0u;
    uint32_t transform_offset = 0u;
};

struct AccelerationStructureBuildSizes {
    uint64_t acceleration_structure_size = 0u;
    uint64_t update_scratch_size = 0u;
    uint64_t build_scratch_size = 0u;
};

struct AccelerationStructureBuildDesc {
    AccelerationStructureType type = AccelerationStructureType::BottomLevel;
    uint32_t flags = k_as_build_none;
    AccelerationStructureBuildMode mode = AccelerationStructureBuildMode::Build;
    AccelerationStructureHandle src{};
    AccelerationStructureHandle dst{};
    std::span<const AccelerationStructureGeometryDesc> geometries{};
    DeviceAddress scratch_address = 0u;
};

struct StridedDeviceAddressRegion {
    DeviceAddress device_address = 0u;
    uint64_t stride = 0u;
    uint64_t size = 0u;
};

} // namespace slw::rhi
