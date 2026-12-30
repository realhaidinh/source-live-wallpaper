#pragma once

#include "slw/core/log.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

#include <windows.h>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4127 4189 4324)
#endif
#include <vk_mem_alloc.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <vector>

namespace slw::rhi::vk {

inline VkSampleCountFlagBits to_vk_samples(SampleCount s) noexcept {
    switch (s) {
    case SampleCount::Count1:
        return VK_SAMPLE_COUNT_1_BIT;
    case SampleCount::Count2:
        return VK_SAMPLE_COUNT_2_BIT;
    case SampleCount::Count4:
        return VK_SAMPLE_COUNT_4_BIT;
    }
    return VK_SAMPLE_COUNT_1_BIT;
}

inline VkCullModeFlags to_vk_cull_mode(CullMode c) noexcept {
    switch (c) {
    case CullMode::None:
        return VK_CULL_MODE_NONE;
    case CullMode::Back:
        return VK_CULL_MODE_BACK_BIT;
    case CullMode::Front:
        return VK_CULL_MODE_FRONT_BIT;
    }
    return VK_CULL_MODE_BACK_BIT;
}

inline VkCompareOp to_vk_compare_op(DepthCompare c) noexcept {
    switch (c) {
    case DepthCompare::Always:
        return VK_COMPARE_OP_ALWAYS;
    case DepthCompare::Less:
        return VK_COMPARE_OP_LESS;
    case DepthCompare::LessEqual:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    }
    return VK_COMPARE_OP_LESS_OR_EQUAL;
}

inline VkFormat to_vk_vertex_format(VertexFormat f) noexcept {
    switch (f) {
    case VertexFormat::Float1:
        return VK_FORMAT_R32_SFLOAT;
    case VertexFormat::Float2:
        return VK_FORMAT_R32G32_SFLOAT;
    case VertexFormat::Float3:
        return VK_FORMAT_R32G32B32_SFLOAT;
    case VertexFormat::Float4:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case VertexFormat::Uint4:
        return VK_FORMAT_R32G32B32A32_UINT;
    case VertexFormat::Snorm16x2:
        return VK_FORMAT_R16G16_SNORM;
    case VertexFormat::Unorm16x2:
        return VK_FORMAT_R16G16_UNORM;
    case VertexFormat::Unorm16x1:
        return VK_FORMAT_R16_UNORM;
    case VertexFormat::Float16x1:
        return VK_FORMAT_R16_SFLOAT;
    case VertexFormat::Float16x2:
        return VK_FORMAT_R16G16_SFLOAT;
    case VertexFormat::Unorm8x4:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case VertexFormat::Uint8x4:
        return VK_FORMAT_R8G8B8A8_UINT;
    case VertexFormat::Snorm8x2:
        return VK_FORMAT_R8G8_SNORM;
    case VertexFormat::Uint1:
        return VK_FORMAT_R32_UINT;
    }
    return VK_FORMAT_R32G32B32_SFLOAT;
}

inline VkBufferUsageFlags to_vk_buffer_usage(uint32_t usage) noexcept {
    VkBufferUsageFlags flags = 0;
    if (usage & k_buffer_usage_vertex) flags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (usage & k_buffer_usage_index) flags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (usage & k_buffer_usage_uniform) flags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (usage & k_buffer_usage_storage) flags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (usage & k_buffer_usage_transfer_src) flags |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (usage & k_buffer_usage_transfer_dst) flags |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (usage & k_buffer_usage_indirect) flags |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (usage & k_buffer_usage_device_address) flags |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (usage & k_buffer_usage_accel_input)
        flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    if (usage & k_buffer_usage_accel_storage) flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    if (usage & k_buffer_usage_shader_binding_table)
        flags |= VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    return flags;
}

inline VkImageUsageFlags to_vk_image_usage(uint32_t usage) noexcept {
    VkImageUsageFlags flags = 0;
    if (usage & k_texture_usage_sampled) flags |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (usage & k_texture_usage_color_attachment) flags |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (usage & k_texture_usage_depth_attachment) flags |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (usage & k_texture_usage_transfer_dst) flags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (usage & k_texture_usage_transfer_src) flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (usage & k_texture_usage_storage) flags |= VK_IMAGE_USAGE_STORAGE_BIT;
    return flags;
}

inline bool is_depth_format(TextureFormat fmt) noexcept {
    return fmt == TextureFormat::D32Float;
}

inline VkImageLayout to_vk_image_layout(ImageLayout layout) noexcept {
    switch (layout) {
    case ImageLayout::Undefined:
        return VK_IMAGE_LAYOUT_UNDEFINED;
    case ImageLayout::General:
        return VK_IMAGE_LAYOUT_GENERAL;
    case ImageLayout::ColorAttachment:
        return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    case ImageLayout::DepthAttachment:
        return VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    case ImageLayout::DepthReadOnly:
        return VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
    case ImageLayout::ShaderReadOnly:
        return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    case ImageLayout::TransferSrc:
        return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    case ImageLayout::TransferDst:
        return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    case ImageLayout::PresentSrc:
        return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }
    return VK_IMAGE_LAYOUT_UNDEFINED;
}

inline VkImageAspectFlags to_vk_image_aspect(uint32_t aspect) noexcept {
    VkImageAspectFlags flags = 0;
    if (aspect & k_image_aspect_color) flags |= VK_IMAGE_ASPECT_COLOR_BIT;
    if (aspect & k_image_aspect_depth) flags |= VK_IMAGE_ASPECT_DEPTH_BIT;
    return flags;
}

inline VkPipelineStageFlags2 to_vk_stage_flags2(uint64_t stages) noexcept {
    VkPipelineStageFlags2 out = VK_PIPELINE_STAGE_2_NONE;
    if (stages & k_stage_top_of_pipe) out |= VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    if (stages & k_stage_draw_indirect) out |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    if (stages & k_stage_vertex_input) out |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
    if (stages & k_stage_vertex_shader) out |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    if (stages & k_stage_fragment_shader) out |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    if (stages & k_stage_early_fragment_tests) out |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT;
    if (stages & k_stage_late_fragment_tests) out |= VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    if (stages & k_stage_color_attachment_output) out |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (stages & k_stage_compute_shader) out |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if (stages & k_stage_transfer) out |= VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    if (stages & k_stage_copy) out |= VK_PIPELINE_STAGE_2_COPY_BIT;
    if (stages & k_stage_clear) out |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
    if (stages & k_stage_bottom_of_pipe) out |= VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    if (stages & k_stage_accel_struct_build) out |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    if (stages & k_stage_ray_tracing_shader) out |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    if (stages & k_stage_all_commands) out |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    return out;
}

inline VkAccessFlags2 to_vk_access_flags2(uint64_t access) noexcept {
    VkAccessFlags2 out = VK_ACCESS_2_NONE;
    if (access & k_access_indirect_command_read) out |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    if (access & k_access_index_read) out |= VK_ACCESS_2_INDEX_READ_BIT;
    if (access & k_access_vertex_attribute_read) out |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
    if (access & k_access_uniform_read) out |= VK_ACCESS_2_UNIFORM_READ_BIT;
    if (access & k_access_shader_read) out |= VK_ACCESS_2_SHADER_READ_BIT;
    if (access & k_access_shader_sampled_read) out |= VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    if (access & k_access_shader_storage_read) out |= VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    if (access & k_access_shader_storage_write) out |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    if (access & k_access_color_attachment_read) out |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
    if (access & k_access_color_attachment_write) out |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    if (access & k_access_depth_stencil_attachment_read) out |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    if (access & k_access_depth_stencil_attachment_write) out |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    if (access & k_access_transfer_read) out |= VK_ACCESS_2_TRANSFER_READ_BIT;
    if (access & k_access_transfer_write) out |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    if (access & k_access_accel_struct_read) out |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    if (access & k_access_accel_struct_write) out |= VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    return out;
}

inline VkShaderStageFlags to_vk_shader_stages(uint32_t stages) noexcept {
    VkShaderStageFlags out = 0;
    if (stages & k_shader_stage_vertex) out |= VK_SHADER_STAGE_VERTEX_BIT;
    if (stages & k_shader_stage_fragment) out |= VK_SHADER_STAGE_FRAGMENT_BIT;
    if (stages & k_shader_stage_compute) out |= VK_SHADER_STAGE_COMPUTE_BIT;
    if (stages & k_shader_stage_raygen) out |= VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    if (stages & k_shader_stage_miss) out |= VK_SHADER_STAGE_MISS_BIT_KHR;
    if (stages & k_shader_stage_closest_hit) out |= VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
    if (stages & k_shader_stage_any_hit) out |= VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
    return out;
}

inline VkIndexType to_vk_index_type(IndexType t) noexcept {
    return t == IndexType::Uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
}

inline VkPipelineBindPoint to_vk_bind_point(PipelineBindPoint bp) noexcept {
    switch (bp) {
    case PipelineBindPoint::Graphics:
        return VK_PIPELINE_BIND_POINT_GRAPHICS;
    case PipelineBindPoint::Compute:
        return VK_PIPELINE_BIND_POINT_COMPUTE;
    case PipelineBindPoint::RayTracing:
        return VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR;
    }
    return VK_PIPELINE_BIND_POINT_GRAPHICS;
}

inline VkAttachmentLoadOp to_vk_load_op(LoadOp op) noexcept {
    switch (op) {
    case LoadOp::Load:
        return VK_ATTACHMENT_LOAD_OP_LOAD;
    case LoadOp::Clear:
        return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case LoadOp::DontCare:
        return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
    return VK_ATTACHMENT_LOAD_OP_CLEAR;
}

inline VkAttachmentStoreOp to_vk_store_op(StoreOp op) noexcept {
    switch (op) {
    case StoreOp::Store:
        return VK_ATTACHMENT_STORE_OP_STORE;
    case StoreOp::DontCare:
        return VK_ATTACHMENT_STORE_OP_DONT_CARE;
    case StoreOp::None:
        return VK_ATTACHMENT_STORE_OP_NONE;
    }
    return VK_ATTACHMENT_STORE_OP_STORE;
}

inline VkResolveModeFlagBits to_vk_resolve_mode(ResolveMode mode) noexcept {
    switch (mode) {
    case ResolveMode::None:
        return VK_RESOLVE_MODE_NONE;
    case ResolveMode::Average:
        return VK_RESOLVE_MODE_AVERAGE_BIT;
    case ResolveMode::SampleZero:
        return VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    }
    return VK_RESOLVE_MODE_NONE;
}

inline VkAccelerationStructureTypeKHR to_vk_as_type(AccelerationStructureType type) noexcept {
    return type == AccelerationStructureType::TopLevel ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                                                       : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
}

inline VkBuildAccelerationStructureModeKHR to_vk_as_build_mode(AccelerationStructureBuildMode mode) noexcept {
    return mode == AccelerationStructureBuildMode::Update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                                          : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
}

inline VkBuildAccelerationStructureFlagsKHR to_vk_as_build_flags(uint32_t flags) noexcept {
    VkBuildAccelerationStructureFlagsKHR out = 0;
    if (flags & k_as_build_allow_update) out |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    if (flags & k_as_build_prefer_fast_trace) out |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (flags & k_as_build_prefer_fast_build) out |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    return out;
}

inline VkGeometryFlagsKHR to_vk_as_geom_flags(uint32_t flags) noexcept {
    VkGeometryFlagsKHR out = 0;
    if (flags & k_as_geom_opaque) out |= VK_GEOMETRY_OPAQUE_BIT_KHR;
    return out;
}

inline VkAccelerationStructureGeometryKHR to_vk_as_geometry(const AccelerationStructureGeometryDesc& g) noexcept {
    VkAccelerationStructureGeometryKHR out{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
    out.flags = to_vk_as_geom_flags(g.flags);
    if (g.is_instances) {
        out.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        out.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        out.geometry.instances.arrayOfPointers = g.instances.array_of_pointers ? VK_TRUE : VK_FALSE;
        out.geometry.instances.data.deviceAddress = g.instances.data;
    } else {
        out.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        out.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        out.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        out.geometry.triangles.vertexData.deviceAddress = g.triangles.vertex_data;
        out.geometry.triangles.vertexStride = g.triangles.vertex_stride;
        out.geometry.triangles.maxVertex = g.triangles.max_vertex;
        out.geometry.triangles.indexType = to_vk_index_type(g.triangles.index_type);
        out.geometry.triangles.indexData.deviceAddress = g.triangles.index_data;
    }
    return out;
}

static_assert(sizeof(AccelerationStructureInstance) == sizeof(VkAccelerationStructureInstanceKHR));
static_assert(sizeof(TransformMatrix3x4) == sizeof(VkTransformMatrixKHR));
static_assert(sizeof(DrawIndexedIndirectCommand) == sizeof(VkDrawIndexedIndirectCommand));

struct BufferSlot {
    uint32_t generation = 0;
    bool alive = false;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    uint64_t size_bytes = 0;
    void* mapped_ptr = nullptr;
};

struct TextureSlot {
    uint32_t generation = 0;
    bool alive = false;
    bool is_cubemap = false;
    bool is_swapchain = false;
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    TextureFormat rhi_format = TextureFormat::Unknown;
    VkImageUsageFlags usage = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    uint32_t bindless_index = k_invalid_bindless_index;
};

struct QueryPoolSlot {
    uint32_t generation = 0;
    bool alive = false;
    VkQueryPool pool = VK_NULL_HANDLE;
    QueryType type = QueryType::Timestamp;
    uint32_t count = 0u;
};

struct PipelineSlot {
    uint32_t generation = 0;
    bool alive = false;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

struct AccelerationStructureSlot {
    uint32_t generation = 0;
    bool alive = false;
    VkAccelerationStructureKHR accel = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceAddress device_address = 0;
    uint64_t size_bytes = 0;
};

struct FrameSync {
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore image_available = VK_NULL_HANDLE;
    VkFence in_flight_fence = VK_NULL_HANDLE;
    bool fence_pending = true; // Created signaled
};

class VkCommandList final : public ICommandList {
public:
    VkCommandList() = default;
    VkCommandList(VkDeviceContext::Impl* impl, VkCommandBuffer cmd) noexcept : m_impl(impl), m_cmd(cmd) {}

    void reset(VkDeviceContext::Impl* impl, VkCommandBuffer cmd) noexcept {
        m_impl = impl;
        m_cmd = cmd;
    }

    [[nodiscard]] VkCommandBuffer raw_cmd() const noexcept { return m_cmd; }

    void pipeline_barrier(const BarrierBatch& batch) noexcept override;
    void begin_rendering(const RenderingInfo& info) noexcept override;
    void end_rendering() noexcept override;
    void set_viewport(const Viewport& viewport) noexcept override;
    void set_scissor(const Rect2D& scissor) noexcept override;
    void set_negative_y_viewport_and_scissor(uint32_t width, uint32_t height) noexcept override;
    void bind_pipeline(PipelineBindPoint bind_point, PipelineHandle pipeline) noexcept override;
    void bind_global_descriptors(PipelineBindPoint bind_point) noexcept override;
    void push_constants(PipelineBindPoint bind_point, uint32_t stages, uint32_t offset, uint32_t size,
                        const void* data) noexcept override;
    void bind_vertex_buffer(uint32_t binding, BufferHandle buffer, uint64_t offset) noexcept override;
    void bind_index_buffer(BufferHandle buffer, uint64_t offset, IndexType index_type) noexcept override;
    void draw(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
              uint32_t first_instance) noexcept override;
    void draw_indexed(uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
                      uint32_t first_instance) noexcept override;
    void draw_indexed_indirect(BufferHandle buffer, uint64_t offset, uint32_t draw_count,
                               uint32_t stride) noexcept override;
    void dispatch(uint32_t group_count_x, uint32_t group_count_y, uint32_t group_count_z) noexcept override;
    void update_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t data_size,
                       const void* data) noexcept override;
    void fill_buffer(BufferHandle dst_buffer, uint64_t dst_offset, uint64_t size, uint32_t data) noexcept override;
    void copy_image(TextureHandle src, ImageLayout src_layout, TextureHandle dst, ImageLayout dst_layout,
                    const ImageCopyRegion& region) noexcept override;
    void reset_query_pool(QueryPoolHandle pool, uint32_t first_query, uint32_t query_count) noexcept override;
    void write_timestamp(uint64_t stage, QueryPoolHandle pool, uint32_t query) noexcept override;
    void begin_query(QueryPoolHandle pool, uint32_t query) noexcept override;
    void end_query(QueryPoolHandle pool, uint32_t query) noexcept override;
    void build_acceleration_structure(const AccelerationStructureBuildDesc& desc,
                                      std::span<const AccelerationStructureBuildRange> ranges) noexcept override;
    void trace_rays(const StridedDeviceAddressRegion& raygen, const StridedDeviceAddressRegion& miss,
                    const StridedDeviceAddressRegion& hit, const StridedDeviceAddressRegion& callable, uint32_t width,
                    uint32_t height, uint32_t depth) noexcept override;

private:
    VkDeviceContext::Impl* m_impl = nullptr;
    VkCommandBuffer m_cmd = VK_NULL_HANDLE;
};

struct VkDeviceContext::Impl {
    HWND hwnd = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    float timestamp_period_ns = 0.0f;
    uint32_t timestamp_valid_bits = 0;
    float max_sampler_anisotropy = 1.0f;
    VkSampleCountFlags framebuffer_sample_counts = VK_SAMPLE_COUNT_1_BIT;
    VkSampleCountFlags sampled_depth_sample_counts = 0;
    bool supports_sampled_msaa_depth = false;
    bool supports_demote_to_helper_invocation = false;
    bool supports_multi_draw_indirect = false;
    bool supports_storage_image_write_without_format = false;
    bool supports_ray_query = false;
    bool supports_ray_tracing = false;
    RtPipelineProperties rt_pipeline_props{};
    uint32_t min_as_scratch_alignment = 256u;
    bool prefer_mailbox_present = false;
    uint32_t graphics_queue_family = UINT32_MAX;
    VkQueue graphics_queue = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
    std::filesystem::path pipeline_cache_path;

    // Swapchain
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapchain_vk_format = VK_FORMAT_B8G8R8A8_SRGB;
    TextureFormat swapchain_format = TextureFormat::Bgra8Srgb;
    VkExtent2D swapchain_extent{ 0, 0 };
    std::vector<VkImage> swapchain_images;
    std::vector<VkImageView> swapchain_views;
    std::vector<TextureHandle> swapchain_textures;
    std::vector<VkSemaphore> render_finished_semaphores; // Per swapchain image index!

    // Per-frame sync
    std::array<FrameSync, k_frames_in_flight> frames{};
    VkCommandList frame_cmd_list{};
    uint32_t current_frame_slot = 0;

    // Immediate upload pool + reusable staging buffer (trimmed after scene load)
    VkCommandPool upload_cmd_pool = VK_NULL_HANDLE;
    VkFence upload_fence = VK_NULL_HANDLE;
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = VK_NULL_HANDLE;
    void* staging_mapped = nullptr;
    uint64_t staging_size_bytes = 0;
    bool upload_batch_active = false;
    VkCommandBuffer upload_batch_cmd = VK_NULL_HANDLE;
    uint64_t upload_batch_offset = 0;
    uint32_t upload_batch_ops = 0;

    // Bindless descriptor set (Set 0) + shared pipeline layout
    VkDescriptorSetLayout bindless_set_layout = VK_NULL_HANDLE;
    VkDescriptorPool bindless_pool = VK_NULL_HANDLE;
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;
    VkPipelineLayout shared_pipeline_layout = VK_NULL_HANDLE;
    VkPipelineLayout rt_pipeline_layout = VK_NULL_HANDLE;
    std::array<VkSampler, 4> samplers{};
    std::vector<uint32_t> free_bindless_indices;
    uint32_t next_bindless_index = 0;
    std::vector<uint32_t> free_cubemap_indices;
    uint32_t next_cubemap_index = 0;
    uint32_t cubemap_capacity = 0;

    // Resource pools
    std::vector<BufferSlot> buffers;
    std::vector<TextureSlot> textures;
    std::vector<PipelineSlot> pipelines;
    std::vector<AccelerationStructureSlot> accel_structs;
    std::vector<QueryPoolSlot> query_pools;

    VoidResult submit_immediate(const auto& record_fn) {
        VkCommandBufferAllocateInfo alloc_info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        alloc_info.commandPool = upload_cmd_pool;
        alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc_info.commandBufferCount = 1;

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(device, &alloc_info, &cmd) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to allocate upload command buffer");
        }

        VkCommandBufferBeginInfo begin_info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &begin_info);

        record_fn(cmd);

        vkEndCommandBuffer(cmd);

        vkResetFences(device, 1, &upload_fence);

        VkCommandBufferSubmitInfo cmd_submit{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cmd_submit.commandBuffer = cmd;

        VkSubmitInfo2 submit_info{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submit_info.commandBufferInfoCount = 1;
        submit_info.pCommandBufferInfos = &cmd_submit;

        VkResult res = vkQueueSubmit2(graphics_queue, 1, &submit_info, upload_fence);
        if (res != VK_SUCCESS) {
            vkFreeCommandBuffers(device, upload_cmd_pool, 1, &cmd);
            return make_error(res == VK_ERROR_DEVICE_LOST ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                              "vkQueueSubmit2 (upload) failed (VkResult {})", static_cast<int>(res));
        }

        const VkResult wait_res = vkWaitForFences(device, 1, &upload_fence, VK_TRUE, UINT64_MAX);
        vkFreeCommandBuffers(device, upload_cmd_pool, 1, &cmd);
        if (wait_res == VK_ERROR_DEVICE_LOST) {
            return make_error(ErrorCode::DeviceLost, "vkWaitForFences (upload) returned VK_ERROR_DEVICE_LOST");
        }
        if (wait_res != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "vkWaitForFences (upload) failed (VkResult {})",
                              static_cast<int>(wait_res));
        }
        return {};
    }

    void release_staging() noexcept;
    bool ensure_staging_capacity(uint64_t min_bytes);
    VoidResult flush_upload_batch();
    Result<uint64_t> reserve_upload_batch_space(uint64_t needed_bytes, uint64_t alignment = 16ull);
    VoidResult create_swapchain(uint32_t req_w, uint32_t req_h);
    void destroy_swapchain_views_and_semaphores();
    uint32_t allocate_bindless_index();
    uint32_t allocate_cubemap_index();
};

} // namespace slw::rhi::vk
