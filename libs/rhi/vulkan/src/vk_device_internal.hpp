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
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags usage = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    uint32_t bindless_index = k_invalid_bindless_index;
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
    std::vector<VkSemaphore> render_finished_semaphores; // Per swapchain image index!

    // Per-frame sync
    std::array<FrameSync, k_frames_in_flight> frames{};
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
