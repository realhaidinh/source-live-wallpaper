#include "slw/rhi/vulkan/vk_device.hpp"
#include "slw/core/log.hpp"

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
#include <fstream>
#include <limits>
#include <vector>

namespace slw::rhi::vk {

namespace {

constexpr const char* k_validation_layer_name = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR VkBool32 VKAPI_CALL debug_messenger_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                        VkDebugUtilsMessageTypeFlagsEXT,
                                                        const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    const char* msg = (data && data->pMessage) ? data->pMessage : "<null>";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        log::error("[Vulkan] {}", msg);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        log::warn("[Vulkan] {}", msg);
    } else {
        log::debug("[Vulkan] {}", msg);
    }
    return VK_FALSE;
}

bool has_layer(std::span<const VkLayerProperties> layers, const char* name) noexcept {
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) return true;
    }
    return false;
}

bool has_extension(std::span<const VkExtensionProperties> exts, const char* name) noexcept {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

VkSampleCountFlagBits to_vk_samples(SampleCount s) noexcept {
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

VkCullModeFlags to_vk_cull_mode(CullMode c) noexcept {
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

VkCompareOp to_vk_compare_op(DepthCompare c) noexcept {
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

VkFormat to_vk_vertex_format(VertexFormat f) noexcept {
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
    case VertexFormat::Uint1:
        return VK_FORMAT_R32_UINT;
    }
    return VK_FORMAT_R32G32B32_SFLOAT;
}

VkBufferUsageFlags to_vk_buffer_usage(uint32_t usage) noexcept {
    VkBufferUsageFlags flags = 0;
    if (usage & k_buffer_usage_vertex) flags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (usage & k_buffer_usage_index) flags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (usage & k_buffer_usage_uniform) flags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (usage & k_buffer_usage_storage) flags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (usage & k_buffer_usage_transfer_src) flags |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (usage & k_buffer_usage_transfer_dst) flags |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (usage & k_buffer_usage_indirect) flags |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (usage & k_buffer_usage_device_address) flags |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (usage & k_buffer_usage_accel_input) flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    if (usage & k_buffer_usage_accel_storage) flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    if (usage & k_buffer_usage_shader_binding_table)
        flags |= VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    return flags;
}

VkImageUsageFlags to_vk_image_usage(uint32_t usage) noexcept {
    VkImageUsageFlags flags = 0;
    if (usage & k_texture_usage_sampled) flags |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (usage & k_texture_usage_color_attachment) flags |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (usage & k_texture_usage_depth_attachment) flags |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (usage & k_texture_usage_transfer_dst) flags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (usage & k_texture_usage_transfer_src) flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (usage & k_texture_usage_storage) flags |= VK_IMAGE_USAGE_STORAGE_BIT;
    return flags;
}

bool is_depth_format(TextureFormat fmt) noexcept {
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

} // namespace

VkFormat to_vk_format(TextureFormat fmt) noexcept {
    switch (fmt) {
    case TextureFormat::Unknown:
        return VK_FORMAT_UNDEFINED;
    case TextureFormat::Rgba8Unorm:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case TextureFormat::Rgba8Srgb:
        return VK_FORMAT_R8G8B8A8_SRGB;
    case TextureFormat::Bgra8Unorm:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case TextureFormat::Bgra8Srgb:
        return VK_FORMAT_B8G8R8A8_SRGB;
    case TextureFormat::Rg8Snorm:
        return VK_FORMAT_R8G8_SNORM;
    case TextureFormat::B10G11R11Float:
        return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case TextureFormat::Rgba16Float:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case TextureFormat::R16Float:
        return VK_FORMAT_R16_SFLOAT;
    case TextureFormat::R32Float:
        return VK_FORMAT_R32_SFLOAT;
    case TextureFormat::Bc1RgbUnorm:
        return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    case TextureFormat::Bc1RgbSrgb:
        return VK_FORMAT_BC1_RGB_SRGB_BLOCK;
    case TextureFormat::Bc1RgbaUnorm:
        return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case TextureFormat::Bc1RgbaSrgb:
        return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case TextureFormat::Bc2Unorm:
        return VK_FORMAT_BC2_UNORM_BLOCK;
    case TextureFormat::Bc2Srgb:
        return VK_FORMAT_BC2_SRGB_BLOCK;
    case TextureFormat::Bc3Unorm:
        return VK_FORMAT_BC3_UNORM_BLOCK;
    case TextureFormat::Bc3Srgb:
        return VK_FORMAT_BC3_SRGB_BLOCK;
    case TextureFormat::Bc4Unorm:
        return VK_FORMAT_BC4_UNORM_BLOCK;
    case TextureFormat::Bc5Unorm:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    case TextureFormat::D32Float:
        return VK_FORMAT_D32_SFLOAT;
    }
    return VK_FORMAT_UNDEFINED;
}

VoidResult probe_vulkan_loader() {
    const VkResult res = volkInitialize();
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "volkInitialize failed with VkResult {}", static_cast<int>(res));
    }
    return {};
}

Result<std::vector<std::byte>> load_spirv_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Unable to open SPIR-V file: {}", path.string());
    }
    const std::streamoff size_off = ifs.tellg();
    if (size_off <= 0 || (size_off % 4) != 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SPIR-V file size ({}) for {}", size_off, path.string());
    }
    std::vector<std::byte> bytes(static_cast<size_t>(size_off));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(bytes.data()), size_off);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to read SPIR-V file: {}", path.string());
    }
    return bytes;
}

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

    void release_staging() noexcept {
        if (allocator != VK_NULL_HANDLE && staging_buf != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator, staging_buf, staging_alloc);
        }
        staging_buf = VK_NULL_HANDLE;
        staging_alloc = VK_NULL_HANDLE;
        staging_mapped = nullptr;
        staging_size_bytes = 0;
    }

    bool ensure_staging_capacity(uint64_t min_bytes) {
        if (staging_buf != VK_NULL_HANDLE && staging_size_bytes >= min_bytes && staging_mapped != nullptr) {
            return true;
        }
        release_staging();
        const uint64_t alloc_bytes = std::max<uint64_t>(min_bytes, 4ull * 1024ull * 1024ull);
        VkBufferCreateInfo stg_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        stg_info.size = alloc_bytes;
        stg_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        VmaAllocationCreateInfo stg_alloc_info{};
        stg_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
        stg_alloc_info.flags =
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VmaAllocationInfo stg_out{};
        if (vmaCreateBuffer(allocator, &stg_info, &stg_alloc_info, &staging_buf, &staging_alloc, &stg_out) !=
                VK_SUCCESS ||
            stg_out.pMappedData == nullptr) {
            release_staging();
            return false;
        }
        staging_mapped = stg_out.pMappedData;
        staging_size_bytes = alloc_bytes;
        return true;
    }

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

    VoidResult create_swapchain(uint32_t req_w, uint32_t req_h) {
        VkSurfaceCapabilitiesKHR caps{};
        if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device, surface, &caps) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed");
        }

        VkExtent2D extent{};
        if (caps.currentExtent.width != UINT32_MAX) {
            extent = caps.currentExtent;
        } else {
            extent.width = std::clamp(req_w, caps.minImageExtent.width, caps.maxImageExtent.width);
            extent.height = std::clamp(req_h, caps.minImageExtent.height, caps.maxImageExtent.height);
        }

        if (extent.width == 0 || extent.height == 0) {
            swapchain_extent = { 0, 0 };
            return {};
        }

        uint32_t fmt_count = 0;
        VkResult fmt_res = vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device, surface, &fmt_count, nullptr);
        if (fmt_res != VK_SUCCESS || fmt_count == 0) {
            return make_error(fmt_res == VK_ERROR_DEVICE_LOST        ? ErrorCode::DeviceLost
                              : fmt_res == VK_ERROR_SURFACE_LOST_KHR ? ErrorCode::SurfaceLost
                                                                     : ErrorCode::RhiError,
                              "vkGetPhysicalDeviceSurfaceFormatsKHR returned no formats (VkResult {}, count={})",
                              static_cast<int>(fmt_res), fmt_count);
        }
        std::vector<VkSurfaceFormatKHR> formats(fmt_count);
        fmt_res = vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device, surface, &fmt_count, formats.data());
        if (fmt_res != VK_SUCCESS || formats.empty()) {
            return make_error(fmt_res == VK_ERROR_DEVICE_LOST        ? ErrorCode::DeviceLost
                              : fmt_res == VK_ERROR_SURFACE_LOST_KHR ? ErrorCode::SurfaceLost
                                                                     : ErrorCode::RhiError,
                              "vkGetPhysicalDeviceSurfaceFormatsKHR failed (VkResult {})", static_cast<int>(fmt_res));
        }

        VkSurfaceFormatKHR chosen_fmt = formats[0];
        for (const auto& f : formats) {
            if (f.format == VK_FORMAT_B8G8R8A8_SRGB && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosen_fmt = f;
                break;
            }
        }

        auto present_mode_name = [](VkPresentModeKHR m) noexcept -> const char* {
            switch (m) {
            case VK_PRESENT_MODE_IMMEDIATE_KHR:
                return "IMMEDIATE";
            case VK_PRESENT_MODE_MAILBOX_KHR:
                return "MAILBOX";
            case VK_PRESENT_MODE_FIFO_KHR:
                return "FIFO";
            case VK_PRESENT_MODE_FIFO_RELAXED_KHR:
                return "FIFO_RELAXED";
            default:
                return "OTHER";
            }
        };

        VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR; // VSync fallback, low power for wallpaper
        if (prefer_mailbox_present) {
            uint32_t mode_count = 0;
            if (vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device, surface, &mode_count, nullptr) ==
                    VK_SUCCESS &&
                mode_count > 0) {
                std::vector<VkPresentModeKHR> modes(mode_count);
                if (vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device, surface, &mode_count, modes.data()) ==
                    VK_SUCCESS) {
                    bool has_mailbox = false;
                    bool has_immediate = false;
                    bool has_fifo_relaxed = false;
                    std::string avail;
                    for (VkPresentModeKHR m : modes) {
                        if (!avail.empty()) avail += ", ";
                        avail += present_mode_name(m);
                        if (m == VK_PRESENT_MODE_MAILBOX_KHR) has_mailbox = true;
                        if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) has_immediate = true;
                        if (m == VK_PRESENT_MODE_FIFO_RELAXED_KHR) has_fifo_relaxed = true;
                    }
                    log::info("Swapchain supported present modes: [{}]", avail);
                    // Prefer MAILBOX -> IMMEDIATE -> FIFO_RELAXED -> FIFO so uncapped FPS isn't locked to VSync.
                    // Desktop child HWNDs are composed by DWM, so IMMEDIATE avoids tearing while removing FIFO stalls.
                    if (has_mailbox) {
                        present_mode = VK_PRESENT_MODE_MAILBOX_KHR;
                    } else if (has_immediate) {
                        present_mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
                    } else if (has_fifo_relaxed) {
                        present_mode = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
                    }
                }
            }
        }

        // Triple-buffer when using non-blocking present modes so DWM holding one image doesn't stall acquire.
        uint32_t image_count = caps.minImageCount;
        if (present_mode == VK_PRESENT_MODE_MAILBOX_KHR || present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
            const uint32_t want = caps.minImageCount + 1u;
            image_count = (caps.maxImageCount > 0u) ? std::min(want, caps.maxImageCount) : want;
        }

        VkSwapchainCreateInfoKHR sc_info{ VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
        sc_info.surface = surface;
        sc_info.minImageCount = image_count;
        sc_info.imageFormat = chosen_fmt.format;
        sc_info.imageColorSpace = chosen_fmt.colorSpace;
        sc_info.imageExtent = extent;
        sc_info.imageArrayLayers = 1;
        sc_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        sc_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        sc_info.preTransform = caps.currentTransform;
        sc_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        sc_info.presentMode = present_mode;
        sc_info.clipped = VK_TRUE;
        sc_info.oldSwapchain = swapchain;
        log::info("Swapchain present mode: {} ({}x{}, images={}, caps=[{}..{}])", present_mode_name(present_mode),
                  extent.width, extent.height, image_count, caps.minImageCount, caps.maxImageCount);

        TextureFormat new_format = TextureFormat::Bgra8Srgb;
        switch (chosen_fmt.format) {
        case VK_FORMAT_B8G8R8A8_SRGB:
            new_format = TextureFormat::Bgra8Srgb;
            break;
        case VK_FORMAT_B8G8R8A8_UNORM:
            new_format = TextureFormat::Bgra8Unorm;
            break;
        case VK_FORMAT_R8G8B8A8_SRGB:
            new_format = TextureFormat::Rgba8Srgb;
            break;
        case VK_FORMAT_R8G8B8A8_UNORM:
            new_format = TextureFormat::Rgba8Unorm;
            break;
        default:
            return make_error(ErrorCode::RhiError, "Unsupported swapchain surface format ({})",
                              static_cast<int>(chosen_fmt.format));
        }

        VkSwapchainKHR new_swapchain = VK_NULL_HANDLE;
        VkResult res = vkCreateSwapchainKHR(device, &sc_info, nullptr, &new_swapchain);
        if (res == VK_ERROR_DEVICE_LOST) {
            return make_error(ErrorCode::DeviceLost, "vkCreateSwapchainKHR returned VK_ERROR_DEVICE_LOST");
        }
        if (res == VK_ERROR_SURFACE_LOST_KHR) {
            return make_error(ErrorCode::SurfaceLost, "vkCreateSwapchainKHR returned VK_ERROR_SURFACE_LOST_KHR");
        }
        if (res != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "vkCreateSwapchainKHR failed (VkResult {})", static_cast<int>(res));
        }

        destroy_swapchain_views_and_semaphores();
        if (swapchain != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device, swapchain, nullptr);
        }
        swapchain = new_swapchain;
        swapchain_vk_format = chosen_fmt.format;
        swapchain_format = new_format;
        swapchain_extent = extent;

        uint32_t actual_count = 0;
        vkGetSwapchainImagesKHR(device, swapchain, &actual_count, nullptr);
        swapchain_images.resize(actual_count);
        vkGetSwapchainImagesKHR(device, swapchain, &actual_count, swapchain_images.data());

        swapchain_views.resize(actual_count, VK_NULL_HANDLE);
        render_finished_semaphores.resize(actual_count, VK_NULL_HANDLE);

        VkSemaphoreCreateInfo sem_info{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        auto rollback_swapchain = [&]() {
            destroy_swapchain_views_and_semaphores();
            swapchain_images.clear();
            if (swapchain != VK_NULL_HANDLE) {
                vkDestroySwapchainKHR(device, swapchain, nullptr);
                swapchain = VK_NULL_HANDLE;
            }
            swapchain_extent = { 0, 0 };
        };
        for (uint32_t i = 0; i < actual_count; ++i) {
            VkImageViewCreateInfo view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            view_info.image = swapchain_images[i];
            view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
            view_info.format = swapchain_vk_format;
            view_info.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            if (vkCreateImageView(device, &view_info, nullptr, &swapchain_views[i]) != VK_SUCCESS) {
                rollback_swapchain();
                return make_error(ErrorCode::RhiError, "Failed to create swapchain image view {}", i);
            }
            if (vkCreateSemaphore(device, &sem_info, nullptr, &render_finished_semaphores[i]) != VK_SUCCESS) {
                rollback_swapchain();
                return make_error(ErrorCode::RhiError, "Failed to create renderFinished semaphore {}", i);
            }
        }

        return {};
    }

    void destroy_swapchain_views_and_semaphores() {
        for (VkImageView v : swapchain_views) {
            if (v != VK_NULL_HANDLE) vkDestroyImageView(device, v, nullptr);
        }
        swapchain_views.clear();
        for (VkSemaphore s : render_finished_semaphores) {
            if (s != VK_NULL_HANDLE) vkDestroySemaphore(device, s, nullptr);
        }
        render_finished_semaphores.clear();
        swapchain_images.clear();
    }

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

    uint32_t allocate_bindless_index() {
        if (!free_bindless_indices.empty()) {
            uint32_t idx = free_bindless_indices.back();
            free_bindless_indices.pop_back();
            return idx;
        }
        if (next_bindless_index >= k_max_bindless_textures) {
            return k_invalid_bindless_index;
        }
        return next_bindless_index++;
    }

    uint32_t allocate_cubemap_index() {
        if (!free_cubemap_indices.empty()) {
            uint32_t idx = free_cubemap_indices.back();
            free_cubemap_indices.pop_back();
            return idx;
        }
        if (next_cubemap_index >= cubemap_capacity) {
            return k_invalid_bindless_index;
        }
        return next_cubemap_index++;
    }
};

VkDeviceContext::VkDeviceContext() : m_impl(std::make_unique<Impl>()) {}
VkDeviceContext::~VkDeviceContext() {
    shutdown();
}

VoidResult VkDeviceContext::initialize(const DeviceCreateInfo& info) {
    shutdown();
    if (!info.hwnd) {
        return make_error(ErrorCode::HostError, "VkDeviceContext::initialize requires a valid HWND");
    }

    struct InitCleanupGuard {
        VkDeviceContext* self = nullptr;
        bool armed = true;
        ~InitCleanupGuard() {
            if (armed && self) self->shutdown();
        }
    } cleanup_guard{ this, true };

    m_impl->hwnd = info.hwnd;

    if (auto res = probe_vulkan_loader(); !res) {
        return res;
    }

    // Check available instance layers & extensions
    uint32_t layer_count = 0;
    vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
    std::vector<VkLayerProperties> avail_layers(layer_count);
    vkEnumerateInstanceLayerProperties(&layer_count, avail_layers.data());

    uint32_t ext_count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(ext_count);
    vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, avail_exts.data());

    std::vector<const char*> layers;
    std::vector<const char*> extensions = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
    };

    bool use_validation = false;
    bool use_sync_validation = false;
    if (info.enable_validation && has_layer(avail_layers, k_validation_layer_name) &&
        has_extension(avail_exts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        layers.push_back(k_validation_layer_name);
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        use_validation = true;
        if (has_extension(avail_exts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
            extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            use_sync_validation = true;
        }
    }

    VkApplicationInfo app_info{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app_info.pApplicationName = "SourceLiveWallpaper";
    app_info.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.pEngineName = "SLW";
    app_info.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    const VkValidationFeatureEnableEXT enabled_val_features[] = {
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
    };
    VkValidationFeaturesEXT val_features{ VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT };
    val_features.enabledValidationFeatureCount = 1;
    val_features.pEnabledValidationFeatures = enabled_val_features;

    VkInstanceCreateInfo inst_info{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    inst_info.pNext = use_sync_validation ? &val_features : nullptr;
    inst_info.pApplicationInfo = &app_info;
    inst_info.enabledLayerCount = static_cast<uint32_t>(layers.size());
    inst_info.ppEnabledLayerNames = layers.data();
    inst_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    inst_info.ppEnabledExtensionNames = extensions.data();

    VkResult res = vkCreateInstance(&inst_info, nullptr, &m_impl->instance);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateInstance failed (VkResult {})", static_cast<int>(res));
    }
    volkLoadInstanceOnly(m_impl->instance);

    if (use_validation && vkCreateDebugUtilsMessengerEXT) {
        VkDebugUtilsMessengerCreateInfoEXT dbg_info{ VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
        dbg_info.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dbg_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dbg_info.pfnUserCallback = &debug_messenger_callback;
        vkCreateDebugUtilsMessengerEXT(m_impl->instance, &dbg_info, nullptr, &m_impl->debug_messenger);
    }

    // Create Win32 surface
    VkWin32SurfaceCreateInfoKHR surf_info{ VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR };
    surf_info.hinstance = GetModuleHandleW(nullptr);
    surf_info.hwnd = info.hwnd;
    res = vkCreateWin32SurfaceKHR(m_impl->instance, &surf_info, nullptr, &m_impl->surface);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateWin32SurfaceKHR failed (VkResult {})", static_cast<int>(res));
    }

    // Pick Vulkan 1.3 physical device
    uint32_t gpu_count = 0;
    vkEnumeratePhysicalDevices(m_impl->instance, &gpu_count, nullptr);
    if (gpu_count == 0) {
        return make_error(ErrorCode::RhiError, "No Vulkan physical devices found");
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(m_impl->instance, &gpu_count, gpus.data());

    int best_score = -1;
    for (VkPhysicalDevice gpu : gpus) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(gpu, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        uint32_t q_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &q_count, nullptr);
        std::vector<VkQueueFamilyProperties> q_props(q_count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &q_count, q_props.data());

        uint32_t chosen_family = UINT32_MAX;
        for (uint32_t q = 0; q < q_count; ++q) {
            VkBool32 present_support = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(gpu, q, m_impl->surface, &present_support);
            if ((q_props[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present_support) {
                chosen_family = q;
                break;
            }
        }
        if (chosen_family == UINT32_MAX) continue;

        int score = 100;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            score += 1000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
            score += 500;

        if (score > best_score) {
            best_score = score;
            m_impl->physical_device = gpu;
            m_impl->graphics_queue_family = chosen_family;
            m_impl->timestamp_valid_bits = q_props[chosen_family].timestampValidBits;
        }
    }

    if (m_impl->physical_device == VK_NULL_HANDLE) {
        return make_error(ErrorCode::RhiError, "No Vulkan 1.3 GPU supporting graphics + present found");
    }

    VkPhysicalDeviceProperties chosen_props{};
    vkGetPhysicalDeviceProperties(m_impl->physical_device, &chosen_props);
    m_impl->timestamp_period_ns = (m_impl->timestamp_valid_bits > 0u) ? chosen_props.limits.timestampPeriod : 0.0f;
    m_impl->max_sampler_anisotropy = std::max(1.0f, chosen_props.limits.maxSamplerAnisotropy);
    m_impl->framebuffer_sample_counts =
        chosen_props.limits.framebufferColorSampleCounts & chosen_props.limits.framebufferDepthSampleCounts;
    {
        VkImageFormatProperties img_props{};
        const VkResult ifr = vkGetPhysicalDeviceImageFormatProperties(
            m_impl->physical_device, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 0, &img_props);
        m_impl->sampled_depth_sample_counts = (ifr == VK_SUCCESS) ? img_props.sampleCounts : 0u;
        m_impl->supports_sampled_msaa_depth = (m_impl->sampled_depth_sample_counts & VK_SAMPLE_COUNT_4_BIT) != 0u;
    }
    log::info("Selected Vulkan 1.3 GPU: {} (sampledDepth4x={}, sampledDepth2x={}, sampledDepth1x={}, maxAniso={:.0f})",
              chosen_props.deviceName,
              (m_impl->sampled_depth_sample_counts & VK_SAMPLE_COUNT_4_BIT) != 0u ? "yes" : "no",
              (m_impl->sampled_depth_sample_counts & VK_SAMPLE_COUNT_2_BIT) != 0u ? "yes" : "no",
              (m_impl->sampled_depth_sample_counts & VK_SAMPLE_COUNT_1_BIT) != 0u ? "yes" : "no",
              m_impl->max_sampler_anisotropy);

    // Enumerate available device extensions once for optional features (RT, low-priority queue)
    std::vector<VkExtensionProperties> dev_ext_props;
    {
        uint32_t dev_ext_count = 0;
        if (vkEnumerateDeviceExtensionProperties(m_impl->physical_device, nullptr, &dev_ext_count, nullptr) ==
                VK_SUCCESS &&
            dev_ext_count > 0) {
            dev_ext_props.resize(dev_ext_count);
            if (vkEnumerateDeviceExtensionProperties(m_impl->physical_device, nullptr, &dev_ext_count,
                                                     dev_ext_props.data()) != VK_SUCCESS) {
                dev_ext_props.clear();
            }
        }
    }
    const bool has_as_exts =
        has_extension(dev_ext_props, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
        has_extension(dev_ext_props, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    const bool has_rq_ext = has_as_exts && has_extension(dev_ext_props, VK_KHR_RAY_QUERY_EXTENSION_NAME);
    const bool has_rtp_ext = has_as_exts && has_extension(dev_ext_props, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);

    // Enable Vulkan 1.3 features: dynamicRendering, synchronization2, descriptorIndexing, scalarBlockLayout,
    // shaderDemoteToHelperInvocation (emitted by DXC for HLSL discard), and optional RT extensions.
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR supported_rtp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR
    };
    VkPhysicalDeviceRayQueryFeaturesKHR supported_rq{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR supported_as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR
    };
    void* rt_query_chain = nullptr;
    if (has_as_exts) {
        rt_query_chain = &supported_as;
        void** tail = &supported_as.pNext;
        if (has_rq_ext) {
            *tail = &supported_rq;
            tail = &supported_rq.pNext;
        }
        if (has_rtp_ext) {
            *tail = &supported_rtp;
            tail = &supported_rtp.pNext;
        }
    }
    VkPhysicalDeviceVulkan11Features supported11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    VkPhysicalDeviceVulkan12Features supported12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan13Features supported13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    supported11.pNext = rt_query_chain;
    supported12.pNext = &supported11;
    supported13.pNext = &supported12;
    VkPhysicalDeviceFeatures2 supported2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    supported2.pNext = &supported13;
    vkGetPhysicalDeviceFeatures2(m_impl->physical_device, &supported2);

    if (supported11.shaderDrawParameters == VK_FALSE) {
        return make_error(ErrorCode::RhiError,
                          "Vulkan device lacks required shaderDrawParameters feature (BaseInstance)");
    }

    const bool has_mdi = (supported2.features.multiDrawIndirect != VK_FALSE) &&
                         (supported2.features.drawIndirectFirstInstance != VK_FALSE) &&
                         (supported11.shaderDrawParameters != VK_FALSE);
    m_impl->supports_multi_draw_indirect = has_mdi;
    m_impl->supports_storage_image_write_without_format =
        (supported2.features.shaderStorageImageWriteWithoutFormat != VK_FALSE) &&
        (supported2.features.shaderStorageImageReadWithoutFormat != VK_FALSE);

    const bool has_as =
        has_as_exts && (supported12.bufferDeviceAddress != VK_FALSE) && (supported_as.accelerationStructure != VK_FALSE);
    const bool has_ray_query = has_as && has_rq_ext && (supported_rq.rayQuery != VK_FALSE);
    const bool has_ray_tracing = has_as && has_rtp_ext && (supported_rtp.rayTracingPipeline != VK_FALSE);
    m_impl->supports_ray_query = has_ray_query;
    m_impl->supports_ray_tracing = has_ray_tracing;
    if (has_ray_query || has_ray_tracing) {
        VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR
        };
        VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtp_props{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR
        };
        if (has_ray_tracing) {
            as_props.pNext = &rtp_props;
        }
        VkPhysicalDeviceProperties2 props2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        props2.pNext = &as_props;
        vkGetPhysicalDeviceProperties2(m_impl->physical_device, &props2);
        m_impl->min_as_scratch_alignment = std::max(as_props.minAccelerationStructureScratchOffsetAlignment, 16u);
        if (has_ray_tracing) {
            m_impl->rt_pipeline_props.shader_group_handle_size = rtp_props.shaderGroupHandleSize;
            m_impl->rt_pipeline_props.shader_group_handle_alignment = rtp_props.shaderGroupHandleAlignment;
            m_impl->rt_pipeline_props.shader_group_base_alignment = rtp_props.shaderGroupBaseAlignment;
            m_impl->rt_pipeline_props.max_ray_recursion_depth = rtp_props.maxRayRecursionDepth;
        }
    }

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR feat_rtp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR
    };
    feat_rtp.rayTracingPipeline = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR feat_rq{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
    feat_rq.rayQuery = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR feat_as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR
    };
    feat_as.accelerationStructure = VK_TRUE;
    void* rt_enable_chain = nullptr;
    if (has_ray_query || has_ray_tracing) {
        rt_enable_chain = &feat_as;
        void** tail = &feat_as.pNext;
        if (has_ray_query) {
            *tail = &feat_rq;
            tail = &feat_rq.pNext;
        }
        if (has_ray_tracing) {
            *tail = &feat_rtp;
            tail = &feat_rtp.pNext;
        }
    }

    VkPhysicalDeviceVulkan11Features feat11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    feat11.pNext = rt_enable_chain;
    feat11.shaderDrawParameters = supported11.shaderDrawParameters;

    VkPhysicalDeviceVulkan13Features feat13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    feat13.pNext = &feat11;
    feat13.dynamicRendering = VK_TRUE;
    feat13.synchronization2 = VK_TRUE;
    feat13.shaderDemoteToHelperInvocation = supported13.shaderDemoteToHelperInvocation;
    m_impl->supports_demote_to_helper_invocation = (supported13.shaderDemoteToHelperInvocation != VK_FALSE);

    VkPhysicalDeviceVulkan12Features feat12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    feat12.pNext = &feat13;
    feat12.descriptorIndexing = VK_TRUE;
    feat12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    feat12.descriptorBindingPartiallyBound = VK_TRUE;
    feat12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    feat12.runtimeDescriptorArray = VK_TRUE;
    feat12.scalarBlockLayout = VK_TRUE;
    feat12.timelineSemaphore = VK_TRUE;
    feat12.bufferDeviceAddress = (has_ray_query || has_ray_tracing) ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceFeatures2 feat2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    feat2.pNext = &feat12;
    if (info.pipeline_statistics && !supported2.features.pipelineStatisticsQuery) {
        return make_error(ErrorCode::RhiError, "GPU lacks pipelineStatisticsQuery");
    }
    feat2.features.pipelineStatisticsQuery = info.pipeline_statistics;
    feat2.features.samplerAnisotropy = VK_TRUE;
    feat2.features.multiDrawIndirect = has_mdi ? VK_TRUE : VK_FALSE;
    feat2.features.drawIndirectFirstInstance = has_mdi ? VK_TRUE : VK_FALSE;
    feat2.features.shaderStorageImageWriteWithoutFormat =
        m_impl->supports_storage_image_write_without_format ? VK_TRUE : VK_FALSE;
    feat2.features.shaderStorageImageReadWithoutFormat =
        m_impl->supports_storage_image_write_without_format ? VK_TRUE : VK_FALSE;

    const float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    queue_info.queueFamilyIndex = m_impl->graphics_queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &queue_priority;

    std::vector<const char*> dev_exts = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    if (has_ray_query || has_ray_tracing) {
        dev_exts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        dev_exts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        if (has_ray_query) dev_exts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        if (has_ray_tracing) dev_exts.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    }
    const char* global_prio_ext = nullptr;
    if (info.low_priority_queue) {
        if (has_extension(dev_ext_props, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME))
            global_prio_ext = VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
        else if (has_extension(dev_ext_props, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME))
            global_prio_ext = VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
    }

    VkDeviceQueueGlobalPriorityCreateInfoKHR global_prio_info{
        VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR
    };
    global_prio_info.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;
    if (global_prio_ext != nullptr) {
        dev_exts.push_back(global_prio_ext);
        queue_info.pNext = &global_prio_info;
    }

    VkDeviceCreateInfo dev_info{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dev_info.pNext = &feat2;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &queue_info;
    dev_info.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dev_info.ppEnabledExtensionNames = dev_exts.data();

    res = vkCreateDevice(m_impl->physical_device, &dev_info, nullptr, &m_impl->device);
    bool using_low_priority = (global_prio_ext != nullptr && res == VK_SUCCESS);
    if (res != VK_SUCCESS && global_prio_ext != nullptr) {
        log::warn("vkCreateDevice with {} (LOW) failed (VkResult {}); falling back to normal queue priority",
                  global_prio_ext, static_cast<int>(res));
        queue_info.pNext = nullptr;
        dev_exts.pop_back();
        dev_info.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
        dev_info.ppEnabledExtensionNames = dev_exts.data();
        res = vkCreateDevice(m_impl->physical_device, &dev_info, nullptr, &m_impl->device);
        using_low_priority = false;
    }
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateDevice failed (VkResult {})", static_cast<int>(res));
    }
    log::info("Vulkan queue priority: {}", using_low_priority ? "LOW (yields to compositor)" : "NORMAL");
    m_impl->prefer_mailbox_present = info.prefer_mailbox_present;
    volkLoadDevice(m_impl->device);
    vkGetDeviceQueue(m_impl->device, m_impl->graphics_queue_family, 0, &m_impl->graphics_queue);

    // Initialize VMA with volk dynamic pointers
    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo vma_info{};
    vma_info.vulkanApiVersion = VK_API_VERSION_1_3;
    vma_info.physicalDevice = m_impl->physical_device;
    vma_info.device = m_impl->device;
    vma_info.instance = m_impl->instance;
    vma_info.pVulkanFunctions = &vma_funcs;
    vma_info.preferredLargeHeapBlockSize = 32ull * 1024ull * 1024ull; // Avoid 256 MiB default slab bloat
    if (m_impl->supports_ray_query || m_impl->supports_ray_tracing) {
        vma_info.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        log::info("Vulkan RT: ray_query={}, ray_tracing_pipeline={} (scratch align {} B, SBT handle {} B, base align {} B)",
                  m_impl->supports_ray_query, m_impl->supports_ray_tracing, m_impl->min_as_scratch_alignment,
                  m_impl->rt_pipeline_props.shader_group_handle_size,
                  m_impl->rt_pipeline_props.shader_group_base_alignment);
    }

    res = vmaCreateAllocator(&vma_info, &m_impl->allocator);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vmaCreateAllocator failed (VkResult {})", static_cast<int>(res));
    }

    // Create immediate upload command pool & fence
    VkCommandPoolCreateInfo up_pool_info{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    up_pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    up_pool_info.queueFamilyIndex = m_impl->graphics_queue_family;
    if (vkCreateCommandPool(m_impl->device, &up_pool_info, nullptr, &m_impl->upload_cmd_pool) != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "Failed to create upload command pool");
    }
    VkFenceCreateInfo fence_info{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(m_impl->device, &fence_info, nullptr, &m_impl->upload_fence) != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "Failed to create upload fence");
    }

    // Create per-frame command pools, command buffers, semaphores, and signaled fences
    VkFenceCreateInfo signaled_fence_info{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    signaled_fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkSemaphoreCreateInfo sem_info{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };

    for (auto& f : m_impl->frames) {
        VkCommandPoolCreateInfo pool_info{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool_info.queueFamilyIndex = m_impl->graphics_queue_family;
        if (vkCreateCommandPool(m_impl->device, &pool_info, nullptr, &f.cmd_pool) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create frame command pool");
        }
        VkCommandBufferAllocateInfo cb_info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cb_info.commandPool = f.cmd_pool;
        cb_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_info.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(m_impl->device, &cb_info, &f.cmd) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to allocate frame command buffer");
        }
        if (vkCreateSemaphore(m_impl->device, &sem_info, nullptr, &f.image_available) != VK_SUCCESS ||
            vkCreateFence(m_impl->device, &signaled_fence_info, nullptr, &f.in_flight_fence) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create frame sync primitives");
        }
    }

    // Create 4 shared samplers: LinearWrapAniso, LinearClamp, PointClamp, ShadowCompare
    {
        VkSamplerCreateInfo s0{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        s0.magFilter = VK_FILTER_LINEAR;
        s0.minFilter = VK_FILTER_LINEAR;
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s0.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s0.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s0.anisotropyEnable = VK_TRUE;
        s0.maxAnisotropy = std::min(8.0f, chosen_props.limits.maxSamplerAnisotropy);
        s0.maxLod = VK_LOD_CLAMP_NONE;
        if (vkCreateSampler(m_impl->device, &s0, nullptr, &m_impl->samplers[0]) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create linear repeat sampler");
        }

        VkSamplerCreateInfo s1 = s0;
        s1.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        s1.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        s1.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        s1.anisotropyEnable = VK_FALSE;
        if (vkCreateSampler(m_impl->device, &s1, nullptr, &m_impl->samplers[1]) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create linear clamp sampler");
        }

        VkSamplerCreateInfo s2 = s1;
        s2.magFilter = VK_FILTER_NEAREST;
        s2.minFilter = VK_FILTER_NEAREST;
        s2.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        if (vkCreateSampler(m_impl->device, &s2, nullptr, &m_impl->samplers[2]) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create nearest clamp sampler");
        }

        VkSamplerCreateInfo s3{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        s3.magFilter = VK_FILTER_LINEAR;
        s3.minFilter = VK_FILTER_LINEAR;
        s3.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        s3.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        s3.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        s3.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        s3.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        s3.compareEnable = VK_TRUE;
        s3.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        s3.maxLod = VK_LOD_CLAMP_NONE;
        if (vkCreateSampler(m_impl->device, &s3, nullptr, &m_impl->samplers[3]) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create shadow comparison sampler");
        }
    }

    // Create Bindless Descriptor Set Layout (Set 0):
    //   binding 0: 4 samplers (0=LinearWrapAniso, 1=LinearClamp, 2=PointClamp, 3=ShadowCompare)
    //   binding 1: k_max_bindless_textures sampled 2D images (UPDATE_AFTER_BIND | PARTIALLY_BOUND)
    //   binding 2: 1 global storage buffer (prop lighting table, PARTIALLY_BOUND)
    //   binding 3: device-sized sampled cube array (UPDATE_AFTER_BIND | PARTIALLY_BOUND)
    //   binding 4: 1 global uniform buffer (FrameGlobals)
    //   binding 5: 1 RW storage buffer (auto-exposure state float)
    //   binding 6: 1 global storage buffer (water material parameters table, full fp32)
    //   binding 7: 1 multisampled depth image (4x MSAA D32F for direct water depth sampling)
    //   binding 8: 1 global storage buffer (GpuLightData array, VS|FS|CS)
    //   binding 9: 1 global storage buffer (ClusterAabb array, CS)
    //   binding 10: 1 global storage buffer (ClusterGridEntry array, FS|CS)
    //   binding 11: 1 global storage buffer (cluster light index list uint[], FS|CS)
    //   binding 12: 1 global storage buffer (skeletal skinning bone matrices, VS)
    //   binding 13: 1 global storage buffer (per-draw WorldDrawData[], VS|FS)
    //   binding 14: 1 global storage buffer (per-draw PropDrawData[], VS|FS)
    //   binding 15: 1 global storage buffer (ShadowSlotData[], VS|FS|CS)
    //   binding 16: 1 sampled 2D depth image (shadow atlas, FS|CS)
    //   binding 17: 1 storage 3D image (froxel scatter RW, CS)
    //   binding 18: 1 storage 3D image (froxel integrated RW, CS)
    //   binding 17: 2 storage 3D images (froxel scatter ping-pong RW, CS)
    //   binding 18: 1 storage 3D image (froxel integrated RW, CS)
    //   binding 19: 1 sampled 3D image (froxel integrated sampled, FS|CS)
    //   binding 20: 2 sampled 3D images (froxel scatter ping-pong sampled, CS)
    //   binding 21: 8 storage 2D images (RWTexture2D<float4> for compute bloom/post, CS, UPDATE_AFTER_BIND)
    //   binding 22: 1 global storage buffer (CubemapProbeData[], FS)
    //   binding 23: 4 storage 2D images (RWTexture2D<float> for Hi-Z/depth/contact shadow, CS, UPDATE_AFTER_BIND)
    {
        constexpr uint32_t k_base_binding_count = 24u;
        constexpr uint32_t k_max_binding_count = 30u;
        const bool has_any_rt = m_impl->supports_ray_query || m_impl->supports_ray_tracing;
        const uint32_t binding_count = has_any_rt ? k_max_binding_count : k_base_binding_count;
        VkDescriptorSetLayoutBinding bindings[k_max_binding_count]{};
        const VkShaderStageFlags rt_stages =
            m_impl->supports_ray_tracing
                ? (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                   VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR)
                : 0u;
        const VkShaderStageFlags k_all_stages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rt_stages;

        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        bindings[0].descriptorCount = static_cast<uint32_t>(m_impl->samplers.size());
        bindings[0].stageFlags = k_all_stages;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[1].descriptorCount = k_max_bindless_textures;
        bindings[1].stageFlags = k_all_stages;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT | rt_stages;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT | rt_stages;

        bindings[4].binding = 4;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = k_all_stages;

        bindings[5].binding = 5;
        bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[5].descriptorCount = 1;
        bindings[5].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[6].binding = 6;
        bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[6].descriptorCount = 1;
        bindings[6].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT;

        bindings[7].binding = 7;
        bindings[7].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[7].descriptorCount = 1;
        bindings[7].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[8].binding = 8;
        bindings[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[8].descriptorCount = 1;
        bindings[8].stageFlags = k_all_stages;

        bindings[9].binding = 9;
        bindings[9].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[9].descriptorCount = 1;
        bindings[9].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[10].binding = 10;
        bindings[10].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[10].descriptorCount = 1;
        bindings[10].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[11].binding = 11;
        bindings[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[11].descriptorCount = 1;
        bindings[11].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[12].binding = 12;
        bindings[12].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[12].descriptorCount = 1;
        bindings[12].stageFlags =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[13].binding = 13;
        bindings[13].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[13].descriptorCount = 1;
        bindings[13].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | rt_stages;

        bindings[14].binding = 14;
        bindings[14].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[14].descriptorCount = 1;
        bindings[14].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | rt_stages;

        bindings[15].binding = 15;
        bindings[15].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[15].descriptorCount = 1;
        bindings[15].stageFlags = k_all_stages;

        bindings[16].binding = 16;
        bindings[16].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[16].descriptorCount = 1;
        bindings[16].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[17].binding = 17;
        bindings[17].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[17].descriptorCount = 2;
        bindings[17].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[18].binding = 18;
        bindings[18].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[18].descriptorCount = 1;
        bindings[18].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[19].binding = 19;
        bindings[19].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[19].descriptorCount = 1;
        bindings[19].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[20].binding = 20;
        bindings[20].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[20].descriptorCount = 2;
        bindings[20].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[21].binding = 21;
        bindings[21].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[21].descriptorCount = 8;
        bindings[21].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | (m_impl->supports_ray_tracing ? VK_SHADER_STAGE_RAYGEN_BIT_KHR : 0u);

        bindings[22].binding = 22;
        bindings[22].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[22].descriptorCount = 1;
        bindings[22].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | rt_stages;

        bindings[23].binding = 23;
        bindings[23].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[23].descriptorCount = 4;
        bindings[23].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | (m_impl->supports_ray_tracing ? VK_SHADER_STAGE_RAYGEN_BIT_KHR : 0u);

        if (has_any_rt) {
            bindings[24].binding = 24;
            bindings[24].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            bindings[24].descriptorCount = k_rt_tlas_slots;
            bindings[24].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rt_stages;

            bindings[25].binding = 25;
            bindings[25].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[25].descriptorCount = 1;
            bindings[25].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

            bindings[26].binding = 26;
            bindings[26].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[26].descriptorCount = k_rt_ring_slots;
            bindings[26].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | rt_stages;

            bindings[27].binding = 27;
            bindings[27].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[27].descriptorCount = 1;
            bindings[27].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | rt_stages;

            bindings[28].binding = 28;
            bindings[28].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[28].descriptorCount = 1;
            bindings[28].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | rt_stages;

            bindings[29].binding = 29;
            bindings[29].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[29].descriptorCount = k_rt_geo_buffer_count;
            bindings[29].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | rt_stages;
        }

        // Reserve all non-cube bindings first. Counting the entire set against
        // each stage is conservative and keeps the pool and layout in sync.
        VkPhysicalDeviceDescriptorIndexingProperties indexing{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES
        };
        VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        properties.pNext = &indexing;
        vkGetPhysicalDeviceProperties2(m_impl->physical_device, &properties);
        std::vector<VkDescriptorPoolSize> pool_sizes = { { VK_DESCRIPTOR_TYPE_SAMPLER, 0 },
                                                         { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 0 },
                                                         { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0 },
                                                         { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 0 },
                                                         { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 0 } };
        if (has_any_rt) {
            pool_sizes.push_back({ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 0 });
        }
        uint32_t reserved = 0;
        for (uint32_t b = 0; b < binding_count; ++b) {
            const auto& binding = bindings[b];
            reserved += binding.descriptorCount;
            for (auto& size : pool_sizes) {
                if (size.type == binding.descriptorType) size.descriptorCount += binding.descriptorCount;
            }
        }
        const uint32_t image_limit = std::min(indexing.maxDescriptorSetUpdateAfterBindSampledImages,
                                              indexing.maxPerStageDescriptorUpdateAfterBindSampledImages);
        const uint32_t resource_limit =
            std::min(indexing.maxPerStageUpdateAfterBindResources, indexing.maxUpdateAfterBindDescriptorsInAllPools);
        auto& images = pool_sizes[1].descriptorCount;
        if (image_limit <= images || resource_limit <= reserved)
            return make_error(ErrorCode::RhiError, "Insufficient bindless descriptor budget for cubemaps");
        // Packed world/prop indices reserve 0xffff for an absent cubemap.
        m_impl->cubemap_capacity = std::min({ 0xffffu, image_limit - images, resource_limit - reserved });
        bindings[3].descriptorCount = m_impl->cubemap_capacity;
        images += m_impl->cubemap_capacity;
        log::info("Bindless cubemap capacity: {} slots", m_impl->cubemap_capacity);

        VkDescriptorBindingFlags bind_flags[k_max_binding_count]{};
        for (uint32_t i = 1; i < binding_count; ++i) {
            bind_flags[i] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        }
        bind_flags[1] |= VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
        bind_flags[3] |= VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;

        VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO
        };
        flags_info.bindingCount = binding_count;
        flags_info.pBindingFlags = bind_flags;

        VkDescriptorSetLayoutCreateInfo dsl_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        dsl_info.pNext = &flags_info;
        dsl_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        dsl_info.bindingCount = binding_count;
        dsl_info.pBindings = bindings;

        if (vkCreateDescriptorSetLayout(m_impl->device, &dsl_info, nullptr, &m_impl->bindless_set_layout) !=
            VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create bindless descriptor set layout");
        }

        VkDescriptorPoolCreateInfo dp_info{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dp_info.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        dp_info.maxSets = 1;
        dp_info.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
        dp_info.pPoolSizes = pool_sizes.data();
        if (vkCreateDescriptorPool(m_impl->device, &dp_info, nullptr, &m_impl->bindless_pool) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create bindless descriptor pool");
        }

        VkDescriptorSetAllocateInfo ds_alloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        ds_alloc.descriptorPool = m_impl->bindless_pool;
        ds_alloc.descriptorSetCount = 1;
        ds_alloc.pSetLayouts = &m_impl->bindless_set_layout;
        if (vkAllocateDescriptorSets(m_impl->device, &ds_alloc, &m_impl->bindless_set) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to allocate bindless descriptor set");
        }

        // Write static samplers into binding 0
        std::array<VkDescriptorImageInfo, 4> samp_infos{};
        for (size_t i = 0; i < samp_infos.size(); ++i) {
            samp_infos[i].sampler = m_impl->samplers[i];
        }
        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_impl->bindless_set;
        write.dstBinding = 0;
        write.descriptorCount = static_cast<uint32_t>(samp_infos.size());
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        write.pImageInfo = samp_infos.data();
        vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
    }

    // Create shared pipeline layout: Set 0 (bindless) + 128-byte push constants
    {
        VkPushConstantRange pc_range{};
        pc_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
        pc_range.offset = 0;
        pc_range.size = k_max_push_constant_bytes;

        VkPipelineLayoutCreateInfo pl_info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pl_info.setLayoutCount = 1;
        pl_info.pSetLayouts = &m_impl->bindless_set_layout;
        pl_info.pushConstantRangeCount = 1;
        pl_info.pPushConstantRanges = &pc_range;
        if (vkCreatePipelineLayout(m_impl->device, &pl_info, nullptr, &m_impl->shared_pipeline_layout) != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "Failed to create shared pipeline layout");
        }

        if (m_impl->supports_ray_tracing) {
            VkPushConstantRange rt_pc_range{};
            rt_pc_range.stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                                     VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR;
            rt_pc_range.offset = 0;
            rt_pc_range.size = k_max_push_constant_bytes;
            pl_info.pPushConstantRanges = &rt_pc_range;
            if (vkCreatePipelineLayout(m_impl->device, &pl_info, nullptr, &m_impl->rt_pipeline_layout) != VK_SUCCESS) {
                return make_error(ErrorCode::RhiError, "Failed to create RT pipeline layout");
            }
        }
    }

    // Create VkPipelineCache (optionally seeded from persistent disk cache)
    {
        m_impl->pipeline_cache_path = info.pipeline_cache_path;
        std::vector<std::byte> initial_cache_data;
        if (!m_impl->pipeline_cache_path.empty()) {
            std::ifstream ifs(m_impl->pipeline_cache_path, std::ios::in | std::ios::binary | std::ios::ate);
            if (ifs.is_open()) {
                const std::streamoff sz = ifs.tellg();
                if (sz > 0 && static_cast<uint64_t>(sz) <= 64ull * 1024ull * 1024ull) {
                    initial_cache_data.resize(static_cast<size_t>(sz));
                    ifs.seekg(0, std::ios::beg);
                    if (!ifs.read(reinterpret_cast<char*>(initial_cache_data.data()), sz)) {
                        initial_cache_data.clear();
                    }
                }
            }
        }
        VkPipelineCacheCreateInfo pc_info{ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
        pc_info.initialDataSize = initial_cache_data.size();
        pc_info.pInitialData = initial_cache_data.empty() ? nullptr : initial_cache_data.data();
        if (vkCreatePipelineCache(m_impl->device, &pc_info, nullptr, &m_impl->pipeline_cache) != VK_SUCCESS) {
            if (!initial_cache_data.empty()) {
                log::warn("vkCreatePipelineCache failed with disk data; retrying with empty cache");
                pc_info.initialDataSize = 0;
                pc_info.pInitialData = nullptr;
                if (vkCreatePipelineCache(m_impl->device, &pc_info, nullptr, &m_impl->pipeline_cache) != VK_SUCCESS) {
                    m_impl->pipeline_cache = VK_NULL_HANDLE;
                }
            } else {
                log::warn("vkCreatePipelineCache failed; continuing without pipeline cache");
                m_impl->pipeline_cache = VK_NULL_HANDLE;
            }
        } else if (!initial_cache_data.empty()) {
            log::info("Loaded VkPipelineCache ({:.1f} KB) from '{}'",
                      static_cast<double>(initial_cache_data.size()) / 1024.0, m_impl->pipeline_cache_path.string());
        }
    }

    // Create initial swapchain
    if (auto sc_res = m_impl->create_swapchain(info.width, info.height); !sc_res) {
        return sc_res;
    }

    log::info("Vulkan 1.3 RHI initialized ({}x{}, validation={})", m_impl->swapchain_extent.width,
              m_impl->swapchain_extent.height, use_validation ? "ON" : "OFF");
    cleanup_guard.armed = false;
    return {};
}

void VkDeviceContext::save_pipeline_cache() const {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->pipeline_cache == VK_NULL_HANDLE ||
        m_impl->pipeline_cache_path.empty()) {
        return;
    }

    size_t data_size = 0;
    if (vkGetPipelineCacheData(m_impl->device, m_impl->pipeline_cache, &data_size, nullptr) != VK_SUCCESS ||
        data_size == 0 || data_size > 64ull * 1024ull * 1024ull) {
        return;
    }
    std::vector<std::byte> bytes(data_size);
    if (vkGetPipelineCacheData(m_impl->device, m_impl->pipeline_cache, &data_size, bytes.data()) != VK_SUCCESS ||
        data_size == 0) {
        return;
    }
    bytes.resize(data_size);

    std::error_code ec;
    if (m_impl->pipeline_cache_path.has_parent_path()) {
        std::filesystem::create_directories(m_impl->pipeline_cache_path.parent_path(), ec);
        if (ec) return;
    }

    const std::filesystem::path tmp_path = m_impl->pipeline_cache_path.string() + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return;
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            return;
        }
    }

    std::filesystem::rename(tmp_path, m_impl->pipeline_cache_path, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::copy_file(tmp_path, m_impl->pipeline_cache_path,
                                   std::filesystem::copy_options::overwrite_existing, ec2);
        std::filesystem::remove(tmp_path, ec);
    }
}

void VkDeviceContext::shutdown() {
    if (!m_impl) return;

    if (m_impl->device == VK_NULL_HANDLE) {
        if (m_impl->instance != VK_NULL_HANDLE) {
            if (m_impl->surface != VK_NULL_HANDLE) {
                vkDestroySurfaceKHR(m_impl->instance, m_impl->surface, nullptr);
            }
            if (m_impl->debug_messenger != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT) {
                vkDestroyDebugUtilsMessengerEXT(m_impl->instance, m_impl->debug_messenger, nullptr);
            }
            vkDestroyInstance(m_impl->instance, nullptr);
        }
        *m_impl = Impl{};
        return;
    }

    vkDeviceWaitIdle(m_impl->device);

    for (auto& p : m_impl->pipelines) {
        if (p.alive && p.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_impl->device, p.pipeline, nullptr);
        }
    }
    m_impl->pipelines.clear();

    for (auto& t : m_impl->textures) {
        if (t.alive) {
            if (t.view != VK_NULL_HANDLE) vkDestroyImageView(m_impl->device, t.view, nullptr);
            if (t.image != VK_NULL_HANDLE) vmaDestroyImage(m_impl->allocator, t.image, t.allocation);
        }
    }
    m_impl->textures.clear();

    for (auto& a : m_impl->accel_structs) {
        if (a.alive) {
            if (a.accel != VK_NULL_HANDLE && vkDestroyAccelerationStructureKHR) {
                vkDestroyAccelerationStructureKHR(m_impl->device, a.accel, nullptr);
            }
            if (a.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(m_impl->allocator, a.buffer, a.allocation);
            }
        }
    }
    m_impl->accel_structs.clear();

    for (auto& b : m_impl->buffers) {
        if (b.alive && b.buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(m_impl->allocator, b.buffer, b.allocation);
        }
    }
    m_impl->buffers.clear();

    if (m_impl->pipeline_cache != VK_NULL_HANDLE) {
        save_pipeline_cache();
        vkDestroyPipelineCache(m_impl->device, m_impl->pipeline_cache, nullptr);
        m_impl->pipeline_cache = VK_NULL_HANDLE;
    }
    if (m_impl->rt_pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_impl->device, m_impl->rt_pipeline_layout, nullptr);
        m_impl->rt_pipeline_layout = VK_NULL_HANDLE;
    }
    if (m_impl->shared_pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_impl->device, m_impl->shared_pipeline_layout, nullptr);
    }
    if (m_impl->bindless_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_impl->device, m_impl->bindless_pool, nullptr);
    }
    if (m_impl->bindless_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_impl->device, m_impl->bindless_set_layout, nullptr);
    }
    for (VkSampler s : m_impl->samplers) {
        if (s != VK_NULL_HANDLE) vkDestroySampler(m_impl->device, s, nullptr);
    }

    for (auto& f : m_impl->frames) {
        if (f.in_flight_fence != VK_NULL_HANDLE) vkDestroyFence(m_impl->device, f.in_flight_fence, nullptr);
        if (f.image_available != VK_NULL_HANDLE) vkDestroySemaphore(m_impl->device, f.image_available, nullptr);
        if (f.cmd_pool != VK_NULL_HANDLE) vkDestroyCommandPool(m_impl->device, f.cmd_pool, nullptr);
    }

    m_impl->release_staging();

    if (m_impl->upload_fence != VK_NULL_HANDLE) vkDestroyFence(m_impl->device, m_impl->upload_fence, nullptr);
    if (m_impl->upload_cmd_pool != VK_NULL_HANDLE)
        vkDestroyCommandPool(m_impl->device, m_impl->upload_cmd_pool, nullptr);

    m_impl->destroy_swapchain_views_and_semaphores();
    if (m_impl->swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(m_impl->device, m_impl->swapchain, nullptr);
    }

    if (m_impl->allocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(m_impl->allocator);
    }

    vkDestroyDevice(m_impl->device, nullptr);

    if (m_impl->surface != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(m_impl->instance, m_impl->surface, nullptr);
    }
    if (m_impl->debug_messenger != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT) {
        vkDestroyDebugUtilsMessengerEXT(m_impl->instance, m_impl->debug_messenger, nullptr);
    }
    if (m_impl->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(m_impl->instance, nullptr);
    }

    // Reset all handles, vectors, bindless counters, and swapchain state for safe re-initialization.
    *m_impl = Impl{};
}

VoidResult VkDeviceContext::resize_swapchain(uint32_t width, uint32_t height) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE) return {};
    if (width == 0 || height == 0) {
        m_impl->swapchain_extent = { 0, 0 };
        return {};
    }
    vkDeviceWaitIdle(m_impl->device);
    return m_impl->create_swapchain(width, height);
}

VoidResult VkDeviceContext::set_prefer_mailbox_present(bool enable) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE) return {};
    if (m_impl->prefer_mailbox_present == enable) return {};
    m_impl->prefer_mailbox_present = enable;
    if (m_impl->swapchain_extent.width == 0 || m_impl->swapchain_extent.height == 0) {
        return {};
    }
    vkDeviceWaitIdle(m_impl->device);
    return m_impl->create_swapchain(m_impl->swapchain_extent.width, m_impl->swapchain_extent.height);
}

void VkDeviceContext::wait_idle() const {
    if (m_impl && m_impl->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_impl->device);
    }
}

Result<bool> VkDeviceContext::begin_frame(FrameContext& out_frame) {
    if (m_impl->swapchain == VK_NULL_HANDLE || m_impl->swapchain_extent.width == 0 ||
        m_impl->swapchain_extent.height == 0) {
        return false;
    }

    const uint32_t slot = m_impl->current_frame_slot;
    FrameSync& sync = m_impl->frames[slot];

    if (sync.fence_pending) {
        const VkResult wait_res = vkWaitForFences(m_impl->device, 1, &sync.in_flight_fence, VK_TRUE, UINT64_MAX);
        if (wait_res == VK_ERROR_DEVICE_LOST) {
            return make_error(ErrorCode::DeviceLost, "vkWaitForFences (frame) returned VK_ERROR_DEVICE_LOST");
        }
        if (wait_res != VK_SUCCESS) {
            return make_error(ErrorCode::RhiError, "vkWaitForFences (frame) failed (VkResult {})",
                              static_cast<int>(wait_res));
        }
    }

    uint32_t image_index = 0;
    VkResult acq = vkAcquireNextImageKHR(m_impl->device, m_impl->swapchain, UINT64_MAX, sync.image_available,
                                         VK_NULL_HANDLE, &image_index);

    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        RECT rc{};
        GetClientRect(m_impl->hwnd, &rc);
        const uint32_t w = static_cast<uint32_t>(std::max<LONG>(0, rc.right - rc.left));
        const uint32_t h = static_cast<uint32_t>(std::max<LONG>(0, rc.bottom - rc.top));
        if (auto r = resize_swapchain(w, h); !r) return std::unexpected(r.error());
        return false;
    }
    if (acq == VK_ERROR_DEVICE_LOST) {
        return make_error(ErrorCode::DeviceLost, "vkAcquireNextImageKHR returned VK_ERROR_DEVICE_LOST");
    }
    if (acq == VK_ERROR_SURFACE_LOST_KHR) {
        return make_error(ErrorCode::SurfaceLost, "vkAcquireNextImageKHR returned VK_ERROR_SURFACE_LOST_KHR");
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        return make_error(ErrorCode::RhiError, "vkAcquireNextImageKHR failed (VkResult {})", static_cast<int>(acq));
    }

    vkResetFences(m_impl->device, 1, &sync.in_flight_fence);
    sync.fence_pending = false;
    vkResetCommandPool(m_impl->device, sync.cmd_pool, 0);

    VkCommandBufferBeginInfo begin_info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(sync.cmd, &begin_info);

    out_frame.cmd = sync.cmd;
    out_frame.swapchain_image = m_impl->swapchain_images[image_index];
    out_frame.swapchain_view = m_impl->swapchain_views[image_index];
    out_frame.swapchain_image_index = image_index;
    out_frame.frame_slot = slot;
    out_frame.width = m_impl->swapchain_extent.width;
    out_frame.height = m_impl->swapchain_extent.height;
    return true;
}

VoidResult VkDeviceContext::end_frame_and_present(const FrameContext& frame) {
    FrameSync& sync = m_impl->frames[frame.frame_slot];
    VkSemaphore render_finished = m_impl->render_finished_semaphores[frame.swapchain_image_index];

    vkEndCommandBuffer(frame.cmd);

    VkSemaphoreSubmitInfo wait_sem{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    wait_sem.semaphore = sync.image_available;
    wait_sem.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkCommandBufferSubmitInfo cmd_submit{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmd_submit.commandBuffer = frame.cmd;

    VkSemaphoreSubmitInfo sig_sem{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    sig_sem.semaphore = render_finished;
    // Wait for graphics (tonemap/present write) and compute (auto-exposure) stages before presenting.
    sig_sem.stageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

    VkSubmitInfo2 submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &wait_sem;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmd_submit;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &sig_sem;

    VkResult res = vkQueueSubmit2(m_impl->graphics_queue, 1, &submit, sync.in_flight_fence);
    if (res == VK_ERROR_DEVICE_LOST) {
        return make_error(ErrorCode::DeviceLost, "vkQueueSubmit2 (present) returned VK_ERROR_DEVICE_LOST");
    }
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkQueueSubmit2 (present) failed (VkResult {})", static_cast<int>(res));
    }
    sync.fence_pending = true;

    VkPresentInfoKHR present{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &render_finished;
    present.swapchainCount = 1;
    present.pSwapchains = &m_impl->swapchain;
    present.pImageIndices = &frame.swapchain_image_index;

    VkResult pres = vkQueuePresentKHR(m_impl->graphics_queue, &present);
    m_impl->current_frame_slot = (m_impl->current_frame_slot + 1u) % k_frames_in_flight;

    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
        RECT rc{};
        GetClientRect(m_impl->hwnd, &rc);
        const uint32_t w = static_cast<uint32_t>(std::max<LONG>(0, rc.right - rc.left));
        const uint32_t h = static_cast<uint32_t>(std::max<LONG>(0, rc.bottom - rc.top));
        return resize_swapchain(w, h);
    }
    if (pres == VK_ERROR_DEVICE_LOST) {
        return make_error(ErrorCode::DeviceLost, "vkQueuePresentKHR returned VK_ERROR_DEVICE_LOST");
    }
    if (pres == VK_ERROR_SURFACE_LOST_KHR) {
        return make_error(ErrorCode::SurfaceLost, "vkQueuePresentKHR returned VK_ERROR_SURFACE_LOST_KHR");
    }
    if (pres != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkQueuePresentKHR failed (VkResult {})", static_cast<int>(pres));
    }
    return {};
}

VoidResult VkDeviceContext::submit_one_shot(const std::function<void(VkCommandBuffer)>& record_fn) {
    if (!record_fn) {
        return make_error(ErrorCode::InvalidFormat, "submit_one_shot received an empty callback");
    }
    return m_impl->submit_immediate([&](VkCommandBuffer cmd) { record_fn(cmd); });
}

VoidResult VkDeviceContext::readback_texture_bgra8(TextureHandle handle, VkImageLayout current_layout,
                                                   std::vector<uint8_t>& out_bgra8, uint32_t& out_width,
                                                   uint32_t& out_height) {

    if (!handle.is_valid() || handle.index >= m_impl->textures.size()) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 received invalid texture handle");
    }
    const TextureSlot& slot = m_impl->textures[handle.index];
    if (!slot.alive || slot.generation != handle.generation || slot.image == VK_NULL_HANDLE || slot.width == 0 ||
        slot.height == 0) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 received stale/empty texture handle");
    }
    if (slot.samples != VK_SAMPLE_COUNT_1_BIT) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 requires a 1x sampled texture");
    }
    if ((slot.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 requires k_texture_usage_transfer_src");
    }

    bool needs_rgba_swizzle = false;
    switch (slot.format) {
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
        needs_rgba_swizzle = false;
        break;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
        needs_rgba_swizzle = true;
        break;
    default:
        return make_error(ErrorCode::InvalidFormat,
                          "readback_texture_bgra8 only supports 8-bit BGRA8/RGBA8 formats (got VkFormat {})",
                          static_cast<int>(slot.format));
    }

    VkPipelineStageFlags2 src_stage = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 src_access = 0;
    switch (current_layout) {
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        src_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        src_access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        src_stage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        src_access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        src_stage = VK_PIPELINE_STAGE_2_COPY_BIT;
        src_access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        src_stage = VK_PIPELINE_STAGE_2_COPY_BIT;
        src_access = VK_ACCESS_2_TRANSFER_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_GENERAL:
        src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        src_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        src_access = 0;
        break;
    default:
        return make_error(ErrorCode::InvalidFormat, "readback_texture_bgra8 does not support layout {}",
                          static_cast<int>(current_layout));
    }

    const uint64_t byte_size = static_cast<uint64_t>(slot.width) * static_cast<uint64_t>(slot.height) * 4ull;

    VkBufferCreateInfo stg_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    stg_info.size = byte_size;
    stg_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    VmaAllocationCreateInfo stg_alloc_info{};
    stg_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    stg_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer stg_buf = VK_NULL_HANDLE;
    VmaAllocation stg_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo stg_out{};
    if (vmaCreateBuffer(m_impl->allocator, &stg_info, &stg_alloc_info, &stg_buf, &stg_alloc, &stg_out) != VK_SUCCESS ||
        stg_out.pMappedData == nullptr) {
        if (stg_buf != VK_NULL_HANDLE) vmaDestroyBuffer(m_impl->allocator, stg_buf, stg_alloc);
        return make_error(ErrorCode::RhiError, "Failed to allocate/map readback staging buffer");
    }

    auto copy_res = m_impl->submit_immediate([&](VkCommandBuffer cmd) {
        if (current_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            cmd_transition_image(cmd, slot.image, VK_IMAGE_ASPECT_COLOR_BIT, current_layout,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src_stage, src_access,
                                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        }

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = { slot.width, slot.height, 1u };

        vkCmdCopyImageToBuffer(cmd, slot.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg_buf, 1, &region);

        if (current_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            cmd_transition_image(cmd, slot.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                 current_layout, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, src_stage,
                                 src_access);
        }
    });

    if (!copy_res) {
        vmaDestroyBuffer(m_impl->allocator, stg_buf, stg_alloc);
        return copy_res;
    }

    if (vmaInvalidateAllocation(m_impl->allocator, stg_alloc, 0, byte_size) != VK_SUCCESS) {
        vmaDestroyBuffer(m_impl->allocator, stg_buf, stg_alloc);
        return make_error(ErrorCode::RhiError, "vmaInvalidateAllocation failed during texture readback");
    }

    out_bgra8.resize(static_cast<size_t>(byte_size));
    std::memcpy(out_bgra8.data(), stg_out.pMappedData, static_cast<size_t>(byte_size));
    vmaDestroyBuffer(m_impl->allocator, stg_buf, stg_alloc);

    if (needs_rgba_swizzle) {
        for (size_t i = 0; i < out_bgra8.size(); i += 4u) {
            std::swap(out_bgra8[i + 0u], out_bgra8[i + 2u]);
        }
    }

    out_width = slot.width;
    out_height = slot.height;
    return {};
}

Result<BufferHandle> VkDeviceContext::create_buffer(const BufferDesc& desc, std::span<const std::byte> initial_data) {

    if (desc.size_bytes == 0) {
        return make_error(ErrorCode::InvalidFormat, "create_buffer size_bytes cannot be 0");
    }

    VkBufferCreateInfo buf_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    buf_info.size = desc.size_bytes;
    buf_info.usage = to_vk_buffer_usage(desc.usage);
    if (!initial_data.empty() && !desc.host_visible) {
        buf_info.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    if (desc.host_visible) {
        alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        alloc_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    }

    VkBuffer vk_buf = VK_NULL_HANDLE;
    VmaAllocation vma_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo vma_out{};
    VkResult res = vmaCreateBuffer(m_impl->allocator, &buf_info, &alloc_info, &vk_buf, &vma_alloc, &vma_out);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vmaCreateBuffer failed (VkResult {})", static_cast<int>(res));
    }

    if (!initial_data.empty()) {
        const size_t copy_bytes = std::min<size_t>(initial_data.size(), static_cast<size_t>(desc.size_bytes));
        if (desc.host_visible && vma_out.pMappedData != nullptr) {
            std::memcpy(vma_out.pMappedData, initial_data.data(), copy_bytes);
            vmaFlushAllocation(m_impl->allocator, vma_alloc, 0, copy_bytes);
        } else {
            // Reuse scratch staging buffer across uploads (trimmed after scene load)
            if (!m_impl->ensure_staging_capacity(copy_bytes)) {
                vmaDestroyBuffer(m_impl->allocator, vk_buf, vma_alloc);
                return make_error(ErrorCode::RhiError, "Failed to allocate staging buffer");
            }
            std::memcpy(m_impl->staging_mapped, initial_data.data(), copy_bytes);
            vmaFlushAllocation(m_impl->allocator, m_impl->staging_alloc, 0, copy_bytes);

            auto up_res = m_impl->submit_immediate([&](VkCommandBuffer cmd) {
                VkBufferCopy region{};
                region.size = copy_bytes;
                vkCmdCopyBuffer(cmd, m_impl->staging_buf, vk_buf, 1, &region);
            });
            if (!up_res) {
                vmaDestroyBuffer(m_impl->allocator, vk_buf, vma_alloc);
                return std::unexpected(up_res.error());
            }
        }
    }

    uint32_t idx = 0;
    for (; idx < m_impl->buffers.size(); ++idx) {
        if (!m_impl->buffers[idx].alive) break;
    }
    if (idx == m_impl->buffers.size()) {
        m_impl->buffers.push_back(BufferSlot{});
    }
    BufferSlot& slot = m_impl->buffers[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.buffer = vk_buf;
    slot.allocation = vma_alloc;
    slot.size_bytes = desc.size_bytes;
    slot.mapped_ptr = desc.host_visible ? vma_out.pMappedData : nullptr;
    return BufferHandle{ idx, slot.generation };
}

void VkDeviceContext::destroy_buffer(BufferHandle handle) {
    if (!handle.is_valid() || handle.index >= m_impl->buffers.size()) return;
    BufferSlot& slot = m_impl->buffers[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    vmaDestroyBuffer(m_impl->allocator, slot.buffer, slot.allocation);
    slot.buffer = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.mapped_ptr = nullptr;
    slot.alive = false;
}

Result<TextureHandle> VkDeviceContext::create_texture(const TextureDesc& desc,
                                                      std::span<const TextureSubresourceUpload> uploads) {

    const VkFormat vk_fmt = to_vk_format(desc.format);
    if (vk_fmt == VK_FORMAT_UNDEFINED) {
        return make_error(ErrorCode::InvalidFormat, "Unsupported TextureFormat in create_texture");
    }

    VkImageCreateInfo img_info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    if (desc.is_cubemap) {
        if (desc.array_layers != 6u) {
            return make_error(ErrorCode::InvalidFormat, "Cubemap create_texture requires array_layers == 6");
        }
        if (desc.width == 0u || desc.width != desc.height) {
            return make_error(ErrorCode::InvalidFormat,
                              "Cubemap create_texture requires non-zero square dimensions ({}x{})", desc.width,
                              desc.height);
        }
        img_info.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }
    img_info.format = vk_fmt;
    img_info.mipLevels = std::max(1u, desc.mip_levels);
    if (desc.is_3d) {
        if (desc.is_cubemap) {
            return make_error(ErrorCode::InvalidFormat, "3D texture cannot also be a cubemap");
        }
        img_info.imageType = VK_IMAGE_TYPE_3D;
        img_info.extent = { std::max(1u, desc.width), std::max(1u, desc.height), std::max(1u, desc.depth) };
        img_info.arrayLayers = 1u;
    } else {
        img_info.imageType = VK_IMAGE_TYPE_2D;
        img_info.extent = { std::max(1u, desc.width), std::max(1u, desc.height), 1u };
        img_info.arrayLayers = std::max(1u, desc.array_layers);
    }
    img_info.samples = to_vk_samples(desc.samples);
    img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    img_info.usage = to_vk_image_usage(desc.usage);
    if (!uploads.empty()) {
        img_info.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    VkImage vk_img = VK_NULL_HANDLE;
    VmaAllocation vma_alloc = VK_NULL_HANDLE;
    VkResult res = vmaCreateImage(m_impl->allocator, &img_info, &alloc_info, &vk_img, &vma_alloc, nullptr);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vmaCreateImage failed (VkResult {})", static_cast<int>(res));
    }

    const VkImageAspectFlags aspect =
        is_depth_format(desc.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;

    VkImageViewCreateInfo view_info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    view_info.image = vk_img;
    if (desc.is_cubemap) {
        view_info.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    } else if (desc.is_3d) {
        view_info.viewType = VK_IMAGE_VIEW_TYPE_3D;
    } else {
        view_info.viewType = (desc.array_layers > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
    view_info.format = vk_fmt;
    view_info.subresourceRange = { aspect, 0, img_info.mipLevels, 0, img_info.arrayLayers };

    VkImageView vk_view = VK_NULL_HANDLE;
    if (vkCreateImageView(m_impl->device, &view_info, nullptr, &vk_view) != VK_SUCCESS) {
        vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
        return make_error(ErrorCode::RhiError, "vkCreateImageView failed");
    }

    if (!uploads.empty()) {
        uint64_t total_bytes = 0;
        for (const auto& u : uploads) {
            total_bytes = (total_bytes + 15ull) & ~15ull; // 16-byte align each subresource for BC blocks
            total_bytes += u.data.size();
        }

        if (total_bytes > 0) {
            if (!m_impl->ensure_staging_capacity(total_bytes)) {
                vkDestroyImageView(m_impl->device, vk_view, nullptr);
                vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                return make_error(ErrorCode::RhiError, "Failed to allocate texture staging buffer");
            }

            std::vector<VkBufferImageCopy> copies;
            copies.reserve(uploads.size());
            uint64_t offset = 0;
            auto* dst_ptr = static_cast<std::byte*>(m_impl->staging_mapped);

            for (const auto& u : uploads) {
                offset = (offset + 15ull) & ~15ull;
                std::memcpy(dst_ptr + offset, u.data.data(), u.data.size());

                VkBufferImageCopy c{};
                c.bufferOffset = offset;
                c.imageSubresource.aspectMask = aspect;
                c.imageSubresource.mipLevel = u.mip_level;
                c.imageSubresource.baseArrayLayer = u.array_layer;
                c.imageSubresource.layerCount = 1;
                c.imageExtent = { std::max(1u, u.width), std::max(1u, u.height), 1u };
                copies.push_back(c);

                offset += u.data.size();
            }
            vmaFlushAllocation(m_impl->allocator, m_impl->staging_alloc, 0, total_bytes);

            auto up_res = m_impl->submit_immediate([&](VkCommandBuffer cmd) {
                cmd_transition_image(cmd, vk_img, aspect, VK_IMAGE_LAYOUT_UNDEFINED,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, 0,
                                     img_info.mipLevels, 0, img_info.arrayLayers);

                vkCmdCopyBufferToImage(cmd, m_impl->staging_buf, vk_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       static_cast<uint32_t>(copies.size()), copies.data());

                cmd_transition_image(cmd, vk_img, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, 0, img_info.mipLevels, 0,
                                     img_info.arrayLayers);
            });
            if (!up_res) {
                vkDestroyImageView(m_impl->device, vk_view, nullptr);
                vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                return std::unexpected(up_res.error());
            }
        }
    }

    uint32_t bindless_idx = k_invalid_bindless_index;
    if (desc.register_bindless && (desc.usage & k_texture_usage_sampled) != 0u && desc.samples == SampleCount::Count1) {
        if (desc.is_cubemap) {
            bindless_idx = m_impl->allocate_cubemap_index();
            if (bindless_idx == k_invalid_bindless_index) {
                vkDestroyImageView(m_impl->device, vk_view, nullptr);
                vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                return make_error(ErrorCode::RhiError, "Bindless cubemap descriptor array exhausted (max={})",
                                  m_impl->cubemap_capacity);
            }
        } else {
            bindless_idx = m_impl->allocate_bindless_index();
            if (bindless_idx == k_invalid_bindless_index) {
                vkDestroyImageView(m_impl->device, vk_view, nullptr);
                vmaDestroyImage(m_impl->allocator, vk_img, vma_alloc);
                return make_error(ErrorCode::RhiError, "Bindless texture descriptor array exhausted (max={})",
                                  k_max_bindless_textures);
            }
        }
        VkDescriptorImageInfo img_desc{};
        img_desc.imageView = vk_view;
        img_desc.imageLayout = is_depth_format(desc.format) ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL
                                                            : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_impl->bindless_set;
        write.dstBinding = desc.is_cubemap ? 3u : 1u;
        write.dstArrayElement = bindless_idx;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        write.pImageInfo = &img_desc;
        vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
    }

    uint32_t idx = 0;
    for (; idx < m_impl->textures.size(); ++idx) {
        if (!m_impl->textures[idx].alive) break;
    }
    if (idx == m_impl->textures.size()) {
        m_impl->textures.push_back(TextureSlot{});
    }
    TextureSlot& slot = m_impl->textures[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.is_cubemap = desc.is_cubemap;
    slot.image = vk_img;
    slot.view = vk_view;
    slot.allocation = vma_alloc;
    slot.format = vk_fmt;
    slot.usage = img_info.usage;
    slot.samples = img_info.samples;
    slot.width = img_info.extent.width;
    slot.height = img_info.extent.height;
    slot.mip_levels = img_info.mipLevels;
    slot.bindless_index = bindless_idx;
    return TextureHandle{ idx, slot.generation };
}

void VkDeviceContext::destroy_texture(TextureHandle handle) {
    if (!handle.is_valid() || handle.index >= m_impl->textures.size()) return;
    TextureSlot& slot = m_impl->textures[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    if (slot.bindless_index != k_invalid_bindless_index) {
        if (slot.is_cubemap) {
            m_impl->free_cubemap_indices.push_back(slot.bindless_index);
        } else {
            m_impl->free_bindless_indices.push_back(slot.bindless_index);
        }
        slot.bindless_index = k_invalid_bindless_index;
    }
    slot.is_cubemap = false;
    vkDestroyImageView(m_impl->device, slot.view, nullptr);
    vmaDestroyImage(m_impl->allocator, slot.image, slot.allocation);
    slot.view = VK_NULL_HANDLE;
    slot.image = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.alive = false;
}

Result<PipelineHandle> VkDeviceContext::create_graphics_pipeline(const GraphicsPipelineDesc& desc) {
    const bool has_color = (desc.color_format != TextureFormat::Unknown);
    if (desc.vertex_spirv.empty() || (has_color && desc.fragment_spirv.empty())) {
        return make_error(ErrorCode::InvalidFormat,
                          "create_graphics_pipeline requires non-empty VS (and FS when color target is set)");
    }

    auto make_shader_module = [&](std::span<const std::byte> spv) -> VkShaderModule {
        VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = spv.size();
        info.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        vkCreateShaderModule(m_impl->device, &info, nullptr, &mod);
        return mod;
    };

    VkShaderModule vs_mod = make_shader_module(desc.vertex_spirv);
    VkShaderModule fs_mod = desc.fragment_spirv.empty() ? VK_NULL_HANDLE : make_shader_module(desc.fragment_spirv);
    if (vs_mod == VK_NULL_HANDLE || (!desc.fragment_spirv.empty() && fs_mod == VK_NULL_HANDLE)) {
        if (vs_mod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, vs_mod, nullptr);
        if (fs_mod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, fs_mod, nullptr);
        return make_error(ErrorCode::RhiError, "vkCreateShaderModule failed");
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    uint32_t stage_count = 1u;
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "VSMain";
    if (fs_mod != VK_NULL_HANDLE) {
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs_mod;
        stages[1].pName = "PSMain";
        stage_count = 2u;
    }

    std::vector<VkVertexInputBindingDescription> vk_bindings;
    vk_bindings.reserve(desc.vertex_bindings.size());
    for (const auto& b : desc.vertex_bindings) {
        vk_bindings.push_back({ b.binding, b.stride, VK_VERTEX_INPUT_RATE_VERTEX });
    }

    std::vector<VkVertexInputAttributeDescription> vk_attrs;
    vk_attrs.reserve(desc.vertex_attributes.size());
    for (const auto& a : desc.vertex_attributes) {
        vk_attrs.push_back({ a.location, a.binding, to_vk_vertex_format(a.format), a.offset });
    }

    VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    vi.vertexBindingDescriptionCount = static_cast<uint32_t>(vk_bindings.size());
    vi.pVertexBindingDescriptions = vk_bindings.data();
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(vk_attrs.size());
    vi.pVertexAttributeDescriptions = vk_attrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = to_vk_cull_mode(desc.cull_mode);
    rs.frontFace = desc.front_face_ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = desc.depth_bias_enable ? VK_TRUE : VK_FALSE;
    rs.depthBiasConstantFactor = desc.depth_bias_constant;
    rs.depthBiasSlopeFactor = desc.depth_bias_slope;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = to_vk_samples(desc.samples);
    ms.alphaToCoverageEnable = desc.alpha_to_coverage ? VK_TRUE : VK_FALSE;

    VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    ds.depthTestEnable = desc.depth_test_enable ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = desc.depth_write_enable ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = to_vk_compare_op(desc.depth_compare);

    VkPipelineColorBlendAttachmentState cb_att{};
    cb_att.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (desc.blend_mode == BlendMode::AlphaBlend) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (desc.blend_mode == BlendMode::Additive) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (desc.blend_mode == BlendMode::PremultVolumetric) {
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
    }

    VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    cb.attachmentCount = has_color ? 1u : 0u;
    cb.pAttachments = has_color ? &cb_att : nullptr;

    VkDynamicState dyn_states[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkFormat color_vk_fmt = to_vk_format(desc.color_format);
    VkFormat depth_vk_fmt = to_vk_format(desc.depth_format);

    VkPipelineRenderingCreateInfo rend_info{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
    rend_info.colorAttachmentCount = (color_vk_fmt != VK_FORMAT_UNDEFINED) ? 1u : 0u;
    rend_info.pColorAttachmentFormats = (color_vk_fmt != VK_FORMAT_UNDEFINED) ? &color_vk_fmt : nullptr;
    rend_info.depthAttachmentFormat = depth_vk_fmt;

    VkGraphicsPipelineCreateInfo gp_info{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    gp_info.pNext = &rend_info;
    gp_info.stageCount = stage_count;
    gp_info.pStages = stages;
    gp_info.pVertexInputState = &vi;
    gp_info.pInputAssemblyState = &ia;
    gp_info.pViewportState = &vp;
    gp_info.pRasterizationState = &rs;
    gp_info.pMultisampleState = &ms;
    gp_info.pDepthStencilState = &ds;
    gp_info.pColorBlendState = &cb;
    gp_info.pDynamicState = &dyn;
    gp_info.layout = m_impl->shared_pipeline_layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult res = vkCreateGraphicsPipelines(m_impl->device, m_impl->pipeline_cache, 1, &gp_info, nullptr, &pipeline);

    vkDestroyShaderModule(m_impl->device, vs_mod, nullptr);
    if (fs_mod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, fs_mod, nullptr);

    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateGraphicsPipelines failed (VkResult {})", static_cast<int>(res));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->pipelines.size(); ++idx) {
        if (!m_impl->pipelines[idx].alive) break;
    }
    if (idx == m_impl->pipelines.size()) {
        m_impl->pipelines.push_back(PipelineSlot{});
    }
    PipelineSlot& slot = m_impl->pipelines[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.pipeline = pipeline;
    return PipelineHandle{ idx, slot.generation };
}

Result<PipelineHandle> VkDeviceContext::create_compute_pipeline(const ComputePipelineDesc& desc) {
    if (desc.compute_spirv.empty()) {
        return make_error(ErrorCode::InvalidFormat, "create_compute_pipeline requires non-empty SPIR-V");
    }

    VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    info.codeSize = desc.compute_spirv.size();
    info.pCode = reinterpret_cast<const uint32_t*>(desc.compute_spirv.data());
    VkShaderModule cs_mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_impl->device, &info, nullptr, &cs_mod) != VK_SUCCESS || cs_mod == VK_NULL_HANDLE) {
        return make_error(ErrorCode::RhiError, "vkCreateShaderModule (compute) failed");
    }

    VkComputePipelineCreateInfo cp_info{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_info.stage.module = cs_mod;
    cp_info.stage.pName = "CSMain";
    cp_info.layout = m_impl->shared_pipeline_layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult res =
        vkCreateComputePipelines(m_impl->device, m_impl->pipeline_cache, 1, &cp_info, nullptr, &pipeline);
    vkDestroyShaderModule(m_impl->device, cs_mod, nullptr);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateComputePipelines failed (VkResult {})", static_cast<int>(res));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->pipelines.size(); ++idx) {
        if (!m_impl->pipelines[idx].alive) break;
    }
    if (idx == m_impl->pipelines.size()) {
        m_impl->pipelines.push_back(PipelineSlot{});
    }
    PipelineSlot& slot = m_impl->pipelines[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.pipeline = pipeline;
    return PipelineHandle{ idx, slot.generation };
}

Result<PipelineHandle> VkDeviceContext::create_ray_tracing_pipeline(const RayTracingPipelineDesc& desc) {
    if (!m_impl || !m_impl->supports_ray_tracing || !vkCreateRayTracingPipelinesKHR) {
        return make_error(ErrorCode::RhiError, "VK_KHR_ray_tracing_pipeline not supported on this device");
    }
    if (desc.library_spirv.empty() || desc.stages.empty() || desc.groups.empty()) {
        return make_error(ErrorCode::InvalidFormat,
                          "create_ray_tracing_pipeline requires non-empty SPIR-V, stages, and groups");
    }

    VkShaderModuleCreateInfo mod_info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    mod_info.codeSize = desc.library_spirv.size();
    mod_info.pCode = reinterpret_cast<const uint32_t*>(desc.library_spirv.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_impl->device, &mod_info, nullptr, &mod) != VK_SUCCESS || mod == VK_NULL_HANDLE) {
        return make_error(ErrorCode::RhiError, "vkCreateShaderModule (ray tracing library) failed");
    }

    std::vector<std::string> entry_names;
    entry_names.reserve(desc.stages.size());
    std::vector<VkPipelineShaderStageCreateInfo> vk_stages;
    vk_stages.reserve(desc.stages.size());
    for (const auto& st : desc.stages) {
        entry_names.emplace_back(st.entry_name);
        VkPipelineShaderStageCreateInfo s{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        switch (st.kind) {
        case RtShaderStageKind::RayGen:
            s.stage = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
            break;
        case RtShaderStageKind::Miss:
            s.stage = VK_SHADER_STAGE_MISS_BIT_KHR;
            break;
        case RtShaderStageKind::ClosestHit:
            s.stage = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
            break;
        case RtShaderStageKind::AnyHit:
            s.stage = VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
            break;
        }
        s.module = mod;
        s.pName = entry_names.back().c_str();
        vk_stages.push_back(s);
    }

    std::vector<VkRayTracingShaderGroupCreateInfoKHR> vk_groups;
    vk_groups.reserve(desc.groups.size());
    for (const auto& g : desc.groups) {
        VkRayTracingShaderGroupCreateInfoKHR vg{ VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR };
        vg.type = (g.kind == RtShaderGroupKind::General) ? VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR
                                                         : VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
        vg.generalShader = (g.general_shader == UINT32_MAX) ? VK_SHADER_UNUSED_KHR : g.general_shader;
        vg.closestHitShader = (g.closest_hit_shader == UINT32_MAX) ? VK_SHADER_UNUSED_KHR : g.closest_hit_shader;
        vg.anyHitShader = (g.any_hit_shader == UINT32_MAX) ? VK_SHADER_UNUSED_KHR : g.any_hit_shader;
        vg.intersectionShader = VK_SHADER_UNUSED_KHR;
        vk_groups.push_back(vg);
    }

    VkRayTracingPipelineCreateInfoKHR rtp_info{ VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR };
    rtp_info.stageCount = static_cast<uint32_t>(vk_stages.size());
    rtp_info.pStages = vk_stages.data();
    rtp_info.groupCount = static_cast<uint32_t>(vk_groups.size());
    rtp_info.pGroups = vk_groups.data();
    rtp_info.maxPipelineRayRecursionDepth =
        std::min(desc.max_pipeline_ray_recursion_depth, m_impl->rt_pipeline_props.max_ray_recursion_depth);
    rtp_info.layout = m_impl->rt_pipeline_layout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult res = vkCreateRayTracingPipelinesKHR(m_impl->device, VK_NULL_HANDLE, m_impl->pipeline_cache, 1,
                                                        &rtp_info, nullptr, &pipeline);
    vkDestroyShaderModule(m_impl->device, mod, nullptr);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateRayTracingPipelinesKHR failed (VkResult {})",
                          static_cast<int>(res));
    }

    uint32_t idx = 0;
    for (; idx < m_impl->pipelines.size(); ++idx) {
        if (!m_impl->pipelines[idx].alive) break;
    }
    if (idx == m_impl->pipelines.size()) {
        m_impl->pipelines.push_back(PipelineSlot{});
    }
    PipelineSlot& slot = m_impl->pipelines[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.pipeline = pipeline;
    return PipelineHandle{ idx, slot.generation };
}

VoidResult VkDeviceContext::get_ray_tracing_shader_group_handles(PipelineHandle pipeline, uint32_t first_group,
                                                                 uint32_t group_count,
                                                                 std::span<std::byte> out_handles) const {
    if (!m_impl || !m_impl->supports_ray_tracing || !vkGetRayTracingShaderGroupHandlesKHR) {
        return make_error(ErrorCode::RhiError, "VK_KHR_ray_tracing_pipeline not supported on this device");
    }
    const VkPipeline vk_pipe = get_vk_pipeline(pipeline);
    if (vk_pipe == VK_NULL_HANDLE) {
        return make_error(ErrorCode::InvalidFormat, "Invalid ray tracing pipeline handle");
    }
    const VkResult res = vkGetRayTracingShaderGroupHandlesKHR(m_impl->device, vk_pipe, first_group, group_count,
                                                              out_handles.size(), out_handles.data());
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkGetRayTracingShaderGroupHandlesKHR failed (VkResult {})",
                          static_cast<int>(res));
    }
    return {};
}

void VkDeviceContext::destroy_pipeline(PipelineHandle handle) {
    if (!handle.is_valid() || handle.index >= m_impl->pipelines.size()) return;
    PipelineSlot& slot = m_impl->pipelines[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    vkDestroyPipeline(m_impl->device, slot.pipeline, nullptr);
    slot.pipeline = VK_NULL_HANDLE;
    slot.alive = false;
}

VkBuffer VkDeviceContext::get_vk_buffer(BufferHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->buffers.size()) return VK_NULL_HANDLE;
    const auto& s = m_impl->buffers[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.buffer : VK_NULL_HANDLE;
}

void* VkDeviceContext::get_buffer_mapped_ptr(BufferHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->buffers.size()) return nullptr;
    const auto& s = m_impl->buffers[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.mapped_ptr : nullptr;
}

VkTextureInfo VkDeviceContext::get_vk_texture(TextureHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->textures.size()) return {};
    const auto& s = m_impl->textures[handle.index];
    if (!s.alive || s.generation != handle.generation) return {};
    return VkTextureInfo{ s.image, s.view, s.format, s.width, s.height, s.mip_levels, s.bindless_index };
}

VkImageView VkDeviceContext::get_vk_texture_view(TextureHandle handle) const noexcept {
    return get_vk_texture(handle).view;
}

uint32_t VkDeviceContext::get_bindless_index(TextureHandle handle) const noexcept {
    return get_vk_texture(handle).bindless_index;
}

VkPipeline VkDeviceContext::get_vk_pipeline(PipelineHandle handle) const noexcept {
    if (!handle.is_valid() || handle.index >= m_impl->pipelines.size()) return VK_NULL_HANDLE;
    const auto& s = m_impl->pipelines[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.pipeline : VK_NULL_HANDLE;
}

VkPipelineLayout VkDeviceContext::shared_pipeline_layout() const noexcept {
    return m_impl->shared_pipeline_layout;
}
VkPipelineLayout VkDeviceContext::rt_pipeline_layout() const noexcept {
    return m_impl->rt_pipeline_layout;
}
VkDescriptorSet VkDeviceContext::bindless_descriptor_set() const noexcept {
    return m_impl->bindless_set;
}

void VkDeviceContext::bind_global_buffer(uint32_t binding, VkDescriptorType type, BufferHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    const VkBuffer buf = get_vk_buffer(handle);
    if (buf == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo buf_info{};
    buf_info.buffer = buf;
    buf_info.offset = 0;
    buf_info.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = binding;
    write.descriptorCount = 1;
    write.descriptorType = type;
    write.pBufferInfo = &buf_info;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

void VkDeviceContext::bind_global_storage_buffer(BufferHandle handle) {
    bind_global_buffer(2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_uniform_buffer(BufferHandle handle) {
    bind_global_buffer(4u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, handle);
}

void VkDeviceContext::bind_global_exposure_buffer(BufferHandle handle) {
    bind_global_buffer(5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_water_materials_buffer(BufferHandle handle) {
    bind_global_buffer(6u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_depth_msaa(TextureHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    const VkTextureInfo info = get_vk_texture(handle);
    if (info.view == VK_NULL_HANDLE) return;

    VkDescriptorImageInfo img_info{};
    img_info.imageView = info.view;
    img_info.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 7;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &img_info;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

VoidResult VkDeviceContext::set_texture_filter(TextureFilter filter) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) {
        return make_error(ErrorCode::RhiError, "VkDeviceContext not initialized for set_texture_filter");
    }

    VkSamplerCreateInfo s0{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    s0.magFilter = VK_FILTER_LINEAR;
    s0.minFilter = VK_FILTER_LINEAR;
    s0.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    s0.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    s0.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    s0.maxLod = VK_LOD_CLAMP_NONE;

    switch (filter) {
    case TextureFilter::Bilinear:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        s0.anisotropyEnable = VK_FALSE;
        s0.maxAnisotropy = 1.0f;
        break;
    case TextureFilter::Trilinear:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.anisotropyEnable = VK_FALSE;
        s0.maxAnisotropy = 1.0f;
        break;
    case TextureFilter::Aniso4x:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.anisotropyEnable = VK_TRUE;
        s0.maxAnisotropy = std::min(4.0f, m_impl->max_sampler_anisotropy);
        break;
    case TextureFilter::Aniso8x:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.anisotropyEnable = VK_TRUE;
        s0.maxAnisotropy = std::min(8.0f, m_impl->max_sampler_anisotropy);
        break;
    case TextureFilter::Aniso16x:
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.anisotropyEnable = VK_TRUE;
        s0.maxAnisotropy = std::min(16.0f, m_impl->max_sampler_anisotropy);
        break;
    }

    VkSampler new_sampler = VK_NULL_HANDLE;
    const VkResult res = vkCreateSampler(m_impl->device, &s0, nullptr, &new_sampler);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vkCreateSampler failed in set_texture_filter (VkResult {})",
                          static_cast<int>(res));
    }

    VkDescriptorImageInfo samp_info{};
    samp_info.sampler = new_sampler;
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 0;
    write.dstArrayElement = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    write.pImageInfo = &samp_info;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);

    if (m_impl->samplers[0] != VK_NULL_HANDLE) {
        vkDestroySampler(m_impl->device, m_impl->samplers[0], nullptr);
    }
    m_impl->samplers[0] = new_sampler;
    return {};
}

void VkDeviceContext::bind_global_lights_buffer(BufferHandle handle) {
    bind_global_buffer(8u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_cluster_buffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    const VkBuffer b_aabbs = get_vk_buffer(aabbs);
    const VkBuffer b_grid = get_vk_buffer(grid);
    const VkBuffer b_indices = get_vk_buffer(indices);
    if (b_aabbs == VK_NULL_HANDLE || b_grid == VK_NULL_HANDLE || b_indices == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo infos[3]{
        { b_aabbs, 0, VK_WHOLE_SIZE },
        { b_grid, 0, VK_WHOLE_SIZE },
        { b_indices, 0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_impl->bindless_set;
        writes[i].dstBinding = 9u + i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(m_impl->device, 3, writes, 0, nullptr);
}

void VkDeviceContext::bind_global_bone_matrices_buffer(BufferHandle handle) {
    bind_global_buffer(12u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_cubemap_probes_buffer(BufferHandle handle) {
    bind_global_buffer(22u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, handle);
}

void VkDeviceContext::bind_global_draw_data_buffers(BufferHandle world_draws, BufferHandle prop_draws) {
    bind_global_buffer(13u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, world_draws);
    bind_global_buffer(14u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, prop_draws);
}

void VkDeviceContext::bind_global_shadow_resources(BufferHandle slots_buf, TextureHandle atlas_tex) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    if (slots_buf.is_valid()) {
        bind_global_buffer(15u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, slots_buf);
    }
    if (atlas_tex.is_valid()) {
        const VkTextureInfo info = get_vk_texture(atlas_tex);
        if (info.view != VK_NULL_HANDLE) {
            VkDescriptorImageInfo img_info{};
            img_info.imageView = info.view;
            img_info.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

            VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            write.dstSet = m_impl->bindless_set;
            write.dstBinding = 16u;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            write.pImageInfo = &img_info;
            vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
        }
    }
}

void VkDeviceContext::bind_global_froxel_textures(TextureHandle scatter_a, TextureHandle scatter_b,
                                                  TextureHandle integrated) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;

    const VkImageView view_a = scatter_a.is_valid() ? get_vk_texture_view(scatter_a) : VK_NULL_HANDLE;
    const VkImageView view_b = scatter_b.is_valid() ? get_vk_texture_view(scatter_b) : VK_NULL_HANDLE;
    const VkImageView view_int = integrated.is_valid() ? get_vk_texture_view(integrated) : VK_NULL_HANDLE;

    VkDescriptorImageInfo rw_scatter_infos[2]{};
    VkDescriptorImageInfo sampled_scatter_infos[2]{};
    VkDescriptorImageInfo int_rw_info{};
    VkDescriptorImageInfo int_sampled_info{};
    VkWriteDescriptorSet writes[4]{};
    uint32_t write_count = 0;

    if (view_a != VK_NULL_HANDLE && view_b != VK_NULL_HANDLE) {
        rw_scatter_infos[0] = { VK_NULL_HANDLE, view_a, VK_IMAGE_LAYOUT_GENERAL };
        rw_scatter_infos[1] = { VK_NULL_HANDLE, view_b, VK_IMAGE_LAYOUT_GENERAL };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 17u;
        writes[write_count].dstArrayElement = 0u;
        writes[write_count].descriptorCount = 2u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[write_count].pImageInfo = rw_scatter_infos;
        ++write_count;

        sampled_scatter_infos[0] = { VK_NULL_HANDLE, view_a, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        sampled_scatter_infos[1] = { VK_NULL_HANDLE, view_b, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 20u;
        writes[write_count].dstArrayElement = 0u;
        writes[write_count].descriptorCount = 2u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[write_count].pImageInfo = sampled_scatter_infos;
        ++write_count;
    }

    if (view_int != VK_NULL_HANDLE) {
        int_rw_info = { VK_NULL_HANDLE, view_int, VK_IMAGE_LAYOUT_GENERAL };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 18u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[write_count].pImageInfo = &int_rw_info;
        ++write_count;

        int_sampled_info = { VK_NULL_HANDLE, view_int, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 19u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[write_count].pImageInfo = &int_sampled_info;
        ++write_count;
    }

    if (write_count > 0) {
        vkUpdateDescriptorSets(m_impl->device, write_count, writes, 0, nullptr);
    }
}

void VkDeviceContext::bind_global_rw_texture_2d(uint32_t slot, TextureHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    if (slot >= 8u || !handle.is_valid()) return;
    const VkImageView view = get_vk_texture_view(handle);
    if (view == VK_NULL_HANDLE) return;

    VkDescriptorImageInfo info{};
    info.imageView = view;
    info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 21u;
    write.dstArrayElement = slot;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(m_impl->device, 1u, &write, 0, nullptr);
}

void VkDeviceContext::bind_global_rw_texture_2d_float(uint32_t slot, TextureHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindless_set == VK_NULL_HANDLE) return;
    if (slot >= 4u || !handle.is_valid()) return;
    const VkImageView view = get_vk_texture_view(handle);
    if (view == VK_NULL_HANDLE) return;

    VkDescriptorImageInfo info{};
    info.imageView = view;
    info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 23u;
    write.dstArrayElement = slot;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(m_impl->device, 1u, &write, 0, nullptr);
}

Result<AccelerationStructureHandle>
VkDeviceContext::create_acceleration_structure(VkAccelerationStructureTypeKHR type, uint64_t size_bytes,
                                               std::string_view /*debug_name*/) {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) ||
        !vkCreateAccelerationStructureKHR || !vkGetAccelerationStructureDeviceAddressKHR) {
        return make_error(ErrorCode::RhiError, "Ray query / acceleration structures not supported on this device");
    }
    if (size_bytes == 0u) {
        return make_error(ErrorCode::InvalidFormat, "Acceleration structure size_bytes cannot be 0");
    }

    VkBufferCreateInfo buf_info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    buf_info.size = size_bytes;
    buf_info.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    VkBuffer vk_buf = VK_NULL_HANDLE;
    VmaAllocation vma_alloc = VK_NULL_HANDLE;
    VkResult res = vmaCreateBuffer(m_impl->allocator, &buf_info, &alloc_info, &vk_buf, &vma_alloc, nullptr);
    if (res != VK_SUCCESS) {
        return make_error(ErrorCode::RhiError, "vmaCreateBuffer for AS failed (VkResult {})", static_cast<int>(res));
    }

    VkAccelerationStructureCreateInfoKHR as_info{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
    as_info.buffer = vk_buf;
    as_info.offset = 0;
    as_info.size = size_bytes;
    as_info.type = type;

    VkAccelerationStructureKHR vk_as = VK_NULL_HANDLE;
    res = vkCreateAccelerationStructureKHR(m_impl->device, &as_info, nullptr, &vk_as);
    if (res != VK_SUCCESS) {
        vmaDestroyBuffer(m_impl->allocator, vk_buf, vma_alloc);
        return make_error(ErrorCode::RhiError, "vkCreateAccelerationStructureKHR failed (VkResult {})",
                          static_cast<int>(res));
    }

    VkAccelerationStructureDeviceAddressInfoKHR addr_info{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR
    };
    addr_info.accelerationStructure = vk_as;
    const VkDeviceAddress addr = vkGetAccelerationStructureDeviceAddressKHR(m_impl->device, &addr_info);

    uint32_t idx = 0;
    for (; idx < m_impl->accel_structs.size(); ++idx) {
        if (!m_impl->accel_structs[idx].alive) break;
    }
    if (idx == m_impl->accel_structs.size()) {
        m_impl->accel_structs.push_back(AccelerationStructureSlot{});
    }
    AccelerationStructureSlot& slot = m_impl->accel_structs[idx];
    slot.generation += 1u;
    slot.alive = true;
    slot.accel = vk_as;
    slot.buffer = vk_buf;
    slot.allocation = vma_alloc;
    slot.device_address = addr;
    slot.size_bytes = size_bytes;
    return AccelerationStructureHandle{ idx, slot.generation };
}

void VkDeviceContext::destroy_acceleration_structure(AccelerationStructureHandle handle) {
    if (!m_impl || !handle.is_valid() || handle.index >= m_impl->accel_structs.size()) return;
    AccelerationStructureSlot& slot = m_impl->accel_structs[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    if (slot.accel != VK_NULL_HANDLE && vkDestroyAccelerationStructureKHR) {
        vkDestroyAccelerationStructureKHR(m_impl->device, slot.accel, nullptr);
    }
    if (slot.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(m_impl->allocator, slot.buffer, slot.allocation);
    }
    slot.accel = VK_NULL_HANDLE;
    slot.buffer = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.device_address = 0;
    slot.size_bytes = 0;
    slot.alive = false;
}

VkDeviceAddress VkDeviceContext::get_buffer_device_address(BufferHandle handle) const noexcept {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) || m_impl->device == VK_NULL_HANDLE)
        return 0;
    const VkBuffer buf = get_vk_buffer(handle);
    if (buf == VK_NULL_HANDLE) return 0;
    VkBufferDeviceAddressInfo info{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
    info.buffer = buf;
    return vkGetBufferDeviceAddress(m_impl->device, &info);
}

VkAccelerationStructureKHR
VkDeviceContext::get_vk_acceleration_structure(AccelerationStructureHandle handle) const noexcept {
    if (!m_impl || !handle.is_valid() || handle.index >= m_impl->accel_structs.size()) return VK_NULL_HANDLE;
    const AccelerationStructureSlot& slot = m_impl->accel_structs[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return VK_NULL_HANDLE;
    return slot.accel;
}

VkDeviceAddress VkDeviceContext::get_as_device_address(AccelerationStructureHandle handle) const noexcept {
    if (!m_impl || !handle.is_valid() || handle.index >= m_impl->accel_structs.size()) return 0;
    const AccelerationStructureSlot& slot = m_impl->accel_structs[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return 0;
    return slot.device_address;
}

void VkDeviceContext::bind_global_tlas(uint32_t slot, AccelerationStructureHandle handle) {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) || m_impl->device == VK_NULL_HANDLE ||
        m_impl->bindless_set == VK_NULL_HANDLE) {
        return;
    }
    if (slot >= k_rt_tlas_slots) return;
    const VkAccelerationStructureKHR vk_as = get_vk_acceleration_structure(handle);
    if (vk_as == VK_NULL_HANDLE) return;

    VkWriteDescriptorSetAccelerationStructureKHR as_write{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
    };
    as_write.accelerationStructureCount = 1;
    as_write.pAccelerationStructures = &vk_as;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.pNext = &as_write;
    write.dstSet = m_impl->bindless_set;
    write.dstBinding = 24u;
    write.dstArrayElement = slot;
    write.descriptorCount = 1u;
    write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    vkUpdateDescriptorSets(m_impl->device, 1u, &write, 0, nullptr);
}

void VkDeviceContext::bind_global_rt_skin_buffers(BufferHandle src_skinned_vb,
                                                  std::span<const BufferHandle, k_rt_ring_slots> dst_pos_buffers) {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) || m_impl->device == VK_NULL_HANDLE ||
        m_impl->bindless_set == VK_NULL_HANDLE) {
        return;
    }
    VkDescriptorBufferInfo src_info{};
    std::array<VkDescriptorBufferInfo, k_rt_ring_slots> dst_infos{};
    VkWriteDescriptorSet writes[2]{};
    uint32_t write_count = 0;

    if (const VkBuffer src_buf = get_vk_buffer(src_skinned_vb); src_buf != VK_NULL_HANDLE) {
        src_info.buffer = src_buf;
        src_info.offset = 0;
        src_info.range = VK_WHOLE_SIZE;
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 25u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = &src_info;
        ++write_count;
    }

    bool all_dst_valid = true;
    for (uint32_t i = 0; i < k_rt_ring_slots; ++i) {
        const VkBuffer b = get_vk_buffer(dst_pos_buffers[i]);
        if (b == VK_NULL_HANDLE) {
            all_dst_valid = false;
            break;
        }
        dst_infos[i] = { b, 0, VK_WHOLE_SIZE };
    }
    if (all_dst_valid) {
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 26u;
        writes[write_count].dstArrayElement = 0u;
        writes[write_count].descriptorCount = k_rt_ring_slots;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = dst_infos.data();
        ++write_count;
    }

    if (write_count > 0) {
        vkUpdateDescriptorSets(m_impl->device, write_count, writes, 0, nullptr);
    }
}

void VkDeviceContext::bind_global_rt_scene_buffers(BufferHandle instances_buf, BufferHandle geoms_buf,
                                                   std::span<const BufferHandle, k_rt_geo_buffer_count> geo_buffers) {
    if (!m_impl || (!m_impl->supports_ray_query && !m_impl->supports_ray_tracing) || m_impl->device == VK_NULL_HANDLE ||
        m_impl->bindless_set == VK_NULL_HANDLE) {
        return;
    }

    VkDescriptorBufferInfo inst_info{};
    VkDescriptorBufferInfo geom_info{};
    std::array<VkDescriptorBufferInfo, k_rt_geo_buffer_count> geo_infos{};
    VkWriteDescriptorSet writes[3]{};
    uint32_t write_count = 0;

    VkBuffer fallback_buf = get_vk_buffer(instances_buf);
    if (fallback_buf == VK_NULL_HANDLE) fallback_buf = get_vk_buffer(geoms_buf);
    for (uint32_t i = 0; i < k_rt_geo_buffer_count && fallback_buf == VK_NULL_HANDLE; ++i) {
        fallback_buf = get_vk_buffer(geo_buffers[i]);
    }

    if (const VkBuffer b = get_vk_buffer(instances_buf); b != VK_NULL_HANDLE) {
        inst_info = { b, 0, VK_WHOLE_SIZE };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 27u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = &inst_info;
        ++write_count;
    }
    if (const VkBuffer b = get_vk_buffer(geoms_buf); b != VK_NULL_HANDLE) {
        geom_info = { b, 0, VK_WHOLE_SIZE };
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 28u;
        writes[write_count].descriptorCount = 1u;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = &geom_info;
        ++write_count;
    }
    if (fallback_buf != VK_NULL_HANDLE) {
        for (uint32_t i = 0; i < k_rt_geo_buffer_count; ++i) {
            const VkBuffer b = get_vk_buffer(geo_buffers[i]);
            geo_infos[i] = { (b != VK_NULL_HANDLE) ? b : fallback_buf, 0, VK_WHOLE_SIZE };
        }
        writes[write_count].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[write_count].dstSet = m_impl->bindless_set;
        writes[write_count].dstBinding = 29u;
        writes[write_count].dstArrayElement = 0u;
        writes[write_count].descriptorCount = k_rt_geo_buffer_count;
        writes[write_count].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[write_count].pBufferInfo = geo_infos.data();
        ++write_count;
    }

    if (write_count > 0) {
        vkUpdateDescriptorSets(m_impl->device, write_count, writes, 0, nullptr);
    }
}

SampleCount VkDeviceContext::clamp_supported_msaa(SampleCount requested, TextureFormat color_fmt) const noexcept {
    if (!m_impl || m_impl->physical_device == VK_NULL_HANDLE || requested == SampleCount::Count1) {
        return SampleCount::Count1;
    }
    const VkFormat vk_color = to_vk_format(color_fmt);
    if (vk_color == VK_FORMAT_UNDEFINED) return SampleCount::Count1;

    VkImageFormatProperties color_props{};
    VkImageFormatProperties depth_props{};
    if (vkGetPhysicalDeviceImageFormatProperties(m_impl->physical_device, vk_color, VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0,
                                                 &color_props) != VK_SUCCESS) {
        return SampleCount::Count1;
    }
    if (vkGetPhysicalDeviceImageFormatProperties(m_impl->physical_device, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D,
                                                 VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                                 0, &depth_props) != VK_SUCCESS) {
        return SampleCount::Count1;
    }
    const VkSampleCountFlags supported =
        m_impl->framebuffer_sample_counts & color_props.sampleCounts & depth_props.sampleCounts;

    if (requested == SampleCount::Count4) {
        if ((supported & VK_SAMPLE_COUNT_4_BIT) != 0u) return SampleCount::Count4;
        if ((supported & VK_SAMPLE_COUNT_2_BIT) != 0u) return SampleCount::Count2;
        return SampleCount::Count1;
    }
    if (requested == SampleCount::Count2) {
        if ((supported & VK_SAMPLE_COUNT_2_BIT) != 0u) return SampleCount::Count2;
        return SampleCount::Count1;
    }
    return SampleCount::Count1;
}

bool VkDeviceContext::supports_sampled_depth(SampleCount samples) const noexcept {
    return m_impl && ((m_impl->sampled_depth_sample_counts & to_vk_samples(samples)) != 0u);
}

bool VkDeviceContext::supports_sampled_msaa_depth() const noexcept {
    return supports_sampled_depth(SampleCount::Count4);
}

bool VkDeviceContext::supports_demote_to_helper_invocation() const noexcept {
    return m_impl && m_impl->supports_demote_to_helper_invocation;
}

bool VkDeviceContext::supports_multi_draw_indirect() const noexcept {
    return m_impl && m_impl->supports_multi_draw_indirect;
}

bool VkDeviceContext::supports_ray_query() const noexcept {
    return m_impl && m_impl->supports_ray_query;
}

bool VkDeviceContext::supports_ray_tracing() const noexcept {
    return m_impl && m_impl->supports_ray_tracing;
}

RtPipelineProperties VkDeviceContext::rt_pipeline_properties() const noexcept {
    return m_impl ? m_impl->rt_pipeline_props : RtPipelineProperties{};
}

uint32_t VkDeviceContext::min_as_scratch_alignment() const noexcept {
    return m_impl ? m_impl->min_as_scratch_alignment : 256u;
}

VkFormat VkDeviceContext::swapchain_vk_format() const noexcept {
    return m_impl->swapchain_vk_format;
}
TextureFormat VkDeviceContext::swapchain_format() const noexcept {
    return m_impl->swapchain_format;
}
uint32_t VkDeviceContext::swapchain_width() const noexcept {
    return m_impl->swapchain_extent.width;
}
uint32_t VkDeviceContext::swapchain_height() const noexcept {
    return m_impl->swapchain_extent.height;
}

bool VkDeviceContext::supports_format_as_hdr_color_target(TextureFormat format) const noexcept {
    if (!m_impl || m_impl->physical_device == VK_NULL_HANDLE) return false;
    const VkFormat vk_fmt = to_vk_format(format);
    if (vk_fmt == VK_FORMAT_UNDEFINED) return false;
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(m_impl->physical_device, vk_fmt, &props);
    constexpr VkFormatFeatureFlags k_required =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (props.optimalTilingFeatures & k_required) == k_required;
}

bool VkDeviceContext::supports_format_as_storage_image(TextureFormat format) const noexcept {
    if (!m_impl || m_impl->physical_device == VK_NULL_HANDLE || !m_impl->supports_storage_image_write_without_format) {
        return false;
    }
    const VkFormat vk_fmt = to_vk_format(format);
    if (vk_fmt == VK_FORMAT_UNDEFINED) return false;
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(m_impl->physical_device, vk_fmt, &props);
    constexpr VkFormatFeatureFlags k_required =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (props.optimalTilingFeatures & k_required) == k_required;
}

VkDevice VkDeviceContext::raw_device() const noexcept {
    return m_impl ? m_impl->device : VK_NULL_HANDLE;
}

float VkDeviceContext::timestamp_period_ns() const noexcept {
    if (!m_impl || m_impl->timestamp_valid_bits == 0u) return 0.0f;
    return m_impl->timestamp_period_ns;
}

uint32_t VkDeviceContext::timestamp_valid_bits() const noexcept {
    return m_impl ? m_impl->timestamp_valid_bits : 0u;
}

void VkDeviceContext::trim_upload_staging() {
    if (m_impl) {
        m_impl->release_staging();
    }
}

void VkDeviceContext::cmd_transition_image(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                                           VkImageLayout old_layout, VkImageLayout new_layout,
                                           VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                           VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                                           uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
                                           uint32_t layer_count) noexcept {

    VkImageMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.image = image;
    barrier.subresourceRange = { aspect, base_mip, mip_count, base_layer, layer_count };

    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void VkDeviceContext::cmd_set_negative_y_viewport_and_scissor(VkCommandBuffer cmd, uint32_t width,
                                                              uint32_t height) noexcept {

    VkViewport vp{};
    vp.x = 0.0f;
    vp.y = static_cast<float>(height);
    vp.width = static_cast<float>(width);
    vp.height = -static_cast<float>(height);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &vp);

    VkRect2D sc{};
    sc.offset = { 0, 0 };
    sc.extent = { width, height };
    vkCmdSetScissor(cmd, 0, 1, &sc);
}

} // namespace slw::rhi::vk
