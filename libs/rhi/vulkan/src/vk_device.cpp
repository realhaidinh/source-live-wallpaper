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

constexpr const char* kValidationLayerName = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR VkBool32 VKAPI_CALL DebugMessengerCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void*) {
    const char* msg = (data && data->pMessage) ? data->pMessage : "<null>";
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        log::Error("[Vulkan] {}", msg);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        log::Warn("[Vulkan] {}", msg);
    } else {
        log::Debug("[Vulkan] {}", msg);
    }
    return VK_FALSE;
}

bool HasLayer(std::span<const VkLayerProperties> layers, const char* name) noexcept {
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) return true;
    }
    return false;
}

bool HasExtension(std::span<const VkExtensionProperties> exts, const char* name) noexcept {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

VkSampleCountFlagBits ToVkSamples(SampleCount s) noexcept {
    return (s == SampleCount::Count4) ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
}

VkCullModeFlags ToVkCullMode(CullMode c) noexcept {
    switch (c) {
    case CullMode::None:  return VK_CULL_MODE_NONE;
    case CullMode::Back:  return VK_CULL_MODE_BACK_BIT;
    case CullMode::Front: return VK_CULL_MODE_FRONT_BIT;
    }
    return VK_CULL_MODE_BACK_BIT;
}

VkCompareOp ToVkCompareOp(DepthCompare c) noexcept {
    switch (c) {
    case DepthCompare::Always:    return VK_COMPARE_OP_ALWAYS;
    case DepthCompare::Less:      return VK_COMPARE_OP_LESS;
    case DepthCompare::LessEqual: return VK_COMPARE_OP_LESS_OR_EQUAL;
    }
    return VK_COMPARE_OP_LESS_OR_EQUAL;
}

VkFormat ToVkVertexFormat(VertexFormat f) noexcept {
    switch (f) {
    case VertexFormat::Float1: return VK_FORMAT_R32_SFLOAT;
    case VertexFormat::Float2: return VK_FORMAT_R32G32_SFLOAT;
    case VertexFormat::Float3: return VK_FORMAT_R32G32B32_SFLOAT;
    case VertexFormat::Float4: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case VertexFormat::Uint4:  return VK_FORMAT_R32G32B32A32_UINT;
    }
    return VK_FORMAT_R32G32B32_SFLOAT;
}

VkBufferUsageFlags ToVkBufferUsage(uint32_t usage) noexcept {
    VkBufferUsageFlags flags = 0;
    if (usage & kBufferUsageVertex)      flags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (usage & kBufferUsageIndex)       flags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    if (usage & kBufferUsageUniform)     flags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (usage & kBufferUsageStorage)     flags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (usage & kBufferUsageTransferSrc) flags |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (usage & kBufferUsageTransferDst) flags |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    return flags;
}

VkImageUsageFlags ToVkImageUsage(uint32_t usage) noexcept {
    VkImageUsageFlags flags = 0;
    if (usage & kTextureUsageSampled)         flags |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (usage & kTextureUsageColorAttachment) flags |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (usage & kTextureUsageDepthAttachment) flags |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (usage & kTextureUsageTransferDst)     flags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (usage & kTextureUsageTransferSrc)     flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    return flags;
}

bool IsDepthFormat(TextureFormat fmt) noexcept {
    return fmt == TextureFormat::D32Float;
}

struct BufferSlot {
    uint32_t generation = 0;
    bool alive = false;
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    uint64_t sizeBytes = 0;
};

struct TextureSlot {
    uint32_t generation = 0;
    bool alive = false;
    bool isCubemap = false;
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags usage = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 1;
    uint32_t bindlessIndex = kInvalidBindlessIndex;
};

struct PipelineSlot {
    uint32_t generation = 0;
    bool alive = false;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

struct FrameSync {
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence inFlightFence = VK_NULL_HANDLE;
    bool fencePending = true; // Created signaled
};

} // namespace

VkFormat ToVkFormat(TextureFormat fmt) noexcept {
    switch (fmt) {
    case TextureFormat::Unknown:      return VK_FORMAT_UNDEFINED;
    case TextureFormat::Rgba8Unorm:   return VK_FORMAT_R8G8B8A8_UNORM;
    case TextureFormat::Rgba8Srgb:    return VK_FORMAT_R8G8B8A8_SRGB;
    case TextureFormat::Bgra8Unorm:   return VK_FORMAT_B8G8R8A8_UNORM;
    case TextureFormat::Bgra8Srgb:    return VK_FORMAT_B8G8R8A8_SRGB;
    case TextureFormat::Rg8Snorm:       return VK_FORMAT_R8G8_SNORM;
    case TextureFormat::B10G11R11Float: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case TextureFormat::Rgba16Float:    return VK_FORMAT_R16G16B16A16_SFLOAT;
    case TextureFormat::Bc1RgbUnorm:  return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    case TextureFormat::Bc1RgbSrgb:   return VK_FORMAT_BC1_RGB_SRGB_BLOCK;
    case TextureFormat::Bc1RgbaUnorm: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case TextureFormat::Bc1RgbaSrgb:  return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case TextureFormat::Bc2Unorm:     return VK_FORMAT_BC2_UNORM_BLOCK;
    case TextureFormat::Bc2Srgb:      return VK_FORMAT_BC2_SRGB_BLOCK;
    case TextureFormat::Bc3Unorm:     return VK_FORMAT_BC3_UNORM_BLOCK;
    case TextureFormat::Bc3Srgb:      return VK_FORMAT_BC3_SRGB_BLOCK;
    case TextureFormat::Bc4Unorm:     return VK_FORMAT_BC4_UNORM_BLOCK;
    case TextureFormat::Bc5Unorm:     return VK_FORMAT_BC5_UNORM_BLOCK;
    case TextureFormat::D32Float:     return VK_FORMAT_D32_SFLOAT;
    }
    return VK_FORMAT_UNDEFINED;
}

VoidResult ProbeVulkanLoader() {
    const VkResult res = volkInitialize();
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "volkInitialize failed with VkResult {}", static_cast<int>(res));
    }
    return {};
}

Result<std::vector<std::byte>> LoadSpirvFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return MakeError(ErrorCode::IoError, "Unable to open SPIR-V file: {}", path.string());
    }
    const std::streamoff sizeOff = ifs.tellg();
    if (sizeOff <= 0 || (sizeOff % 4) != 0) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid SPIR-V file size ({}) for {}", sizeOff, path.string());
    }
    std::vector<std::byte> bytes(static_cast<size_t>(sizeOff));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(bytes.data()), sizeOff);
    if (!ifs) {
        return MakeError(ErrorCode::IoError, "Failed to read SPIR-V file: {}", path.string());
    }
    return bytes;
}

struct VkDeviceContext::Impl {
    HWND hwnd = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    float timestampPeriodNs = 0.0f;
    uint32_t timestampValidBits = 0;
    bool supportsSampledMsaaDepth = false;
    bool supportsDemoteToHelperInvocation = false;
    bool preferMailboxPresent = false;
    uint32_t graphicsQueueFamily = UINT32_MAX;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    std::filesystem::path pipelineCachePath;

    // Swapchain
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapchainVkFormat = VK_FORMAT_B8G8R8A8_SRGB;
    TextureFormat swapchainFormat = TextureFormat::Bgra8Srgb;
    VkExtent2D swapchainExtent{ 0, 0 };
    std::vector<VkImage> swapchainImages;
    std::vector<VkImageView> swapchainViews;
    std::vector<VkSemaphore> renderFinishedSemaphores; // Per swapchain image index!

    // Per-frame sync
    std::array<FrameSync, kFramesInFlight> frames{};
    uint32_t currentFrameSlot = 0;

    // Immediate upload pool + reusable staging buffer (trimmed after scene load)
    VkCommandPool uploadCmdPool = VK_NULL_HANDLE;
    VkFence uploadFence = VK_NULL_HANDLE;
    VkBuffer stagingBuf = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = VK_NULL_HANDLE;
    void* stagingMapped = nullptr;
    uint64_t stagingSizeBytes = 0;

    void ReleaseStaging() noexcept {
        if (allocator != VK_NULL_HANDLE && stagingBuf != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator, stagingBuf, stagingAlloc);
        }
        stagingBuf = VK_NULL_HANDLE;
        stagingAlloc = VK_NULL_HANDLE;
        stagingMapped = nullptr;
        stagingSizeBytes = 0;
    }

    bool EnsureStagingCapacity(uint64_t minBytes) {
        if (stagingBuf != VK_NULL_HANDLE && stagingSizeBytes >= minBytes && stagingMapped != nullptr) {
            return true;
        }
        ReleaseStaging();
        const uint64_t allocBytes = std::max<uint64_t>(minBytes, 4ull * 1024ull * 1024ull);
        VkBufferCreateInfo stgInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        stgInfo.size = allocBytes;
        stgInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

        VmaAllocationCreateInfo stgAllocInfo{};
        stgAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        stgAllocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                             VMA_ALLOCATION_CREATE_MAPPED_BIT;

        VmaAllocationInfo stgOut{};
        if (vmaCreateBuffer(allocator, &stgInfo, &stgAllocInfo, &stagingBuf, &stagingAlloc, &stgOut) != VK_SUCCESS ||
            stgOut.pMappedData == nullptr) {
            ReleaseStaging();
            return false;
        }
        stagingMapped = stgOut.pMappedData;
        stagingSizeBytes = allocBytes;
        return true;
    }

    // Bindless descriptor set (Set 0) + shared pipeline layout
    VkDescriptorSetLayout bindlessSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool bindlessPool = VK_NULL_HANDLE;
    VkDescriptorSet bindlessSet = VK_NULL_HANDLE;
    VkPipelineLayout sharedPipelineLayout = VK_NULL_HANDLE;
    std::array<VkSampler, 3> samplers{};
    std::vector<uint32_t> freeBindlessIndices;
    uint32_t nextBindlessIndex = 0;
    std::vector<uint32_t> freeCubemapIndices;
    uint32_t nextCubemapIndex = 0;

    // Resource pools
    std::vector<BufferSlot> buffers;
    std::vector<TextureSlot> textures;
    std::vector<PipelineSlot> pipelines;

    VoidResult CreateSwapchain(uint32_t reqW, uint32_t reqH) {
        VkSurfaceCapabilitiesKHR caps{};
        if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, &caps) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed");
        }

        VkExtent2D extent{};
        if (caps.currentExtent.width != UINT32_MAX) {
            extent = caps.currentExtent;
        } else {
            extent.width = std::clamp(reqW, caps.minImageExtent.width, caps.maxImageExtent.width);
            extent.height = std::clamp(reqH, caps.minImageExtent.height, caps.maxImageExtent.height);
        }

        if (extent.width == 0 || extent.height == 0) {
            swapchainExtent = { 0, 0 };
            return {};
        }

        uint32_t fmtCount = 0;
        VkResult fmtRes = vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &fmtCount, nullptr);
        if (fmtRes != VK_SUCCESS || fmtCount == 0) {
            return MakeError(
                fmtRes == VK_ERROR_DEVICE_LOST ? ErrorCode::DeviceLost :
                fmtRes == VK_ERROR_SURFACE_LOST_KHR ? ErrorCode::SurfaceLost : ErrorCode::RhiError,
                "vkGetPhysicalDeviceSurfaceFormatsKHR returned no formats (VkResult {}, count={})",
                static_cast<int>(fmtRes), fmtCount);
        }
        std::vector<VkSurfaceFormatKHR> formats(fmtCount);
        fmtRes = vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &fmtCount, formats.data());
        if (fmtRes != VK_SUCCESS || formats.empty()) {
            return MakeError(
                fmtRes == VK_ERROR_DEVICE_LOST ? ErrorCode::DeviceLost :
                fmtRes == VK_ERROR_SURFACE_LOST_KHR ? ErrorCode::SurfaceLost : ErrorCode::RhiError,
                "vkGetPhysicalDeviceSurfaceFormatsKHR failed (VkResult {})", static_cast<int>(fmtRes));
        }

        VkSurfaceFormatKHR chosenFmt = formats[0];
        for (const auto& f : formats) {
            if (f.format == VK_FORMAT_B8G8R8A8_SRGB && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosenFmt = f;
                break;
            }
        }

        uint32_t imageCount = caps.minImageCount;

        VkSwapchainCreateInfoKHR scInfo{ VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
        scInfo.surface = surface;
        scInfo.minImageCount = imageCount;
        scInfo.imageFormat = chosenFmt.format;
        scInfo.imageColorSpace = chosenFmt.colorSpace;
        scInfo.imageExtent = extent;
        scInfo.imageArrayLayers = 1;
        scInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        scInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        scInfo.preTransform = caps.currentTransform;
        scInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR; // VSync fallback, low power for wallpaper
        if (preferMailboxPresent) {
            uint32_t modeCount = 0;
            if (vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &modeCount, nullptr) == VK_SUCCESS &&
                modeCount > 0) {
                std::vector<VkPresentModeKHR> modes(modeCount);
                if (vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &modeCount, modes.data()) == VK_SUCCESS) {
                    for (VkPresentModeKHR m : modes) {
                        if (m == VK_PRESENT_MODE_MAILBOX_KHR) {
                            presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
                            break;
                        }
                    }
                }
            }
        }
        scInfo.presentMode = presentMode;
        scInfo.clipped = VK_TRUE;
        scInfo.oldSwapchain = swapchain;
        log::Info("Swapchain present mode: {} ({}x{}, images={}, caps=[{}..{}])",
                  presentMode == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX" : "FIFO",
                  extent.width, extent.height, imageCount,
                  caps.minImageCount, caps.maxImageCount);

        VkSwapchainKHR newSwapchain = VK_NULL_HANDLE;
        VkResult res = vkCreateSwapchainKHR(device, &scInfo, nullptr, &newSwapchain);
        if (res == VK_ERROR_DEVICE_LOST) {
            return MakeError(ErrorCode::DeviceLost, "vkCreateSwapchainKHR returned VK_ERROR_DEVICE_LOST");
        }
        if (res == VK_ERROR_SURFACE_LOST_KHR) {
            return MakeError(ErrorCode::SurfaceLost, "vkCreateSwapchainKHR returned VK_ERROR_SURFACE_LOST_KHR");
        }
        if (res != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "vkCreateSwapchainKHR failed (VkResult {})", static_cast<int>(res));
        }

        DestroySwapchainViewsAndSemaphores();
        if (swapchain != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device, swapchain, nullptr);
        }
        swapchain = newSwapchain;
        swapchainVkFormat = chosenFmt.format;
        switch (chosenFmt.format) {
        case VK_FORMAT_B8G8R8A8_SRGB:  swapchainFormat = TextureFormat::Bgra8Srgb;  break;
        case VK_FORMAT_B8G8R8A8_UNORM: swapchainFormat = TextureFormat::Bgra8Unorm; break;
        case VK_FORMAT_R8G8B8A8_SRGB:  swapchainFormat = TextureFormat::Rgba8Srgb;  break;
        case VK_FORMAT_R8G8B8A8_UNORM: swapchainFormat = TextureFormat::Rgba8Unorm; break;
        default:
            return MakeError(ErrorCode::RhiError,
                             "Unsupported swapchain surface format ({})",
                             static_cast<int>(chosenFmt.format));
        }
        swapchainExtent = extent;

        uint32_t actualCount = 0;
        vkGetSwapchainImagesKHR(device, swapchain, &actualCount, nullptr);
        swapchainImages.resize(actualCount);
        vkGetSwapchainImagesKHR(device, swapchain, &actualCount, swapchainImages.data());

        swapchainViews.resize(actualCount, VK_NULL_HANDLE);
        renderFinishedSemaphores.resize(actualCount, VK_NULL_HANDLE);

        VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        for (uint32_t i = 0; i < actualCount; ++i) {
            VkImageViewCreateInfo viewInfo{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
            viewInfo.image = swapchainImages[i];
            viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            viewInfo.format = swapchainVkFormat;
            viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            if (vkCreateImageView(device, &viewInfo, nullptr, &swapchainViews[i]) != VK_SUCCESS) {
                return MakeError(ErrorCode::RhiError, "Failed to create swapchain image view {}", i);
            }
            if (vkCreateSemaphore(device, &semInfo, nullptr, &renderFinishedSemaphores[i]) != VK_SUCCESS) {
                return MakeError(ErrorCode::RhiError, "Failed to create renderFinished semaphore {}", i);
            }
        }

        return {};
    }

    void DestroySwapchainViewsAndSemaphores() {
        for (VkImageView v : swapchainViews) {
            if (v != VK_NULL_HANDLE) vkDestroyImageView(device, v, nullptr);
        }
        swapchainViews.clear();
        for (VkSemaphore s : renderFinishedSemaphores) {
            if (s != VK_NULL_HANDLE) vkDestroySemaphore(device, s, nullptr);
        }
        renderFinishedSemaphores.clear();
        swapchainImages.clear();
    }

    VoidResult SubmitImmediate(const auto& recordFn) {
        VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        allocInfo.commandPool = uploadCmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;

        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (vkAllocateCommandBuffers(device, &allocInfo, &cmd) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "Failed to allocate upload command buffer");
        }

        VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &beginInfo);

        recordFn(cmd);

        vkEndCommandBuffer(cmd);

        vkResetFences(device, 1, &uploadFence);

        VkCommandBufferSubmitInfo cmdSubmit{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cmdSubmit.commandBuffer = cmd;

        VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submitInfo.commandBufferInfoCount = 1;
        submitInfo.pCommandBufferInfos = &cmdSubmit;

        VkResult res = vkQueueSubmit2(graphicsQueue, 1, &submitInfo, uploadFence);
        if (res != VK_SUCCESS) {
            vkFreeCommandBuffers(device, uploadCmdPool, 1, &cmd);
            return MakeError(res == VK_ERROR_DEVICE_LOST ? ErrorCode::DeviceLost : ErrorCode::RhiError,
                             "vkQueueSubmit2 (upload) failed (VkResult {})", static_cast<int>(res));
        }

        const VkResult waitRes = vkWaitForFences(device, 1, &uploadFence, VK_TRUE, UINT64_MAX);
        vkFreeCommandBuffers(device, uploadCmdPool, 1, &cmd);
        if (waitRes == VK_ERROR_DEVICE_LOST) {
            return MakeError(ErrorCode::DeviceLost, "vkWaitForFences (upload) returned VK_ERROR_DEVICE_LOST");
        }
        if (waitRes != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "vkWaitForFences (upload) failed (VkResult {})", static_cast<int>(waitRes));
        }
        return {};
    }

    uint32_t AllocateBindlessIndex() {
        if (!freeBindlessIndices.empty()) {
            uint32_t idx = freeBindlessIndices.back();
            freeBindlessIndices.pop_back();
            return idx;
        }
        if (nextBindlessIndex >= kMaxBindlessTextures) {
            return kInvalidBindlessIndex;
        }
        return nextBindlessIndex++;
    }

    uint32_t AllocateCubemapIndex() {
        if (!freeCubemapIndices.empty()) {
            uint32_t idx = freeCubemapIndices.back();
            freeCubemapIndices.pop_back();
            return idx;
        }
        if (nextCubemapIndex >= kMaxBindlessCubemaps) {
            return kInvalidBindlessIndex;
        }
        return nextCubemapIndex++;
    }
};

VkDeviceContext::VkDeviceContext() : m_impl(std::make_unique<Impl>()) {}
VkDeviceContext::~VkDeviceContext() { Shutdown(); }

VoidResult VkDeviceContext::Initialize(const DeviceCreateInfo& info) {
    Shutdown();
    if (!info.hwnd) {
        return MakeError(ErrorCode::HostError, "VkDeviceContext::Initialize requires a valid HWND");
    }

    struct InitCleanupGuard {
        VkDeviceContext* self = nullptr;
        bool armed = true;
        ~InitCleanupGuard() {
            if (armed && self) self->Shutdown();
        }
    } cleanupGuard{ this, true };

    m_impl->hwnd = info.hwnd;

    if (auto res = ProbeVulkanLoader(); !res) {
        return res;
    }

    // Check available instance layers & extensions
    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availLayers.data());

    uint32_t extCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> availExts(extCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availExts.data());

    std::vector<const char*> layers;
    std::vector<const char*> extensions = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
    };

    bool useValidation = false;
    bool useSyncValidation = false;
    if (info.enableValidation &&
        HasLayer(availLayers, kValidationLayerName) &&
        HasExtension(availExts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        layers.push_back(kValidationLayerName);
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        useValidation = true;
        if (HasExtension(availExts, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME)) {
            extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            useSyncValidation = true;
        }
    }

    VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    appInfo.pApplicationName = "SourceLiveWallpaper";
    appInfo.applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.pEngineName = "SLW";
    appInfo.engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    const VkValidationFeatureEnableEXT enabledValFeatures[] = {
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT,
    };
    VkValidationFeaturesEXT valFeatures{ VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT };
    valFeatures.enabledValidationFeatureCount = 1;
    valFeatures.pEnabledValidationFeatures = enabledValFeatures;

    VkInstanceCreateInfo instInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    instInfo.pNext = useSyncValidation ? &valFeatures : nullptr;
    instInfo.pApplicationInfo = &appInfo;
    instInfo.enabledLayerCount = static_cast<uint32_t>(layers.size());
    instInfo.ppEnabledLayerNames = layers.data();
    instInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    instInfo.ppEnabledExtensionNames = extensions.data();

    VkResult res = vkCreateInstance(&instInfo, nullptr, &m_impl->instance);
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vkCreateInstance failed (VkResult {})", static_cast<int>(res));
    }
    volkLoadInstanceOnly(m_impl->instance);

    if (useValidation && vkCreateDebugUtilsMessengerEXT) {
        VkDebugUtilsMessengerCreateInfoEXT dbgInfo{ VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
        dbgInfo.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dbgInfo.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dbgInfo.pfnUserCallback = &DebugMessengerCallback;
        vkCreateDebugUtilsMessengerEXT(m_impl->instance, &dbgInfo, nullptr, &m_impl->debugMessenger);
    }

    // Create Win32 surface
    VkWin32SurfaceCreateInfoKHR surfInfo{ VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR };
    surfInfo.hinstance = GetModuleHandleW(nullptr);
    surfInfo.hwnd = info.hwnd;
    res = vkCreateWin32SurfaceKHR(m_impl->instance, &surfInfo, nullptr, &m_impl->surface);
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vkCreateWin32SurfaceKHR failed (VkResult {})", static_cast<int>(res));
    }

    // Pick Vulkan 1.3 physical device
    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(m_impl->instance, &gpuCount, nullptr);
    if (gpuCount == 0) {
        return MakeError(ErrorCode::RhiError, "No Vulkan physical devices found");
    }
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(m_impl->instance, &gpuCount, gpus.data());

    int bestScore = -1;
    for (VkPhysicalDevice gpu : gpus) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(gpu, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qProps(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qCount, qProps.data());

        uint32_t chosenFamily = UINT32_MAX;
        for (uint32_t q = 0; q < qCount; ++q) {
            VkBool32 presentSupport = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(gpu, q, m_impl->surface, &presentSupport);
            if ((qProps[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) && presentSupport) {
                chosenFamily = q;
                break;
            }
        }
        if (chosenFamily == UINT32_MAX) continue;

        int score = 100;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 1000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 500;

        if (score > bestScore) {
            bestScore = score;
            m_impl->physicalDevice = gpu;
            m_impl->graphicsQueueFamily = chosenFamily;
            m_impl->timestampValidBits = qProps[chosenFamily].timestampValidBits;
        }
    }

    if (m_impl->physicalDevice == VK_NULL_HANDLE) {
        return MakeError(ErrorCode::RhiError, "No Vulkan 1.3 GPU supporting graphics + present found");
    }

    VkPhysicalDeviceProperties chosenProps{};
    vkGetPhysicalDeviceProperties(m_impl->physicalDevice, &chosenProps);
    m_impl->timestampPeriodNs = (m_impl->timestampValidBits > 0u) ? chosenProps.limits.timestampPeriod : 0.0f;
    {
        VkImageFormatProperties imgProps{};
        const VkResult ifr = vkGetPhysicalDeviceImageFormatProperties(
            m_impl->physicalDevice,
            VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_TYPE_2D,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            0,
            &imgProps);
        m_impl->supportsSampledMsaaDepth =
            (ifr == VK_SUCCESS) && ((imgProps.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0);
    }
    log::Info("Selected Vulkan 1.3 GPU: {} (sampledDepth4x={})",
              chosenProps.deviceName, m_impl->supportsSampledMsaaDepth ? "yes" : "no");

    // Enable Vulkan 1.3 features: dynamicRendering, synchronization2, descriptorIndexing, scalarBlockLayout,
    // and shaderDemoteToHelperInvocation (emitted by DXC for HLSL discard).
    VkPhysicalDeviceVulkan13Features supported13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceFeatures2 supported2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    supported2.pNext = &supported13;
    vkGetPhysicalDeviceFeatures2(m_impl->physicalDevice, &supported2);

    VkPhysicalDeviceVulkan13Features feat13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    feat13.dynamicRendering = VK_TRUE;
    feat13.synchronization2 = VK_TRUE;
    feat13.shaderDemoteToHelperInvocation = supported13.shaderDemoteToHelperInvocation;
    m_impl->supportsDemoteToHelperInvocation = (supported13.shaderDemoteToHelperInvocation != VK_FALSE);

    VkPhysicalDeviceVulkan12Features feat12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    feat12.pNext = &feat13;
    feat12.descriptorIndexing = VK_TRUE;
    feat12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    feat12.descriptorBindingPartiallyBound = VK_TRUE;
    feat12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    feat12.runtimeDescriptorArray = VK_TRUE;
    feat12.scalarBlockLayout = VK_TRUE;
    feat12.timelineSemaphore = VK_TRUE;

    VkPhysicalDeviceFeatures2 feat2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    feat2.pNext = &feat12;
    feat2.features.samplerAnisotropy = VK_TRUE;

    const float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    queueInfo.queueFamilyIndex = m_impl->graphicsQueueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;

    std::vector<const char*> devExts = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    const char* globalPrioExt = nullptr;
    if (info.lowPriorityQueue) {
        uint32_t devExtCount = 0;
        if (vkEnumerateDeviceExtensionProperties(m_impl->physicalDevice, nullptr, &devExtCount, nullptr) == VK_SUCCESS &&
            devExtCount > 0) {
            std::vector<VkExtensionProperties> extProps(devExtCount);
            if (vkEnumerateDeviceExtensionProperties(m_impl->physicalDevice, nullptr, &devExtCount, extProps.data()) == VK_SUCCESS) {
                bool hasKhr = false;
                bool hasExt = false;
                for (const auto& ep : extProps) {
                    if (std::strcmp(ep.extensionName, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME) == 0) hasKhr = true;
                    if (std::strcmp(ep.extensionName, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME) == 0) hasExt = true;
                }
                if (hasKhr) globalPrioExt = VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
                else if (hasExt) globalPrioExt = VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
            }
        }
    }

    VkDeviceQueueGlobalPriorityCreateInfoKHR globalPrioInfo{
        VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR
    };
    globalPrioInfo.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;
    if (globalPrioExt != nullptr) {
        devExts.push_back(globalPrioExt);
        queueInfo.pNext = &globalPrioInfo;
    }

    VkDeviceCreateInfo devInfo{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    devInfo.pNext = &feat2;
    devInfo.queueCreateInfoCount = 1;
    devInfo.pQueueCreateInfos = &queueInfo;
    devInfo.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
    devInfo.ppEnabledExtensionNames = devExts.data();

    res = vkCreateDevice(m_impl->physicalDevice, &devInfo, nullptr, &m_impl->device);
    bool usingLowPriority = (globalPrioExt != nullptr && res == VK_SUCCESS);
    if (res != VK_SUCCESS && globalPrioExt != nullptr) {
        log::Warn("vkCreateDevice with {} (LOW) failed (VkResult {}); falling back to normal queue priority",
                  globalPrioExt, static_cast<int>(res));
        queueInfo.pNext = nullptr;
        devExts.pop_back();
        devInfo.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
        devInfo.ppEnabledExtensionNames = devExts.data();
        res = vkCreateDevice(m_impl->physicalDevice, &devInfo, nullptr, &m_impl->device);
        usingLowPriority = false;
    }
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vkCreateDevice failed (VkResult {})", static_cast<int>(res));
    }
    log::Info("Vulkan queue priority: {}", usingLowPriority ? "LOW (yields to compositor)" : "NORMAL");
    m_impl->preferMailboxPresent = info.preferMailboxPresent;
    volkLoadDevice(m_impl->device);
    vkGetDeviceQueue(m_impl->device, m_impl->graphicsQueueFamily, 0, &m_impl->graphicsQueue);

    // Initialize VMA with volk dynamic pointers
    VmaVulkanFunctions vmaFuncs{};
    vmaFuncs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vmaFuncs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo vmaInfo{};
    vmaInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    vmaInfo.physicalDevice = m_impl->physicalDevice;
    vmaInfo.device = m_impl->device;
    vmaInfo.instance = m_impl->instance;
    vmaInfo.pVulkanFunctions = &vmaFuncs;
    vmaInfo.preferredLargeHeapBlockSize = 32ull * 1024ull * 1024ull; // Avoid 256 MiB default slab bloat

    res = vmaCreateAllocator(&vmaInfo, &m_impl->allocator);
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vmaCreateAllocator failed (VkResult {})", static_cast<int>(res));
    }

    // Create immediate upload command pool & fence
    VkCommandPoolCreateInfo upPoolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    upPoolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    upPoolInfo.queueFamilyIndex = m_impl->graphicsQueueFamily;
    if (vkCreateCommandPool(m_impl->device, &upPoolInfo, nullptr, &m_impl->uploadCmdPool) != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "Failed to create upload command pool");
    }
    VkFenceCreateInfo fenceInfo{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(m_impl->device, &fenceInfo, nullptr, &m_impl->uploadFence) != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "Failed to create upload fence");
    }

    // Create per-frame command pools, command buffers, semaphores, and signaled fences
    VkFenceCreateInfo signaledFenceInfo{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    signaledFenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };

    for (auto& f : m_impl->frames) {
        VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = m_impl->graphicsQueueFamily;
        if (vkCreateCommandPool(m_impl->device, &poolInfo, nullptr, &f.cmdPool) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "Failed to create frame command pool");
        }
        VkCommandBufferAllocateInfo cbInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbInfo.commandPool = f.cmdPool;
        cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbInfo.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(m_impl->device, &cbInfo, &f.cmd) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "Failed to allocate frame command buffer");
        }
        if (vkCreateSemaphore(m_impl->device, &semInfo, nullptr, &f.imageAvailable) != VK_SUCCESS ||
            vkCreateFence(m_impl->device, &signaledFenceInfo, nullptr, &f.inFlightFence) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "Failed to create frame sync primitives");
        }
    }

    // Create 3 shared samplers: LinearWrapAniso, LinearClamp, PointClamp
    {
        VkSamplerCreateInfo s0{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        s0.magFilter = VK_FILTER_LINEAR;
        s0.minFilter = VK_FILTER_LINEAR;
        s0.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s0.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s0.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s0.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s0.anisotropyEnable = VK_TRUE;
        s0.maxAnisotropy = std::min(8.0f, chosenProps.limits.maxSamplerAnisotropy);
        s0.maxLod = VK_LOD_CLAMP_NONE;
        vkCreateSampler(m_impl->device, &s0, nullptr, &m_impl->samplers[0]);

        VkSamplerCreateInfo s1 = s0;
        s1.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        s1.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        s1.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        s1.anisotropyEnable = VK_FALSE;
        vkCreateSampler(m_impl->device, &s1, nullptr, &m_impl->samplers[1]);

        VkSamplerCreateInfo s2 = s1;
        s2.magFilter = VK_FILTER_NEAREST;
        s2.minFilter = VK_FILTER_NEAREST;
        s2.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        vkCreateSampler(m_impl->device, &s2, nullptr, &m_impl->samplers[2]);
    }

    // Create Bindless Descriptor Set Layout (Set 0):
    //   binding 0: 3 samplers
    //   binding 1: kMaxBindlessTextures sampled 2D images (UPDATE_AFTER_BIND | PARTIALLY_BOUND)
    //   binding 2: 1 global storage buffer (prop lighting table, PARTIALLY_BOUND)
    //   binding 3: kMaxBindlessCubemaps sampled cube images (UPDATE_AFTER_BIND | PARTIALLY_BOUND)
    //   binding 4: 1 global uniform buffer (FrameGlobals: fog, time, camera, viewport, planar refl, sun, clip)
    //   binding 5: 1 RW storage buffer (auto-exposure state float)
    //   binding 6: 1 global storage buffer (water material parameters table, full fp32)
    //   binding 7: 1 multisampled depth image (4x MSAA D32F for direct water depth sampling, DEPTH_READ_ONLY_OPTIMAL)
    //   binding 8: 1 global storage buffer (GpuLightData array, VS|FS|CS)
    //   binding 9: 1 global storage buffer (ClusterAabb array, CS)
    //   binding 10: 1 global storage buffer (ClusterGridEntry array, FS|CS)
    //   binding 11: 1 global storage buffer (cluster light index list uint[], FS|CS)
    {
        VkDescriptorSetLayoutBinding bindings[13]{};
        constexpr VkShaderStageFlags kAllStages =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        bindings[0].descriptorCount = static_cast<uint32_t>(m_impl->samplers.size());
        bindings[0].stageFlags = kAllStages;

        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[1].descriptorCount = kMaxBindlessTextures;
        bindings[1].stageFlags = kAllStages;

        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[2].descriptorCount = 1;
        bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT;

        bindings[3].binding = 3;
        bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[3].descriptorCount = kMaxBindlessCubemaps;
        bindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT;

        bindings[4].binding = 4;
        bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[4].descriptorCount = 1;
        bindings[4].stageFlags = kAllStages;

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
        bindings[7].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        bindings[8].binding = 8;
        bindings[8].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[8].descriptorCount = 1;
        bindings[8].stageFlags = kAllStages;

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
        bindings[12].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        VkDescriptorBindingFlags bindFlags[13] = {
            0,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT
        };

        VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO
        };
        flagsInfo.bindingCount = 13;
        flagsInfo.pBindingFlags = bindFlags;

        VkDescriptorSetLayoutCreateInfo dslInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        dslInfo.pNext = &flagsInfo;
        dslInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        dslInfo.bindingCount = 13;
        dslInfo.pBindings = bindings;

        if (vkCreateDescriptorSetLayout(m_impl->device, &dslInfo, nullptr, &m_impl->bindlessSetLayout) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "Failed to create bindless descriptor set layout");
        }

        VkDescriptorPoolSize poolSizes[4] = {
            { VK_DESCRIPTOR_TYPE_SAMPLER, static_cast<uint32_t>(m_impl->samplers.size()) },
            { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxBindlessTextures + kMaxBindlessCubemaps + 1u },
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8 },
            { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 }
        };
        VkDescriptorPoolCreateInfo dpInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dpInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        dpInfo.maxSets = 1;
        dpInfo.poolSizeCount = 4;
        dpInfo.pPoolSizes = poolSizes;
        if (vkCreateDescriptorPool(m_impl->device, &dpInfo, nullptr, &m_impl->bindlessPool) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "Failed to create bindless descriptor pool");
        }

        VkDescriptorSetAllocateInfo dsAlloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        dsAlloc.descriptorPool = m_impl->bindlessPool;
        dsAlloc.descriptorSetCount = 1;
        dsAlloc.pSetLayouts = &m_impl->bindlessSetLayout;
        if (vkAllocateDescriptorSets(m_impl->device, &dsAlloc, &m_impl->bindlessSet) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "Failed to allocate bindless descriptor set");
        }

        // Write static samplers into binding 0
        std::array<VkDescriptorImageInfo, 3> sampInfos{};
        for (size_t i = 0; i < 3; ++i) {
            sampInfos[i].sampler = m_impl->samplers[i];
        }
        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_impl->bindlessSet;
        write.dstBinding = 0;
        write.descriptorCount = 3;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        write.pImageInfo = sampInfos.data();
        vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
    }

    // Create shared pipeline layout: Set 0 (bindless) + 128-byte push constants
    {
        VkPushConstantRange pcRange{};
        pcRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
        pcRange.offset = 0;
        pcRange.size = kMaxPushConstantBytes;

        VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &m_impl->bindlessSetLayout;
        plInfo.pushConstantRangeCount = 1;
        plInfo.pPushConstantRanges = &pcRange;
        if (vkCreatePipelineLayout(m_impl->device, &plInfo, nullptr, &m_impl->sharedPipelineLayout) != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "Failed to create shared pipeline layout");
        }
    }

    // Create VkPipelineCache (optionally seeded from persistent disk cache)
    {
        m_impl->pipelineCachePath = info.pipelineCachePath;
        std::vector<std::byte> initialCacheData;
        if (!m_impl->pipelineCachePath.empty()) {
            std::ifstream ifs(m_impl->pipelineCachePath, std::ios::in | std::ios::binary | std::ios::ate);
            if (ifs.is_open()) {
                const std::streamoff sz = ifs.tellg();
                if (sz > 0 && static_cast<uint64_t>(sz) <= 64ull * 1024ull * 1024ull) {
                    initialCacheData.resize(static_cast<size_t>(sz));
                    ifs.seekg(0, std::ios::beg);
                    if (!ifs.read(reinterpret_cast<char*>(initialCacheData.data()), sz)) {
                        initialCacheData.clear();
                    }
                }
            }
        }
        VkPipelineCacheCreateInfo pcInfo{ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
        pcInfo.initialDataSize = initialCacheData.size();
        pcInfo.pInitialData = initialCacheData.empty() ? nullptr : initialCacheData.data();
        if (vkCreatePipelineCache(m_impl->device, &pcInfo, nullptr, &m_impl->pipelineCache) != VK_SUCCESS) {
            if (!initialCacheData.empty()) {
                log::Warn("vkCreatePipelineCache failed with disk data; retrying with empty cache");
                pcInfo.initialDataSize = 0;
                pcInfo.pInitialData = nullptr;
                if (vkCreatePipelineCache(m_impl->device, &pcInfo, nullptr, &m_impl->pipelineCache) != VK_SUCCESS) {
                    m_impl->pipelineCache = VK_NULL_HANDLE;
                }
            } else {
                log::Warn("vkCreatePipelineCache failed; continuing without pipeline cache");
                m_impl->pipelineCache = VK_NULL_HANDLE;
            }
        } else if (!initialCacheData.empty()) {
            log::Info("Loaded VkPipelineCache ({:.1f} KB) from '{}'",
                      static_cast<double>(initialCacheData.size()) / 1024.0,
                      m_impl->pipelineCachePath.string());
        }
    }

    // Create initial swapchain
    if (auto scRes = m_impl->CreateSwapchain(info.width, info.height); !scRes) {
        return scRes;
    }

    log::Info("Vulkan 1.3 RHI initialized ({}x{}, validation={})",
              m_impl->swapchainExtent.width,
              m_impl->swapchainExtent.height,
              useValidation ? "ON" : "OFF");
    cleanupGuard.armed = false;
    return {};
}

void VkDeviceContext::SavePipelineCache() const {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE ||
        m_impl->pipelineCache == VK_NULL_HANDLE ||
        m_impl->pipelineCachePath.empty()) {
        return;
    }

    size_t dataSize = 0;
    if (vkGetPipelineCacheData(m_impl->device, m_impl->pipelineCache, &dataSize, nullptr) != VK_SUCCESS ||
        dataSize == 0 || dataSize > 64ull * 1024ull * 1024ull) {
        return;
    }
    std::vector<std::byte> bytes(dataSize);
    if (vkGetPipelineCacheData(m_impl->device, m_impl->pipelineCache, &dataSize, bytes.data()) != VK_SUCCESS ||
        dataSize == 0) {
        return;
    }
    bytes.resize(dataSize);

    std::error_code ec;
    if (m_impl->pipelineCachePath.has_parent_path()) {
        std::filesystem::create_directories(m_impl->pipelineCachePath.parent_path(), ec);
        if (ec) return;
    }

    const std::filesystem::path tmpPath = m_impl->pipelineCachePath.string() + ".tmp";
    {
        std::ofstream ofs(tmpPath, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return;
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ofs.flush();
        if (!ofs.good()) return;
    }

    std::filesystem::rename(tmpPath, m_impl->pipelineCachePath, ec);
    if (ec) {
        std::error_code ec2;
        std::filesystem::copy_file(tmpPath, m_impl->pipelineCachePath,
                                   std::filesystem::copy_options::overwrite_existing, ec2);
        std::filesystem::remove(tmpPath, ec);
    }
}

void VkDeviceContext::Shutdown() {
    if (!m_impl) return;

    if (m_impl->device == VK_NULL_HANDLE) {
        if (m_impl->instance != VK_NULL_HANDLE) {
            if (m_impl->surface != VK_NULL_HANDLE) {
                vkDestroySurfaceKHR(m_impl->instance, m_impl->surface, nullptr);
            }
            if (m_impl->debugMessenger != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT) {
                vkDestroyDebugUtilsMessengerEXT(m_impl->instance, m_impl->debugMessenger, nullptr);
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

    for (auto& b : m_impl->buffers) {
        if (b.alive && b.buffer != VK_NULL_HANDLE) {
            vmaDestroyBuffer(m_impl->allocator, b.buffer, b.allocation);
        }
    }
    m_impl->buffers.clear();

    if (m_impl->pipelineCache != VK_NULL_HANDLE) {
        SavePipelineCache();
        vkDestroyPipelineCache(m_impl->device, m_impl->pipelineCache, nullptr);
        m_impl->pipelineCache = VK_NULL_HANDLE;
    }
    if (m_impl->sharedPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_impl->device, m_impl->sharedPipelineLayout, nullptr);
    }
    if (m_impl->bindlessPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_impl->device, m_impl->bindlessPool, nullptr);
    }
    if (m_impl->bindlessSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_impl->device, m_impl->bindlessSetLayout, nullptr);
    }
    for (VkSampler s : m_impl->samplers) {
        if (s != VK_NULL_HANDLE) vkDestroySampler(m_impl->device, s, nullptr);
    }

    for (auto& f : m_impl->frames) {
        if (f.inFlightFence != VK_NULL_HANDLE) vkDestroyFence(m_impl->device, f.inFlightFence, nullptr);
        if (f.imageAvailable != VK_NULL_HANDLE) vkDestroySemaphore(m_impl->device, f.imageAvailable, nullptr);
        if (f.cmdPool != VK_NULL_HANDLE) vkDestroyCommandPool(m_impl->device, f.cmdPool, nullptr);
    }

    m_impl->ReleaseStaging();

    if (m_impl->uploadFence != VK_NULL_HANDLE) vkDestroyFence(m_impl->device, m_impl->uploadFence, nullptr);
    if (m_impl->uploadCmdPool != VK_NULL_HANDLE) vkDestroyCommandPool(m_impl->device, m_impl->uploadCmdPool, nullptr);

    m_impl->DestroySwapchainViewsAndSemaphores();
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
    if (m_impl->debugMessenger != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT) {
        vkDestroyDebugUtilsMessengerEXT(m_impl->instance, m_impl->debugMessenger, nullptr);
    }
    if (m_impl->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(m_impl->instance, nullptr);
    }

    // Reset all handles, vectors, bindless counters, and swapchain state for safe re-initialization.
    *m_impl = Impl{};
}

VoidResult VkDeviceContext::ResizeSwapchain(uint32_t width, uint32_t height) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE) return {};
    if (width == 0 || height == 0) {
        m_impl->swapchainExtent = { 0, 0 };
        return {};
    }
    vkDeviceWaitIdle(m_impl->device);
    return m_impl->CreateSwapchain(width, height);
}

void VkDeviceContext::WaitIdle() const {
    if (m_impl && m_impl->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_impl->device);
    }
}

Result<bool> VkDeviceContext::BeginFrame(FrameContext& outFrame) {
    if (m_impl->swapchain == VK_NULL_HANDLE ||
        m_impl->swapchainExtent.width == 0 ||
        m_impl->swapchainExtent.height == 0) {
        return false;
    }

    const uint32_t slot = m_impl->currentFrameSlot;
    FrameSync& sync = m_impl->frames[slot];

    if (sync.fencePending) {
        const VkResult waitRes = vkWaitForFences(m_impl->device, 1, &sync.inFlightFence, VK_TRUE, UINT64_MAX);
        if (waitRes == VK_ERROR_DEVICE_LOST) {
            return MakeError(ErrorCode::DeviceLost, "vkWaitForFences (frame) returned VK_ERROR_DEVICE_LOST");
        }
        if (waitRes != VK_SUCCESS) {
            return MakeError(ErrorCode::RhiError, "vkWaitForFences (frame) failed (VkResult {})", static_cast<int>(waitRes));
        }
    }

    uint32_t imageIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(
        m_impl->device, m_impl->swapchain, UINT64_MAX, sync.imageAvailable, VK_NULL_HANDLE, &imageIndex);

    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        RECT rc{};
        GetClientRect(m_impl->hwnd, &rc);
        const uint32_t w = static_cast<uint32_t>(std::max<LONG>(0, rc.right - rc.left));
        const uint32_t h = static_cast<uint32_t>(std::max<LONG>(0, rc.bottom - rc.top));
        if (auto r = ResizeSwapchain(w, h); !r) return std::unexpected(r.error());
        return false;
    }
    if (acq == VK_ERROR_DEVICE_LOST) {
        return MakeError(ErrorCode::DeviceLost, "vkAcquireNextImageKHR returned VK_ERROR_DEVICE_LOST");
    }
    if (acq == VK_ERROR_SURFACE_LOST_KHR) {
        return MakeError(ErrorCode::SurfaceLost, "vkAcquireNextImageKHR returned VK_ERROR_SURFACE_LOST_KHR");
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        return MakeError(ErrorCode::RhiError, "vkAcquireNextImageKHR failed (VkResult {})", static_cast<int>(acq));
    }

    vkResetFences(m_impl->device, 1, &sync.inFlightFence);
    sync.fencePending = false;
    vkResetCommandPool(m_impl->device, sync.cmdPool, 0);

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(sync.cmd, &beginInfo);

    outFrame.cmd = sync.cmd;
    outFrame.swapchainImage = m_impl->swapchainImages[imageIndex];
    outFrame.swapchainView = m_impl->swapchainViews[imageIndex];
    outFrame.swapchainImageIndex = imageIndex;
    outFrame.frameSlot = slot;
    outFrame.width = m_impl->swapchainExtent.width;
    outFrame.height = m_impl->swapchainExtent.height;
    return true;
}

VoidResult VkDeviceContext::EndFrameAndPresent(const FrameContext& frame) {
    FrameSync& sync = m_impl->frames[frame.frameSlot];
    VkSemaphore renderFinished = m_impl->renderFinishedSemaphores[frame.swapchainImageIndex];

    vkEndCommandBuffer(frame.cmd);

    VkSemaphoreSubmitInfo waitSem{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    waitSem.semaphore = sync.imageAvailable;
    waitSem.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkCommandBufferSubmitInfo cmdSubmit{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmit.commandBuffer = frame.cmd;

    VkSemaphoreSubmitInfo sigSem{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    sigSem.semaphore = renderFinished;
    // Wait for graphics (tonemap/present write) and compute (auto-exposure) stages before presenting.
    sigSem.stageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

    VkSubmitInfo2 submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &waitSem;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdSubmit;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &sigSem;

    VkResult res = vkQueueSubmit2(m_impl->graphicsQueue, 1, &submit, sync.inFlightFence);
    if (res == VK_ERROR_DEVICE_LOST) {
        return MakeError(ErrorCode::DeviceLost, "vkQueueSubmit2 (present) returned VK_ERROR_DEVICE_LOST");
    }
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vkQueueSubmit2 (present) failed (VkResult {})", static_cast<int>(res));
    }
    sync.fencePending = true;

    VkPresentInfoKHR present{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &renderFinished;
    present.swapchainCount = 1;
    present.pSwapchains = &m_impl->swapchain;
    present.pImageIndices = &frame.swapchainImageIndex;

    VkResult pres = vkQueuePresentKHR(m_impl->graphicsQueue, &present);
    m_impl->currentFrameSlot = (m_impl->currentFrameSlot + 1u) % kFramesInFlight;

    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
        RECT rc{};
        GetClientRect(m_impl->hwnd, &rc);
        const uint32_t w = static_cast<uint32_t>(std::max<LONG>(0, rc.right - rc.left));
        const uint32_t h = static_cast<uint32_t>(std::max<LONG>(0, rc.bottom - rc.top));
        return ResizeSwapchain(w, h);
    }
    if (pres == VK_ERROR_DEVICE_LOST) {
        return MakeError(ErrorCode::DeviceLost, "vkQueuePresentKHR returned VK_ERROR_DEVICE_LOST");
    }
    if (pres == VK_ERROR_SURFACE_LOST_KHR) {
        return MakeError(ErrorCode::SurfaceLost, "vkQueuePresentKHR returned VK_ERROR_SURFACE_LOST_KHR");
    }
    if (pres != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vkQueuePresentKHR failed (VkResult {})", static_cast<int>(pres));
    }
    return {};
}

VoidResult VkDeviceContext::SubmitOneShot(const std::function<void(VkCommandBuffer)>& recordFn) {
    if (!recordFn) {
        return MakeError(ErrorCode::InvalidFormat, "SubmitOneShot received an empty callback");
    }
    return m_impl->SubmitImmediate([&](VkCommandBuffer cmd) { recordFn(cmd); });
}

VoidResult VkDeviceContext::ReadbackTextureBgra8(
    TextureHandle handle,
    VkImageLayout currentLayout,
    std::vector<uint8_t>& outBgra8,
    uint32_t& outWidth,
    uint32_t& outHeight) {

    if (!handle.IsValid() || handle.index >= m_impl->textures.size()) {
        return MakeError(ErrorCode::InvalidFormat, "ReadbackTextureBgra8 received invalid texture handle");
    }
    const TextureSlot& slot = m_impl->textures[handle.index];
    if (!slot.alive || slot.generation != handle.generation || slot.image == VK_NULL_HANDLE ||
        slot.width == 0 || slot.height == 0) {
        return MakeError(ErrorCode::InvalidFormat, "ReadbackTextureBgra8 received stale/empty texture handle");
    }
    if (slot.samples != VK_SAMPLE_COUNT_1_BIT) {
        return MakeError(ErrorCode::InvalidFormat, "ReadbackTextureBgra8 requires a 1x sampled texture");
    }
    if ((slot.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0) {
        return MakeError(ErrorCode::InvalidFormat, "ReadbackTextureBgra8 requires kTextureUsageTransferSrc");
    }

    bool needsRgbaSwizzle = false;
    switch (slot.format) {
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
        needsRgbaSwizzle = false;
        break;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
        needsRgbaSwizzle = true;
        break;
    default:
        return MakeError(ErrorCode::InvalidFormat,
                         "ReadbackTextureBgra8 only supports 8-bit BGRA8/RGBA8 formats (got VkFormat {})",
                         static_cast<int>(slot.format));
    }

    VkPipelineStageFlags2 srcStage = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 srcAccess = 0;
    switch (currentLayout) {
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        srcStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        srcAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        srcStage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        srcAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        srcStage = VK_PIPELINE_STAGE_2_COPY_BIT;
        srcAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        srcStage = VK_PIPELINE_STAGE_2_COPY_BIT;
        srcAccess = VK_ACCESS_2_TRANSFER_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_GENERAL:
        srcStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        srcAccess = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
        srcStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        srcAccess = 0;
        break;
    default:
        return MakeError(ErrorCode::InvalidFormat,
                         "ReadbackTextureBgra8 does not support layout {}",
                         static_cast<int>(currentLayout));
    }

    const uint64_t byteSize = static_cast<uint64_t>(slot.width) * static_cast<uint64_t>(slot.height) * 4ull;

    VkBufferCreateInfo stgInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    stgInfo.size = byteSize;
    stgInfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    VmaAllocationCreateInfo stgAllocInfo{};
    stgAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    stgAllocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                         VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer stgBuf = VK_NULL_HANDLE;
    VmaAllocation stgAlloc = VK_NULL_HANDLE;
    VmaAllocationInfo stgOut{};
    if (vmaCreateBuffer(m_impl->allocator, &stgInfo, &stgAllocInfo, &stgBuf, &stgAlloc, &stgOut) != VK_SUCCESS ||
        stgOut.pMappedData == nullptr) {
        if (stgBuf != VK_NULL_HANDLE) vmaDestroyBuffer(m_impl->allocator, stgBuf, stgAlloc);
        return MakeError(ErrorCode::RhiError, "Failed to allocate/map readback staging buffer");
    }

    auto copyRes = m_impl->SubmitImmediate([&](VkCommandBuffer cmd) {
        if (currentLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            CmdTransitionImage(
                cmd, slot.image, VK_IMAGE_ASPECT_COLOR_BIT,
                currentLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                srcStage, srcAccess,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        }

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = { slot.width, slot.height, 1u };

        vkCmdCopyImageToBuffer(
            cmd, slot.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stgBuf, 1, &region);

        if (currentLayout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            CmdTransitionImage(
                cmd, slot.image, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, currentLayout,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                srcStage, srcAccess);
        }
    });

    if (!copyRes) {
        vmaDestroyBuffer(m_impl->allocator, stgBuf, stgAlloc);
        return copyRes;
    }

    if (vmaInvalidateAllocation(m_impl->allocator, stgAlloc, 0, byteSize) != VK_SUCCESS) {
        vmaDestroyBuffer(m_impl->allocator, stgBuf, stgAlloc);
        return MakeError(ErrorCode::RhiError, "vmaInvalidateAllocation failed during texture readback");
    }

    outBgra8.resize(static_cast<size_t>(byteSize));
    std::memcpy(outBgra8.data(), stgOut.pMappedData, static_cast<size_t>(byteSize));
    vmaDestroyBuffer(m_impl->allocator, stgBuf, stgAlloc);

    if (needsRgbaSwizzle) {
        for (size_t i = 0; i < outBgra8.size(); i += 4u) {
            std::swap(outBgra8[i + 0u], outBgra8[i + 2u]);
        }
    }

    outWidth = slot.width;
    outHeight = slot.height;
    return {};
}

Result<BufferHandle> VkDeviceContext::CreateBuffer(
    const BufferDesc& desc,
    std::span<const std::byte> initialData) {

    if (desc.sizeBytes == 0) {
        return MakeError(ErrorCode::InvalidFormat, "CreateBuffer sizeBytes cannot be 0");
    }

    VkBufferCreateInfo bufInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bufInfo.size = desc.sizeBytes;
    bufInfo.usage = ToVkBufferUsage(desc.usage);
    if (!initialData.empty() && !desc.hostVisible) {
        bufInfo.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    if (desc.hostVisible) {
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                          VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }

    VkBuffer vkBuf = VK_NULL_HANDLE;
    VmaAllocation vmaAlloc = VK_NULL_HANDLE;
    VmaAllocationInfo vmaOut{};
    VkResult res = vmaCreateBuffer(m_impl->allocator, &bufInfo, &allocInfo, &vkBuf, &vmaAlloc, &vmaOut);
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vmaCreateBuffer failed (VkResult {})", static_cast<int>(res));
    }

    if (!initialData.empty()) {
        const size_t copyBytes = std::min<size_t>(initialData.size(), static_cast<size_t>(desc.sizeBytes));
        if (desc.hostVisible && vmaOut.pMappedData != nullptr) {
            std::memcpy(vmaOut.pMappedData, initialData.data(), copyBytes);
            vmaFlushAllocation(m_impl->allocator, vmaAlloc, 0, copyBytes);
        } else {
            // Reuse scratch staging buffer across uploads (trimmed after scene load)
            if (!m_impl->EnsureStagingCapacity(copyBytes)) {
                vmaDestroyBuffer(m_impl->allocator, vkBuf, vmaAlloc);
                return MakeError(ErrorCode::RhiError, "Failed to allocate staging buffer");
            }
            std::memcpy(m_impl->stagingMapped, initialData.data(), copyBytes);
            vmaFlushAllocation(m_impl->allocator, m_impl->stagingAlloc, 0, copyBytes);

            auto upRes = m_impl->SubmitImmediate([&](VkCommandBuffer cmd) {
                VkBufferCopy region{};
                region.size = copyBytes;
                vkCmdCopyBuffer(cmd, m_impl->stagingBuf, vkBuf, 1, &region);
            });
            if (!upRes) {
                vmaDestroyBuffer(m_impl->allocator, vkBuf, vmaAlloc);
                return std::unexpected(upRes.error());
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
    slot.buffer = vkBuf;
    slot.allocation = vmaAlloc;
    slot.sizeBytes = desc.sizeBytes;
    return BufferHandle{ idx, slot.generation };
}

void VkDeviceContext::DestroyBuffer(BufferHandle handle) {
    if (!handle.IsValid() || handle.index >= m_impl->buffers.size()) return;
    BufferSlot& slot = m_impl->buffers[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    vmaDestroyBuffer(m_impl->allocator, slot.buffer, slot.allocation);
    slot.buffer = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.alive = false;
}

Result<TextureHandle> VkDeviceContext::CreateTexture(
    const TextureDesc& desc,
    std::span<const TextureSubresourceUpload> uploads) {

    const VkFormat vkFmt = ToVkFormat(desc.format);
    if (vkFmt == VK_FORMAT_UNDEFINED) {
        return MakeError(ErrorCode::InvalidFormat, "Unsupported TextureFormat in CreateTexture");
    }

    VkImageCreateInfo imgInfo{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    if (desc.isCubemap) {
        if (desc.arrayLayers != 6u) {
            return MakeError(ErrorCode::InvalidFormat, "Cubemap CreateTexture requires arrayLayers == 6");
        }
        if (desc.width == 0u || desc.width != desc.height) {
            return MakeError(ErrorCode::InvalidFormat, "Cubemap CreateTexture requires non-zero square dimensions ({}x{})", desc.width, desc.height);
        }
        imgInfo.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }
    imgInfo.imageType = VK_IMAGE_TYPE_2D;
    imgInfo.format = vkFmt;
    imgInfo.extent = { std::max(1u, desc.width), std::max(1u, desc.height), 1u };
    imgInfo.mipLevels = std::max(1u, desc.mipLevels);
    imgInfo.arrayLayers = std::max(1u, desc.arrayLayers);
    imgInfo.samples = ToVkSamples(desc.samples);
    imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage = ToVkImageUsage(desc.usage);
    if (!uploads.empty()) {
        imgInfo.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;

    VkImage vkImg = VK_NULL_HANDLE;
    VmaAllocation vmaAlloc = VK_NULL_HANDLE;
    VkResult res = vmaCreateImage(m_impl->allocator, &imgInfo, &allocInfo, &vkImg, &vmaAlloc, nullptr);
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vmaCreateImage failed (VkResult {})", static_cast<int>(res));
    }

    const VkImageAspectFlags aspect = IsDepthFormat(desc.format)
                                          ? VK_IMAGE_ASPECT_DEPTH_BIT
                                          : VK_IMAGE_ASPECT_COLOR_BIT;

    VkImageViewCreateInfo viewInfo{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    viewInfo.image = vkImg;
    if (desc.isCubemap) {
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    } else {
        viewInfo.viewType = (desc.arrayLayers > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
    viewInfo.format = vkFmt;
    viewInfo.subresourceRange = { aspect, 0, imgInfo.mipLevels, 0, imgInfo.arrayLayers };

    VkImageView vkView = VK_NULL_HANDLE;
    if (vkCreateImageView(m_impl->device, &viewInfo, nullptr, &vkView) != VK_SUCCESS) {
        vmaDestroyImage(m_impl->allocator, vkImg, vmaAlloc);
        return MakeError(ErrorCode::RhiError, "vkCreateImageView failed");
    }

    if (!uploads.empty()) {
        uint64_t totalBytes = 0;
        for (const auto& u : uploads) {
            totalBytes = (totalBytes + 15ull) & ~15ull; // 16-byte align each subresource for BC blocks
            totalBytes += u.data.size();
        }

        if (totalBytes > 0) {
            if (!m_impl->EnsureStagingCapacity(totalBytes)) {
                vkDestroyImageView(m_impl->device, vkView, nullptr);
                vmaDestroyImage(m_impl->allocator, vkImg, vmaAlloc);
                return MakeError(ErrorCode::RhiError, "Failed to allocate texture staging buffer");
            }

            std::vector<VkBufferImageCopy> copies;
            copies.reserve(uploads.size());
            uint64_t offset = 0;
            auto* dstPtr = static_cast<std::byte*>(m_impl->stagingMapped);

            for (const auto& u : uploads) {
                offset = (offset + 15ull) & ~15ull;
                std::memcpy(dstPtr + offset, u.data.data(), u.data.size());

                VkBufferImageCopy c{};
                c.bufferOffset = offset;
                c.imageSubresource.aspectMask = aspect;
                c.imageSubresource.mipLevel = u.mipLevel;
                c.imageSubresource.baseArrayLayer = u.arrayLayer;
                c.imageSubresource.layerCount = 1;
                c.imageExtent = { std::max(1u, u.width), std::max(1u, u.height), 1u };
                copies.push_back(c);

                offset += u.data.size();
            }
            vmaFlushAllocation(m_impl->allocator, m_impl->stagingAlloc, 0, totalBytes);

            auto upRes = m_impl->SubmitImmediate([&](VkCommandBuffer cmd) {
                CmdTransitionImage(
                    cmd, vkImg, aspect,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_NONE, 0,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    0, imgInfo.mipLevels, 0, imgInfo.arrayLayers);

                vkCmdCopyBufferToImage(
                    cmd, m_impl->stagingBuf, vkImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    static_cast<uint32_t>(copies.size()), copies.data());

                CmdTransitionImage(
                    cmd, vkImg, aspect,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    0, imgInfo.mipLevels, 0, imgInfo.arrayLayers);
            });
            if (!upRes) {
                vkDestroyImageView(m_impl->device, vkView, nullptr);
                vmaDestroyImage(m_impl->allocator, vkImg, vmaAlloc);
                return std::unexpected(upRes.error());
            }
        }
    }

    uint32_t bindlessIdx = kInvalidBindlessIndex;
    if (desc.registerBindless && (desc.usage & kTextureUsageSampled) != 0u && desc.samples == SampleCount::Count1) {
        if (desc.isCubemap) {
            bindlessIdx = m_impl->AllocateCubemapIndex();
            if (bindlessIdx == kInvalidBindlessIndex) {
                vkDestroyImageView(m_impl->device, vkView, nullptr);
                vmaDestroyImage(m_impl->allocator, vkImg, vmaAlloc);
                return MakeError(ErrorCode::RhiError,
                                 "Bindless cubemap descriptor array exhausted (max={})",
                                 kMaxBindlessCubemaps);
            }
        } else {
            bindlessIdx = m_impl->AllocateBindlessIndex();
            if (bindlessIdx == kInvalidBindlessIndex) {
                vkDestroyImageView(m_impl->device, vkView, nullptr);
                vmaDestroyImage(m_impl->allocator, vkImg, vmaAlloc);
                return MakeError(ErrorCode::RhiError,
                                 "Bindless texture descriptor array exhausted (max={})",
                                 kMaxBindlessTextures);
            }
        }
        VkDescriptorImageInfo imgDesc{};
        imgDesc.imageView = vkView;
        imgDesc.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_impl->bindlessSet;
        write.dstBinding = desc.isCubemap ? 3u : 1u;
        write.dstArrayElement = bindlessIdx;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        write.pImageInfo = &imgDesc;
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
    slot.isCubemap = desc.isCubemap;
    slot.image = vkImg;
    slot.view = vkView;
    slot.allocation = vmaAlloc;
    slot.format = vkFmt;
    slot.usage = imgInfo.usage;
    slot.samples = imgInfo.samples;
    slot.width = imgInfo.extent.width;
    slot.height = imgInfo.extent.height;
    slot.mipLevels = imgInfo.mipLevels;
    slot.bindlessIndex = bindlessIdx;
    return TextureHandle{ idx, slot.generation };
}

void VkDeviceContext::DestroyTexture(TextureHandle handle) {
    if (!handle.IsValid() || handle.index >= m_impl->textures.size()) return;
    TextureSlot& slot = m_impl->textures[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    if (slot.bindlessIndex != kInvalidBindlessIndex) {
        if (slot.isCubemap) {
            m_impl->freeCubemapIndices.push_back(slot.bindlessIndex);
        } else {
            m_impl->freeBindlessIndices.push_back(slot.bindlessIndex);
        }
        slot.bindlessIndex = kInvalidBindlessIndex;
    }
    slot.isCubemap = false;
    vkDestroyImageView(m_impl->device, slot.view, nullptr);
    vmaDestroyImage(m_impl->allocator, slot.image, slot.allocation);
    slot.view = VK_NULL_HANDLE;
    slot.image = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.alive = false;
}

Result<PipelineHandle> VkDeviceContext::CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) {
    const bool hasColor = (desc.colorFormat != TextureFormat::Unknown);
    if (desc.vertexSpirv.empty() || (hasColor && desc.fragmentSpirv.empty())) {
        return MakeError(ErrorCode::InvalidFormat, "CreateGraphicsPipeline requires non-empty VS (and FS when color target is set)");
    }

    auto makeShaderModule = [&](std::span<const std::byte> spv) -> VkShaderModule {
        VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        info.codeSize = spv.size();
        info.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        vkCreateShaderModule(m_impl->device, &info, nullptr, &mod);
        return mod;
    };

    VkShaderModule vsMod = makeShaderModule(desc.vertexSpirv);
    VkShaderModule fsMod = desc.fragmentSpirv.empty() ? VK_NULL_HANDLE : makeShaderModule(desc.fragmentSpirv);
    if (vsMod == VK_NULL_HANDLE || (!desc.fragmentSpirv.empty() && fsMod == VK_NULL_HANDLE)) {
        if (vsMod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, vsMod, nullptr);
        if (fsMod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, fsMod, nullptr);
        return MakeError(ErrorCode::RhiError, "vkCreateShaderModule failed");
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    uint32_t stageCount = 1u;
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vsMod;
    stages[0].pName = "VSMain";
    if (fsMod != VK_NULL_HANDLE) {
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fsMod;
        stages[1].pName = "PSMain";
        stageCount = 2u;
    }

    std::vector<VkVertexInputBindingDescription> vkBindings;
    vkBindings.reserve(desc.vertexBindings.size());
    for (const auto& b : desc.vertexBindings) {
        vkBindings.push_back({ b.binding, b.stride, VK_VERTEX_INPUT_RATE_VERTEX });
    }

    std::vector<VkVertexInputAttributeDescription> vkAttrs;
    vkAttrs.reserve(desc.vertexAttributes.size());
    for (const auto& a : desc.vertexAttributes) {
        vkAttrs.push_back({ a.location, a.binding, ToVkVertexFormat(a.format), a.offset });
    }

    VkPipelineVertexInputStateCreateInfo vi{ VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
    vi.vertexBindingDescriptionCount = static_cast<uint32_t>(vkBindings.size());
    vi.pVertexBindingDescriptions = vkBindings.data();
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(vkAttrs.size());
    vi.pVertexAttributeDescriptions = vkAttrs.data();

    VkPipelineInputAssemblyStateCreateInfo ia{ VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{ VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{ VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = ToVkCullMode(desc.cullMode);
    rs.frontFace = desc.frontFaceCCW ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{ VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
    ms.rasterizationSamples = ToVkSamples(desc.samples);
    ms.alphaToCoverageEnable = desc.alphaToCoverage ? VK_TRUE : VK_FALSE;

    VkPipelineDepthStencilStateCreateInfo ds{ VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
    ds.depthTestEnable = desc.depthTestEnable ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = desc.depthWriteEnable ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = ToVkCompareOp(desc.depthCompare);

    VkPipelineColorBlendAttachmentState cbAtt{};
    cbAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (desc.blendMode == BlendMode::AlphaBlend) {
        cbAtt.blendEnable = VK_TRUE;
        cbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
        cbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
    } else if (desc.blendMode == BlendMode::Additive) {
        cbAtt.blendEnable = VK_TRUE;
        cbAtt.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        cbAtt.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cbAtt.colorBlendOp = VK_BLEND_OP_ADD;
        cbAtt.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbAtt.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbAtt.alphaBlendOp = VK_BLEND_OP_ADD;
    }

    VkPipelineColorBlendStateCreateInfo cb{ VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
    cb.attachmentCount = hasColor ? 1u : 0u;
    cb.pAttachments = hasColor ? &cbAtt : nullptr;

    VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dyn{ VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;

    VkFormat colorVkFmt = ToVkFormat(desc.colorFormat);
    VkFormat depthVkFmt = ToVkFormat(desc.depthFormat);

    VkPipelineRenderingCreateInfo rendInfo{ VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
    rendInfo.colorAttachmentCount = (colorVkFmt != VK_FORMAT_UNDEFINED) ? 1u : 0u;
    rendInfo.pColorAttachmentFormats = (colorVkFmt != VK_FORMAT_UNDEFINED) ? &colorVkFmt : nullptr;
    rendInfo.depthAttachmentFormat = depthVkFmt;

    VkGraphicsPipelineCreateInfo gpInfo{ VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
    gpInfo.pNext = &rendInfo;
    gpInfo.stageCount = stageCount;
    gpInfo.pStages = stages;
    gpInfo.pVertexInputState = &vi;
    gpInfo.pInputAssemblyState = &ia;
    gpInfo.pViewportState = &vp;
    gpInfo.pRasterizationState = &rs;
    gpInfo.pMultisampleState = &ms;
    gpInfo.pDepthStencilState = &ds;
    gpInfo.pColorBlendState = &cb;
    gpInfo.pDynamicState = &dyn;
    gpInfo.layout = m_impl->sharedPipelineLayout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult res = vkCreateGraphicsPipelines(m_impl->device, m_impl->pipelineCache, 1, &gpInfo, nullptr, &pipeline);

    vkDestroyShaderModule(m_impl->device, vsMod, nullptr);
    if (fsMod != VK_NULL_HANDLE) vkDestroyShaderModule(m_impl->device, fsMod, nullptr);

    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vkCreateGraphicsPipelines failed (VkResult {})", static_cast<int>(res));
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

Result<PipelineHandle> VkDeviceContext::CreateComputePipeline(const ComputePipelineDesc& desc) {
    if (desc.computeSpirv.empty()) {
        return MakeError(ErrorCode::InvalidFormat, "CreateComputePipeline requires non-empty SPIR-V");
    }

    VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    info.codeSize = desc.computeSpirv.size();
    info.pCode = reinterpret_cast<const uint32_t*>(desc.computeSpirv.data());
    VkShaderModule csMod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_impl->device, &info, nullptr, &csMod) != VK_SUCCESS || csMod == VK_NULL_HANDLE) {
        return MakeError(ErrorCode::RhiError, "vkCreateShaderModule (compute) failed");
    }

    VkComputePipelineCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = csMod;
    cpInfo.stage.pName = "CSMain";
    cpInfo.layout = m_impl->sharedPipelineLayout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult res = vkCreateComputePipelines(m_impl->device, m_impl->pipelineCache, 1, &cpInfo, nullptr, &pipeline);
    vkDestroyShaderModule(m_impl->device, csMod, nullptr);
    if (res != VK_SUCCESS) {
        return MakeError(ErrorCode::RhiError, "vkCreateComputePipelines failed (VkResult {})", static_cast<int>(res));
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

void VkDeviceContext::DestroyPipeline(PipelineHandle handle) {
    if (!handle.IsValid() || handle.index >= m_impl->pipelines.size()) return;
    PipelineSlot& slot = m_impl->pipelines[handle.index];
    if (!slot.alive || slot.generation != handle.generation) return;
    vkDestroyPipeline(m_impl->device, slot.pipeline, nullptr);
    slot.pipeline = VK_NULL_HANDLE;
    slot.alive = false;
}

VkBuffer VkDeviceContext::GetVkBuffer(BufferHandle handle) const noexcept {
    if (!handle.IsValid() || handle.index >= m_impl->buffers.size()) return VK_NULL_HANDLE;
    const auto& s = m_impl->buffers[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.buffer : VK_NULL_HANDLE;
}

VkTextureInfo VkDeviceContext::GetVkTexture(TextureHandle handle) const noexcept {
    if (!handle.IsValid() || handle.index >= m_impl->textures.size()) return {};
    const auto& s = m_impl->textures[handle.index];
    if (!s.alive || s.generation != handle.generation) return {};
    return VkTextureInfo{ s.image, s.view, s.format, s.width, s.height, s.mipLevels, s.bindlessIndex };
}

uint32_t VkDeviceContext::GetBindlessIndex(TextureHandle handle) const noexcept {
    return GetVkTexture(handle).bindlessIndex;
}

VkPipeline VkDeviceContext::GetVkPipeline(PipelineHandle handle) const noexcept {
    if (!handle.IsValid() || handle.index >= m_impl->pipelines.size()) return VK_NULL_HANDLE;
    const auto& s = m_impl->pipelines[handle.index];
    return (s.alive && s.generation == handle.generation) ? s.pipeline : VK_NULL_HANDLE;
}

VkPipelineLayout VkDeviceContext::SharedPipelineLayout() const noexcept { return m_impl->sharedPipelineLayout; }
VkDescriptorSet VkDeviceContext::BindlessDescriptorSet() const noexcept { return m_impl->bindlessSet; }

void VkDeviceContext::BindGlobalStorageBuffer(BufferHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindlessSet == VK_NULL_HANDLE) return;
    const VkBuffer buf = GetVkBuffer(handle);
    if (buf == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buf;
    bufInfo.offset = 0;
    bufInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindlessSet;
    write.dstBinding = 2;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

void VkDeviceContext::BindGlobalUniformBuffer(BufferHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindlessSet == VK_NULL_HANDLE) return;
    const VkBuffer buf = GetVkBuffer(handle);
    if (buf == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buf;
    bufInfo.offset = 0;
    bufInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindlessSet;
    write.dstBinding = 4;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

void VkDeviceContext::BindGlobalExposureBuffer(BufferHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindlessSet == VK_NULL_HANDLE) return;
    const VkBuffer buf = GetVkBuffer(handle);
    if (buf == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buf;
    bufInfo.offset = 0;
    bufInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindlessSet;
    write.dstBinding = 5;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

void VkDeviceContext::BindGlobalWaterMaterialsBuffer(BufferHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindlessSet == VK_NULL_HANDLE) return;
    const VkBuffer buf = GetVkBuffer(handle);
    if (buf == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buf;
    bufInfo.offset = 0;
    bufInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindlessSet;
    write.dstBinding = 6;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

void VkDeviceContext::BindGlobalDepthMsaa(TextureHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindlessSet == VK_NULL_HANDLE) return;
    const VkTextureInfo info = GetVkTexture(handle);
    if (info.view == VK_NULL_HANDLE) return;

    VkDescriptorImageInfo imgInfo{};
    imgInfo.imageView = info.view;
    imgInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindlessSet;
    write.dstBinding = 7;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    write.pImageInfo = &imgInfo;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

void VkDeviceContext::BindGlobalLightsBuffer(BufferHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindlessSet == VK_NULL_HANDLE) return;
    const VkBuffer buf = GetVkBuffer(handle);
    if (buf == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buf;
    bufInfo.offset = 0;
    bufInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindlessSet;
    write.dstBinding = 8;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

void VkDeviceContext::BindGlobalClusterBuffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindlessSet == VK_NULL_HANDLE) return;
    const VkBuffer bAabbs = GetVkBuffer(aabbs);
    const VkBuffer bGrid = GetVkBuffer(grid);
    const VkBuffer bIndices = GetVkBuffer(indices);
    if (bAabbs == VK_NULL_HANDLE || bGrid == VK_NULL_HANDLE || bIndices == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo infos[3]{
        { bAabbs, 0, VK_WHOLE_SIZE },
        { bGrid, 0, VK_WHOLE_SIZE },
        { bIndices, 0, VK_WHOLE_SIZE },
    };
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_impl->bindlessSet;
        writes[i].dstBinding = 9u + i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(m_impl->device, 3, writes, 0, nullptr);
}

void VkDeviceContext::BindGlobalBoneMatricesBuffer(BufferHandle handle) {
    if (!m_impl || m_impl->device == VK_NULL_HANDLE || m_impl->bindlessSet == VK_NULL_HANDLE) return;
    const VkBuffer buf = GetVkBuffer(handle);
    if (buf == VK_NULL_HANDLE) return;

    VkDescriptorBufferInfo bufInfo{};
    bufInfo.buffer = buf;
    bufInfo.offset = 0;
    bufInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
    write.dstSet = m_impl->bindlessSet;
    write.dstBinding = 12;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufInfo;
    vkUpdateDescriptorSets(m_impl->device, 1, &write, 0, nullptr);
}

bool VkDeviceContext::SupportsSampledMsaaDepth() const noexcept {
    return m_impl && m_impl->supportsSampledMsaaDepth;
}

bool VkDeviceContext::SupportsDemoteToHelperInvocation() const noexcept {
    return m_impl && m_impl->supportsDemoteToHelperInvocation;
}

VkFormat VkDeviceContext::SwapchainVkFormat() const noexcept { return m_impl->swapchainVkFormat; }
TextureFormat VkDeviceContext::SwapchainFormat() const noexcept { return m_impl->swapchainFormat; }
uint32_t VkDeviceContext::SwapchainWidth() const noexcept { return m_impl->swapchainExtent.width; }
uint32_t VkDeviceContext::SwapchainHeight() const noexcept { return m_impl->swapchainExtent.height; }

bool VkDeviceContext::SupportsFormatAsHdrColorTarget(TextureFormat format) const noexcept {
    if (!m_impl || m_impl->physicalDevice == VK_NULL_HANDLE) return false;
    const VkFormat vkFmt = ToVkFormat(format);
    if (vkFmt == VK_FORMAT_UNDEFINED) return false;
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(m_impl->physicalDevice, vkFmt, &props);
    constexpr VkFormatFeatureFlags kRequired =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    return (props.optimalTilingFeatures & kRequired) == kRequired;
}

VkDevice VkDeviceContext::RawDevice() const noexcept {
    return m_impl ? m_impl->device : VK_NULL_HANDLE;
}

float VkDeviceContext::TimestampPeriodNs() const noexcept {
    if (!m_impl || m_impl->timestampValidBits == 0u) return 0.0f;
    return m_impl->timestampPeriodNs;
}

uint32_t VkDeviceContext::TimestampValidBits() const noexcept {
    return m_impl ? m_impl->timestampValidBits : 0u;
}

void VkDeviceContext::TrimUploadStaging() {
    if (m_impl) {
        m_impl->ReleaseStaging();
    }
}

void VkDeviceContext::CmdTransitionImage(
    VkCommandBuffer cmd,
    VkImage image,
    VkImageAspectFlags aspect,
    VkImageLayout oldLayout,
    VkImageLayout newLayout,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess,
    uint32_t baseMip,
    uint32_t mipCount,
    uint32_t baseLayer,
    uint32_t layerCount) noexcept {

    VkImageMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.image = image;
    barrier.subresourceRange = { aspect, baseMip, mipCount, baseLayer, layerCount };

    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void VkDeviceContext::CmdSetNegativeYViewportAndScissor(
    VkCommandBuffer cmd,
    uint32_t width,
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
