#pragma once

#include "slw/core/error.hpp"
#include "slw/rhi/handles.hpp"
#include "slw/rhi/types.hpp"

#include <volk.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

struct HWND__;
using HWND = HWND__*;

namespace slw::rhi::vk {

inline constexpr uint32_t kFramesInFlight = 2;
inline constexpr uint32_t kMaxBindlessTextures = 2048;
inline constexpr uint32_t kMaxBindlessCubemaps = 128;
inline constexpr uint32_t kMaxPushConstantBytes = 128;

// Standalone loader check (used by M1 daemon scaffold).
[[nodiscard]] VoidResult ProbeVulkanLoader();

// Helper to load a compiled .spv shader file from disk.
[[nodiscard]] Result<std::vector<std::byte>> LoadSpirvFile(const std::filesystem::path& path);

struct DeviceCreateInfo {
    HWND hwnd = nullptr;
    uint32_t width = 1280;
    uint32_t height = 720;
    bool enableValidation = false;
    bool lowPriorityQueue = false;     // Request VK_QUEUE_GLOBAL_PRIORITY_LOW when supported (yields to DWM)
    bool preferMailboxPresent = false; // Prefer MAILBOX over FIFO to prevent DWM/VSync stalls under fps_cap
    std::filesystem::path pipelineCachePath; // Optional persistent VkPipelineCache file path
};

struct FrameContext {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkImage swapchainImage = VK_NULL_HANDLE;
    VkImageView swapchainView = VK_NULL_HANDLE;
    uint32_t swapchainImageIndex = 0;
    uint32_t frameSlot = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct VkTextureInfo {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevels = 1;
    uint32_t bindlessIndex = kInvalidBindlessIndex;
};

// Minimal Vulkan 1.3 RHI device:
// - Dynamic Rendering + Synchronization2 + Bindless Descriptor Indexing (Set 0)
// - VMA allocator + one-shot staging uploader
// - Per-swapchain-image renderFinished semaphores (zero validation warnings)
class VkDeviceContext {
public:
    VkDeviceContext();
    ~VkDeviceContext();

    VkDeviceContext(const VkDeviceContext&) = delete;
    VkDeviceContext& operator=(const VkDeviceContext&) = delete;

    [[nodiscard]] VoidResult Initialize(const DeviceCreateInfo& info);
    void Shutdown();
    void SavePipelineCache() const;

    [[nodiscard]] VoidResult ResizeSwapchain(uint32_t width, uint32_t height);
    void WaitIdle() const;

    // Frame lifecycle
    // Returns false in outAcquired (with VoidResult OK) if window is minimized or swapchain was recreated.
    [[nodiscard]] Result<bool> BeginFrame(FrameContext& outFrame);
    [[nodiscard]] VoidResult EndFrameAndPresent(const FrameContext& frame);

    // Resource creation / destruction
    [[nodiscard]] Result<BufferHandle> CreateBuffer(
        const BufferDesc& desc,
        std::span<const std::byte> initialData = {});
    void DestroyBuffer(BufferHandle handle);

    [[nodiscard]] Result<TextureHandle> CreateTexture(
        const TextureDesc& desc,
        std::span<const TextureSubresourceUpload> uploads = {});
    void DestroyTexture(TextureHandle handle);

    [[nodiscard]] Result<PipelineHandle> CreateGraphicsPipeline(const GraphicsPipelineDesc& desc);
    [[nodiscard]] Result<PipelineHandle> CreateComputePipeline(const ComputePipelineDesc& desc);
    void DestroyPipeline(PipelineHandle handle);

    // Accessors for M3.3 renderer command recording
    [[nodiscard]] VkBuffer GetVkBuffer(BufferHandle handle) const noexcept;
    [[nodiscard]] VkTextureInfo GetVkTexture(TextureHandle handle) const noexcept;
    [[nodiscard]] uint32_t GetBindlessIndex(TextureHandle handle) const noexcept;
    [[nodiscard]] VkPipeline GetVkPipeline(PipelineHandle handle) const noexcept;

    // Reads back a 1x BGRA8/RGBA8 texture (must have kTextureUsageTransferSrc) into tightly packed BGRA8 bytes.
    // Restores the image to currentLayout after the copy.
    [[nodiscard]] VoidResult ReadbackTextureBgra8(
        TextureHandle handle,
        VkImageLayout currentLayout,
        std::vector<uint8_t>& outBgra8,
        uint32_t& outWidth,
        uint32_t& outHeight);

    // Executes a one-shot command buffer synchronously on the graphics queue (used for offscreen capture).
    [[nodiscard]] VoidResult SubmitOneShot(const std::function<void(VkCommandBuffer)>& recordFn);

    [[nodiscard]] VkPipelineLayout SharedPipelineLayout() const noexcept;
    [[nodiscard]] VkDescriptorSet BindlessDescriptorSet() const noexcept;
    void BindGlobalStorageBuffer(BufferHandle handle);
    void BindGlobalUniformBuffer(BufferHandle handle);
    void BindGlobalExposureBuffer(BufferHandle handle);
    void BindGlobalWaterMaterialsBuffer(BufferHandle handle);
    // Updates Set 0 binding 7 (no UPDATE_AFTER_BIND_BIT); caller must ensure GPU is idle (e.g. WaitIdle).
    void BindGlobalDepthMsaa(TextureHandle handle);
    // Updates Set 0 bindings 8..12 (clustered forward + skeletal skinning SSBOs); caller must ensure GPU is idle.
    void BindGlobalLightsBuffer(BufferHandle handle);
    void BindGlobalClusterBuffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices);
    void BindGlobalBoneMatricesBuffer(BufferHandle handle);
    [[nodiscard]] VkFormat SwapchainVkFormat() const noexcept;
    [[nodiscard]] TextureFormat SwapchainFormat() const noexcept;
    [[nodiscard]] uint32_t SwapchainWidth() const noexcept;
    [[nodiscard]] uint32_t SwapchainHeight() const noexcept;
    [[nodiscard]] bool SupportsFormatAsHdrColorTarget(TextureFormat format) const noexcept;
    [[nodiscard]] bool SupportsSampledMsaaDepth() const noexcept;
    [[nodiscard]] bool SupportsDemoteToHelperInvocation() const noexcept;
    [[nodiscard]] VkDevice RawDevice() const noexcept;
    [[nodiscard]] float TimestampPeriodNs() const noexcept;
    [[nodiscard]] uint32_t TimestampValidBits() const noexcept;
    void TrimUploadStaging();

    // Convenience command helpers
    static void CmdTransitionImage(
        VkCommandBuffer cmd,
        VkImage image,
        VkImageAspectFlags aspect,
        VkImageLayout oldLayout,
        VkImageLayout newLayout,
        VkPipelineStageFlags2 srcStage,
        VkAccessFlags2 srcAccess,
        VkPipelineStageFlags2 dstStage,
        VkAccessFlags2 dstAccess,
        uint32_t baseMip = 0,
        uint32_t mipCount = 1,
        uint32_t baseLayer = 0,
        uint32_t layerCount = 1) noexcept;

    // Sets a Vulkan negative-height viewport matching Source/DirectX clip-space Y orientation.
    static void CmdSetNegativeYViewportAndScissor(
        VkCommandBuffer cmd,
        uint32_t width,
        uint32_t height) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

[[nodiscard]] VkFormat ToVkFormat(TextureFormat fmt) noexcept;

} // namespace slw::rhi::vk
