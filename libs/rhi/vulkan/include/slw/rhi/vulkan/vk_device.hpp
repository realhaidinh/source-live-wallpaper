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

inline constexpr uint32_t k_frames_in_flight = 2;
inline constexpr uint32_t k_rt_ring_slots = 3;
inline constexpr uint32_t k_rt_tlas_slots = 4; // 0..2 main world ring, 3 static 3D skybox
inline constexpr uint32_t k_rt_geo_buffer_count = 6; // world_vb, world_ib, prop_vb, prop_ib, skinned_vb, skinned_rt_ib
inline constexpr uint32_t k_rw_tex2d_slots = 24u;      // Set 0 binding 21 RWTexture2D<float4> slots
inline constexpr uint32_t k_rw_tex2d_float_slots = 8u; // Set 0 binding 23 RWTexture2D<float> slots
inline constexpr uint32_t k_max_bindless_textures = 2048;
inline constexpr uint32_t k_max_push_constant_bytes = 128;

// Standalone loader check (used by M1 daemon scaffold).
[[nodiscard]] VoidResult probe_vulkan_loader();

// Helper to load a compiled .spv shader file from disk.
[[nodiscard]] Result<std::vector<std::byte>> load_spirv_file(const std::filesystem::path& path);

struct DeviceCreateInfo {
    HWND hwnd = nullptr;
    uint32_t width = 1280;
    uint32_t height = 720;
    bool enable_validation = false;
    bool low_priority_queue = false;     // Request VK_QUEUE_GLOBAL_PRIORITY_LOW when supported (yields to DWM)
    bool prefer_mailbox_present = false; // Prefer MAILBOX over FIFO to prevent DWM/VSync stalls under fps_cap
    bool pipeline_statistics = false;
    std::filesystem::path pipeline_cache_path; // Optional persistent VkPipelineCache file path
};

struct FrameContext {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkImage swapchain_image = VK_NULL_HANDLE;
    VkImageView swapchain_view = VK_NULL_HANDLE;
    uint32_t swapchain_image_index = 0;
    uint32_t frame_slot = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct VkTextureInfo {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    uint32_t bindless_index = k_invalid_bindless_index;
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

    [[nodiscard]] VoidResult initialize(const DeviceCreateInfo& info);
    void shutdown();
    void save_pipeline_cache() const;

    [[nodiscard]] VoidResult resize_swapchain(uint32_t width, uint32_t height);
    // Switches between uncapped non-blocking present (MAILBOX -> IMMEDIATE -> FIFO_RELAXED) and FIFO VSync.
    // Recreates the swapchain only when the setting changes.
    [[nodiscard]] VoidResult set_prefer_mailbox_present(bool enable);
    void wait_idle() const;

    // Frame lifecycle
    // Returns false (with Result OK) if window is minimized or swapchain was recreated.
    [[nodiscard]] Result<bool> begin_frame(FrameContext& out_frame);
    [[nodiscard]] VoidResult end_frame_and_present(const FrameContext& frame);

    // Resource creation / destruction
    [[nodiscard]] Result<BufferHandle> create_buffer(const BufferDesc& desc,
                                                     std::span<const std::byte> initial_data = {});
    void destroy_buffer(BufferHandle handle);

    [[nodiscard]] Result<TextureHandle> create_texture(const TextureDesc& desc,
                                                       std::span<const TextureSubresourceUpload> uploads = {});
    void destroy_texture(TextureHandle handle);

    [[nodiscard]] Result<PipelineHandle> create_graphics_pipeline(const GraphicsPipelineDesc& desc);
    [[nodiscard]] Result<PipelineHandle> create_compute_pipeline(const ComputePipelineDesc& desc);
    [[nodiscard]] Result<PipelineHandle> create_ray_tracing_pipeline(const RayTracingPipelineDesc& desc);
    [[nodiscard]] VoidResult get_ray_tracing_shader_group_handles(PipelineHandle pipeline, uint32_t first_group,
                                                                  uint32_t group_count,
                                                                  std::span<std::byte> out_handles) const;
    void destroy_pipeline(PipelineHandle handle);

    [[nodiscard]] Result<AccelerationStructureHandle>
    create_acceleration_structure(VkAccelerationStructureTypeKHR type, uint64_t size_bytes,
                                  std::string_view debug_name = {});
    void destroy_acceleration_structure(AccelerationStructureHandle handle);

    // Accessors for M3.3 renderer command recording
    [[nodiscard]] VkBuffer get_vk_buffer(BufferHandle handle) const noexcept;
    [[nodiscard]] void* get_buffer_mapped_ptr(BufferHandle handle) const noexcept;
    [[nodiscard]] VkDeviceAddress get_buffer_device_address(BufferHandle handle) const noexcept;
    [[nodiscard]] VkAccelerationStructureKHR
    get_vk_acceleration_structure(AccelerationStructureHandle handle) const noexcept;
    [[nodiscard]] VkDeviceAddress get_as_device_address(AccelerationStructureHandle handle) const noexcept;
    [[nodiscard]] VkTextureInfo get_vk_texture(TextureHandle handle) const noexcept;
    [[nodiscard]] VkImageView get_vk_texture_view(TextureHandle handle) const noexcept;
    [[nodiscard]] uint32_t get_bindless_index(TextureHandle handle) const noexcept;
    [[nodiscard]] VkPipeline get_vk_pipeline(PipelineHandle handle) const noexcept;

    // Reads back a 1x BGRA8/RGBA8 texture (must have k_texture_usage_transfer_src) into tightly packed BGRA8 bytes.
    // Restores the image to current_layout after the copy.
    [[nodiscard]] VoidResult readback_texture_bgra8(TextureHandle handle, VkImageLayout current_layout,
                                                    std::vector<uint8_t>& out_bgra8, uint32_t& out_width,
                                                    uint32_t& out_height);

    // Executes a one-shot command buffer synchronously on the graphics queue (used for offscreen capture).
    [[nodiscard]] VoidResult submit_one_shot(const std::function<void(VkCommandBuffer)>& record_fn);

    [[nodiscard]] VkPipelineLayout shared_pipeline_layout() const noexcept;
    [[nodiscard]] VkPipelineLayout rt_pipeline_layout() const noexcept;
    [[nodiscard]] VkDescriptorSet bindless_descriptor_set() const noexcept;
    void bind_global_storage_buffer(BufferHandle handle);
    void bind_global_uniform_buffer(BufferHandle handle);
    void bind_global_exposure_buffer(BufferHandle handle);
    void bind_global_water_materials_buffer(BufferHandle handle);
    // Updates Set 0 binding 7 (no UPDATE_AFTER_BIND_BIT); caller must ensure GPU is idle (e.g. wait_idle).
    void bind_global_depth_msaa(TextureHandle handle);
    // Updates Set 0 binding 0 slot 0 (LinearWrapAniso); caller must ensure GPU is idle (e.g. wait_idle).
    [[nodiscard]] VoidResult set_texture_filter(TextureFilter filter);
    // Updates Set 0 bindings 8..12 (clustered forward + skeletal skinning SSBOs); caller must ensure GPU is idle.
    void bind_global_lights_buffer(BufferHandle handle);
    void bind_global_cluster_buffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices);
    void bind_global_bone_matrices_buffer(BufferHandle handle);
    void bind_global_cubemap_probes_buffer(BufferHandle handle);
    void bind_global_draw_data_buffers(BufferHandle world_draws, BufferHandle prop_draws);
    // Updates Set 0 bindings 15..16 (shadow slots SSBO + shadow atlas sampled depth image); caller must ensure GPU is idle.
    void bind_global_shadow_resources(BufferHandle slots_buf, TextureHandle atlas_tex);
    // Updates Set 0 bindings 17..20 (froxel 3D storage & sampled ping-pong images); caller must ensure GPU is idle.
    void bind_global_froxel_textures(TextureHandle scatter_a, TextureHandle scatter_b, TextureHandle integrated);
    // Updates Set 0 binding 21 slot [0..15] (RWTexture2D<float4>, UPDATE_AFTER_BIND).
    void bind_global_rw_texture_2d(uint32_t slot, TextureHandle handle);
    // Updates Set 0 binding 23 slot [0..7] (RWTexture2D<float>, UPDATE_AFTER_BIND).
    void bind_global_rw_texture_2d_float(uint32_t slot, TextureHandle handle);
    // Updates Set 0 binding 24 slot [0..3] (TLAS array: 0..2 main ring, 3 static sky3d); caller must ensure GPU is idle.
    void bind_global_tlas(uint32_t slot, AccelerationStructureHandle handle);
    // Updates Set 0 bindings 25..26 (RT compute skinning src & 3-slot dst buffers); caller must ensure GPU is idle.
    void bind_global_rt_skin_buffers(BufferHandle src_skinned_vb,
                                     std::span<const BufferHandle, k_rt_ring_slots> dst_pos_buffers);
    // Updates Set 0 bindings 27..29 (RT instance meta, geometry meta, and 6 read-only scene VB/IB buffers).
    void bind_global_rt_scene_buffers(BufferHandle instances_buf, BufferHandle geoms_buf,
                                      std::span<const BufferHandle, k_rt_geo_buffer_count> geo_buffers);
    [[nodiscard]] VkFormat swapchain_vk_format() const noexcept;
    [[nodiscard]] TextureFormat swapchain_format() const noexcept;
    [[nodiscard]] uint32_t swapchain_width() const noexcept;
    [[nodiscard]] uint32_t swapchain_height() const noexcept;
    [[nodiscard]] bool supports_format_as_hdr_color_target(TextureFormat format) const noexcept;
    [[nodiscard]] bool supports_format_as_storage_image(TextureFormat format) const noexcept;
    [[nodiscard]] SampleCount clamp_supported_msaa(SampleCount requested, TextureFormat color_fmt) const noexcept;
    [[nodiscard]] bool supports_sampled_depth(SampleCount samples) const noexcept;
    [[nodiscard]] bool supports_sampled_msaa_depth() const noexcept;
    [[nodiscard]] bool supports_demote_to_helper_invocation() const noexcept;
    [[nodiscard]] bool supports_multi_draw_indirect() const noexcept;
    [[nodiscard]] bool supports_ray_query() const noexcept;
    [[nodiscard]] bool supports_ray_tracing() const noexcept;
    [[nodiscard]] RtPipelineProperties rt_pipeline_properties() const noexcept;
    [[nodiscard]] uint32_t min_as_scratch_alignment() const noexcept;
    [[nodiscard]] VkDevice raw_device() const noexcept;
    [[nodiscard]] float timestamp_period_ns() const noexcept;
    [[nodiscard]] uint32_t timestamp_valid_bits() const noexcept;
    void begin_upload_batch();
    [[nodiscard]] VoidResult end_upload_batch();
    void trim_upload_staging();

    // Convenience command helpers
    static void cmd_transition_image(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                                     VkImageLayout old_layout, VkImageLayout new_layout,
                                     VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                     VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access, uint32_t base_mip = 0,
                                     uint32_t mip_count = 1, uint32_t base_layer = 0,
                                     uint32_t layer_count = 1) noexcept;

    // Sets a Vulkan negative-height viewport matching Source/DirectX clip-space Y orientation.
    static void cmd_set_negative_y_viewport_and_scissor(VkCommandBuffer cmd, uint32_t width, uint32_t height) noexcept;

private:
    void bind_global_buffer(uint32_t binding, VkDescriptorType type, BufferHandle handle);

    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

[[nodiscard]] VkFormat to_vk_format(TextureFormat fmt) noexcept;

} // namespace slw::rhi::vk
