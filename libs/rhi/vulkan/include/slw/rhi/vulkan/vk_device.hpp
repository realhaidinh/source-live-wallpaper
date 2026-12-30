#pragma once

#include "slw/core/error.hpp"
#include "slw/rhi/device.hpp"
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

using slw::rhi::k_frames_in_flight;
using slw::rhi::k_max_bindless_textures;
using slw::rhi::k_max_push_constant_bytes;
using slw::rhi::k_rt_geo_buffer_count;
using slw::rhi::k_rt_ring_slots;
using slw::rhi::k_rt_tlas_slots;
using slw::rhi::k_rw_tex2d_float_slots;
using slw::rhi::k_rw_tex2d_slots;
using slw::rhi::load_spirv_file;

// Standalone loader check (used by M1 daemon scaffold).
[[nodiscard]] VoidResult probe_vulkan_loader();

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

struct VkTextureInfo {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 1;
    uint32_t bindless_index = k_invalid_bindless_index;
};

// Vulkan 1.3 implementation of slw::rhi::IDevice:
// - Dynamic Rendering + Synchronization2 + Bindless Descriptor Indexing (Set 0)
// - VMA allocator + one-shot staging uploader
// - Per-swapchain-image renderFinished semaphores (zero validation warnings)
class VkDeviceContext final : public IDevice {
public:
    VkDeviceContext();
    ~VkDeviceContext() override;

    VkDeviceContext(const VkDeviceContext&) = delete;
    VkDeviceContext& operator=(const VkDeviceContext&) = delete;

    [[nodiscard]] VoidResult initialize(const DeviceCreateInfo& info);
    [[nodiscard]] VoidResult initialize(const rhi::DeviceCreateInfo& info);
    void shutdown() override;
    void save_pipeline_cache() const override;

    [[nodiscard]] VoidResult resize_swapchain(uint32_t width, uint32_t height) override;
    // Switches between uncapped non-blocking present (MAILBOX -> IMMEDIATE -> FIFO_RELAXED) and FIFO VSync.
    // Recreates the swapchain only when the setting changes.
    [[nodiscard]] VoidResult set_prefer_mailbox_present(bool enable) override;
    void wait_idle() const override;

    // Frame lifecycle
    // Returns false (with Result OK) if window is minimized or swapchain was recreated.
    [[nodiscard]] Result<bool> begin_frame(FrameContext& out_frame) override;
    [[nodiscard]] VoidResult end_frame_and_present(const FrameContext& frame) override;

    // Resource creation / destruction
    [[nodiscard]] Result<BufferHandle> create_buffer(const BufferDesc& desc,
                                                     std::span<const std::byte> initial_data = {}) override;
    void destroy_buffer(BufferHandle handle) override;

    [[nodiscard]] Result<TextureHandle> create_texture(const TextureDesc& desc,
                                                       std::span<const TextureSubresourceUpload> uploads = {}) override;
    void destroy_texture(TextureHandle handle) override;

    [[nodiscard]] Result<PipelineHandle> create_graphics_pipeline(const GraphicsPipelineDesc& desc) override;
    [[nodiscard]] Result<std::vector<PipelineHandle>>
    create_graphics_pipelines(std::span<const GraphicsPipelineDesc> descs, ThreadPool* pool = nullptr) override;
    [[nodiscard]] Result<std::unique_ptr<IPipelineBatch>>
    begin_graphics_pipeline_batch(std::span<const GraphicsPipelineDesc> descs, ThreadPool* pool,
                                  JobPriority priority = JobPriority::Background) override;
    [[nodiscard]] Result<PipelineHandle> create_compute_pipeline(const ComputePipelineDesc& desc) override;
    [[nodiscard]] Result<PipelineHandle> create_ray_tracing_pipeline(const RayTracingPipelineDesc& desc) override;
    [[nodiscard]] VoidResult get_ray_tracing_shader_group_handles(PipelineHandle pipeline, uint32_t first_group,
                                                                  uint32_t group_count,
                                                                  std::span<std::byte> out_handles) const override;
    void destroy_pipeline(PipelineHandle handle) override;

    [[nodiscard]] Result<AccelerationStructureHandle>
    create_acceleration_structure(AccelerationStructureType type, uint64_t size_bytes,
                                  std::string_view debug_name = {}) override;
    void destroy_acceleration_structure(AccelerationStructureHandle handle) override;
    [[nodiscard]] AccelerationStructureBuildSizes
    get_acceleration_structure_build_sizes(const AccelerationStructureBuildDesc& desc,
                                           std::span<const uint32_t> max_primitive_counts) const noexcept override;

    [[nodiscard]] Result<QueryPoolHandle> create_query_pool(const QueryPoolDesc& desc) override;
    void destroy_query_pool(QueryPoolHandle handle) override;
    [[nodiscard]] bool get_query_pool_results(QueryPoolHandle handle, uint32_t first_query, uint32_t query_count,
                                              std::span<uint64_t> out_values) const override;

    // Resource inspection (IDevice)
    [[nodiscard]] void* get_buffer_mapped_ptr(BufferHandle handle) const noexcept override;
    [[nodiscard]] DeviceAddress get_buffer_device_address(BufferHandle handle) const noexcept override;
    [[nodiscard]] DeviceAddress get_as_device_address(AccelerationStructureHandle handle) const noexcept override;
    [[nodiscard]] TextureInfo get_texture_info(TextureHandle handle) const noexcept override;
    [[nodiscard]] uint32_t get_bindless_index(TextureHandle handle) const noexcept override;

    // Vulkan-specific inspection helpers (used internally and by Vulkan-specific tests)
    [[nodiscard]] VkBuffer get_vk_buffer(BufferHandle handle) const noexcept;
    [[nodiscard]] VkAccelerationStructureKHR
    get_vk_acceleration_structure(AccelerationStructureHandle handle) const noexcept;
    [[nodiscard]] VkTextureInfo get_vk_texture(TextureHandle handle) const noexcept;
    [[nodiscard]] VkImageView get_vk_texture_view(TextureHandle handle) const noexcept;
    [[nodiscard]] VkPipeline get_vk_pipeline(PipelineHandle handle) const noexcept;

    // Reads back a 1x BGRA8/RGBA8 texture (must have k_texture_usage_transfer_src) into tightly packed BGRA8 bytes.
    // Restores the image to current_layout after the copy.
    [[nodiscard]] VoidResult readback_texture_bgra8(TextureHandle handle, ImageLayout current_layout,
                                                    std::vector<uint8_t>& out_bgra8, uint32_t& out_width,
                                                    uint32_t& out_height) override;

    // Executes a one-shot command list synchronously on the graphics queue (used for offscreen capture).
    [[nodiscard]] VoidResult submit_one_shot(const std::function<void(ICommandList&)>& record_fn) override;

    [[nodiscard]] VkPipelineLayout shared_pipeline_layout() const noexcept;
    [[nodiscard]] VkPipelineLayout rt_pipeline_layout() const noexcept;
    [[nodiscard]] VkDescriptorSet bindless_descriptor_set() const noexcept;
    void bind_global_storage_buffer(BufferHandle handle) override;
    void bind_global_uniform_buffer(BufferHandle handle) override;
    void bind_global_exposure_buffer(BufferHandle handle) override;
    void bind_global_water_materials_buffer(BufferHandle handle) override;
    void bind_global_depth_msaa(TextureHandle handle) override;
    [[nodiscard]] VoidResult set_texture_filter(TextureFilter filter) override;
    void bind_global_lights_buffer(BufferHandle handle) override;
    void bind_global_cluster_buffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices) override;
    void bind_global_bone_matrices_buffer(BufferHandle handle) override;
    void bind_global_cubemap_probes_buffer(BufferHandle handle) override;
    void bind_global_draw_data_buffers(BufferHandle world_draws, BufferHandle prop_draws) override;
    void bind_global_shadow_resources(BufferHandle slots_buf, TextureHandle atlas_tex) override;
    void bind_global_froxel_textures(TextureHandle scatter_a, TextureHandle scatter_b,
                                     TextureHandle integrated) override;
    void bind_global_rw_texture_2d(uint32_t slot, TextureHandle handle) override;
    void bind_global_rw_texture_2d_float(uint32_t slot, TextureHandle handle) override;
    void bind_global_tlas(uint32_t slot, AccelerationStructureHandle handle) override;
    void bind_global_rt_skin_buffers(BufferHandle src_skinned_vb,
                                     std::span<const BufferHandle, k_rt_ring_slots> dst_pos_buffers) override;
    void bind_global_rt_scene_buffers(BufferHandle instances_buf, BufferHandle geoms_buf,
                                      std::span<const BufferHandle, k_rt_geo_buffer_count> geo_buffers) override;
    [[nodiscard]] VkFormat swapchain_vk_format() const noexcept;
    [[nodiscard]] TextureFormat swapchain_format() const noexcept override;
    [[nodiscard]] uint32_t swapchain_width() const noexcept override;
    [[nodiscard]] uint32_t swapchain_height() const noexcept override;
    [[nodiscard]] bool supports_format_as_hdr_color_target(TextureFormat format) const noexcept override;
    [[nodiscard]] bool supports_format_as_storage_image(TextureFormat format) const noexcept override;
    [[nodiscard]] SampleCount clamp_supported_msaa(SampleCount requested,
                                                   TextureFormat color_fmt) const noexcept override;
    [[nodiscard]] bool supports_sampled_depth(SampleCount samples) const noexcept override;
    [[nodiscard]] bool supports_sampled_msaa_depth() const noexcept override;
    [[nodiscard]] bool supports_demote_to_helper_invocation() const noexcept override;
    [[nodiscard]] bool supports_multi_draw_indirect() const noexcept override;
    [[nodiscard]] bool supports_ray_query() const noexcept override;
    [[nodiscard]] bool supports_ray_tracing() const noexcept override;
    [[nodiscard]] RtPipelineProperties rt_pipeline_properties() const noexcept override;
    [[nodiscard]] uint32_t min_as_scratch_alignment() const noexcept override;
    [[nodiscard]] VkDevice raw_device() const noexcept;
    [[nodiscard]] float timestamp_period_ns() const noexcept override;
    [[nodiscard]] uint32_t timestamp_valid_bits() const noexcept override;
    void begin_upload_batch() override;
    [[nodiscard]] VoidResult end_upload_batch() override;
    void trim_upload_staging() override;

    // Convenience Vulkan command helpers (used internally)
    static void cmd_transition_image(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                                     VkImageLayout old_layout, VkImageLayout new_layout,
                                     VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                     VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access, uint32_t base_mip = 0,
                                     uint32_t mip_count = 1, uint32_t base_layer = 0,
                                     uint32_t layer_count = 1) noexcept;

    static void cmd_set_negative_y_viewport_and_scissor(VkCommandBuffer cmd, uint32_t width, uint32_t height) noexcept;

    struct Impl;

private:
    void bind_global_buffer(uint32_t binding, VkDescriptorType type, BufferHandle handle);

    std::unique_ptr<Impl> m_impl;
};

[[nodiscard]] VkFormat to_vk_format(TextureFormat fmt) noexcept;

} // namespace slw::rhi::vk
