#pragma once

#include "slw/core/error.hpp"
#include "slw/rhi/device.hpp"
#include "slw/rhi/handles.hpp"
#include "slw/rhi/types.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace slw::rhi::d3d12 {

// DirectX 12 implementation of slw::rhi::IDevice:
// - Shader Model 6.6 + Bindless CBV/SRV/UAV Descriptor Heap + Root Constants (128 B)
// - DXGI Flip-Discard Swapchain with tearing/VSync support
// - Hardware Ray Tracing (DXR 1.1: RayQuery + StateObject RT pipelines + BLAS/TLAS)
// - Batched & parallel graphics pipeline compilation
class D3D12DeviceContext final : public IDevice {
public:
    D3D12DeviceContext();
    ~D3D12DeviceContext() override;

    D3D12DeviceContext(const D3D12DeviceContext&) = delete;
    D3D12DeviceContext& operator=(const D3D12DeviceContext&) = delete;

    [[nodiscard]] VoidResult initialize(const rhi::DeviceCreateInfo& info);
    void shutdown() override;
    void save_pipeline_cache() const override;

    [[nodiscard]] VoidResult resize_swapchain(uint32_t width, uint32_t height) override;
    [[nodiscard]] VoidResult set_prefer_mailbox_present(bool enable) override;
    void wait_idle() const override;

    // Frame lifecycle
    [[nodiscard]] Result<bool> begin_frame(FrameContext& out_frame) override;
    [[nodiscard]] VoidResult end_frame_and_present(const FrameContext& frame) override;

    // Resource creation / destruction
    [[nodiscard]] Result<BufferHandle> create_buffer(const BufferDesc& desc,
                                                     std::span<const std::byte> initial_data = {}) override;
    void destroy_buffer(BufferHandle handle) override;

    [[nodiscard]] Result<TextureHandle>
    create_texture(const TextureDesc& desc, std::span<const TextureSubresourceUpload> uploads = {}) override;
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

    // Resource inspection
    [[nodiscard]] void* get_buffer_mapped_ptr(BufferHandle handle) const noexcept override;
    [[nodiscard]] DeviceAddress get_buffer_device_address(BufferHandle handle) const noexcept override;
    [[nodiscard]] DeviceAddress get_as_device_address(AccelerationStructureHandle handle) const noexcept override;
    [[nodiscard]] TextureInfo get_texture_info(TextureHandle handle) const noexcept override;
    [[nodiscard]] uint32_t get_bindless_index(TextureHandle handle) const noexcept override;

    // Readback & synchronous one-shot execution
    [[nodiscard]] VoidResult readback_texture_bgra8(TextureHandle handle, ImageLayout current_layout,
                                                    std::vector<uint8_t>& out_bgra8, uint32_t& out_width,
                                                    uint32_t& out_height) override;
    [[nodiscard]] VoidResult submit_one_shot(const std::function<void(ICommandList&)>& record_fn) override;

    // Global bindless resource bindings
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

    // Swapchain & device capabilities
    [[nodiscard]] BackendApi backend_api() const noexcept override { return BackendApi::DirectX12; }
    [[nodiscard]] std::string_view shader_file_extension() const noexcept override { return ".dxil"; }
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
    [[nodiscard]] float timestamp_period_ns() const noexcept override;
    [[nodiscard]] uint32_t timestamp_valid_bits() const noexcept override;

    // Upload batching
    void begin_upload_batch() override;
    [[nodiscard]] VoidResult end_upload_batch() override;
    void trim_upload_staging() override;

    struct Impl;

private:
    std::unique_ptr<Impl> m_impl;
};

} // namespace slw::rhi::d3d12
