#pragma once

#include "slw/core/error.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/rhi/command_list.hpp"
#include "slw/rhi/handles.hpp"
#include "slw/rhi/types.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace slw::rhi {

// Helper to load a compiled shader binary (.spv or .dxil) from disk.
[[nodiscard]] inline Result<std::vector<std::byte>> load_shader_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Unable to open shader file: {}", path.string());
    }
    const std::streamoff size_off = ifs.tellg();
    if (size_off <= 0) {
        return make_error(ErrorCode::InvalidFormat, "Invalid shader file size ({}) for {}", size_off, path.string());
    }
    std::vector<std::byte> bytes(static_cast<size_t>(size_off));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(bytes.data()), size_off);
    if (!ifs) {
        return make_error(ErrorCode::IoError, "Failed to read shader file: {}", path.string());
    }
    return bytes;
}

// Helper to load a compiled .spv shader file from disk.
[[nodiscard]] inline Result<std::vector<std::byte>> load_spirv_file(const std::filesystem::path& path) {
    auto res = load_shader_file(path);
    if (!res) return res;
    if ((res->size() % 4u) != 0u) {
        return make_error(ErrorCode::InvalidFormat, "Invalid SPIR-V file size ({}) for {}", res->size(), path.string());
    }
    return res;
}

struct DeviceCreateInfo {
    void* native_window_handle = nullptr; // Platform window handle (e.g. HWND on Win32)
    uint32_t width = 1280u;
    uint32_t height = 720u;
    bool enable_validation = false;
    bool low_priority_queue = false;     // Request low-priority GPU queue when supported (yields to compositor)
    bool prefer_mailbox_present = false; // Prefer MAILBOX over FIFO to prevent compositor/VSync stalls under fps_cap
    bool pipeline_statistics = false;
    bool enable_gpu_based_validation = false; // D3D12 shader and resource-state validation
    std::filesystem::path pipeline_cache_path; // Optional persistent pipeline cache file path
};

struct FrameContext {
    ICommandList* cmd = nullptr;
    TextureHandle swapchain_texture{};
    uint32_t swapchain_image_index = 0u;
    uint32_t frame_slot = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
};

// Handle to an in-flight graphics pipeline batch compilation.
// Destruction cleanly cancels/waits for any background worker jobs and releases uncommitted resources.
class IPipelineBatch {
public:
    virtual ~IPipelineBatch() = default;
    [[nodiscard]] virtual bool is_ready() const noexcept = 0;
    // Must be called on the render thread; waits if not yet ready and registers handles on the device.
    [[nodiscard]] virtual Result<std::vector<PipelineHandle>> finalize() = 0;
};

// Abstract render backend interface implemented by concrete GPU backends (e.g. Vulkan 1.3).
class IDevice {
public:
    virtual ~IDevice() = default;

    // Lifecycle & swapchain
    virtual void shutdown() = 0;
    virtual void save_pipeline_cache() const = 0;

    [[nodiscard]] virtual VoidResult resize_swapchain(uint32_t width, uint32_t height) = 0;
    [[nodiscard]] virtual VoidResult set_prefer_mailbox_present(bool enable) = 0;
    virtual void wait_idle() const = 0;

    // Frame lifecycle
    // Returns false (with Result OK) if window is minimized or swapchain was recreated.
    [[nodiscard]] virtual Result<bool> begin_frame(FrameContext& out_frame) = 0;
    [[nodiscard]] virtual VoidResult end_frame_and_present(const FrameContext& frame) = 0;

    // Resource creation & destruction
    [[nodiscard]] virtual Result<BufferHandle> create_buffer(const BufferDesc& desc,
                                                             std::span<const std::byte> initial_data = {}) = 0;
    virtual void destroy_buffer(BufferHandle handle) = 0;

    [[nodiscard]] virtual Result<TextureHandle>
    create_texture(const TextureDesc& desc, std::span<const TextureSubresourceUpload> uploads = {}) = 0;
    virtual void destroy_texture(TextureHandle handle) = 0;

    [[nodiscard]] virtual Result<PipelineHandle> create_graphics_pipeline(const GraphicsPipelineDesc& desc) = 0;
    // Batched graphics pipeline creation (deduplicates shader modules and compiles in parallel when pool != nullptr).
    [[nodiscard]] virtual Result<std::vector<PipelineHandle>>
    create_graphics_pipelines(std::span<const GraphicsPipelineDesc> descs, ThreadPool* pool = nullptr) {
        (void)pool;
        std::vector<PipelineHandle> out;
        out.reserve(descs.size());
        for (const auto& d : descs) {
            auto r = create_graphics_pipeline(d);
            if (!r) {
                for (PipelineHandle h : out) {
                    destroy_pipeline(h);
                }
                return std::unexpected(r.error());
            }
            out.push_back(*r);
        }
        return out;
    }
    // Non-blocking background graphics pipeline batch compilation.
    // Must be called (and finalized/destroyed) on the render thread; worker jobs never touch device handle tables.
    [[nodiscard]] virtual Result<std::unique_ptr<IPipelineBatch>>
    begin_graphics_pipeline_batch(std::span<const GraphicsPipelineDesc> descs, ThreadPool* pool,
                                  JobPriority priority = JobPriority::Background) {
        (void)priority;
        auto built = create_graphics_pipelines(descs, pool);
        if (!built) return std::unexpected(built.error());
        struct ImmediateBatch final : IPipelineBatch {
            IDevice* dev = nullptr;
            std::vector<PipelineHandle> handles;
            bool finalized = false;
            ~ImmediateBatch() override {
                if (!finalized && dev) {
                    for (PipelineHandle h : handles) {
                        if (h.is_valid()) dev->destroy_pipeline(h);
                    }
                }
            }
            [[nodiscard]] bool is_ready() const noexcept override { return true; }
            [[nodiscard]] Result<std::vector<PipelineHandle>> finalize() override {
                finalized = true;
                return std::move(handles);
            }
        };
        auto batch = std::make_unique<ImmediateBatch>();
        batch->dev = this;
        batch->handles = std::move(*built);
        return std::unique_ptr<IPipelineBatch>(std::move(batch));
    }
    [[nodiscard]] virtual Result<PipelineHandle> create_compute_pipeline(const ComputePipelineDesc& desc) = 0;
    [[nodiscard]] virtual Result<PipelineHandle> create_ray_tracing_pipeline(const RayTracingPipelineDesc& desc) = 0;
    [[nodiscard]] virtual VoidResult get_ray_tracing_shader_group_handles(PipelineHandle pipeline,
                                                                          uint32_t first_group, uint32_t group_count,
                                                                          std::span<std::byte> out_handles) const = 0;
    virtual void destroy_pipeline(PipelineHandle handle) = 0;

    [[nodiscard]] virtual Result<AccelerationStructureHandle>
    create_acceleration_structure(AccelerationStructureType type, uint64_t size_bytes,
                                  std::string_view debug_name = {}) = 0;
    virtual void destroy_acceleration_structure(AccelerationStructureHandle handle) = 0;
    [[nodiscard]] virtual AccelerationStructureBuildSizes
    get_acceleration_structure_build_sizes(const AccelerationStructureBuildDesc& desc,
                                           std::span<const uint32_t> max_primitive_counts) const noexcept = 0;

    [[nodiscard]] virtual Result<QueryPoolHandle> create_query_pool(const QueryPoolDesc& desc) = 0;
    virtual void destroy_query_pool(QueryPoolHandle handle) = 0;
    [[nodiscard]] virtual bool get_query_pool_results(QueryPoolHandle handle, uint32_t first_query,
                                                      uint32_t query_count, std::span<uint64_t> out_values) const = 0;

    // Resource inspection
    [[nodiscard]] virtual void* get_buffer_mapped_ptr(BufferHandle handle) const noexcept = 0;
    [[nodiscard]] virtual DeviceAddress get_buffer_device_address(BufferHandle handle) const noexcept = 0;
    [[nodiscard]] virtual DeviceAddress get_as_device_address(AccelerationStructureHandle handle) const noexcept = 0;
    [[nodiscard]] virtual TextureInfo get_texture_info(TextureHandle handle) const noexcept = 0;
    [[nodiscard]] virtual uint32_t get_bindless_index(TextureHandle handle) const noexcept = 0;

    // Readback & synchronous one-shot execution
    [[nodiscard]] virtual VoidResult readback_texture_bgra8(TextureHandle handle, ImageLayout current_layout,
                                                            std::vector<uint8_t>& out_bgra8, uint32_t& out_width,
                                                            uint32_t& out_height) = 0;
    [[nodiscard]] virtual VoidResult submit_one_shot(const std::function<void(ICommandList&)>& record_fn) = 0;

    // Global bindless resource bindings (Set 0)
    virtual void bind_global_storage_buffer(BufferHandle handle) = 0;
    virtual void bind_global_uniform_buffer(BufferHandle handle) = 0;
    virtual void bind_global_exposure_buffer(BufferHandle handle) = 0;
    virtual void bind_global_water_materials_buffer(BufferHandle handle) = 0;
    virtual void bind_global_depth_msaa(TextureHandle handle) = 0;
    [[nodiscard]] virtual VoidResult set_texture_filter(TextureFilter filter) = 0;
    virtual void bind_global_lights_buffer(BufferHandle handle) = 0;
    virtual void bind_global_cluster_buffers(BufferHandle aabbs, BufferHandle grid, BufferHandle indices) = 0;
    virtual void bind_global_bone_matrices_buffer(BufferHandle handle) = 0;
    virtual void bind_global_cubemap_probes_buffer(BufferHandle handle) = 0;
    virtual void bind_global_draw_data_buffers(BufferHandle world_draws, BufferHandle prop_draws) = 0;
    virtual void bind_global_shadow_resources(BufferHandle slots_buf, TextureHandle atlas_tex) = 0;
    virtual void bind_global_froxel_textures(TextureHandle scatter_a, TextureHandle scatter_b,
                                             TextureHandle integrated) = 0;
    virtual void bind_global_rw_texture_2d(uint32_t slot, TextureHandle handle) = 0;
    virtual void bind_global_rw_texture_2d_float(uint32_t slot, TextureHandle handle) = 0;
    virtual void bind_global_tlas(uint32_t slot, AccelerationStructureHandle handle) = 0;
    virtual void bind_global_rt_skin_buffers(BufferHandle src_skinned_vb,
                                             std::span<const BufferHandle, k_rt_ring_slots> dst_pos_buffers) = 0;
    virtual void bind_global_rt_scene_buffers(BufferHandle instances_buf, BufferHandle geoms_buf,
                                              std::span<const BufferHandle, k_rt_geo_buffer_count> geo_buffers) = 0;

    // Swapchain & device capabilities
    [[nodiscard]] virtual BackendApi backend_api() const noexcept { return BackendApi::Vulkan; }
    [[nodiscard]] virtual std::string_view shader_file_extension() const noexcept { return ".spv"; }
    [[nodiscard]] virtual TextureFormat swapchain_format() const noexcept = 0;
    [[nodiscard]] virtual uint32_t swapchain_width() const noexcept = 0;
    [[nodiscard]] virtual uint32_t swapchain_height() const noexcept = 0;
    [[nodiscard]] virtual bool supports_format_as_hdr_color_target(TextureFormat format) const noexcept = 0;
    [[nodiscard]] virtual bool supports_format_as_storage_image(TextureFormat format) const noexcept = 0;
    [[nodiscard]] virtual SampleCount clamp_supported_msaa(SampleCount requested,
                                                           TextureFormat color_fmt) const noexcept = 0;
    [[nodiscard]] virtual bool supports_sampled_depth(SampleCount samples) const noexcept = 0;
    [[nodiscard]] virtual bool supports_sampled_msaa_depth() const noexcept = 0;
    [[nodiscard]] virtual bool supports_demote_to_helper_invocation() const noexcept = 0;
    [[nodiscard]] virtual bool supports_multi_draw_indirect() const noexcept = 0;
    [[nodiscard]] virtual bool supports_ray_query() const noexcept = 0;
    [[nodiscard]] virtual bool supports_ray_tracing() const noexcept = 0;
    [[nodiscard]] virtual RtPipelineProperties rt_pipeline_properties() const noexcept = 0;
    [[nodiscard]] virtual uint32_t min_as_scratch_alignment() const noexcept = 0;
    [[nodiscard]] virtual float timestamp_period_ns() const noexcept = 0;
    [[nodiscard]] virtual uint32_t timestamp_valid_bits() const noexcept = 0;

    // Upload batching
    virtual void begin_upload_batch() = 0;
    [[nodiscard]] virtual VoidResult end_upload_batch() = 0;
    virtual void trim_upload_staging() = 0;
};

[[nodiscard]] inline Result<std::vector<std::byte>> load_shader_binary(const IDevice& rhi,
                                                                       const std::filesystem::path& shader_dir,
                                                                       std::string_view stem) {
    std::string filename;
    filename.reserve(stem.size() + 8u);
    filename.append(stem);
    const auto extension = rhi.shader_file_extension();
    filename.append(extension);
    const auto path = shader_dir / filename;
    return extension == ".spv" ? load_spirv_file(path) : load_shader_file(path);
}

} // namespace slw::rhi
