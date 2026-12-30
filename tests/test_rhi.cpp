#include <doctest/doctest.h>

#include "ddgi_volume.hpp"
#include "rt_pipeline.hpp"
#include "rt_scene.hpp"
#include "slw/rhi/d3d12/d3d12_device.hpp"
#include "slw/rhi/device.hpp"
#include "slw/rhi/handles.hpp"
#include "slw/rhi/types.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

namespace {

class MockCommandList final : public slw::rhi::ICommandList {
public:
    uint32_t barrier_calls = 0u;
    uint32_t last_image_barriers = 0u;
    slw::rhi::ImageLayout last_old_layout = slw::rhi::ImageLayout::Undefined;
    slw::rhi::ImageLayout last_new_layout = slw::rhi::ImageLayout::Undefined;

    void pipeline_barrier(const slw::rhi::BarrierBatch& batch) noexcept override {
        ++barrier_calls;
        last_image_barriers = static_cast<uint32_t>(batch.image_barriers.size());
        if (!batch.image_barriers.empty()) {
            last_old_layout = batch.image_barriers[0].old_layout;
            last_new_layout = batch.image_barriers[0].new_layout;
        }
    }
    void begin_rendering(const slw::rhi::RenderingInfo&) noexcept override {}
    void end_rendering() noexcept override {}
    void set_viewport(const slw::rhi::Viewport&) noexcept override {}
    void set_scissor(const slw::rhi::Rect2D&) noexcept override {}
    void set_negative_y_viewport_and_scissor(uint32_t, uint32_t) noexcept override {}
    void bind_pipeline(slw::rhi::PipelineBindPoint, slw::rhi::PipelineHandle) noexcept override {}
    void bind_global_descriptors(slw::rhi::PipelineBindPoint) noexcept override {}
    void push_constants(slw::rhi::PipelineBindPoint, uint32_t, uint32_t, uint32_t, const void*) noexcept override {}
    void bind_vertex_buffer(uint32_t, slw::rhi::BufferHandle, uint64_t) noexcept override {}
    void bind_index_buffer(slw::rhi::BufferHandle, uint64_t, slw::rhi::IndexType) noexcept override {}
    void draw(uint32_t, uint32_t, uint32_t, uint32_t) noexcept override {}
    void draw_indexed(uint32_t, uint32_t, uint32_t, int32_t, uint32_t) noexcept override {}
    void draw_indexed_indirect(slw::rhi::BufferHandle, uint64_t, uint32_t, uint32_t) noexcept override {}
    void dispatch(uint32_t, uint32_t, uint32_t) noexcept override {}
    void update_buffer(slw::rhi::BufferHandle, uint64_t, uint64_t, const void*) noexcept override {}
    void fill_buffer(slw::rhi::BufferHandle, uint64_t, uint64_t, uint32_t) noexcept override {}
    void copy_image(slw::rhi::TextureHandle, slw::rhi::ImageLayout, slw::rhi::TextureHandle, slw::rhi::ImageLayout,
                    const slw::rhi::ImageCopyRegion&) noexcept override {}
    void reset_query_pool(slw::rhi::QueryPoolHandle, uint32_t, uint32_t) noexcept override {}
    void write_timestamp(uint64_t, slw::rhi::QueryPoolHandle, uint32_t) noexcept override {}
    void begin_query(slw::rhi::QueryPoolHandle, uint32_t) noexcept override {}
    void end_query(slw::rhi::QueryPoolHandle, uint32_t) noexcept override {}
    void build_acceleration_structure(const slw::rhi::AccelerationStructureBuildDesc&,
                                      std::span<const slw::rhi::AccelerationStructureBuildRange>) noexcept override {}
    void trace_rays(const slw::rhi::StridedDeviceAddressRegion&, const slw::rhi::StridedDeviceAddressRegion&,
                    const slw::rhi::StridedDeviceAddressRegion&, const slw::rhi::StridedDeviceAddressRegion&, uint32_t,
                    uint32_t, uint32_t) noexcept override {}
};

class MockDevice final : public slw::rhi::IDevice {
public:
    MockCommandList cmd_list{};

    void shutdown() override {}
    void save_pipeline_cache() const override {}
    slw::VoidResult resize_swapchain(uint32_t, uint32_t) override { return {}; }
    slw::VoidResult set_prefer_mailbox_present(bool) override { return {}; }
    void wait_idle() const override {}
    slw::Result<bool> begin_frame(slw::rhi::FrameContext& out) override {
        out.cmd = &cmd_list;
        out.swapchain_texture = slw::rhi::TextureHandle{ 0u, 1u };
        out.width = 1280u;
        out.height = 720u;
        return true;
    }
    slw::VoidResult end_frame_and_present(const slw::rhi::FrameContext&) override { return {}; }
    slw::Result<slw::rhi::BufferHandle> create_buffer(const slw::rhi::BufferDesc&,
                                                      std::span<const std::byte>) override {
        return slw::rhi::BufferHandle{ 0u, 1u };
    }
    void destroy_buffer(slw::rhi::BufferHandle) override {}
    slw::Result<slw::rhi::TextureHandle> create_texture(const slw::rhi::TextureDesc&,
                                                        std::span<const slw::rhi::TextureSubresourceUpload>) override {
        return slw::rhi::TextureHandle{ 0u, 1u };
    }
    void destroy_texture(slw::rhi::TextureHandle) override {}
    slw::Result<slw::rhi::PipelineHandle> create_graphics_pipeline(const slw::rhi::GraphicsPipelineDesc&) override {
        return slw::rhi::PipelineHandle{ 0u, 1u };
    }
    slw::Result<slw::rhi::PipelineHandle> create_compute_pipeline(const slw::rhi::ComputePipelineDesc&) override {
        return slw::rhi::PipelineHandle{ 0u, 1u };
    }
    slw::Result<slw::rhi::PipelineHandle>
    create_ray_tracing_pipeline(const slw::rhi::RayTracingPipelineDesc&) override {
        return slw::rhi::PipelineHandle{ 0u, 1u };
    }
    slw::VoidResult get_ray_tracing_shader_group_handles(slw::rhi::PipelineHandle, uint32_t, uint32_t,
                                                         std::span<std::byte>) const override {
        return {};
    }
    void destroy_pipeline(slw::rhi::PipelineHandle) override {}
    slw::Result<slw::rhi::AccelerationStructureHandle> create_acceleration_structure(slw::rhi::AccelerationStructureType,
                                                                                     uint64_t,
                                                                                     std::string_view) override {
        return slw::rhi::AccelerationStructureHandle{ 0u, 1u };
    }
    void destroy_acceleration_structure(slw::rhi::AccelerationStructureHandle) override {}
    slw::rhi::AccelerationStructureBuildSizes
    get_acceleration_structure_build_sizes(const slw::rhi::AccelerationStructureBuildDesc&,
                                           std::span<const uint32_t>) const noexcept override {
        return {};
    }
    slw::Result<slw::rhi::QueryPoolHandle> create_query_pool(const slw::rhi::QueryPoolDesc&) override {
        return slw::rhi::QueryPoolHandle{ 0u, 1u };
    }
    void destroy_query_pool(slw::rhi::QueryPoolHandle) override {}
    bool get_query_pool_results(slw::rhi::QueryPoolHandle, uint32_t, uint32_t, std::span<uint64_t>) const override {
        return false;
    }
    void* get_buffer_mapped_ptr(slw::rhi::BufferHandle) const noexcept override { return nullptr; }
    slw::rhi::DeviceAddress get_buffer_device_address(slw::rhi::BufferHandle) const noexcept override { return 0u; }
    slw::rhi::DeviceAddress get_as_device_address(slw::rhi::AccelerationStructureHandle) const noexcept override {
        return 0u;
    }
    slw::rhi::TextureInfo get_texture_info(slw::rhi::TextureHandle) const noexcept override { return {}; }
    uint32_t get_bindless_index(slw::rhi::TextureHandle) const noexcept override { return 0u; }
    slw::VoidResult readback_texture_bgra8(slw::rhi::TextureHandle, slw::rhi::ImageLayout, std::vector<uint8_t>&,
                                           uint32_t&, uint32_t&) override {
        return {};
    }
    slw::VoidResult submit_one_shot(const std::function<void(slw::rhi::ICommandList&)>& fn) override {
        if (fn) fn(cmd_list);
        return {};
    }
    void bind_global_storage_buffer(slw::rhi::BufferHandle) override {}
    void bind_global_uniform_buffer(slw::rhi::BufferHandle) override {}
    void bind_global_exposure_buffer(slw::rhi::BufferHandle) override {}
    void bind_global_water_materials_buffer(slw::rhi::BufferHandle) override {}
    void bind_global_depth_msaa(slw::rhi::TextureHandle) override {}
    slw::VoidResult set_texture_filter(slw::rhi::TextureFilter) override { return {}; }
    void bind_global_lights_buffer(slw::rhi::BufferHandle) override {}
    void bind_global_cluster_buffers(slw::rhi::BufferHandle, slw::rhi::BufferHandle, slw::rhi::BufferHandle) override {}
    void bind_global_bone_matrices_buffer(slw::rhi::BufferHandle) override {}
    void bind_global_cubemap_probes_buffer(slw::rhi::BufferHandle) override {}
    void bind_global_draw_data_buffers(slw::rhi::BufferHandle, slw::rhi::BufferHandle) override {}
    void bind_global_shadow_resources(slw::rhi::BufferHandle, slw::rhi::TextureHandle) override {}
    void bind_global_froxel_textures(slw::rhi::TextureHandle, slw::rhi::TextureHandle,
                                     slw::rhi::TextureHandle) override {}
    void bind_global_rw_texture_2d(uint32_t, slw::rhi::TextureHandle) override {}
    void bind_global_rw_texture_2d_float(uint32_t, slw::rhi::TextureHandle) override {}
    void bind_global_tlas(uint32_t, slw::rhi::AccelerationStructureHandle) override {}
    void bind_global_rt_skin_buffers(slw::rhi::BufferHandle,
                                     std::span<const slw::rhi::BufferHandle, slw::rhi::k_rt_ring_slots>) override {}
    void bind_global_rt_scene_buffers(
        slw::rhi::BufferHandle, slw::rhi::BufferHandle,
        std::span<const slw::rhi::BufferHandle, slw::rhi::k_rt_geo_buffer_count>) override {}
    slw::rhi::TextureFormat swapchain_format() const noexcept override { return slw::rhi::TextureFormat::Bgra8Srgb; }
    uint32_t swapchain_width() const noexcept override { return 1280u; }
    uint32_t swapchain_height() const noexcept override { return 720u; }
    bool supports_format_as_hdr_color_target(slw::rhi::TextureFormat) const noexcept override { return true; }
    bool supports_format_as_storage_image(slw::rhi::TextureFormat) const noexcept override { return true; }
    slw::rhi::SampleCount clamp_supported_msaa(slw::rhi::SampleCount r, slw::rhi::TextureFormat) const noexcept override {
        return r;
    }
    bool supports_sampled_depth(slw::rhi::SampleCount) const noexcept override { return true; }
    bool supports_sampled_msaa_depth() const noexcept override { return true; }
    bool supports_demote_to_helper_invocation() const noexcept override { return false; }
    bool supports_multi_draw_indirect() const noexcept override { return false; }
    bool supports_ray_query() const noexcept override { return false; }
    bool supports_ray_tracing() const noexcept override { return false; }
    slw::rhi::RtPipelineProperties rt_pipeline_properties() const noexcept override { return {}; }
    uint32_t min_as_scratch_alignment() const noexcept override { return 256u; }
    float timestamp_period_ns() const noexcept override { return 1.0f; }
    uint32_t timestamp_valid_bits() const noexcept override { return 64u; }
    void begin_upload_batch() override {}
    slw::VoidResult end_upload_batch() override { return {}; }
    void trim_upload_staging() override {}
};

} // namespace

TEST_CASE("Abstract RHI IDevice and ICommandList work headlessly with mock backend") {
    MockDevice mock_dev;
    slw::rhi::IDevice& dev = mock_dev;

    slw::rhi::FrameContext frame{};
    auto acq = dev.begin_frame(frame);
    REQUIRE(acq.has_value());
    CHECK(*acq);
    REQUIRE(frame.cmd != nullptr);
    CHECK(frame.swapchain_texture.is_valid());

    frame.cmd->transition_image(frame.swapchain_texture, slw::rhi::k_image_aspect_color,
                                slw::rhi::ImageLayout::Undefined, slw::rhi::ImageLayout::PresentSrc,
                                slw::rhi::k_stage_none, slw::rhi::k_access_none, slw::rhi::k_stage_bottom_of_pipe,
                                slw::rhi::k_access_none);
    CHECK(mock_dev.cmd_list.barrier_calls == 1u);
    CHECK(mock_dev.cmd_list.last_image_barriers == 1u);
    CHECK(mock_dev.cmd_list.last_old_layout == slw::rhi::ImageLayout::Undefined);
    CHECK(mock_dev.cmd_list.last_new_layout == slw::rhi::ImageLayout::PresentSrc);

    slw::renderer::RtPipeline rt_pipe;
    CHECK(rt_pipe.initialize(dev, ".").has_value());
    CHECK(!rt_pipe.is_initialized());

    slw::renderer::DdgiVolume ddgi;
    CHECK(ddgi.initialize(dev, ".").has_value());
    CHECK(!ddgi.is_ready());

    slw::renderer::RtScene rt_scene;
    CHECK(rt_scene.initialize(dev, ".").has_value());
    CHECK(!rt_scene.has_valid_tlas());
}

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

TEST_CASE("RHI RT handles, buffer usage flags, and Vulkan acceleration structure lifecycle") {
    slw::rhi::AccelerationStructureHandle invalid_as{};
    CHECK(!invalid_as.is_valid());

    CHECK((slw::rhi::k_buffer_usage_device_address & slw::rhi::k_buffer_usage_indirect) == 0u);
    CHECK((slw::rhi::k_buffer_usage_accel_input & slw::rhi::k_buffer_usage_device_address) == 0u);
    CHECK((slw::rhi::k_buffer_usage_accel_storage & slw::rhi::k_buffer_usage_accel_input) == 0u);

    HWND hwnd = CreateWindowExW(0, L"STATIC", L"slw_rhi_test", WS_POPUP, 0, 0, 64, 64, nullptr, nullptr,
                                GetModuleHandleW(nullptr), nullptr);
    REQUIRE(hwnd != nullptr);

    slw::rhi::vk::VkDeviceContext rhi;
    slw::rhi::vk::DeviceCreateInfo info{};
    info.hwnd = hwnd;
    info.width = 64;
    info.height = 64;
    info.enable_validation = false;

    auto init_res = rhi.initialize(info);
    if (!init_res) {
        DestroyWindow(hwnd);
        return; // Skip gracefully on headless/no-GPU CI
    }

    if (rhi.supports_ray_query()) {
        CHECK(rhi.min_as_scratch_alignment() >= 1u);

        slw::rhi::BufferDesc bdesc{};
        bdesc.size_bytes = 256;
        bdesc.usage = slw::rhi::k_buffer_usage_storage | slw::rhi::k_buffer_usage_device_address |
                      slw::rhi::k_buffer_usage_accel_input;
        auto buf_res = rhi.create_buffer(bdesc);
        REQUIRE(buf_res.has_value());
        CHECK(rhi.get_buffer_device_address(*buf_res) != 0u);

        auto as_res = rhi.create_acceleration_structure(slw::rhi::AccelerationStructureType::BottomLevel, 4096,
                                                        "test_blas");
        REQUIRE(as_res.has_value());
        CHECK(as_res->is_valid());
        CHECK(rhi.get_vk_acceleration_structure(*as_res) != VK_NULL_HANDLE);
        CHECK(rhi.get_as_device_address(*as_res) != 0u);

        rhi.destroy_acceleration_structure(*as_res);
        CHECK(rhi.get_vk_acceleration_structure(*as_res) == VK_NULL_HANDLE);
        rhi.destroy_buffer(*buf_res);
    }

    rhi.shutdown();
    DestroyWindow(hwnd);
}

TEST_CASE("SBT layout aligns strides and region bases across hardware alignments (Review Focus #2)") {
    const slw::rhi::RtPipelineProperties nv{ 32u, 32u, 64u, 31u };
    const auto l1 = slw::rhi::compute_sbt_layout(nv, 3u, 2u, 4u);
    CHECK(l1.handle_stride == 32u);
    CHECK(l1.raygen_region_offset == 0u);
    CHECK(l1.raygen_entry_stride == 64u);
    CHECK((l1.miss_region_offset % 64u) == 0u);
    CHECK((l1.hit_region_offset % 64u) == 0u);
    CHECK(l1.total_size >= l1.hit_region_offset + l1.hit_region_size);

    const slw::rhi::RtPipelineProperties strict{ 32u, 64u, 128u, 1u };
    const auto l2 = slw::rhi::compute_sbt_layout(strict, 3u, 2u, 4u);
    CHECK(l2.handle_stride == 64u);
    CHECK(l2.raygen_entry_stride == 128u);
    CHECK((l2.miss_region_offset % 128u) == 0u);
    CHECK((l2.hit_region_offset % 128u) == 0u);
    CHECK(l2.miss_region_size == 128u);
    CHECK(l2.hit_region_size == 256u);

    // Unaligned raw VkDeviceAddress must be padded to shaderGroupBaseAlignment (Review Critical #4)
    CHECK(slw::rhi::compute_sbt_base_padding(0x1000ull, 64u) == 0u);
    CHECK(slw::rhi::compute_sbt_base_padding(0x1010ull, 64u) == 48u);
    CHECK(((0x1010ull + slw::rhi::compute_sbt_base_padding(0x1010ull, 64u)) % 64u) == 0u);
    CHECK(slw::rhi::compute_sbt_base_padding(0x1020ull, 128u) == 96u);
}

TEST_CASE("GraphicsPipelineDesc supports Modulate2x blend mode and Snorm8x2 vertex format") {
    slw::rhi::GraphicsPipelineDesc desc{};
    desc.blend_mode = slw::rhi::BlendMode::Modulate2x;
    desc.depth_test_enable = true;
    desc.depth_write_enable = false;
    CHECK(desc.blend_mode == slw::rhi::BlendMode::Modulate2x);
    CHECK(desc.blend_mode != slw::rhi::BlendMode::Opaque);
    CHECK(desc.blend_mode != slw::rhi::BlendMode::AlphaBlend);
    CHECK(desc.blend_mode != slw::rhi::BlendMode::Additive);

    slw::rhi::VertexAttributeDesc attr{};
    attr.location = 1u;
    attr.binding = 0u;
    attr.offset = 12u;
    attr.format = slw::rhi::VertexFormat::Snorm8x2;
    CHECK(attr.format == slw::rhi::VertexFormat::Snorm8x2);
}

TEST_CASE("R8Unorm texture upload and expanded RW storage slots") {
    CHECK(slw::rhi::vk::to_vk_format(slw::rhi::TextureFormat::R8Unorm) == VK_FORMAT_R8_UNORM);

    HWND hwnd = CreateWindowExW(0, L"STATIC", L"slw_rhi_r8_test", WS_POPUP, 0, 0, 64, 64, nullptr, nullptr,
                                GetModuleHandleW(nullptr), nullptr);
    REQUIRE(hwnd != nullptr);

    slw::rhi::vk::VkDeviceContext rhi;
    slw::rhi::vk::DeviceCreateInfo info{};
    info.hwnd = hwnd;
    info.width = 64;
    info.height = 64;
    info.enable_validation = false;

    auto init_res = rhi.initialize(info);
    if (!init_res) {
        DestroyWindow(hwnd);
        return; // Skip gracefully on headless/no-GPU CI
    }

    // 4x4 mipmapped R8Unorm texture (3 mips: 4x4, 2x2, 1x1)
    const std::byte mip0[16]{};
    const std::byte mip1[4]{};
    const std::byte mip2[1]{};
    const slw::rhi::TextureSubresourceUpload uploads[3] = {
        { 0u, 0u, 4u, 4u, mip0 },
        { 1u, 0u, 2u, 2u, mip1 },
        { 2u, 0u, 1u, 1u, mip2 },
    };

    slw::rhi::TextureDesc r8_desc{};
    r8_desc.width = 4u;
    r8_desc.height = 4u;
    r8_desc.mip_levels = 3u;
    r8_desc.format = slw::rhi::TextureFormat::R8Unorm;
    r8_desc.usage = slw::rhi::k_texture_usage_sampled | slw::rhi::k_texture_usage_transfer_dst;
    r8_desc.register_bindless = true;
    r8_desc.debug_name = "test_r8_unorm";

    auto r8_res = rhi.create_texture(r8_desc, uploads);
    REQUIRE(r8_res.has_value());
    CHECK(r8_res->is_valid());
    CHECK(rhi.get_bindless_index(*r8_res) != slw::rhi::k_invalid_bindless_index);

    // 4x4 Rgba16Float storage texture bound to expanded slot 15 (g_rwTex2D[16])
    slw::rhi::TextureDesc rw_rgba_desc{};
    rw_rgba_desc.width = 4u;
    rw_rgba_desc.height = 4u;
    rw_rgba_desc.format = slw::rhi::TextureFormat::Rgba16Float;
    rw_rgba_desc.usage = slw::rhi::k_texture_usage_sampled | slw::rhi::k_texture_usage_storage;
    rw_rgba_desc.register_bindless = false;
    rw_rgba_desc.debug_name = "test_rw_rgba16f";

    auto rw_rgba_res = rhi.create_texture(rw_rgba_desc);
    REQUIRE(rw_rgba_res.has_value());
    CHECK(rw_rgba_res->is_valid());
    rhi.bind_global_rw_texture_2d(15u, *rw_rgba_res);

    // 4x4 R16Float storage texture bound to expanded slot 7 (g_rwTex2DFloat[8])
    slw::rhi::TextureDesc rw_r16_desc{};
    rw_r16_desc.width = 4u;
    rw_r16_desc.height = 4u;
    rw_r16_desc.format = slw::rhi::TextureFormat::R16Float;
    rw_r16_desc.usage = slw::rhi::k_texture_usage_sampled | slw::rhi::k_texture_usage_storage;
    rw_r16_desc.register_bindless = false;
    rw_r16_desc.debug_name = "test_rw_r16f";

    auto rw_r16_res = rhi.create_texture(rw_r16_desc);
    REQUIRE(rw_r16_res.has_value());
    CHECK(rw_r16_res->is_valid());
    rhi.bind_global_rw_texture_2d_float(7u, *rw_r16_res);

    rhi.destroy_texture(*rw_r16_res);
    rhi.destroy_texture(*rw_rgba_res);
    rhi.destroy_texture(*r8_res);
    rhi.shutdown();
    DestroyWindow(hwnd);
}

TEST_CASE("IDevice batched & async graphics pipeline creation defaults and uninitialized Vulkan guard") {
    MockDevice mock;
    slw::rhi::IDevice& dev = mock;

    std::array<slw::rhi::GraphicsPipelineDesc, 3> descs{};
    auto sync_res = dev.create_graphics_pipelines(descs, nullptr);
    REQUIRE(sync_res.has_value());
    CHECK(sync_res->size() == 3u);
    for (auto h : *sync_res) {
        CHECK(h.is_valid());
        dev.destroy_pipeline(h);
    }

    auto batch_res = dev.begin_graphics_pipeline_batch(descs, nullptr, slw::JobPriority::Background);
    REQUIRE(batch_res.has_value());
    CHECK((*batch_res)->is_ready());
    auto fin_res = (*batch_res)->finalize();
    REQUIRE(fin_res.has_value());
    CHECK(fin_res->size() == 3u);
    for (auto h : *fin_res) {
        CHECK(h.is_valid());
        dev.destroy_pipeline(h);
    }

    // Uncommitted batch destructor must release pipelines cleanly without leaking.
    {
        auto uncommitted = dev.begin_graphics_pipeline_batch(descs, nullptr);
        REQUIRE(uncommitted.has_value());
        CHECK((*uncommitted)->is_ready());
    }

    // Uninitialized VkDeviceContext must reject batch compilation cleanly with RhiError.
    slw::rhi::vk::VkDeviceContext uninit_vk;
    auto uninit_res = uninit_vk.begin_graphics_pipeline_batch(descs, nullptr);
    CHECK(!uninit_res.has_value());
    CHECK(uninit_res.error().code == slw::ErrorCode::RhiError);

    // Uninitialized D3D12DeviceContext must reject batch compilation cleanly with RhiError.
    slw::rhi::d3d12::D3D12DeviceContext uninit_dx12;
    auto uninit_dx12_res = uninit_dx12.begin_graphics_pipeline_batch(descs, nullptr);
    CHECK(!uninit_dx12_res.has_value());
    CHECK(uninit_dx12_res.error().code == slw::ErrorCode::RhiError);
}

TEST_CASE("D3D12DeviceContext lifecycle, resources, bindless descriptors, and DXR acceleration structures") {
    struct TestWindow {
        HWND handle;
        ~TestWindow() {
            if (handle) DestroyWindow(handle);
        }
    };
    const TestWindow window{ CreateWindowExW(0, L"STATIC", L"slw_rhi_dx12_test", WS_POPUP, 0, 0, 64, 64, nullptr,
                                             nullptr, GetModuleHandleW(nullptr), nullptr) };
    REQUIRE(window.handle != nullptr);

    slw::rhi::d3d12::D3D12DeviceContext dx12;
    slw::rhi::DeviceCreateInfo info{};
    info.native_window_handle = window.handle;
    info.width = 64u;
    info.height = 64u;
    info.enable_validation = false;

    auto init_res = dx12.initialize(info);
    if (!init_res && init_res.error().code == slw::ErrorCode::UnsupportedFeature) {
        MESSAGE(init_res.error().message);
        return;
    }
    REQUIRE_MESSAGE(init_res.has_value(), (init_res ? "" : init_res.error().message));

    CHECK(dx12.backend_api() == slw::rhi::BackendApi::DirectX12);
    CHECK(dx12.shader_file_extension() == ".dxil");
    CHECK(dx12.swapchain_width() == 64u);
    CHECK(dx12.swapchain_height() == 64u);
    CHECK(dx12.supports_multi_draw_indirect());
    CHECK(dx12.min_as_scratch_alignment() >= 256u);

    // 4x4 mipmapped R8Unorm texture + bindless registration
    const std::byte mip0[16]{};
    const std::byte mip1[4]{};
    const std::byte mip2[1]{};
    const slw::rhi::TextureSubresourceUpload uploads[3] = {
        { 0u, 0u, 4u, 4u, mip0 },
        { 1u, 0u, 2u, 2u, mip1 },
        { 2u, 0u, 1u, 1u, mip2 },
    };
    slw::rhi::TextureDesc r8_desc{};
    r8_desc.width = 4u;
    r8_desc.height = 4u;
    r8_desc.mip_levels = 3u;
    r8_desc.format = slw::rhi::TextureFormat::R8Unorm;
    r8_desc.usage = slw::rhi::k_texture_usage_sampled | slw::rhi::k_texture_usage_transfer_dst;
    r8_desc.register_bindless = true;
    auto r8_res = dx12.create_texture(r8_desc, uploads);
    REQUIRE(r8_res.has_value());
    CHECK(dx12.get_bindless_index(*r8_res) != slw::rhi::k_invalid_bindless_index);

    // Storage texture + global RW binding
    slw::rhi::TextureDesc rw_desc{};
    rw_desc.width = 4u;
    rw_desc.height = 4u;
    rw_desc.format = slw::rhi::TextureFormat::Rgba16Float;
    rw_desc.usage = slw::rhi::k_texture_usage_sampled | slw::rhi::k_texture_usage_storage;
    rw_desc.register_bindless = false;
    auto rw_res = dx12.create_texture(rw_desc);
    REQUIRE(rw_res.has_value());
    dx12.bind_global_rw_texture_2d(15u, *rw_res);

    // Recreate back buffers and clear a frame through the rendering entry point.
    REQUIRE(dx12.resize_swapchain(80u, 72u).has_value());
    slw::rhi::FrameContext frame{};
    auto beg = dx12.begin_frame(frame);
    REQUIRE(beg.has_value());
    REQUIRE(*beg);
    REQUIRE(frame.cmd != nullptr);
    CHECK(frame.width == 80u);
    CHECK(frame.height == 72u);
    slw::rhi::RenderingAttachment color{};
    color.texture = frame.swapchain_texture;
    color.clear_color.f32 = { 0.2f, 0.4f, 0.6f, 1.0f };
    frame.cmd->begin_rendering({ { 0, 0, frame.width, frame.height }, std::span(&color, 1u) });
    frame.cmd->end_rendering();
    frame.cmd->transition_image(frame.swapchain_texture, slw::rhi::k_image_aspect_color,
                                slw::rhi::ImageLayout::ColorAttachment, slw::rhi::ImageLayout::PresentSrc,
                                slw::rhi::k_stage_color_attachment_output, slw::rhi::k_access_color_attachment_write,
                                slw::rhi::k_stage_bottom_of_pipe, slw::rhi::k_access_none);
    CHECK(dx12.end_frame_and_present(frame).has_value());
    dx12.wait_idle();

    if (dx12.supports_ray_query() || dx12.supports_ray_tracing()) {
        slw::rhi::BufferDesc bdesc{};
        bdesc.size_bytes = 256u;
        bdesc.usage = slw::rhi::k_buffer_usage_storage | slw::rhi::k_buffer_usage_device_address |
                      slw::rhi::k_buffer_usage_accel_input;
        auto buf_res = dx12.create_buffer(bdesc);
        REQUIRE(buf_res.has_value());
        CHECK(dx12.get_buffer_device_address(*buf_res) != 0u);

        auto as_res = dx12.create_acceleration_structure(slw::rhi::AccelerationStructureType::BottomLevel, 4096u,
                                                         "test_dx12_blas");
        REQUIRE(as_res.has_value());
        CHECK(dx12.get_as_device_address(*as_res) != 0u);
        dx12.destroy_acceleration_structure(*as_res);
        dx12.destroy_buffer(*buf_res);
    }

    dx12.destroy_texture(*rw_res);
    dx12.destroy_texture(*r8_res);
    dx12.shutdown();
}
#endif
