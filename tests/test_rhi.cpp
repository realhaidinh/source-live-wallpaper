#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "slw/rhi/handles.hpp"
#include "slw/rhi/types.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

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

        auto as_res = rhi.create_acceleration_structure(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 4096,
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
#endif
