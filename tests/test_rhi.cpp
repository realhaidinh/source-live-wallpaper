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
#endif
