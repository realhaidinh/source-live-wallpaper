#include "slw/core/log.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

#include <windows.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>

namespace {

struct ViewerState {
    bool running = true;
    bool resized = false;
    uint32_t width = 1280;
    uint32_t height = 720;
};

struct TonemapPushConstants {
    uint32_t hdrTextureIndex = 0;
    float exposure = 1.0f;
    float _pad0 = 0.0f;
    float _pad1 = 0.0f;
};

LRESULT CALLBACK ViewerWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* st = reinterpret_cast<ViewerState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        st = static_cast<ViewerState*>(cs->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(st));
        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }

    if (st) {
        switch (msg) {
        case WM_CLOSE:
            st->running = false;
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            st->running = false;
            PostQuitMessage(0);
            return 0;
        case WM_SIZE:
            st->width = LOWORD(lParam);
            st->height = HIWORD(lParam);
            st->resized = true;
            return 0;
        case WM_KEYDOWN:
            if (wParam == VK_ESCAPE) {
                st->running = false;
                PostQuitMessage(0);
            }
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace

int main() {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    slw::log::SetLevel(slw::log::Level::Debug);
    slw::log::Info("slw-viewer starting (M3.2 Vulkan 1.3 RHI verification)");

    ViewerState state{};
    HINSTANCE hInst = GetModuleHandleW(nullptr);
    constexpr wchar_t kClassName[] = L"SlwViewerWindowClass";

    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.lpfnWndProc = &ViewerWndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = kClassName;
    RegisterClassExW(&wc);

    RECT rc{ 0, 0, static_cast<LONG>(state.width), static_cast<LONG>(state.height) };
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);

    HWND hwnd = CreateWindowExW(
        0, kClassName, L"Source Live Wallpaper — Vulkan 1.3 Viewer (M3.2)",
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        CW_USEDEFAULT, CW_USEDEFAULT,
        rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, hInst, &state);

    if (!hwnd) {
        slw::log::Error("CreateWindowExW failed");
        return 1;
    }

    slw::rhi::vk::VkDeviceContext rhi;
    slw::rhi::vk::DeviceCreateInfo devInfo{};
    devInfo.hwnd = hwnd;
    devInfo.width = state.width;
    devInfo.height = state.height;
#ifndef NDEBUG
    devInfo.enableValidation = true;
#endif

    if (auto res = rhi.Initialize(devInfo); !res) {
        slw::log::Error("RHI init failed: {}", res.error().message);
        return 1;
    }

    const std::filesystem::path shaderDir(SLW_SHADER_DIR);
    auto vsSpv = slw::rhi::vk::LoadSpirvFile(shaderDir / "tonemap_vs.spv");
    auto fsSpv = slw::rhi::vk::LoadSpirvFile(shaderDir / "tonemap_ps.spv");
    if (!vsSpv || !fsSpv) {
        slw::log::Error("Failed to load tonemap SPIR-V from '{}'", shaderDir.string());
        return 1;
    }

    slw::rhi::GraphicsPipelineDesc gpDesc{};
    gpDesc.vertexSpirv = *vsSpv;
    gpDesc.fragmentSpirv = *fsSpv;
    gpDesc.colorFormat = rhi.SwapchainFormat();
    gpDesc.cullMode = slw::rhi::CullMode::None;

    auto pipeRes = rhi.CreateGraphicsPipeline(gpDesc);
    if (!pipeRes) {
        slw::log::Error("Failed to create tonemap pipeline: {}", pipeRes.error().message);
        return 1;
    }
    const slw::rhi::PipelineHandle tonemapPipe = *pipeRes;

    const auto startTime = std::chrono::steady_clock::now();

    while (state.running) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                state.running = false;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!state.running) break;

        if (state.resized) {
            state.resized = false;
            if (auto r = rhi.ResizeSwapchain(state.width, state.height); !r) {
                slw::log::Error("ResizeSwapchain failed: {}", r.error().message);
                break;
            }
        }

        slw::rhi::vk::FrameContext frame{};
        auto acq = rhi.BeginFrame(frame);
        if (!acq) {
            slw::log::Error("BeginFrame failed: {}", acq.error().message);
            break;
        }
        if (!*acq) {
            Sleep(16);
            continue;
        }

        slw::rhi::vk::VkDeviceContext::CmdTransitionImage(
            frame.cmd, frame.swapchainImage, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        VkRenderingAttachmentInfo colorAtt{ VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
        colorAtt.imageView = frame.swapchainView;
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAtt.clearValue.color = { { 0.05f, 0.05f, 0.08f, 1.0f } };

        VkRenderingInfo rendInfo{ VK_STRUCTURE_TYPE_RENDERING_INFO };
        rendInfo.renderArea = { { 0, 0 }, { frame.width, frame.height } };
        rendInfo.layerCount = 1;
        rendInfo.colorAttachmentCount = 1;
        rendInfo.pColorAttachments = &colorAtt;

        vkCmdBeginRendering(frame.cmd, &rendInfo);
        slw::rhi::vk::VkDeviceContext::CmdSetNegativeYViewportAndScissor(frame.cmd, frame.width, frame.height);

        VkDescriptorSet bindlessSet = rhi.BindlessDescriptorSet();
        vkCmdBindDescriptorSets(
            frame.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
            rhi.SharedPipelineLayout(), 0, 1, &bindlessSet, 0, nullptr);
        vkCmdBindPipeline(frame.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, rhi.GetVkPipeline(tonemapPipe));

        const float t = std::chrono::duration<float>(std::chrono::steady_clock::now() - startTime).count();
        TonemapPushConstants pc{};
        pc.exposure = 1.0f + 0.35f * std::sin(t * 2.0f);
        vkCmdPushConstants(
            frame.cmd, rhi.SharedPipelineLayout(),
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(pc), &pc);

        vkCmdDraw(frame.cmd, 3, 1, 0, 0);
        vkCmdEndRendering(frame.cmd);

        slw::rhi::vk::VkDeviceContext::CmdTransitionImage(
            frame.cmd, frame.swapchainImage, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_NONE, 0);

        if (auto p = rhi.EndFrameAndPresent(frame); !p) {
            slw::log::Error("EndFrameAndPresent failed: {}", p.error().message);
            break;
        }
    }

    rhi.WaitIdle();
    rhi.DestroyPipeline(tonemapPipe);
    rhi.Shutdown();
    slw::log::Info("slw-viewer exited cleanly");
    return 0;
}
