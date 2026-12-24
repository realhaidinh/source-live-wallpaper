#include "slw/core/config.hpp"
#include "slw/core/log.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/host/desktop_host.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"

#include <windows.h>

#include <filesystem>

namespace {

std::filesystem::path ResolveConfigPath() {
    wchar_t exePath[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    std::filesystem::path dir = std::filesystem::path(exePath).parent_path();
    return dir / "slw.toml";
}

slw::Config LoadOrDefaultConfig(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        slw::log::Info("Config '{}' not found; using built-in defaults", path.string());
        return slw::Config{};
    }
    auto res = slw::LoadConfigFile(path);
    if (!res) {
        slw::log::Warn("Failed to load config ({}): {}; falling back to defaults",
                       slw::ErrorCodeName(res.error().code), res.error().message);
        return slw::Config{};
    }
    return *res;
}

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    slw::log::SetLevel(slw::log::Level::Debug);
    slw::log::SetLogFile("slw.log");
    slw::log::Info("slw-daemon starting (v0.1 M1 scaffold)");

    const auto configPath = ResolveConfigPath();
    slw::Config config = LoadOrDefaultConfig(configPath);
    slw::log::Info("Config active: map='{}', fps_cap={}, exposure={:.2f}, pause_on_battery={}",
                   config.map, config.fpsCap, config.exposure, config.pauseOnBattery);

    if (auto vkRes = slw::rhi::vk::ProbeVulkanLoader(); !vkRes) {
        slw::log::Error("Vulkan loader check failed: {}", vkRes.error().message);
        return 1;
    }
    slw::log::Info("Vulkan loader initialized via volk");

    slw::ThreadPool pool;
    slw::log::Info("ThreadPool started with {} workers", pool.WorkerCount());

    slw::host::TrayWatcherWindow tray;
    slw::host::TrayCallbacks callbacks{};
    callbacks.onPauseToggled = [](bool paused) {
        slw::log::Info("Wallpaper state changed: {}", paused ? "PAUSED" : "RUNNING");
    };
    callbacks.onReloadRequested = [&config, &configPath]() {
        config = LoadOrDefaultConfig(configPath);
        slw::log::Info("Config reloaded: map='{}', fps_cap={}", config.map, config.fpsCap);
    };
    callbacks.onTaskbarCreated = []() {
        slw::log::Info("Explorer restarted -> reattach hook ready for M4");
    };
    callbacks.onDisplayChanged = [](uint32_t w, uint32_t h) {
        slw::log::Info("Display changed: {}x{}", w, h);
    };
    callbacks.onExitRequested = []() {
        slw::log::Info("Exit requested via tray/session");
    };

    if (auto res = tray.Create(std::move(callbacks)); !res) {
        slw::log::Error("Failed to create tray watcher window: {}", res.error().message);
        return 1;
    }

    const int exitCode = tray.RunMessageLoop();
    tray.Destroy();
    slw::host::RestoreDesktopWallpaper();
    slw::log::Info("slw-daemon exited cleanly (code={})", exitCode);
    return exitCode;
}
