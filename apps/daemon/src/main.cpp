#include "slw/core/config.hpp"
#include "slw/core/log.hpp"
#include "slw/core/pause_state.hpp"
#include "slw/host/desktop_host.hpp"
#include "slw/ipc/pipe_win32.hpp"
#include "slw/ipc/protocol.hpp"
#include "slw/renderer/renderer.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/sim/sim_thread.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/sim/triple_buffer.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <windows.h>
#include <psapi.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kMaxDeviceLostRetries = 3;
constexpr uint32_t kFramesToResetRetries = 60;
constexpr uint32_t kMaxSmokeTestSeconds  = 86400;
constexpr UINT_PTR kSmokeTestTimerId     = 9001;
constexpr wchar_t kSingleInstanceMutex[] = L"Local\\SlwDaemonSingleInstance";

struct DaemonCliOptions {
    std::filesystem::path configPath;
    std::string mapOverride;
    std::optional<uint32_t> fpsOverride;
    std::wstring ipcPipeOverride;
    uint32_t smokeTestSeconds = 0;
    bool ignoreOcclusion = false;
    bool reinitTest = false; // Verifies VkDeviceContext Init -> Shutdown -> Init cycle cleanly
    bool disableCache = false;
};

std::filesystem::path ExeDirectory() {
    wchar_t exePath[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    return std::filesystem::path(exePath).parent_path();
}

bool FileExistsNoThrow(const std::filesystem::path& path) noexcept {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && !ec;
}

std::filesystem::path ResolveConfigPath() {
    return ExeDirectory() / "slw.toml";
}

std::filesystem::path ResolveCacheDir(const slw::Config& cfg) {
    if (!cfg.cacheDir.empty()) {
        return cfg.cacheDir;
    }
    return ExeDirectory() / "cache";
}

void LaunchSettingsUi(slw::host::TrayWatcherWindow& tray) {
    const std::filesystem::path uiExe = ExeDirectory() / "slw-ui.exe";
    if (!FileExistsNoThrow(uiExe)) {
        slw::log::Warn("Unable to launch slw-ui: '{}' not found", uiExe.string());
        tray.ShowBalloon(L"Source Live Wallpaper", L"slw-ui.exe was not found next to slw-daemon.exe.", true);
        return;
    }
    std::wstring cmdLine = L"\"" + uiExe.wstring() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(uiExe.c_str(), cmdLine.data(), nullptr, nullptr, FALSE,
                        0, nullptr, ExeDirectory().c_str(), &si, &pi)) {
        slw::log::Warn("CreateProcessW for slw-ui.exe failed (Win32 error {})", GetLastError());
        tray.ShowBalloon(L"Source Live Wallpaper", L"Failed to launch slw-ui.exe.", true);
        return;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    slw::log::Info("Launched slw-ui.exe (pid={})", pi.dwProcessId);
}

std::filesystem::path ResolveShaderDir() {
    const std::filesystem::path portable = ExeDirectory() / "shaders";
    if (FileExistsNoThrow(portable / "world_vs.spv")) {
        return portable;
    }
    return std::filesystem::path(SLW_SHADER_DIR);
}

std::wstring Utf8ToWide(std::string_view utf8) {
    if (utf8.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed);
    return out;
}

double QueryWorkingSetMB() noexcept {
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return 0.0;
    }
    return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
}

bool ParseUint32Wide(LPCWSTR text, uint32_t& outVal) noexcept {
    if (!text || text[0] == L'\0' || text[0] == L'-') return false;
    errno = 0;
    wchar_t* end = nullptr;
    const unsigned long long v = wcstoull(text, &end, 10);
    if (errno != 0 || end == text || *end != L'\0' || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    outVal = static_cast<uint32_t>(v);
    return true;
}

bool IsRecoverableGpuError(slw::ErrorCode code) noexcept {
    return code == slw::ErrorCode::DeviceLost || code == slw::ErrorCode::SurfaceLost;
}

slw::Config LoadOrDefaultConfig(const std::filesystem::path& path) {
    if (!FileExistsNoThrow(path)) {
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

DaemonCliOptions ParseCommandLine() {
    DaemonCliOptions opt{};
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return opt;

    auto toUtf8 = [](LPCWSTR ws) -> std::string {
        if (!ws) return {};
        const int needed = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
        if (needed <= 1) return {};
        std::string s(static_cast<size_t>(needed - 1), '\0');
        WideCharToMultiByte(CP_UTF8, 0, ws, -1, s.data(), needed, nullptr, nullptr);
        return s;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = toUtf8(argv[i]);
        if (arg == "--config") {
            if (i + 1 >= argc) {
                slw::log::Warn("Missing value for --config");
                continue;
            }
            opt.configPath = argv[++i];
        } else if (arg == "--map") {
            if (i + 1 >= argc) {
                slw::log::Warn("Missing value for --map");
                continue;
            }
            opt.mapOverride = toUtf8(argv[++i]);
        } else if (arg == "--fps-cap") {
            if (i + 1 >= argc) {
                slw::log::Warn("Missing value for --fps-cap");
                continue;
            }
            uint32_t f = 0;
            if (ParseUint32Wide(argv[++i], f) && (f == 30 || f == 60)) {
                opt.fpsOverride = f;
            } else {
                slw::log::Warn("Ignoring invalid --fps-cap value (expected 30 or 60)");
            }
        } else if (arg == "--smoke-test") {
            if (i + 1 >= argc) {
                slw::log::Warn("Missing value for --smoke-test");
                continue;
            }
            uint32_t sec = 0;
            if (ParseUint32Wide(argv[++i], sec)) {
                opt.smokeTestSeconds = std::min(sec, kMaxSmokeTestSeconds);
            } else {
                slw::log::Warn("Ignoring invalid --smoke-test duration");
            }
        } else if (arg == "--ignore-occlusion") {
            opt.ignoreOcclusion = true;
        } else if (arg == "--reinit-test") {
            opt.reinitTest = true;
        } else if (arg == "--no-cache") {
            opt.disableCache = true;
        } else if (arg == "--ipc-pipe") {
            if (i + 1 >= argc) {
                slw::log::Warn("Missing value for --ipc-pipe");
                continue;
            }
            opt.ipcPipeOverride = argv[++i];
        } else {
            slw::log::Warn("Ignoring unknown argument '{}'", arg);
        }
    }

    LocalFree(argv);
    return opt;
}

class HighResFrameTimer {
public:
    HighResFrameTimer() {
#ifdef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
        m_timer = CreateWaitableTimerExW(
            nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
#endif
        if (!m_timer) {
            m_timer = CreateWaitableTimerW(nullptr, FALSE, nullptr);
        }
    }

    ~HighResFrameTimer() {
        if (m_timer) CloseHandle(m_timer);
    }

    HighResFrameTimer(const HighResFrameTimer&) = delete;
    HighResFrameTimer& operator=(const HighResFrameTimer&) = delete;

    void WaitUntil(std::chrono::steady_clock::time_point targetTime) const {
        const auto now = std::chrono::steady_clock::now();
        if (targetTime <= now) return;

        const auto remainingNs = std::chrono::duration_cast<std::chrono::nanoseconds>(targetTime - now).count();
        if (m_timer) {
            if (remainingNs <= 200'000) return; // Avoid Sleep(1) oversleeping on sub-0.2 ms tails.
            // Negative value in 100-ns intervals = relative wait.
            LARGE_INTEGER due{};
            due.QuadPart = -(remainingNs / 100);
            if (SetWaitableTimer(m_timer, &due, 0, nullptr, nullptr, FALSE)) {
                WaitForSingleObject(m_timer, INFINITE);
                return;
            }
        }
        const DWORD ms = static_cast<DWORD>(std::max<int64_t>(1, remainingNs / 1'000'000));
        Sleep(ms);
    }

private:
    HANDLE m_timer = nullptr;
};

struct DaemonSharedState {
    std::mutex mutex;
    std::condition_variable cv;
    std::condition_variable ackCv;

    bool shutdownRequested = false;
    bool gpuReleaseRequested = false;
    bool gpuReleasedAck = false;
    bool reattachPending = false;
    bool monitorSwitchPending = false;
    bool reloadFromDiskPending = false;
    bool displayResizePending = false;
    bool configReloadPending = false;

    HWND wallpaperHwnd = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;

    slw::Config config;
    std::filesystem::path shaderDir;

    slw::PauseState pauseState;

    uint64_t totalFramesRendered = 0;
    uint64_t totalDeviceLostRecoveries = 0;
    uint32_t lastDrawCalls = 0;
    double lastAvgFrameCpuMs = 0.0;
    double lastMaxFrameCpuMs = 0.0;
    double lastAvgRecCpuMs = 0.0;
    double lastMaxRecCpuMs = 0.0;
    double lastMeasuredFps = 0.0;
    float lastLoadMs = 0.0f;
    bool lastLoadCacheHit = false;
    std::string loadedMapName;
    std::string activeMonitorName;
    std::string desktopModeName;
    std::vector<std::string> availableMaps;
    slw::sim::SimThread* activeSimThread = nullptr; // Guarded by mutex; null when stopped
};

struct RenderRuntime {
    slw::vfs::FileSystem vfs;
    std::filesystem::path mountedGameDir;
    bool mountedViaAutoDetect = false;
    std::string loadedMap;
    slw::renderer::CameraParams defaultCamera{};
    slw::renderer::CameraParams camera{};
    slw::rhi::vk::VkDeviceContext rhi;
    slw::renderer::WorldRenderer renderer;
    slw::sim::SimWorld simWorld;
    slw::sim::TripleBuffer<slw::sim::SimSnapshot> simTriple;
    slw::sim::SimThread simThread;
    std::vector<slw::renderer::DynamicDrawTransform> dynamicTransforms;
    std::vector<slw::renderer::DynamicSpriteState> dynamicSprites;
    std::vector<slw::renderer::DynamicLightState> dynamicLights;
    std::vector<slw::renderer::DynamicAnimState> dynamicAnims;
    std::chrono::steady_clock::time_point lastSimAcquireTime{};
    std::chrono::steady_clock::time_point animStartTime = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point lastFrameTime = std::chrono::steady_clock::now();
    DaemonSharedState* sharedState = nullptr;
    bool gpuReady = false;
    uint32_t retryCount = 0;
    uint32_t successfulFramesSinceRecovery = 0;

    void StopSim() {
        if (sharedState) {
            std::scoped_lock lock(sharedState->mutex);
            if (sharedState->activeSimThread == &simThread) {
                sharedState->activeSimThread = nullptr;
            }
        }
        simThread.Stop();
    }

    void StartSim() {
        if (!sharedState) return;
        simThread.Start(simWorld, simTriple, sharedState->pauseState);
        lastSimAcquireTime = std::chrono::steady_clock::now();
        {
            std::scoped_lock lock(sharedState->mutex);
            sharedState->activeSimThread = &simThread;
        }
    }

    void ReleaseGpu() {
        StopSim();
        renderer.Shutdown();
        rhi.Shutdown();
        gpuReady = false;
    }

    slw::VoidResult EnsureVfsMounted(const slw::Config& cfg) {
        const bool wantAuto = cfg.gameDir.empty();
        if (wantAuto && mountedViaAutoDetect && vfs.GameMountCount() > 0) {
            return {};
        }

        std::filesystem::path desiredDir = cfg.gameDir;
        if (wantAuto) {
            auto found = slw::vfs::FindHl2GameDir();
            if (!found) return std::unexpected(found.error());
            desiredDir = *found;
        }
        if (desiredDir == mountedGameDir && vfs.GameMountCount() > 0) {
            mountedViaAutoDetect = wantAuto;
            return {};
        }

        vfs.ClearGameMounts();
        if (auto r = vfs.MountGameDirectory(desiredDir); !r) {
            return r;
        }
        mountedGameDir = desiredDir;
        mountedViaAutoDetect = wantAuto;

        // Populate available map list for IPC map selector (slw-ui).
        auto rawMaps = vfs.ListFiles("maps/", ".bsp", false);
        std::vector<std::string> mapNames;
        mapNames.reserve(rawMaps.size());
        for (const auto& p : rawMaps) {
            std::string_view sv = p;
            if (sv.starts_with("maps/")) sv.remove_prefix(5);
            if (sv.ends_with(".bsp")) sv.remove_suffix(4);
            if (!sv.empty()) mapNames.emplace_back(sv);
        }
        if (sharedState) {
            std::scoped_lock lock(sharedState->mutex);
            sharedState->availableMaps = std::move(mapNames);
        }
        return {};
    }

    slw::VoidResult LoadSceneIntoGpu(const slw::Config& cfg) {
        if (auto r = EnsureVfsMounted(cfg); !r) return r;

        const auto loadStart = std::chrono::steady_clock::now();
        slw::scene::SceneCacheStats cacheStats{};
        slw::Result<slw::scene::WorldScene> sceneRes = cfg.enableDiskCache
            ? slw::scene::LoadWorldSceneCached(vfs, cfg.map, ResolveCacheDir(cfg), {}, &cacheStats)
            : slw::scene::LoadWorldSceneFromVfs(vfs, cfg.map);
        if (!sceneRes) return std::unexpected(sceneRes.error());

        if (sceneRes->initialCamera.has_value()) {
            defaultCamera.origin = sceneRes->initialCamera->origin;
            defaultCamera.angles = sceneRes->initialCamera->angles;
            defaultCamera.fov43 = sceneRes->initialCamera->fov43;
        } else {
            defaultCamera = slw::renderer::CameraParams{};
        }

        if (cfg.cameraOverride.has_value()) {
            camera.origin = cfg.cameraOverride->origin;
            camera.angles = cfg.cameraOverride->angles;
            camera.fov43 = cfg.cameraOverride->fov;
        } else {
            camera = defaultCamera;
        }

        if (auto upRes = renderer.UploadScene(*sceneRes); !upRes) {
            return upRes;
        }
        vfs.UnmountPakfile();
        loadedMap = cfg.map;

        // Extract solid static world triangles for M10 NPC grounding BVH before freeing vertices/indices.
        slw::sim::NavCollisionBvh navBvh;
        {
            std::vector<glm::vec3> colPos;
            std::vector<uint32_t> colIdx;
            slw::scene::ExtractSolidWorldTriangles(*sceneRes, colPos, colIdx);
            navBvh.Build(colPos, colIdx);
        }

        // Release heavy GPU-uploaded CPU buffers immediately before loading SimWorld.
        std::vector<slw::scene::SceneTexture>().swap(sceneRes->textures);
        std::vector<uint16_t>().swap(sceneRes->lightmapAtlas.rgba16fData);
        std::vector<slw::scene::WorldVertex>().swap(sceneRes->vertices);
        std::vector<uint32_t>().swap(sceneRes->indices);
        std::vector<slw::scene::PropVertex>().swap(sceneRes->propVertices);
        std::vector<uint32_t>().swap(sceneRes->propIndices);
        std::vector<slw::scene::SkinnedVertex>().swap(sceneRes->skinnedVertices);
        std::vector<uint32_t>().swap(sceneRes->skinnedIndices);

        // Rebuild and restart 20 Hz simulation world for the newly loaded map.
        StopSim();
        std::vector<slw::sim::EntityBounds> entBounds;
        std::vector<slw::sim::EntitySkeletonBinding> skelBindings;
        entBounds.reserve(sceneRes->dynamicEntities.size());
        for (const auto& de : sceneRes->dynamicEntities) {
            entBounds.push_back(slw::sim::EntityBounds{ de.entityId, de.localMins, de.localMaxs });
            if (de.skeletonIndex != slw::scene::kInvalidIndex) {
                skelBindings.push_back(slw::sim::EntitySkeletonBinding{
                    de.entityId,
                    de.skeletonIndex,
                    de.initialSequence,
                    de.holdAnimation,
                    de.randomAnimation,
                    de.playbackRate
                });
            }
        }
        simWorld.Load(sceneRes->entities, entBounds);
        if (!sceneRes->skeletons.empty() && !skelBindings.empty()) {
            simWorld.SetSkeletonData(sceneRes->skeletons, skelBindings);
        }
        simWorld.SetNavigationData(sceneRes->navGraph, std::move(navBvh));
        dynamicTransforms.clear();
        dynamicSprites.clear();
        dynamicLights.clear();
        dynamicAnims.clear();
        animStartTime = std::chrono::steady_clock::now();
        lastFrameTime = animStartTime;
        StartSim();

        const float ms = std::chrono::duration<float, std::milli>(
            std::chrono::steady_clock::now() - loadStart).count();
        if (sharedState) {
            std::scoped_lock lock(sharedState->mutex);
            sharedState->lastLoadMs = ms;
            sharedState->lastLoadCacheHit = cacheStats.cacheHit;
            sharedState->loadedMapName = loadedMap;
        }
        slw::log::Info("Daemon loaded map '{}' in {:.1f} ms (cache={}, dynEntities={}, RAM={:.1f} MB)",
                       loadedMap, ms, cacheStats.cacheHit ? "HIT" : "MISS",
                       sceneRes->dynamicEntities.size(), QueryWorkingSetMB());
        return {};
    }

    slw::VoidResult InitGpuAndScene(
        HWND hwnd,
        uint32_t width,
        uint32_t height,
        const std::filesystem::path& shaderDir,
        const slw::Config& cfg) {

        ReleaseGpu();
        if (!hwnd || !IsWindow(hwnd) || width == 0 || height == 0) {
            return slw::MakeError(slw::ErrorCode::HostError, "Invalid wallpaper HWND/dimensions for GPU init");
        }

        slw::rhi::vk::DeviceCreateInfo devInfo{};
        devInfo.hwnd = hwnd;
        devInfo.width = width;
        devInfo.height = height;
        devInfo.lowPriorityQueue = true;
        devInfo.preferMailboxPresent = true;
        if (cfg.enableDiskCache) {
            devInfo.pipelineCachePath = ResolveCacheDir(cfg) / "vk_pipeline_cache.bin";
        }
#ifndef NDEBUG
        devInfo.enableValidation = true;
#endif
        if (auto r = rhi.Initialize(devInfo); !r) {
            ReleaseGpu();
            return r;
        }
        if (auto r = renderer.Initialize(rhi, shaderDir); !r) {
            ReleaseGpu();
            return r;
        }
        rhi.SavePipelineCache();
        if (auto r = renderer.ResizeTargets(rhi.SwapchainWidth(), rhi.SwapchainHeight()); !r) {
            ReleaseGpu();
            return r;
        }
        gpuReady = true;

        if (auto r = LoadSceneIntoGpu(cfg); !r) {
            ReleaseGpu();
            return r;
        }
        return {};
    }
};

void RunRenderThread(DaemonSharedState& shared, slw::host::TrayWatcherWindow& tray) {
    RenderRuntime rt{};
    rt.sharedState = &shared;
    HighResFrameTimer frameTimer;

    auto windowStart = std::chrono::steady_clock::now();
    uint32_t windowFrames = 0;
    double windowCpuMsSum = 0.0;
    double windowCpuMsMax = 0.0;
    double windowRecMsSum = 0.0;
    double windowRecMsMax = 0.0;
    double windowAcqMsSum = 0.0;
    double windowAcqMsMax = 0.0;
    double windowPresMsSum = 0.0;
    double windowPresMsMax = 0.0;
    bool wasPaused = false;
    auto resetSloWindow = [&]() {
        windowStart = std::chrono::steady_clock::now();
        windowFrames = 0;
        windowCpuMsSum = 0.0;
        windowCpuMsMax = 0.0;
        windowRecMsSum = 0.0;
        windowRecMsMax = 0.0;
        windowAcqMsSum = 0.0;
        windowAcqMsMax = 0.0;
        windowPresMsSum = 0.0;
        windowPresMsMax = 0.0;
    };

    auto pauseWithError = [&](slw::PauseReason reason, std::wstring_view tooltip, std::wstring_view balloon) {
        shared.pauseState.SetReason(reason, true);
        const uint32_t mask = shared.pauseState.Reasons();
        tray.SetPausedState(true, Utf8ToWide(slw::FormatPauseReasons(mask)));
        tray.ShowBalloon(tooltip, balloon, true);
    };

    auto scheduleRecovery = [&](const slw::Error& err) {
        rt.ReleaseGpu();

        if (!IsRecoverableGpuError(err.code)) {
            slw::log::Error("Fatal daemon initialization/load error ({}): {}",
                            slw::ErrorCodeName(err.code), err.message);
            pauseWithError(
                slw::PauseReason::FatalError,
                L"Source Live Wallpaper",
                Utf8ToWide(err.message));
            return;
        }

        if (rt.retryCount >= kMaxDeviceLostRetries) {
            slw::log::Error("Device lost recovery exhausted ({} retries); pausing daemon ({})",
                            kMaxDeviceLostRetries, err.message);
            pauseWithError(
                slw::PauseReason::DeviceLostLimit,
                L"Source Live Wallpaper",
                L"Graphics device was lost repeatedly and rendering has been paused.");
            return;
        }

        rt.retryCount += 1u;
        const auto backoff = std::chrono::milliseconds(250u << (rt.retryCount - 1u));
        slw::log::Warn("GPU/surface recovery {}/{} after '{}' (backoff {} ms)",
                       rt.retryCount, kMaxDeviceLostRetries, err.message, backoff.count());

        // Interruptible backoff wait: wakes immediately on shutdown or Explorer restart release.
        std::unique_lock lock(shared.mutex);
        shared.cv.wait_for(lock, backoff, [&]() {
            return shared.shutdownRequested || shared.gpuReleaseRequested;
        });
    };

    for (;;) {
        HWND hwnd = nullptr;
        uint32_t width = 0, height = 0;
        bool doRelease = false;
        bool doResize = false;
        bool doReload = false;
        slw::Config cfgCopy;
        std::filesystem::path shaderDirCopy;

        {
            std::unique_lock lock(shared.mutex);
            const bool pausedBeforeWait = shared.pauseState.IsPaused();
            if (pausedBeforeWait) {
                wasPaused = true;
            }
            shared.cv.wait(lock, [&]() {
                return shared.shutdownRequested ||
                       shared.gpuReleaseRequested ||
                       (!shared.pauseState.IsPaused() &&
                        shared.wallpaperHwnd != nullptr &&
                        shared.width > 0 && shared.height > 0);
            });

            if (shared.shutdownRequested) {
                break;
            }
            if (shared.gpuReleaseRequested) {
                doRelease = true;
            } else {
                // Only consume resize/reload once unpaused with a valid surface so events while
                // paused are never dropped.
                doResize = shared.displayResizePending;
                shared.displayResizePending = false;
                doReload = shared.configReloadPending;
                shared.configReloadPending = false;
                hwnd = shared.wallpaperHwnd;
                width = shared.width;
                height = shared.height;
                cfgCopy = shared.config;
                shaderDirCopy = shared.shaderDir;
            }
        }

        if (doRelease) {
            rt.ReleaseGpu();
            {
                std::scoped_lock lock(shared.mutex);
                shared.gpuReleaseRequested = false;
                shared.gpuReleasedAck = true;
            }
            shared.ackCv.notify_all();
            continue;
        }

        if (shared.pauseState.IsPaused() || !hwnd || width == 0 || height == 0) {
            wasPaused = true;
            continue;
        }
        if (wasPaused) {
            wasPaused = false;
            resetSloWindow();
        }

        if (!rt.gpuReady) {
            if (auto r = rt.InitGpuAndScene(hwnd, width, height, shaderDirCopy, cfgCopy); !r) {
                scheduleRecovery(r.error());
            } else {
                if (rt.retryCount > 0) {
                    std::scoped_lock lock(shared.mutex);
                    shared.totalDeviceLostRecoveries += 1u;
                    slw::log::Info("GPU recovery succeeded on attempt {}", rt.retryCount);
                }
                rt.successfulFramesSinceRecovery = 0;
                resetSloWindow();
            }
            continue;
        }

        if (doResize) {
            if (auto r = rt.rhi.ResizeSwapchain(width, height); !r) {
                if (IsRecoverableGpuError(r.error().code)) {
                    scheduleRecovery(r.error());
                    continue;
                }
                slw::log::Error("ResizeSwapchain failed: {}", r.error().message);
            } else if (rt.rhi.SwapchainWidth() > 0 && rt.rhi.SwapchainHeight() > 0) {
                if (auto tr = rt.renderer.ResizeTargets(rt.rhi.SwapchainWidth(), rt.rhi.SwapchainHeight()); !tr) {
                    slw::log::Error("ResizeTargets failed: {}", tr.error().message);
                    Sleep(100);
                    continue;
                }
            }
        }

        if (doReload) {
            const bool gameDirChanged =
                (!cfgCopy.gameDir.empty() && cfgCopy.gameDir != rt.mountedGameDir) ||
                (cfgCopy.gameDir.empty() && !rt.mountedViaAutoDetect);
            if (cfgCopy.map != rt.loadedMap || gameDirChanged) {
                if (auto r = rt.LoadSceneIntoGpu(cfgCopy); !r) {
                    slw::log::Error("Map reload '{}' failed: {}", cfgCopy.map, r.error().message);
                    tray.ShowBalloon(L"Source Live Wallpaper",
                                     Utf8ToWide("Failed to load map '" + cfgCopy.map + "': " + r.error().message),
                                     true);
                }
            } else if (cfgCopy.cameraOverride.has_value()) {
                rt.camera.origin = cfgCopy.cameraOverride->origin;
                rt.camera.angles = cfgCopy.cameraOverride->angles;
                rt.camera.fov43 = cfgCopy.cameraOverride->fov;
            } else {
                rt.camera = rt.defaultCamera;
            }
            resetSloWindow();
            slw::log::Info("Render config updated: map='{}', fps_cap={}, exposure={:.2f}",
                           cfgCopy.map, cfgCopy.fpsCap, cfgCopy.exposure);
        }

        const auto frameStart = std::chrono::steady_clock::now();
        const uint32_t fpsCap = (cfgCopy.fpsCap == 60) ? 60u : 30u;
        const auto frameBudget = std::chrono::nanoseconds(1'000'000'000LL / fpsCap);

        if (rt.rhi.SwapchainWidth() == 0 || rt.rhi.SwapchainHeight() == 0) {
            Sleep(50);
            continue;
        }
        if (auto tr = rt.renderer.ResizeTargets(rt.rhi.SwapchainWidth(), rt.rhi.SwapchainHeight()); !tr) {
            if (IsRecoverableGpuError(tr.error().code)) {
                scheduleRecovery(tr.error());
            } else {
                slw::log::Error("ResizeTargets failed: {}", tr.error().message);
                Sleep(100);
            }
            continue;
        }

        slw::rhi::vk::FrameContext frame{};
        const auto acqStart = std::chrono::steady_clock::now();
        auto acq = rt.rhi.BeginFrame(frame);
        const double acqMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - acqStart).count();
        if (!acq) {
            if (IsRecoverableGpuError(acq.error().code)) {
                scheduleRecovery(acq.error());
            } else {
                slw::log::Error("BeginFrame failed: {}", acq.error().message);
                Sleep(100);
            }
            continue;
        }
        if (!*acq) {
            frameTimer.WaitUntil(frameStart + frameBudget);
            continue;
        }

        slw::renderer::RenderTargetView rtv{};
        rtv.image = frame.swapchainImage;
        rtv.view = frame.swapchainView;
        rtv.width = frame.width;
        rtv.height = frame.height;
        rtv.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        rtv.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        // Acquire latest 20 Hz simulation snapshot from lock-free TripleBuffer.
        // Anchor interpolation alpha to the snapshot's actual publish timestamp (not Acquire time).
        const auto simNow = std::chrono::steady_clock::now();
        const double simNowSec = std::chrono::duration<double>(simNow.time_since_epoch()).count();
        if (rt.simTriple.Acquire()) {
            rt.lastSimAcquireTime = simNow;
        }
        const slw::sim::SimSnapshot& snap = rt.simTriple.ReadBuffer();
        const double refTime = (snap.publishTime > 0.0) ? snap.publishTime
            : std::chrono::duration<double>(rt.lastSimAcquireTime.time_since_epoch()).count();
        const float simAlpha = std::clamp(
            static_cast<float>((simNowSec - refTime) / slw::sim::kSimDt),
            0.0f, 1.0f);

        rt.dynamicTransforms.resize(snap.transforms.size());
        for (size_t i = 0; i < snap.transforms.size(); ++i) {
            const auto& t = snap.transforms[i];
            rt.dynamicTransforms[i] = slw::renderer::DynamicDrawTransform{
                t.entityId,
                slw::sim::InterpolateTransformMatrix(t, simAlpha),
                t.visible,
                t.bodyGroup,
                t.templateEntityId
            };
        }

        rt.dynamicSprites.resize(snap.sprites.size());
        for (size_t i = 0; i < snap.sprites.size(); ++i) {
            const auto& sp = snap.sprites[i];
            rt.dynamicSprites[i] = slw::renderer::DynamicSpriteState{
                sp.entityId,
                glm::mix(sp.prevPos, sp.currPos, simAlpha),
                sp.color,
                sp.alpha,
                sp.scale,
                sp.visible,
                sp.renderMode
            };
        }

        rt.dynamicLights.resize(snap.lights.size());
        for (size_t i = 0; i < snap.lights.size(); ++i) {
            const auto& lt = snap.lights[i];
            const glm::vec3 dirLerp = glm::mix(lt.prevDir, lt.currDir, simAlpha);
            const float dirLen = glm::length(dirLerp);
            rt.dynamicLights[i] = slw::renderer::DynamicLightState{
                glm::mix(lt.prevPos, lt.currPos, simAlpha),
                (dirLen > 1e-4f) ? (dirLerp / dirLen) : lt.currDir,
                lt.linearColor,
                glm::mix(lt.prevIntensity, lt.currIntensity, simAlpha),
                lt.radius,
                lt.kind,
                lt.flags,
                lt.constantAttn,
                lt.linearAttn,
                lt.quadraticAttn,
                lt.stopDot,
                lt.stopDot2
            };
        }

        auto lerpCycle = [](float a, float b, float t, bool looping) noexcept -> float {
            if (looping) {
                if (b < a && (a - b) > 0.5f) {
                    float c = a + ((b + 1.0f) - a) * t;
                    return (c >= 1.0f) ? (c - 1.0f) : c;
                }
                if (b > a && (b - a) > 0.5f) {
                    float c = (a + 1.0f) + (b - (a + 1.0f)) * t;
                    return (c >= 1.0f) ? (c - 1.0f) : c;
                }
            }
            return a + (b - a) * t;
        };
        rt.dynamicAnims.resize(snap.anims.size());
        for (size_t i = 0; i < snap.anims.size(); ++i) {
            const auto& an = snap.anims[i];
            slw::renderer::DynamicAnimState dst{};
            dst.entityId = an.entityId;
            dst.skeletonIndex = an.skeletonIndex;
            dst.eval.sequence = an.seq;
            dst.eval.prevSequence = an.prevSeq;
            dst.eval.cycle = lerpCycle(an.prevCycle, an.currCycle, simAlpha, an.looping);
            dst.eval.prevCycle = lerpCycle(an.prevSeqPrevCycle, an.prevSeqCurrCycle, simAlpha, an.prevSeqLooping);
            dst.eval.blendWeight = glm::mix(an.prevBlendWeight, an.currBlendWeight, simAlpha);
            dst.eval.poseParamCount = an.poseParamCount;
            for (uint32_t p = 0; p < dst.eval.poseParamCount && p < slw::scene::kMaxPoseParams; ++p) {
                dst.eval.poseParams[p] = glm::mix(an.prevPoseParams[p], an.currPoseParams[p], simAlpha);
            }
            rt.dynamicAnims[i] = dst;
        }

        const float frameDtSec = std::clamp(
            std::chrono::duration<float>(simNow - rt.lastFrameTime).count(), 0.0f, 0.25f);
        rt.lastFrameTime = simNow;
        const float animTimeSec = std::chrono::duration<float>(simNow - rt.animStartTime).count();

        slw::renderer::AtmosphereParams atmo{};
        atmo.timeSeconds = animTimeSec;
        atmo.deltaTimeSeconds = frameDtSec;
        if (snap.fog.active) {
            atmo.hasFogOverride = true;
            atmo.fog.enabled = snap.fog.enabled;
            atmo.fog.blend = snap.fog.blend;
            atmo.fog.radial = snap.fog.radial;
            atmo.fog.color = snap.fog.color;
            atmo.fog.color2 = snap.fog.color2;
            atmo.fog.dir = snap.fog.dir;
            atmo.fog.start = snap.fog.start;
            atmo.fog.end = snap.fog.end;
            atmo.fog.maxDensity = snap.fog.maxDensity;
            atmo.fog.farZ = snap.fog.farZ;
        }
        if (snap.tonemap.active) {
            atmo.tonemap.autoExposure = true;
            atmo.tonemap.autoExposureMin = snap.tonemap.autoExposureMin;
            atmo.tonemap.autoExposureMax = snap.tonemap.autoExposureMax;
            atmo.tonemap.tonemapRate = snap.tonemap.tonemapRate;
            atmo.tonemap.bloomScale = snap.tonemap.bloomScale;
            atmo.tonemap.keyValue = 0.22f;
        }
        atmo.sprites = rt.dynamicSprites;
        atmo.hasLightsOverride = true;
        atmo.lights = rt.dynamicLights;
        atmo.anims = rt.dynamicAnims;

        slw::renderer::CameraParams frameCam = rt.camera;
        if (!cfgCopy.cameraOverride.has_value() && snap.camera.active) {
            frameCam.origin = glm::mix(snap.camera.prevOrigin, snap.camera.currOrigin, simAlpha);
            frameCam.angles = slw::sim::LerpQAngle(snap.camera.prevAngles, snap.camera.currAngles, simAlpha);
            frameCam.fov43 = glm::mix(snap.camera.prevFov43, snap.camera.currFov43, simAlpha);
        }

        if (auto rec = rt.renderer.RecordFrame(frame.cmd, rtv, frameCam, cfgCopy.exposure, rt.dynamicTransforms, nullptr, &atmo); !rec) {
            // Recreate GPU state so the unsignaled fence / acquired imageAvailable semaphore is cleaned safely.
            slw::log::Error("RecordFrame failed: {}", rec.error().message);
            scheduleRecovery(slw::Error{ slw::ErrorCode::DeviceLost, rec.error().message });
            continue;
        }

        const auto presStart = std::chrono::steady_clock::now();
        if (auto pres = rt.rhi.EndFrameAndPresent(frame); !pres) {
            slw::log::Error("EndFrameAndPresent failed: {}", pres.error().message);
            scheduleRecovery(IsRecoverableGpuError(pres.error().code)
                                 ? pres.error()
                                 : slw::Error{ slw::ErrorCode::DeviceLost, pres.error().message });
            continue;
        }
        const auto frameEnd = std::chrono::steady_clock::now();
        const double presMs = std::chrono::duration<double, std::milli>(frameEnd - presStart).count();
        const double cpuMs = std::chrono::duration<double, std::milli>(frameEnd - frameStart).count();

        if (rt.retryCount > 0) {
            rt.successfulFramesSinceRecovery += 1u;
            if (rt.successfulFramesSinceRecovery >= kFramesToResetRetries) {
                rt.retryCount = 0;
                rt.successfulFramesSinceRecovery = 0;
            }
        }

        windowFrames += 1u;
        windowCpuMsSum += cpuMs;
        windowCpuMsMax = std::max(windowCpuMsMax, cpuMs);
        const double recMs = rt.renderer.LastStats().cpuTotalRecordMs;
        windowRecMsSum += recMs;
        windowRecMsMax = std::max(windowRecMsMax, recMs);
        windowAcqMsSum += acqMs;
        windowAcqMsMax = std::max(windowAcqMsMax, acqMs);
        windowPresMsSum += presMs;
        windowPresMsMax = std::max(windowPresMsMax, presMs);

        {
            std::scoped_lock lock(shared.mutex);
            shared.totalFramesRendered += 1u;
            shared.lastDrawCalls = rt.renderer.LastStats().drawCalls;
        }

        const double elapsedSec = std::chrono::duration<double>(frameEnd - windowStart).count();
        if (elapsedSec >= 5.0) {
            const double avgMs = windowCpuMsSum / std::max<uint32_t>(1, windowFrames);
            const double avgRecMs = windowRecMsSum / std::max<uint32_t>(1, windowFrames);
            const double fps = static_cast<double>(windowFrames) / elapsedSec;
            const double ramMb = QueryWorkingSetMB();
            {
                std::scoped_lock lock(shared.mutex);
                shared.lastAvgFrameCpuMs = avgMs;
                shared.lastMaxFrameCpuMs = windowCpuMsMax;
                shared.lastAvgRecCpuMs = avgRecMs;
                shared.lastMaxRecCpuMs = windowRecMsMax;
                shared.lastMeasuredFps = fps;
            }
            slw::log::Info(
                "SLO | fps={:.1f}/{} | acq={:.2f}/{:.2f}ms rec={:.3f}/{:.3f}ms pres={:.2f}/{:.2f}ms | wall avg={:.2f}ms max={:.2f}ms | drawCalls={} | RAM={:.1f} MB | recoveries={}",
                fps, fpsCap,
                windowAcqMsSum / std::max<uint32_t>(1, windowFrames), windowAcqMsMax,
                avgRecMs, windowRecMsMax,
                windowPresMsSum / std::max<uint32_t>(1, windowFrames), windowPresMsMax,
                avgMs, windowCpuMsMax,
                rt.renderer.LastStats().drawCalls, ramMb, shared.totalDeviceLostRecoveries);

            resetSloWindow();
        }

        frameTimer.WaitUntil(frameStart + frameBudget);
    }

    rt.ReleaseGpu();
    slw::log::Info("Render thread stopped cleanly");
}

int RunReinitVerificationTest(slw::host::IDesktopHost& desktopHost, const std::filesystem::path& shaderDir, const slw::Config& cfg) {
    slw::log::Info("Running VkDeviceContext Init -> Shutdown -> Init re-initialization test");
    RenderRuntime rt{};
    const auto rect = desktopHost.PrimaryMonitorScreenRect();

    for (int cycle = 1; cycle <= 2; ++cycle) {
        if (auto r = rt.InitGpuAndScene(desktopHost.WallpaperHwnd(), rect.width, rect.height, shaderDir, cfg); !r) {
            slw::log::Error("Re-init test cycle {} failed: {}", cycle, r.error().message);
            return 1;
        }
        slw::rhi::vk::FrameContext frame{};
        auto acq = rt.rhi.BeginFrame(frame);
        if (!acq || !*acq) {
            slw::log::Error("Re-init test cycle {} BeginFrame failed", cycle);
            rt.ReleaseGpu();
            return 1;
        }
        slw::renderer::RenderTargetView rtv{
            frame.swapchainImage, frame.swapchainView, frame.width, frame.height,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
        };
        if (auto rec = rt.renderer.RecordFrame(frame.cmd, rtv, rt.camera, cfg.exposure); !rec) {
            slw::log::Error("Re-init test cycle {} RecordFrame failed: {}", cycle, rec.error().message);
            rt.ReleaseGpu();
            return 1;
        }
        if (auto pres = rt.rhi.EndFrameAndPresent(frame); !pres) {
            slw::log::Error("Re-init test cycle {} EndFrameAndPresent failed: {}", cycle, pres.error().message);
            rt.ReleaseGpu();
            return 1;
        }
        rt.ReleaseGpu();
        slw::log::Info("Re-init test cycle {} passed cleanly (RAM={:.1f} MB)", cycle, QueryWorkingSetMB());
    }
    return 0;
}

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    slw::log::SetLevel(slw::log::Level::Info);
    slw::log::SetLogFile(ExeDirectory() / "slw.log");

    HANDLE singleInstanceMutex = CreateMutexW(nullptr, TRUE, kSingleInstanceMutex);
    if (singleInstanceMutex != nullptr && GetLastError() == ERROR_ALREADY_EXISTS) {
        slw::log::Warn("Another slw-daemon instance is already running; exiting");
        CloseHandle(singleInstanceMutex);
        return 0;
    }

    const DaemonCliOptions cli = ParseCommandLine();
    const std::filesystem::path configPath = cli.configPath.empty() ? ResolveConfigPath() : cli.configPath;

    slw::log::Info("slw-daemon starting (v0.2 M8)");

    slw::Config config = LoadOrDefaultConfig(configPath);
    if (!cli.mapOverride.empty()) config.map = cli.mapOverride;
    if (cli.fpsOverride.has_value()) config.fpsCap = *cli.fpsOverride;
    if (cli.disableCache) config.enableDiskCache = false;

    slw::log::Info("Config active: map='{}', fps_cap={}, exposure={:.2f}, monitor='{}', disk_cache={}, pause_on_battery={}",
                   config.map, config.fpsCap, config.exposure,
                   config.monitor.empty() ? "primary" : config.monitor,
                   config.enableDiskCache, config.pauseOnBattery);

    if (auto vkRes = slw::rhi::vk::ProbeVulkanLoader(); !vkRes) {
        slw::log::Error("Vulkan loader check failed: {}", vkRes.error().message);
        if (singleInstanceMutex) CloseHandle(singleInstanceMutex);
        return 1;
    }

    auto desktopHost = slw::host::CreateWin32DesktopHost();
    if (auto attachRes = desktopHost->AttachMonitor(config.monitor); !attachRes) {
        slw::log::Error("Failed to attach desktop host: {}", attachRes.error().message);
        if (singleInstanceMutex) CloseHandle(singleInstanceMutex);
        return 1;
    }

    const auto shaderDir = ResolveShaderDir();
    if (cli.reinitTest) {
        const int rc = RunReinitVerificationTest(*desktopHost, shaderDir, config);
        desktopHost->Detach();
        if (singleInstanceMutex) CloseHandle(singleInstanceMutex);
        return rc;
    }

    DaemonSharedState shared{};
    shared.config = config;
    shared.shaderDir = shaderDir;
    shared.wallpaperHwnd = desktopHost->WallpaperHwnd();
    shared.width = desktopHost->PrimaryMonitorScreenRect().width;
    shared.height = desktopHost->PrimaryMonitorScreenRect().height;
    shared.activeMonitorName = desktopHost->ActiveMonitorName();
    shared.desktopModeName = std::string(slw::host::DesktopModeName(desktopHost->Mode()));

    slw::host::TrayWatcherWindow tray;
    slw::host::AutoPauseWatcher autoPause;
    slw::ipc::PipeServer ipcServer;
    std::jthread renderThread;
    bool shutdownDone = false;

    auto performShutdown = [&]() {
        if (shutdownDone) return;
        shutdownDone = true;
        ipcServer.Stop();
        {
            std::scoped_lock lock(shared.mutex);
            shared.shutdownRequested = true;
        }
        shared.cv.notify_all();
        if (renderThread.joinable()) {
            renderThread.join();
        }
        autoPause.Stop();
        desktopHost->Detach();
        tray.Destroy();
    };

    auto updatePause = [&](slw::PauseReason reason, bool active) {
        const uint32_t prevMask = shared.pauseState.Reasons();
        const bool toggled = shared.pauseState.SetReason(reason, active);
        const uint32_t nextMask = shared.pauseState.Reasons();
        if (prevMask != nextMask) {
            const bool isPaused = nextMask != 0u;
            const std::string reasonStr = slw::FormatPauseReasons(nextMask);
            if (toggled) {
                slw::log::Info("Wallpaper state -> {} (reasons={})",
                               isPaused ? "PAUSED" : "RUNNING", reasonStr);
            }
            tray.SetPausedState(isPaused, Utf8ToWide(reasonStr));
            {
                std::scoped_lock lock(shared.mutex);
                if (shared.activeSimThread) shared.activeSimThread->NotifyStateChanged();
            }
            shared.cv.notify_all();
        }
    };

    auto applyAutoPauseSnapshot = [&](const slw::host::AutoPauseSnapshot& snap) {
        if (!cli.ignoreOcclusion) {
            updatePause(slw::PauseReason::OccludedOrFullscreen, snap.occludedOrFullscreen);
            updatePause(slw::PauseReason::NotificationState, snap.notificationStateBusy);
        }
        bool pauseBattery = false;
        {
            std::scoped_lock lock(shared.mutex);
            pauseBattery = shared.config.pauseOnBattery;
        }
        updatePause(slw::PauseReason::OnBattery, pauseBattery && snap.onBattery);
    };

    auto reattachDesktopHost = [&](std::string_view reason) {
        slw::log::Info("{} -> releasing GPU surface and re-attaching desktop host", reason);
        std::string monitorSelector;
        {
            std::unique_lock lock(shared.mutex);
            monitorSelector = shared.config.monitor;
            shared.reattachPending = true;
            shared.gpuReleaseRequested = true;
            shared.gpuReleasedAck = false;
            shared.wallpaperHwnd = nullptr;
            shared.width = 0;
            shared.height = 0;
        }
        shared.cv.notify_all();

        bool released = false;
        {
            std::unique_lock lock(shared.mutex);
            released = shared.ackCv.wait_for(lock, std::chrono::seconds(3), [&]() {
                return shared.gpuReleasedAck;
            });
        }
        if (!released) {
            slw::log::Warn("Render thread did not release GPU within 3 s; deferring desktop re-attach");
            return;
        }

        if (auto r = desktopHost->AttachMonitor(monitorSelector); !r) {
            slw::log::Error("Desktop host attach failed: {}", r.error().message);
            return;
        }
        const auto rect = desktopHost->PrimaryMonitorScreenRect();
        autoPause.SetTargetMonitor(rect, desktopHost->IsSpanningAllMonitors());
        {
            std::scoped_lock lock(shared.mutex);
            shared.reattachPending = false;
            shared.monitorSwitchPending = false;
            shared.wallpaperHwnd = desktopHost->WallpaperHwnd();
            shared.width = rect.width;
            shared.height = rect.height;
            shared.activeMonitorName = desktopHost->ActiveMonitorName();
            shared.desktopModeName = std::string(slw::host::DesktopModeName(desktopHost->Mode()));
        }
        shared.cv.notify_all();
    };

    auto reloadConfigFromDisk = [&]() {
        slw::Config reloaded = LoadOrDefaultConfig(configPath);
        if (!cli.mapOverride.empty()) reloaded.map = cli.mapOverride;
        if (cli.fpsOverride.has_value()) reloaded.fpsCap = *cli.fpsOverride;
        if (cli.disableCache) reloaded.enableDiskCache = false;
        bool monitorChanged = false;
        {
            std::scoped_lock lock(shared.mutex);
            monitorChanged = (reloaded.monitor != shared.config.monitor);
            shared.config = reloaded;
            shared.configReloadPending = true;
        }
        if (monitorChanged) {
            reattachDesktopHost("Monitor setting changed via config reload");
        }
        autoPause.EvaluateNow();
        shared.cv.notify_all();
        slw::log::Info("Config reloaded: map='{}', fps_cap={}, monitor='{}'",
                       reloaded.map, reloaded.fpsCap,
                       reloaded.monitor.empty() ? "primary" : reloaded.monitor);
    };

    slw::host::TrayCallbacks callbacks{};
    callbacks.onSettingsRequested = [&]() {
        LaunchSettingsUi(tray);
    };
    callbacks.onPauseToggled = [&](bool shouldPause) {
        updatePause(slw::PauseReason::Manual, shouldPause);
    };
    callbacks.onReloadRequested = [&]() {
        reloadConfigFromDisk();
    };
    callbacks.onTaskbarCreated = [&]() {
        reattachDesktopHost("Explorer restarted");
    };
    callbacks.onDisplayChanged = [&](uint32_t w, uint32_t h) {
        slw::log::Info("Display changed ({}x{}) -> updating desktop host bounds", w, h);
        if (auto r = desktopHost->UpdateBounds(); !r) {
            slw::log::Error("UpdateBounds failed: {}", r.error().message);
            return;
        }
        const auto rect = desktopHost->PrimaryMonitorScreenRect();
        autoPause.SetTargetMonitor(rect, desktopHost->IsSpanningAllMonitors());
        {
            std::scoped_lock lock(shared.mutex);
            shared.width = rect.width;
            shared.height = rect.height;
            shared.activeMonitorName = desktopHost->ActiveMonitorName();
            shared.displayResizePending = true;
        }
        shared.cv.notify_all();
    };
    callbacks.onSessionLockChanged = [&](bool locked) {
        updatePause(slw::PauseReason::SessionLocked, locked);
    };
    callbacks.onSessionActiveChanged = [&](bool connected) {
        updatePause(slw::PauseReason::SessionInactive, !connected);
    };
    callbacks.onDisplayPowerChanged = [&](bool displayOn) {
        updatePause(slw::PauseReason::DisplayOff, !displayOn);
    };
    callbacks.onSuspendChanged = [&](bool suspended) {
        updatePause(slw::PauseReason::SystemSuspended, suspended);
    };
    callbacks.onPowerStatusChanged = [&]() {
        autoPause.EvaluateNow();
    };
    auto processMainThreadPending = [&]() {
        bool needReattach = false;
        bool needMonitorSwitch = false;
        bool needReload = false;
        {
            std::scoped_lock lock(shared.mutex);
            needReattach = shared.reattachPending || shared.gpuReleaseRequested;
            needMonitorSwitch = shared.monitorSwitchPending;
            needReload = shared.reloadFromDiskPending;
            shared.reloadFromDiskPending = false;
        }
        if (needReload) {
            reloadConfigFromDisk();
        } else if (needMonitorSwitch) {
            reattachDesktopHost("Monitor switched via IPC");
        } else if (needReattach) {
            reattachDesktopHost("Deferred Explorer restart re-attach");
        }
    };
    callbacks.onPeriodicCheck = [&]() {
        autoPause.EvaluateNow();
        processMainThreadPending();
    };
    callbacks.onWake = [&]() {
        autoPause.EvaluateNow();
        processMainThreadPending();
    };
    callbacks.onExitRequested = []() {
        slw::log::Info("Exit requested via tray");
    };
    callbacks.onEndSession = [&]() {
        slw::log::Info("WM_ENDSESSION received -> stopping render thread and restoring wallpaper");
        performShutdown();
    };

    if (auto res = tray.Create(std::move(callbacks)); !res) {
        slw::log::Error("Failed to create tray watcher window: {}", res.error().message);
        desktopHost->Detach();
        if (singleInstanceMutex) CloseHandle(singleInstanceMutex);
        return 1;
    }

    // Start Named Pipe IPC server (\\.\pipe\slw_ipc, restricted to current user SID)
    auto handleIpcRequest = [&](const slw::ipc::Frame& req) -> slw::ipc::Frame {
        auto makeAck = [](std::string msg) {
            slw::ipc::Frame f{};
            f.msgType = slw::ipc::MsgType::Ack;
            f.flags = slw::ipc::kFlagResponse;
            f.payload = slw::ipc::SerializeAck(slw::ipc::AckPayload{ std::move(msg) });
            return f;
        };
        auto makeErr = [](slw::ErrorCode code, std::string msg) {
            slw::ipc::Frame f{};
            f.msgType = slw::ipc::MsgType::Error;
            f.flags = slw::ipc::kFlagResponse | slw::ipc::kFlagError;
            f.payload = slw::ipc::SerializeError(slw::ipc::ErrorPayload{
                static_cast<uint32_t>(code), std::move(msg)
            });
            return f;
        };

        switch (req.msgType) {
        case slw::ipc::MsgType::LoadMap: {
            auto p = slw::ipc::DeserializeLoadMap(req.payload);
            if (!p || p->mapName.empty()) {
                return makeErr(slw::ErrorCode::InvalidFormat, "Invalid or empty map name");
            }
            slw::Config snapCfg;
            {
                std::scoped_lock lock(shared.mutex);
                shared.config.map = p->mapName;
                shared.configReloadPending = true;
                snapCfg = shared.config;
            }
            if (p->persist) {
                if (auto sr = slw::SaveConfigFile(configPath, snapCfg); !sr) {
                    slw::log::Warn("IPC LoadMap: failed to save config: {}", sr.error().message);
                }
            }
            shared.cv.notify_all();
            return makeAck("Loading map " + p->mapName);
        }
        case slw::ipc::MsgType::SetFpsCap: {
            auto p = slw::ipc::DeserializeSetFpsCap(req.payload);
            if (!p || (p->fpsCap != 30u && p->fpsCap != 60u)) {
                return makeErr(slw::ErrorCode::ConfigError, "fps_cap must be 30 or 60");
            }
            slw::Config snapCfg;
            {
                std::scoped_lock lock(shared.mutex);
                shared.config.fpsCap = p->fpsCap;
                shared.configReloadPending = true;
                snapCfg = shared.config;
            }
            if (p->persist) {
                if (auto sr = slw::SaveConfigFile(configPath, snapCfg); !sr) {
                    slw::log::Warn("IPC SetFpsCap: failed to save config: {}", sr.error().message);
                }
            }
            shared.cv.notify_all();
            return makeAck("FPS cap updated");
        }
        case slw::ipc::MsgType::SetCameraMode: {
            auto p = slw::ipc::DeserializeSetCameraMode(req.payload);
            if (!p) return makeErr(slw::ErrorCode::InvalidFormat, "Invalid SetCameraMode payload");
            if (p->useOverride && (p->fov < 20.0f || p->fov > 130.0f)) {
                return makeErr(slw::ErrorCode::ConfigError, "Camera FOV must be in [20, 130]");
            }
            slw::Config snapCfg;
            {
                std::scoped_lock lock(shared.mutex);
                if (p->useOverride) {
                    shared.config.cameraOverride = slw::CameraOverride{ p->origin, p->angles, p->fov };
                } else {
                    shared.config.cameraOverride.reset();
                }
                shared.configReloadPending = true;
                snapCfg = shared.config;
            }
            if (p->persist) {
                if (auto sr = slw::SaveConfigFile(configPath, snapCfg); !sr) {
                    slw::log::Warn("IPC SetCameraMode: failed to save config: {}", sr.error().message);
                }
            }
            shared.cv.notify_all();
            return makeAck("Camera mode updated");
        }
        case slw::ipc::MsgType::Pause:
            updatePause(slw::PauseReason::Manual, true);
            return makeAck("Paused");
        case slw::ipc::MsgType::Resume:
            updatePause(slw::PauseReason::Manual, false);
            return makeAck("Resumed");
        case slw::ipc::MsgType::QueryTelemetry: {
            slw::ipc::TelemetryPayload tel{};
            {
                std::scoped_lock lock(shared.mutex);
                tel.fps = shared.lastMeasuredFps;
                tel.fpsCap = shared.config.fpsCap;
                tel.avgRecCpuMs = shared.lastAvgRecCpuMs;
                tel.avgWallMs = shared.lastAvgFrameCpuMs;
                tel.drawCalls = shared.lastDrawCalls;
                tel.totalFrames = shared.totalFramesRendered;
                tel.recoveries = shared.totalDeviceLostRecoveries;
                tel.currentMap = shared.loadedMapName.empty() ? shared.config.map : shared.loadedMapName;
                tel.activeMonitor = shared.activeMonitorName;
                tel.desktopMode = shared.desktopModeName;
                tel.lastLoadMs = shared.lastLoadMs;
                tel.lastLoadCacheHit = shared.lastLoadCacheHit;
            }
            tel.ramMb = QueryWorkingSetMB();
            const uint32_t mask = shared.pauseState.Reasons();
            tel.paused = (mask != 0u);
            tel.pauseReasons = slw::FormatPauseReasons(mask);

            slw::ipc::Frame f{};
            f.msgType = slw::ipc::MsgType::Telemetry;
            f.flags = slw::ipc::kFlagResponse;
            f.payload = slw::ipc::SerializeTelemetry(tel);
            return f;
        }
        case slw::ipc::MsgType::GetConfig: {
            slw::Config snapCfg;
            {
                std::scoped_lock lock(shared.mutex);
                snapCfg = shared.config;
            }
            slw::ipc::Frame f{};
            f.msgType = slw::ipc::MsgType::ConfigData;
            f.flags = slw::ipc::kFlagResponse;
            f.payload = slw::ipc::SerializeConfigData(snapCfg);
            return f;
        }
        case slw::ipc::MsgType::SetSettings: {
            auto p = slw::ipc::DeserializeSetSettings(req.payload);
            if (!p) return makeErr(slw::ErrorCode::InvalidFormat, "Invalid SetSettings payload");
            if (p->exposure <= 0.0f || p->exposure > 32.0f) {
                return makeErr(slw::ErrorCode::ConfigError, "Exposure must be in (0, 32]");
            }
            slw::Config snapCfg;
            bool monitorChanged = false;
            {
                std::scoped_lock lock(shared.mutex);
                monitorChanged = (p->monitor != shared.config.monitor);
                shared.config.exposure = p->exposure;
                shared.config.pauseOnBattery = p->pauseOnBattery;
                shared.config.monitor = p->monitor;
                shared.config.enableDiskCache = p->enableDiskCache;
                shared.config.gameDir = std::filesystem::path(p->gameDir);
                shared.configReloadPending = true;
                if (monitorChanged) shared.monitorSwitchPending = true;
                snapCfg = shared.config;
            }
            if (p->persist) {
                if (auto sr = slw::SaveConfigFile(configPath, snapCfg); !sr) {
                    slw::log::Warn("IPC SetSettings: failed to save config: {}", sr.error().message);
                }
            }
            tray.WakeMainThread();
            shared.cv.notify_all();
            return makeAck("Settings updated");
        }
        case slw::ipc::MsgType::ListMaps: {
            std::vector<std::string> maps;
            std::filesystem::path gameDirSnap;
            {
                std::scoped_lock lock(shared.mutex);
                maps = shared.availableMaps;
                gameDirSnap = shared.config.gameDir;
            }
            // If daemon started paused before RenderThread mounted VFS, enumerate on demand.
            if (maps.empty()) {
                std::filesystem::path desiredDir = gameDirSnap;
                if (desiredDir.empty()) {
                    if (auto found = slw::vfs::FindHl2GameDir()) desiredDir = *found;
                }
                if (!desiredDir.empty()) {
                    slw::vfs::FileSystem tmpVfs;
                    if (tmpVfs.MountGameDirectory(desiredDir)) {
                        for (const auto& p : tmpVfs.ListFiles("maps/", ".bsp", false)) {
                            std::string_view sv = p;
                            if (sv.starts_with("maps/")) sv.remove_prefix(5);
                            if (sv.ends_with(".bsp")) sv.remove_suffix(4);
                            if (!sv.empty()) maps.emplace_back(sv);
                        }
                        if (!maps.empty()) {
                            std::scoped_lock lock(shared.mutex);
                            if (shared.availableMaps.empty()) shared.availableMaps = maps;
                        }
                    }
                }
            }
            slw::ipc::Frame f{};
            f.msgType = slw::ipc::MsgType::MapList;
            f.flags = slw::ipc::kFlagResponse;
            f.payload = slw::ipc::SerializeMapList(maps);
            return f;
        }
        case slw::ipc::MsgType::ListMonitors: {
            const auto mons = slw::host::EnumerateMonitors();
            std::vector<slw::ipc::MonitorEntry> entries;
            entries.reserve(mons.size());
            for (const auto& m : mons) {
                entries.push_back(slw::ipc::MonitorEntry{
                    m.index, m.deviceName, m.friendlyName,
                    m.rect.x, m.rect.y, m.rect.width, m.rect.height, m.isPrimary
                });
            }
            slw::ipc::Frame f{};
            f.msgType = slw::ipc::MsgType::MonitorList;
            f.flags = slw::ipc::kFlagResponse;
            f.payload = slw::ipc::SerializeMonitorList(entries);
            return f;
        }
        case slw::ipc::MsgType::ClearCache: {
            std::filesystem::path cacheDir;
            {
                std::scoped_lock lock(shared.mutex);
                cacheDir = ResolveCacheDir(shared.config);
            }
            auto cleared = slw::scene::ClearDiskCache(cacheDir);
            if (!cleared) {
                return makeErr(cleared.error().code, cleared.error().message);
            }
            return makeAck(std::format("Cleared {} cache file(s)", *cleared));
        }
        case slw::ipc::MsgType::ReloadConfig: {
            {
                std::scoped_lock lock(shared.mutex);
                shared.reloadFromDiskPending = true;
            }
            tray.WakeMainThread();
            return makeAck("Reloading config");
        }
        default:
            return makeErr(slw::ErrorCode::UnsupportedFeature, "Unknown IPC message type");
        }
    };

    const std::wstring pipeName = cli.ipcPipeOverride.empty()
        ? std::wstring(slw::ipc::kDefaultPipeName)
        : cli.ipcPipeOverride;
    if (auto ipcRes = ipcServer.Start(handleIpcRequest, pipeName, "0.2.0"); !ipcRes) {
        slw::log::Warn("IPC server failed to start: {}", ipcRes.error().message);
    } else {
        slw::log::Info("IPC server listening on named pipe");
    }

    if (auto apRes = autoPause.Start(desktopHost->PrimaryMonitorScreenRect(),
                                     applyAutoPauseSnapshot,
                                     desktopHost->IsSpanningAllMonitors()); !apRes) {
        slw::log::Warn("AutoPauseWatcher failed to start: {}", apRes.error().message);
    }

    if (cli.smokeTestSeconds > 0 && tray.Hwnd()) {
        slw::log::Info("Smoke test mode enabled ({} s, ignoreOcclusion={})",
                       cli.smokeTestSeconds, cli.ignoreOcclusion ? "true" : "false");
        SetTimer(tray.Hwnd(), kSmokeTestTimerId, cli.smokeTestSeconds * 1000u,
                 [](HWND hwnd, UINT, UINT_PTR id, DWORD) {
                     KillTimer(hwnd, id);
                     PostQuitMessage(0);
                 });
    }

    renderThread = std::jthread([&](std::stop_token) {
        RunRenderThread(shared, tray);
    });

    const int exitCode = tray.RunMessageLoop();
    performShutdown();

    if (singleInstanceMutex) {
        ReleaseMutex(singleInstanceMutex);
        CloseHandle(singleInstanceMutex);
    }

    slw::log::Info(
        "slw-daemon summary | frames={} | lastFps={:.1f} | avgRecCpu={:.3f}ms maxRecCpu={:.3f}ms | avgWall={:.2f}ms maxWall={:.2f}ms | drawCalls={} | RAM={:.1f} MB | recoveries={}",
        shared.totalFramesRendered, shared.lastMeasuredFps,
        shared.lastAvgRecCpuMs, shared.lastMaxRecCpuMs,
        shared.lastAvgFrameCpuMs, shared.lastMaxFrameCpuMs,
        shared.lastDrawCalls, QueryWorkingSetMB(),
        shared.totalDeviceLostRecoveries);
    slw::log::Info("slw-daemon exited cleanly (code={})", exitCode);
    return exitCode;
}
