#pragma once

#include "slw/core/error.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct HWND__;
using HWND = HWND__*;

namespace slw::host {

enum class DesktopMode : uint8_t {
    ClassicWorkerW = 0, // Windows 10 / pre-24H2: child of top-level WorkerW behind SHELLDLL_DefView
    RaisedProgman  = 1, // Windows 11 24H2+: WS_EX_LAYERED child of Progman behind SHELLDLL_DefView
};

[[nodiscard]] constexpr std::string_view DesktopModeName(DesktopMode mode) noexcept {
    switch (mode) {
    case DesktopMode::ClassicWorkerW: return "ClassicWorkerW";
    case DesktopMode::RaisedProgman:  return "RaisedProgman";
    }
    return "Unknown";
}

struct MonitorRect {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct MonitorInfo {
    uint32_t index = 0;
    std::string deviceName;   // e.g. "\\\\.\\DISPLAY1"
    std::string friendlyName; // e.g. "DISPLAY1 (1920x1080) [Primary]"
    MonitorRect rect{};
    bool isPrimary = false;
};

// Enumerates all currently active display monitors on Windows.
[[nodiscard]] std::vector<MonitorInfo> EnumerateMonitors();

// Abstraction over Windows desktop wallpaper window attachment (Spec v3.1 Section 5.1).
// Supports both Classic Desktop (WorkerW) and Raised Desktop (Progman with WS_EX_NOREDIRECTIONBITMAP).
class IDesktopHost {
public:
    virtual ~IDesktopHost() = default;

    // Discovers desktop hierarchy, creates wallpaper child window sized to the primary monitor,
    // and positions it behind desktop icons.
    [[nodiscard]] virtual VoidResult AttachPrimaryMonitor() = 0;

    // Attaches to a specific monitor selector:
    //   "" or "primary" -> primary monitor
    //   "span" or "all" -> full virtual desktop spanning all monitors
    //   device name (e.g. "\\\\.\\DISPLAY2") or 0-based index ("0", "1", ...)
    // Falls back to primary monitor if the requested display is not connected.
    [[nodiscard]] virtual VoidResult AttachMonitor(std::string_view monitorSelector) = 0;

    // Recomputes target monitor bounds in parent coordinates and updates child window size/position.
    [[nodiscard]] virtual VoidResult UpdateBounds() = 0;

    // Hides, unparents, and destroys the wallpaper window, then restores the user's original wallpaper.
    virtual void Detach() = 0;

    [[nodiscard]] virtual HWND WallpaperHwnd() const noexcept = 0;
    [[nodiscard]] virtual MonitorRect PrimaryMonitorScreenRect() const noexcept = 0;
    [[nodiscard]] virtual DesktopMode Mode() const noexcept = 0;
    [[nodiscard]] virtual std::string ActiveMonitorName() const = 0;
    [[nodiscard]] virtual bool IsSpanningAllMonitors() const noexcept = 0;
};

[[nodiscard]] std::unique_ptr<IDesktopHost> CreateWin32DesktopHost();

// Returns Windows CurrentBuildNumber from registry (e.g. 26100 for Win11 24H2), or 0 on failure.
[[nodiscard]] uint32_t QueryWindowsBuildNumber() noexcept;

struct TrayCallbacks {
    std::function<void(bool paused)> onPauseToggled;
    std::function<void()> onSettingsRequested;
    std::function<void()> onReloadRequested;
    std::function<void()> onExitRequested;
    std::function<void()> onTaskbarCreated;
    std::function<void(uint32_t width, uint32_t height)> onDisplayChanged;
    std::function<void(bool locked)> onSessionLockChanged;
    std::function<void(bool connected)> onSessionActiveChanged;
    std::function<void(bool displayOn)> onDisplayPowerChanged;
    std::function<void(bool suspended)> onSuspendChanged;
    std::function<void()> onPowerStatusChanged;
    std::function<void()> onPeriodicCheck;
    std::function<void()> onWake;
    std::function<void()> onEndSession;
};

// Hidden top-level window hosting:
// - Tray icon (Pause / Reload / Exit + balloon notifications)
// - Broadcast message receiver for TaskbarCreated & WM_DISPLAYCHANGE
// - Session lock/unlock & power broadcast receiver (Spec v3.1 Sections 2 & 5.2)
class TrayWatcherWindow {
public:
    TrayWatcherWindow() = default;
    ~TrayWatcherWindow();

    TrayWatcherWindow(const TrayWatcherWindow&) = delete;
    TrayWatcherWindow& operator=(const TrayWatcherWindow&) = delete;

    [[nodiscard]] VoidResult Create(TrayCallbacks callbacks);
    void Destroy();
    void SetPausedState(bool paused, std::wstring_view reasonText = {});
    void ShowBalloon(std::wstring_view title, std::wstring_view message, bool isError = false);
    void WakeMainThread();
    void RequestQuit(int exitCode = 0);
    [[nodiscard]] HWND Hwnd() const noexcept;

    // Runs standard Win32 message loop until WM_QUIT.
    int RunMessageLoop();

private:
    struct Impl;
    Impl* m_impl = nullptr;
};

struct AutoPauseSnapshot {
    bool occludedOrFullscreen = false;
    bool notificationStateBusy = false;
    bool onBattery = false;
};

// Event-driven monitor occlusion / fullscreen / D3D notification / battery watcher (Spec v3.1 Section 5.2).
// Installs out-of-context WinEventHooks so foreground/maximize/move/minimize changes pause immediately
// without busy polling.
class AutoPauseWatcher {
public:
    using SnapshotCallback = std::function<void(const AutoPauseSnapshot&)>;

    AutoPauseWatcher() = default;
    ~AutoPauseWatcher();

    AutoPauseWatcher(const AutoPauseWatcher&) = delete;
    AutoPauseWatcher& operator=(const AutoPauseWatcher&) = delete;

    [[nodiscard]] VoidResult Start(MonitorRect targetMonitor, SnapshotCallback callback, bool spanAllMonitors = false);
    void Stop();
    void SetTargetMonitor(MonitorRect targetMonitor, bool spanAllMonitors = false);
    void EvaluateNow();

    [[nodiscard]] static AutoPauseSnapshot QueryCurrentSnapshot(MonitorRect targetMonitor, bool spanAllMonitors = false);

private:
    struct Impl;
    Impl* m_impl = nullptr;
};

// Triggers Windows to repaint the user's original wallpaper without clearing wallpaper settings
// (Phase 0 finding -> Spec v3.1 Section 5.1).
void RestoreDesktopWallpaper();

} // namespace slw::host
