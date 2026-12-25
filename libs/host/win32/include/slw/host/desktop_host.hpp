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
using LPARAM = long long;

namespace slw::host {

enum class DesktopMode : uint8_t {
    ClassicWorkerW = 0, // Windows 10 / pre-24H2: child of top-level WorkerW behind SHELLDLL_DefView
    RaisedProgman = 1, // Windows 11 24H2+: WS_EX_LAYERED child of Progman behind SHELLDLL_DefView
};

[[nodiscard]] constexpr std::string_view desktop_mode_name(DesktopMode mode) noexcept {
    switch (mode) {
    case DesktopMode::ClassicWorkerW:
        return "ClassicWorkerW";
    case DesktopMode::RaisedProgman:
        return "RaisedProgman";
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
    std::string device_name;   // e.g. "\\\\.\\DISPLAY1"
    std::string friendly_name; // e.g. "DISPLAY1 (1920x1080) [Primary]"
    MonitorRect rect{};
    bool is_primary = false;
};

// Enumerates all currently active display monitors on Windows.
[[nodiscard]] std::vector<MonitorInfo> enumerate_monitors();

// Abstraction over Windows desktop wallpaper window attachment (Spec v3.1 Section 5.1).
// Supports both Classic Desktop (WorkerW) and Raised Desktop (Progman with WS_EX_NOREDIRECTIONBITMAP).
class IDesktopHost {
public:
    virtual ~IDesktopHost() = default;

    // Discovers desktop hierarchy, creates wallpaper child window sized to the primary monitor,
    // and positions it behind desktop icons.
    [[nodiscard]] virtual VoidResult attach_primary_monitor() = 0;

    // Attaches to a specific monitor selector:
    //   "" or "primary" -> primary monitor
    //   "span" or "all" -> full virtual desktop spanning all monitors
    //   device name (e.g. "\\\\.\\DISPLAY2") or 0-based index ("0", "1", ...)
    // Falls back to primary monitor if the requested display is not connected.
    [[nodiscard]] virtual VoidResult attach_monitor(std::string_view monitor_selector) = 0;

    // Recomputes target monitor bounds in parent coordinates and updates child window size/position.
    [[nodiscard]] virtual VoidResult update_bounds() = 0;

    // Hides, unparents, and destroys the wallpaper window, then restores the user's original wallpaper.
    virtual void detach() = 0;

    [[nodiscard]] virtual HWND wallpaper_hwnd() const noexcept = 0;
    [[nodiscard]] virtual MonitorRect primary_monitor_screen_rect() const noexcept = 0;
    [[nodiscard]] virtual DesktopMode mode() const noexcept = 0;
    [[nodiscard]] virtual std::string active_monitor_name() const = 0;
    [[nodiscard]] virtual bool is_spanning_all_monitors() const noexcept = 0;
};

[[nodiscard]] std::unique_ptr<IDesktopHost> create_win32_desktop_host();

// Returns Windows CurrentBuildNumber from registry (e.g. 26100 for Win11 24H2), or 0 on failure.
[[nodiscard]] uint32_t query_windows_build_number() noexcept;

struct TrayCallbacks {
    std::function<void(bool paused)> on_pause_toggled;
    std::function<void(bool muted)> on_audio_mute_toggled;
    std::function<void()> on_settings_requested;
    std::function<void()> on_reload_requested;
    std::function<void()> on_exit_requested;
    std::function<void()> on_taskbar_created;
    std::function<void(uint32_t width, uint32_t height)> on_display_changed;
    std::function<void(bool locked)> on_session_lock_changed;
    std::function<void(bool connected)> on_session_active_changed;
    std::function<void(bool display_on)> on_display_power_changed;
    std::function<void(bool suspended)> on_suspend_changed;
    std::function<void()> on_power_status_changed;
    std::function<void()> on_periodic_check;
    std::function<void()> on_wake;
    std::function<void()> on_end_session;
    std::function<void(LPARAM l_param)> on_raw_input;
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

    [[nodiscard]] VoidResult create(TrayCallbacks callbacks);
    void destroy();
    void set_paused_state(bool paused, std::wstring_view reason_text = {});
    void set_audio_muted_state(bool muted);
    void show_balloon(std::wstring_view title, std::wstring_view message, bool is_error = false);
    void wake_main_thread();
    void request_quit(int exit_code = 0);
    [[nodiscard]] HWND hwnd() const noexcept;

    // Runs standard Win32 message loop until WM_QUIT.
    int run_message_loop();

private:
    struct Impl;
    Impl* m_impl = nullptr;
};

struct AutoPauseSnapshot {
    bool occluded_or_fullscreen = false;
    bool notification_state_busy = false;
    bool on_battery = false;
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

    [[nodiscard]] VoidResult start(MonitorRect target_monitor, SnapshotCallback callback,
                                   bool span_all_monitors = false, bool occlusion_enabled = true);
    void stop();
    void set_target_monitor(MonitorRect target_monitor, bool span_all_monitors = false);
    void set_occlusion_enabled(bool enabled);
    void evaluate_now();

    [[nodiscard]] static AutoPauseSnapshot query_current_snapshot(MonitorRect target_monitor,
                                                                  bool span_all_monitors = false);

private:
    struct Impl;
    Impl* m_impl = nullptr;
};

// Triggers Windows to repaint the user's original wallpaper without clearing wallpaper settings
// (Phase 0 finding -> Spec v3.1 Section 5.1).
void restore_desktop_wallpaper();

struct CursorPositionQuery {
    bool inside_monitor = false;
    float norm_x = 0.5f;
    float norm_y = 0.5f;
};

// Fast user-mode cursor query normalized to [0, 1]^2 over target_monitor.
[[nodiscard]] CursorPositionQuery query_normalized_cursor(MonitorRect target_monitor) noexcept;

// Pure classification helper for Windows UI Automation hit-testing (exposed for unit tests).
// Returns true ONLY for empty desktop background (SysListView32 List or desktop shell Pane),
// rejecting desktop icons (ListItem) and ordinary application controls.
[[nodiscard]] bool is_empty_desktop_uia_hit(long control_type, std::wstring_view class_name) noexcept;

// Dedicated MTA UI Automation worker thread + Raw Input (RIDEV_INPUTSINK) click watcher for
// empty-desktop click SoundStimulus (Spec v3.1 Section 9; zero explorer.exe injection).
class DesktopInteractionWatcher {
public:
    using ClickCallback = std::function<void(float norm_x, float norm_y)>;

    DesktopInteractionWatcher() = default;
    ~DesktopInteractionWatcher();

    DesktopInteractionWatcher(const DesktopInteractionWatcher&) = delete;
    DesktopInteractionWatcher& operator=(const DesktopInteractionWatcher&) = delete;

    [[nodiscard]] VoidResult start(HWND raw_input_hwnd, MonitorRect target_monitor, ClickCallback on_empty_click);
    void stop();

    void set_target_monitor(MonitorRect target_monitor) noexcept;
    void set_enabled(bool enabled) noexcept;

    // Called from TrayWatcherWindow's message loop on WM_INPUT.
    void on_raw_input(LPARAM l_param) noexcept;

    // Directly submits a screen coordinate for asynchronous UIA hit-testing on the worker thread.
    void submit_click_point(int32_t screen_x, int32_t screen_y) noexcept;

private:
    struct Impl;
    Impl* m_impl = nullptr;
};

} // namespace slw::host
