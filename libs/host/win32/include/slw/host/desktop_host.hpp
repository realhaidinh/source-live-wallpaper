#pragma once

#include "slw/core/error.hpp"

#include <cstdint>
#include <functional>

namespace slw::host {

struct TrayCallbacks {
    std::function<void(bool paused)> onPauseToggled;
    std::function<void()> onReloadRequested;
    std::function<void()> onExitRequested;
    std::function<void()> onTaskbarCreated;
    std::function<void(uint32_t width, uint32_t height)> onDisplayChanged;
};

// Hidden top-level window hosting:
// - Tray icon (Pause / Reload / Exit)
// - Broadcast message receiver for TaskbarCreated & WM_DISPLAYCHANGE (Spec v3.1 Section 2)
class TrayWatcherWindow {
public:
    TrayWatcherWindow() = default;
    ~TrayWatcherWindow();

    TrayWatcherWindow(const TrayWatcherWindow&) = delete;
    TrayWatcherWindow& operator=(const TrayWatcherWindow&) = delete;

    [[nodiscard]] VoidResult Create(TrayCallbacks callbacks);
    void Destroy();
    void SetPausedState(bool paused);

    // Runs standard Win32 message loop until WM_QUIT.
    int RunMessageLoop();

private:
    struct Impl;
    Impl* m_impl = nullptr;
};

// Detaches wallpaper child window and triggers Windows to repaint the user's original wallpaper
// without clearing wallpaper settings (Phase 0 finding -> Spec v3.1 Section 5.1).
void RestoreDesktopWallpaper();

} // namespace slw::host
