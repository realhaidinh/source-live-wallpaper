#include "slw/host/desktop_host.hpp"
#include "slw/core/log.hpp"

#include <windows.h>
#include <dwmapi.h>
#include <shellapi.h>

#include <algorithm>
#include <array>
#include <cwchar>

namespace slw::host {

namespace {

#ifndef EVENT_OBJECT_CLOAKED
#define EVENT_OBJECT_CLOAKED 0x8017
#endif
#ifndef EVENT_OBJECT_UNCLOAKED
#define EVENT_OBJECT_UNCLOAKED 0x8018
#endif

constexpr ULONGLONG kWindowEventDebounceMs = 100;

bool IsWindowCloaked(HWND hwnd) noexcept {
    DWORD cloaked = 0;
    const HRESULT hr = DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, &cloaked, sizeof(cloaked));
    return SUCCEEDED(hr) && cloaked != 0;
}

bool IsIgnoredShellWindow(HWND hwnd) noexcept {
    wchar_t cls[64]{};
    if (GetClassNameW(hwnd, cls, _countof(cls)) <= 0) return false;
    return wcscmp(cls, L"Progman") == 0 ||
           wcscmp(cls, L"WorkerW") == 0 ||
           wcscmp(cls, L"Shell_TrayWnd") == 0 ||
           wcscmp(cls, L"Shell_SecondaryTrayWnd") == 0;
}

struct CoverageEnumCtx {
    RECT monitorRect{};
    DWORD ownPid = 0;
    bool covered = false;
};

BOOL CALLBACK EnumWindowCoverageProc(HWND hwnd, LPARAM lParam) {
    auto* ctx = reinterpret_cast<CoverageEnumCtx*>(lParam);
    if (!IsWindowVisible(hwnd) || IsIconic(hwnd)) return TRUE;

    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    if (pid == ctx->ownPid) return TRUE;

    const LONG_PTR exStyle = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
    if ((exStyle & WS_EX_TOOLWINDOW) != 0 && (exStyle & WS_EX_APPWINDOW) == 0) return TRUE;
    if (IsIgnoredShellWindow(hwnd)) return TRUE;
    if (IsWindowCloaked(hwnd)) return TRUE;

    RECT wr{};
    if (!GetWindowRect(hwnd, &wr)) return TRUE;
    if (wr.right - wr.left < 64 || wr.bottom - wr.top < 64) return TRUE;

    RECT inter{};
    if (!IntersectRect(&inter, &wr, &ctx->monitorRect)) return TRUE;

    const bool isMaximized = IsZoomed(hwnd) != FALSE;
    const int64_t monW = std::max<int64_t>(1, ctx->monitorRect.right - ctx->monitorRect.left);
    const int64_t monH = std::max<int64_t>(1, ctx->monitorRect.bottom - ctx->monitorRect.top);
    const int64_t monArea = monW * monH;
    const int64_t intArea = static_cast<int64_t>(inter.right - inter.left) *
                            static_cast<int64_t>(inter.bottom - inter.top);

    // Pause when any maximized window occupies the monitor OR a window covers >= 98% (borderless fullscreen).
    if ((isMaximized && intArea * 2 >= monArea) || (intArea * 100 >= monArea * 98)) {
        ctx->covered = true;
        return FALSE;
    }
    return TRUE;
}

bool QueryNotificationStateBusy() noexcept {
    QUERY_USER_NOTIFICATION_STATE quns = QUNS_ACCEPTS_NOTIFICATIONS;
    if (FAILED(SHQueryUserNotificationState(&quns))) {
        return false;
    }
    return quns == QUNS_BUSY ||
           quns == QUNS_RUNNING_D3D_FULL_SCREEN ||
           quns == QUNS_PRESENTATION_MODE;
}

bool QueryOnBattery() noexcept {
    SYSTEM_POWER_STATUS sps{};
    if (!GetSystemPowerStatus(&sps)) {
        return false;
    }
    // ACLineStatus == 0 -> offline (on battery); 1 -> AC; 255 -> unknown.
    return sps.ACLineStatus == 0;
}

bool QueryOccludedSingle(MonitorRect targetMonitor) {
    if (targetMonitor.width == 0 || targetMonitor.height == 0) return false;
    CoverageEnumCtx ctx{};
    ctx.monitorRect = {
        targetMonitor.x,
        targetMonitor.y,
        targetMonitor.x + static_cast<LONG>(targetMonitor.width),
        targetMonitor.y + static_cast<LONG>(targetMonitor.height),
    };
    ctx.ownPid = GetCurrentProcessId();
    EnumWindows(&EnumWindowCoverageProc, reinterpret_cast<LPARAM>(&ctx));
    return ctx.covered;
}

bool QueryOccluded(MonitorRect targetMonitor, bool spanAllMonitors) {
    if (!spanAllMonitors) {
        return QueryOccludedSingle(targetMonitor);
    }
    const auto monitors = EnumerateMonitors();
    if (monitors.empty()) {
        return QueryOccludedSingle(targetMonitor);
    }
    // In span mode, pause only when EVERY monitor is covered by a maximized/fullscreen window.
    for (const auto& m : monitors) {
        if (!QueryOccludedSingle(m.rect)) {
            return false;
        }
    }
    return true;
}

} // namespace

// Note: AutoPauseWatcher::Start() and Stop() must be called on the same message-pumping thread.
struct AutoPauseWatcher::Impl {
    static inline thread_local Impl* s_tlsCurrent = nullptr;

    MonitorRect monitor{};
    bool spanAllMonitors = false;
    SnapshotCallback callback;
    DWORD ownerThreadId = 0;
    ULONGLONG lastEventEvalMs = 0;
    AutoPauseSnapshot lastSnapshot{};
    std::array<HWINEVENTHOOK, 5> hooks{};

    void EvaluateFull() {
        if (!callback) return;
        lastSnapshot = AutoPauseWatcher::QueryCurrentSnapshot(monitor, spanAllMonitors);
        lastEventEvalMs = GetTickCount64();
        callback(lastSnapshot);
    }

    void EvaluateWindowEvent() {
        if (!callback) return;
        const ULONGLONG now = GetTickCount64();
        if (now - lastEventEvalMs < kWindowEventDebounceMs) {
            return;
        }
        lastEventEvalMs = now;
        lastSnapshot.occludedOrFullscreen = QueryOccluded(monitor, spanAllMonitors);
        callback(lastSnapshot);
    }

    static void CALLBACK WinEventProc(
        HWINEVENTHOOK,
        DWORD event,
        HWND hwnd,
        LONG idObject,
        LONG idChild,
        DWORD,
        DWORD) {
        if (!s_tlsCurrent || hwnd == nullptr) return;
        if (event >= EVENT_OBJECT_SHOW && event <= EVENT_OBJECT_UNCLOAKED) {
            if (idObject != OBJID_WINDOW || idChild != CHILDID_SELF) return;
            // Ignore child popups, tooltips, hover previews, shell, and tool windows to avoid
            // EnumWindows + DwmGetWindowAttribute churn while moving the mouse.
            if (GetAncestor(hwnd, GA_ROOT) != hwnd) return;
            if (IsIgnoredShellWindow(hwnd)) return;
            const LONG_PTR exStyle = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            if ((exStyle & WS_EX_TOOLWINDOW) != 0 && (exStyle & WS_EX_APPWINDOW) == 0) return;
        }
        s_tlsCurrent->EvaluateWindowEvent();
    }
};

AutoPauseWatcher::~AutoPauseWatcher() {
    Stop();
}

AutoPauseSnapshot AutoPauseWatcher::QueryCurrentSnapshot(MonitorRect targetMonitor, bool spanAllMonitors) {
    AutoPauseSnapshot snap{};
    snap.notificationStateBusy = QueryNotificationStateBusy();
    snap.onBattery = QueryOnBattery();
    snap.occludedOrFullscreen = QueryOccluded(targetMonitor, spanAllMonitors);
    return snap;
}

VoidResult AutoPauseWatcher::Start(MonitorRect targetMonitor, SnapshotCallback callback, bool spanAllMonitors) {
    Stop();
    m_impl = new Impl();
    m_impl->monitor = targetMonitor;
    m_impl->spanAllMonitors = spanAllMonitors;
    m_impl->callback = std::move(callback);
    m_impl->ownerThreadId = GetCurrentThreadId();
    Impl::s_tlsCurrent = m_impl;

    const DWORD flags = WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS;
    struct HookRange { DWORD minEvt; DWORD maxEvt; const char* name; };
    static constexpr std::array<HookRange, 5> kRanges = {{
        { EVENT_SYSTEM_FOREGROUND,    EVENT_SYSTEM_FOREGROUND,    "FOREGROUND" },
        { EVENT_SYSTEM_MOVESIZEEND,   EVENT_SYSTEM_MOVESIZEEND,   "MOVESIZEEND" },
        { EVENT_SYSTEM_MINIMIZESTART, EVENT_SYSTEM_MINIMIZEEND,   "MINIMIZE" },
        { EVENT_OBJECT_SHOW,          EVENT_OBJECT_HIDE,          "SHOW/HIDE" },
        { EVENT_OBJECT_CLOAKED,       EVENT_OBJECT_UNCLOAKED,     "CLOAK" },
    }};

    for (size_t i = 0; i < kRanges.size(); ++i) {
        m_impl->hooks[i] = SetWinEventHook(
            kRanges[i].minEvt, kRanges[i].maxEvt,
            nullptr, &Impl::WinEventProc, 0, 0, flags);
        if (!m_impl->hooks[i]) {
            log::Warn("SetWinEventHook({}) failed (Win32 error {})", kRanges[i].name, GetLastError());
        }
    }

    m_impl->EvaluateFull();
    return {};
}

void AutoPauseWatcher::Stop() {
    if (!m_impl) return;
    if (m_impl->ownerThreadId != GetCurrentThreadId()) {
        log::Warn("AutoPauseWatcher::Stop called from a different thread than Start");
    }
    for (HWINEVENTHOOK& h : m_impl->hooks) {
        if (h) {
            UnhookWinEvent(h);
            h = nullptr;
        }
    }
    if (Impl::s_tlsCurrent == m_impl) {
        Impl::s_tlsCurrent = nullptr;
    }
    delete m_impl;
    m_impl = nullptr;
}

void AutoPauseWatcher::SetTargetMonitor(MonitorRect targetMonitor, bool spanAllMonitors) {
    if (!m_impl) return;
    m_impl->monitor = targetMonitor;
    m_impl->spanAllMonitors = spanAllMonitors;
    m_impl->EvaluateFull();
}

void AutoPauseWatcher::EvaluateNow() {
    if (!m_impl) return;
    m_impl->EvaluateFull();
}

} // namespace slw::host
