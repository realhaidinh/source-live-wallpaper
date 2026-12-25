#include "slw/core/log.hpp"
#include "slw/host/desktop_host.hpp"

#include <windows.h>

#include <objbase.h>
#include <oleauto.h>
#include <uiautomation.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cwchar>
#include <mutex>
#include <thread>

namespace slw::host {

namespace {

constexpr ULONGLONG k_click_debounce_ms = 150;

bool is_desktop_shell_class(std::wstring_view cls) noexcept {
    return cls == L"SysListView32" || cls == L"SHELLDLL_DefView" || cls == L"WorkerW" || cls == L"Progman" ||
           cls == L"SlwWallpaperSurfaceClass";
}

bool is_desktop_host_root_class(std::wstring_view cls) noexcept {
    return cls == L"Progman" || cls == L"WorkerW";
}

bool is_point_on_desktop_window(POINT pt) noexcept {
    HWND hwnd = WindowFromPoint(pt);
    if (!hwnd) return false;

    // Require the top-level root ancestor to be Progman or WorkerW so ordinary app windows
    // containing a SysListView32 (e.g. file managers, dialogs) are never misclassified as desktop.
    HWND root = GetAncestor(hwnd, GA_ROOT);
    if (!root) root = hwnd;

    wchar_t root_cls[64]{};
    if (GetClassNameW(root, root_cls, _countof(root_cls)) <= 0 || !is_desktop_host_root_class(root_cls)) {
        return false;
    }

    if (hwnd == root) return true;
    wchar_t cls[64]{};
    return GetClassNameW(hwnd, cls, _countof(cls)) > 0 && is_desktop_shell_class(cls);
}

} // namespace

CursorPositionQuery query_normalized_cursor(MonitorRect target_monitor) noexcept {
    CursorPositionQuery out{};
    if (target_monitor.width == 0 || target_monitor.height == 0) {
        return out;
    }
    POINT pt{};
    if (!GetCursorPos(&pt)) {
        return out;
    }
    const int32_t left = target_monitor.x;
    const int32_t top = target_monitor.y;
    const int32_t right = left + static_cast<int32_t>(target_monitor.width);
    const int32_t bottom = top + static_cast<int32_t>(target_monitor.height);
    if (pt.x < left || pt.x >= right || pt.y < top || pt.y >= bottom) {
        return out;
    }
    out.inside_monitor = true;
    out.norm_x = std::clamp(static_cast<float>(pt.x - left) / static_cast<float>(target_monitor.width), 0.0f, 1.0f);
    out.norm_y = std::clamp(static_cast<float>(pt.y - top) / static_cast<float>(target_monitor.height), 0.0f, 1.0f);
    return out;
}

bool is_empty_desktop_uia_hit(long control_type, std::wstring_view class_name) noexcept {
    // Desktop icons are UIA_ListItemControlTypeId (50007) — explicitly reject.
    if (control_type == UIA_ListItemControlTypeId) {
        return false;
    }
    // Empty desktop canvas inside SysListView32 reports UIA_ListControlTypeId (50008).
    if (control_type == UIA_ListControlTypeId) {
        return class_name.empty() || class_name == L"SysListView32";
    }
    // Desktop shell host panes (when icons are hidden or Raised Progman hit-tests the pane).
    if (control_type == UIA_PaneControlTypeId) {
        return is_desktop_shell_class(class_name);
    }
    return false;
}

struct DesktopInteractionWatcher::Impl {
    HWND raw_input_hwnd = nullptr;
    bool raw_input_registered = false;
    ClickCallback on_empty_click;

    std::mutex mutex;
    std::condition_variable cv;
    MonitorRect monitor{};
    std::atomic<bool> enabled{ true };
    bool stop_requested = false;
    bool has_pending_click = false;
    POINT pending_click{};
    ULONGLONG last_click_tick_ms = 0;

    std::jthread worker;

    void worker_loop() {
        const HRESULT com_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        IUIAutomation* uia = nullptr;
        if (SUCCEEDED(com_hr) || com_hr == RPC_E_CHANGED_MODE) {
            const HRESULT uia_hr =
                CoCreateInstance(CLSID_CUIAutomation, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&uia));
            if (FAILED(uia_hr)) {
                log::warn("UI Automation CoCreateInstance failed (hr=0x{:08X}); desktop click hit-testing disabled",
                          static_cast<uint32_t>(uia_hr));
                uia = nullptr;
            }
        } else {
            log::warn("CoInitializeEx(MTA) failed on UIA worker (hr=0x{:08X})", static_cast<uint32_t>(com_hr));
        }

        for (;;) {
            POINT pt{};
            MonitorRect mon{};
            bool run_hit_test = false;
            {
                std::unique_lock lock(mutex);
                cv.wait(lock, [&]() { return stop_requested || has_pending_click; });
                if (stop_requested) {
                    break;
                }
                if (has_pending_click) {
                    pt = pending_click;
                    mon = monitor;
                    has_pending_click = false;
                    run_hit_test = enabled.load(std::memory_order_acquire) && mon.width > 0 && mon.height > 0;
                }
            }

            if (!run_hit_test || !uia) continue;

            // Verify point lies inside the wallpaper monitor before invoking Win32/COM.
            const int32_t left = mon.x;
            const int32_t top = mon.y;
            const int32_t right = left + static_cast<int32_t>(mon.width);
            const int32_t bottom = top + static_cast<int32_t>(mon.height);
            if (pt.x < left || pt.x >= right || pt.y < top || pt.y >= bottom) {
                continue;
            }

            // Fast Win32 pre-filter: skip cross-process UIA call for ordinary application windows / taskbar.
            if (!is_point_on_desktop_window(pt)) {
                continue;
            }

            IUIAutomationElement* elem = nullptr;
            if (FAILED(uia->ElementFromPoint(pt, &elem)) || !elem) {
                continue;
            }

            CONTROLTYPEID ctrl_type = 0;
            BSTR cls_bstr = nullptr;
            const HRESULT type_hr = elem->get_CurrentControlType(&ctrl_type);
            (void)elem->get_CurrentClassName(&cls_bstr);

            const std::wstring_view cls_view =
                cls_bstr ? std::wstring_view(cls_bstr, SysStringLen(cls_bstr)) : std::wstring_view{};
            const bool is_empty_desktop = SUCCEEDED(type_hr) && is_empty_desktop_uia_hit(ctrl_type, cls_view);

            if (cls_bstr) SysFreeString(cls_bstr);
            elem->Release();

            if (is_empty_desktop && on_empty_click) {
                const float nx =
                    std::clamp(static_cast<float>(pt.x - left) / static_cast<float>(mon.width), 0.0f, 1.0f);
                const float ny =
                    std::clamp(static_cast<float>(pt.y - top) / static_cast<float>(mon.height), 0.0f, 1.0f);
                on_empty_click(nx, ny);
            }
        }

        if (uia) {
            uia->Release();
            uia = nullptr;
        }
        if (SUCCEEDED(com_hr)) {
            CoUninitialize();
        }
    }
};

DesktopInteractionWatcher::~DesktopInteractionWatcher() {
    stop();
}

VoidResult DesktopInteractionWatcher::start(HWND raw_input_hwnd, MonitorRect target_monitor,
                                            ClickCallback on_empty_click) {
    stop();
    m_impl = new Impl();
    m_impl->raw_input_hwnd = raw_input_hwnd;
    m_impl->monitor = target_monitor;
    m_impl->on_empty_click = std::move(on_empty_click);

    if (raw_input_hwnd) {
        RAWINPUTDEVICE rid{};
        rid.usUsagePage = 0x01; // HID_USAGE_PAGE_GENERIC
        rid.usUsage = 0x02;     // HID_USAGE_GENERIC_MOUSE
        rid.dwFlags = RIDEV_INPUTSINK;
        rid.hwndTarget = raw_input_hwnd;
        if (RegisterRawInputDevices(&rid, 1, sizeof(rid))) {
            m_impl->raw_input_registered = true;
        } else {
            log::warn("RegisterRawInputDevices(RIDEV_INPUTSINK) failed (Win32 error {})", GetLastError());
        }
    }

    m_impl->worker = std::jthread([impl = m_impl](std::stop_token) { impl->worker_loop(); });
    return {};
}

void DesktopInteractionWatcher::stop() {
    if (!m_impl) return;
    if (m_impl->raw_input_registered) {
        RAWINPUTDEVICE rid{};
        rid.usUsagePage = 0x01;
        rid.usUsage = 0x02;
        rid.dwFlags = RIDEV_REMOVE;
        rid.hwndTarget = nullptr;
        RegisterRawInputDevices(&rid, 1, sizeof(rid));
        m_impl->raw_input_registered = false;
    }
    {
        std::scoped_lock lock(m_impl->mutex);
        m_impl->stop_requested = true;
    }
    m_impl->cv.notify_all();
    if (m_impl->worker.joinable()) {
        m_impl->worker.join();
    }
    delete m_impl;
    m_impl = nullptr;
}

void DesktopInteractionWatcher::set_target_monitor(MonitorRect target_monitor) noexcept {
    if (!m_impl) return;
    std::scoped_lock lock(m_impl->mutex);
    m_impl->monitor = target_monitor;
}

void DesktopInteractionWatcher::set_enabled(bool enabled) noexcept {
    if (!m_impl) return;
    m_impl->enabled.store(enabled, std::memory_order_release);
}

void DesktopInteractionWatcher::on_raw_input(LPARAM l_param) noexcept {
    if (!m_impl || !m_impl->enabled.load(std::memory_order_acquire)) return;
    RAWINPUT raw{};
    UINT size = sizeof(raw);
    const UINT copied =
        GetRawInputData(reinterpret_cast<HRAWINPUT>(l_param), RID_INPUT, &raw, &size, sizeof(RAWINPUTHEADER));
    if (copied == static_cast<UINT>(-1) || copied < sizeof(RAWINPUTHEADER) + sizeof(RAWMOUSE)) {
        return;
    }
    if (raw.header.dwType != RIM_TYPEMOUSE) return;
    if ((raw.data.mouse.usButtonFlags & RI_MOUSE_LEFT_BUTTON_DOWN) == 0u) return;

    POINT pt{};
    if (!GetCursorPos(&pt)) return;
    submit_click_point(pt.x, pt.y);
}

void DesktopInteractionWatcher::submit_click_point(int32_t screen_x, int32_t screen_y) noexcept {
    if (!m_impl || !m_impl->enabled.load(std::memory_order_acquire)) return;
    const ULONGLONG now = GetTickCount64();
    bool notify = false;
    {
        std::scoped_lock lock(m_impl->mutex);
        if (!m_impl->enabled.load(std::memory_order_acquire)) return;
        if (now - m_impl->last_click_tick_ms < k_click_debounce_ms) return;
        m_impl->last_click_tick_ms = now;
        m_impl->pending_click = POINT{ screen_x, screen_y };
        m_impl->has_pending_click = true;
        notify = true;
    }
    if (notify) {
        m_impl->cv.notify_one();
    }
}

} // namespace slw::host
