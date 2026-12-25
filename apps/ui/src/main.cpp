#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/ipc/pipe_win32.hpp"
#include "slw/ipc/protocol.hpp"

#include <imgui.h>
#include <imgui_impl_dx11.h>
#include <imgui_impl_win32.h>

#include <windows.h>
#include <d3d11.h>
#include <dwmapi.h>
#include <shellapi.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <vector>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace {

constexpr wchar_t kUiWindowClass[]       = L"SlwUiWindowClass";
constexpr wchar_t kUiSingleInstance[]    = L"Local\\SlwUiSingleInstance";

struct Dx11State {
    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    IDXGISwapChain* swapChain = nullptr;
    ID3D11RenderTargetView* rtv = nullptr;
    UINT resizeWidth = 0;
    UINT resizeHeight = 0;
};

Dx11State g_dx{};

void CreateRenderTarget() {
    ID3D11Texture2D* backBuffer = nullptr;
    if (SUCCEEDED(g_dx.swapChain->GetBuffer(0, IID_PPV_ARGS(&backBuffer))) && backBuffer) {
        g_dx.device->CreateRenderTargetView(backBuffer, nullptr, &g_dx.rtv);
        backBuffer->Release();
    }
}

void CleanupRenderTarget() {
    if (g_dx.rtv) {
        g_dx.rtv->Release();
        g_dx.rtv = nullptr;
    }
}

bool CreateDeviceD3D(HWND hWnd) {
    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount = 2;
    sd.BufferDesc.Width = 0;
    sd.BufferDesc.Height = 0;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator = 60;
    sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hWnd;
    sd.SampleDesc.Count = 1;
    sd.SampleDesc.Quality = 0;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    UINT createFlags = 0;
    D3D_FEATURE_LEVEL featureLevel{};
    const D3D_FEATURE_LEVEL levels[2] = { D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0 };
    HRESULT res = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, createFlags,
        levels, 2, D3D11_SDK_VERSION, &sd,
        &g_dx.swapChain, &g_dx.device, &featureLevel, &g_dx.context);
    if (res == DXGI_ERROR_UNSUPPORTED) {
        res = D3D11CreateDeviceAndSwapChain(
            nullptr, D3D_DRIVER_TYPE_WARP, nullptr, createFlags,
            levels, 2, D3D11_SDK_VERSION, &sd,
            &g_dx.swapChain, &g_dx.device, &featureLevel, &g_dx.context);
    }
    if (FAILED(res)) return false;

    CreateRenderTarget();
    return true;
}

void CleanupDeviceD3D() {
    CleanupRenderTarget();
    if (g_dx.swapChain) { g_dx.swapChain->Release(); g_dx.swapChain = nullptr; }
    if (g_dx.context)   { g_dx.context->Release();   g_dx.context = nullptr; }
    if (g_dx.device)    { g_dx.device->Release();    g_dx.device = nullptr; }
}

LRESULT WINAPI UiWndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (ImGui_ImplWin32_WndProcHandler(hWnd, msg, wParam, lParam)) {
        return true;
    }
    switch (msg) {
    case WM_SIZE:
        if (wParam == SIZE_MINIMIZED) return 0;
        g_dx.resizeWidth = LOWORD(lParam);
        g_dx.resizeHeight = HIWORD(lParam);
        return 0;
    case WM_SYSCOMMAND:
        if ((wParam & 0xfff0) == SC_KEYMENU) return 0;
        break;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

std::filesystem::path ExeDirectory() {
    wchar_t exePath[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    return std::filesystem::path(exePath).parent_path();
}

std::string ToLowerAscii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

bool LaunchDaemonProcess() {
    const std::filesystem::path daemonExe = ExeDirectory() / "slw-daemon.exe";
    std::error_code ec;
    if (!std::filesystem::exists(daemonExe, ec)) return false;

    std::wstring cmdLine = L"\"" + daemonExe.wstring() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(daemonExe.c_str(), cmdLine.data(), nullptr, nullptr, FALSE,
                        0, nullptr, ExeDirectory().c_str(), &si, &pi)) {
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

struct UiCliOptions {
    std::wstring pipeName = slw::ipc::kDefaultPipeName;
    bool selfTest = false;
};

UiCliOptions ParseCli() {
    UiCliOptions opt{};
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return opt;
    for (int i = 1; i < argc; ++i) {
        if (wcscmp(argv[i], L"--ipc-pipe") == 0 && i + 1 < argc) {
            opt.pipeName = argv[++i];
        } else if (wcscmp(argv[i], L"--self-test") == 0) {
            opt.selfTest = true;
        }
    }
    LocalFree(argv);
    return opt;
}

struct UiAppState {
    slw::ipc::PipeClient client;
    std::wstring pipeName = slw::ipc::kDefaultPipeName;

    bool connected = false;
    slw::Config config{};
    slw::ipc::TelemetryPayload telemetry{};
    std::vector<std::string> maps;
    std::vector<slw::ipc::MonitorEntry> monitors;

    // Editable UI fields
    char mapFilter[128]{};
    std::string selectedMap;
    int fpsCapIndex = 0; // 0 = 30, 1 = 60
    float exposure = 1.0f;
    bool pauseOnBattery = true;
    bool enableDiskCache = true;
    std::string monitorSelector;
    char gameDirBuf[512]{};

    bool useCameraOverride = false;
    float camOrigin[3]{ 0.0f, 0.0f, 0.0f };
    float camAngles[3]{ 0.0f, 0.0f, 0.0f };
    float camFov = 75.0f;

    std::string statusText = "Connecting to slw-daemon...";
    bool statusIsError = false;
    std::chrono::steady_clock::time_point lastPollTime{};

    void SetStatus(std::string msg, bool isErr = false) {
        statusText = std::move(msg);
        statusIsError = isErr;
    }

    void SyncEditorsFromConfig() {
        selectedMap = config.map;
        fpsCapIndex = (config.fpsCap == 60u) ? 1 : 0;
        exposure = config.exposure;
        pauseOnBattery = config.pauseOnBattery;
        enableDiskCache = config.enableDiskCache;
        monitorSelector = config.monitor;
        const std::string gd = config.gameDir.generic_string();
        std::snprintf(gameDirBuf, sizeof(gameDirBuf), "%s", gd.c_str());

        useCameraOverride = config.cameraOverride.has_value();
        if (config.cameraOverride.has_value()) {
            camOrigin[0] = config.cameraOverride->origin.x;
            camOrigin[1] = config.cameraOverride->origin.y;
            camOrigin[2] = config.cameraOverride->origin.z;
            camAngles[0] = config.cameraOverride->angles.x;
            camAngles[1] = config.cameraOverride->angles.y;
            camAngles[2] = config.cameraOverride->angles.z;
            camFov = config.cameraOverride->fov;
        }
    }

    bool RefreshAll() {
        if (!connected) return false;

        if (auto r = client.SendRequest(slw::ipc::MsgType::GetConfig); r && r->msgType == slw::ipc::MsgType::ConfigData) {
            if (auto cfg = slw::ipc::DeserializeConfigData(r->payload)) {
                config = std::move(*cfg);
                SyncEditorsFromConfig();
            }
        } else if (!r) {
            connected = false;
            SetStatus("Disconnected from daemon: " + r.error().message, true);
            return false;
        }

        if (auto r = client.SendRequest(slw::ipc::MsgType::ListMaps); r && r->msgType == slw::ipc::MsgType::MapList) {
            if (auto ml = slw::ipc::DeserializeMapList(r->payload)) {
                maps = std::move(*ml);
            }
        }

        if (auto r = client.SendRequest(slw::ipc::MsgType::ListMonitors); r && r->msgType == slw::ipc::MsgType::MonitorList) {
            if (auto mons = slw::ipc::DeserializeMonitorList(r->payload)) {
                monitors = std::move(*mons);
            }
        }

        PollTelemetry();
        return true;
    }

    void PollTelemetry() {
        if (!connected) return;
        auto r = client.SendRequest(slw::ipc::MsgType::QueryTelemetry);
        if (!r) {
            connected = false;
            SetStatus("Lost connection to slw-daemon", true);
            return;
        }
        if (r->msgType == slw::ipc::MsgType::Telemetry) {
            if (auto t = slw::ipc::DeserializeTelemetry(r->payload)) {
                telemetry = std::move(*t);
            }
        }
        lastPollTime = std::chrono::steady_clock::now();
    }

    bool TryConnect() {
        if (auto r = client.Connect(pipeName, 1000u); !r) {
            connected = false;
            SetStatus("slw-daemon is not running (" + r.error().message + ")", true);
            return false;
        }
        connected = true;
        SetStatus("Connected to slw-daemon v" + client.DaemonVersion(), false);
        RefreshAll();
        return true;
    }

    void HandleAckResponse(const slw::Result<slw::ipc::Frame>& r) {
        if (!r) {
            connected = false;
            SetStatus("IPC error: " + r.error().message, true);
            return;
        }
        if (r->msgType == slw::ipc::MsgType::Ack) {
            if (auto a = slw::ipc::DeserializeAck(r->payload)) {
                SetStatus(a->message, false);
            } else {
                SetStatus("OK", false);
            }
        } else if (r->msgType == slw::ipc::MsgType::Error) {
            if (auto e = slw::ipc::DeserializeError(r->payload)) {
                SetStatus("Error: " + e->message, true);
            } else {
                SetStatus("Daemon returned error", true);
            }
        }
    }

    void SendLoadMap(const std::string& mapName) {
        const auto payload = slw::ipc::SerializeLoadMap(slw::ipc::LoadMapPayload{ mapName, true });
        HandleAckResponse(client.SendRequest(slw::ipc::MsgType::LoadMap, payload));
        PollTelemetry();
    }

    void SendApplySettings() {
        const uint32_t fps = (fpsCapIndex == 1) ? 60u : 30u;
        {
            const auto p = slw::ipc::SerializeSetFpsCap(slw::ipc::SetFpsCapPayload{ fps, true });
            HandleAckResponse(client.SendRequest(slw::ipc::MsgType::SetFpsCap, p));
            if (!connected) return;
        }
        {
            slw::ipc::SetSettingsPayload sp{};
            sp.exposure = exposure;
            sp.pauseOnBattery = pauseOnBattery;
            sp.monitor = monitorSelector;
            sp.enableDiskCache = enableDiskCache;
            sp.gameDir = gameDirBuf;
            sp.persist = true;
            const auto p = slw::ipc::SerializeSetSettings(sp);
            HandleAckResponse(client.SendRequest(slw::ipc::MsgType::SetSettings, p));
        }
        if (connected) {
            if (auto r = client.SendRequest(slw::ipc::MsgType::ListMaps);
                r && r->msgType == slw::ipc::MsgType::MapList) {
                if (auto ml = slw::ipc::DeserializeMapList(r->payload)) {
                    maps = std::move(*ml);
                }
            }
        }
        PollTelemetry();
    }

    void SendCameraMode() {
        slw::ipc::SetCameraModePayload cp{};
        cp.useOverride = useCameraOverride;
        cp.origin = { camOrigin[0], camOrigin[1], camOrigin[2] };
        cp.angles = { camAngles[0], camAngles[1], camAngles[2] };
        cp.fov = camFov;
        cp.persist = true;
        const auto p = slw::ipc::SerializeSetCameraMode(cp);
        HandleAckResponse(client.SendRequest(slw::ipc::MsgType::SetCameraMode, p));
    }
};

void ApplyDarkTheme() {
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 0.0f;
    style.FrameRounding = 4.0f;
    style.GrabRounding = 4.0f;
    style.TabRounding = 4.0f;
    style.WindowPadding = ImVec2(14.0f, 12.0f);
    style.FramePadding = ImVec2(8.0f, 5.0f);
    style.ItemSpacing = ImVec2(8.0f, 7.0f);

    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg]       = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    c[ImGuiCol_ChildBg]        = ImVec4(0.12f, 0.13f, 0.16f, 1.00f);
    c[ImGuiCol_FrameBg]        = ImVec4(0.16f, 0.18f, 0.22f, 1.00f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.22f, 0.25f, 0.30f, 1.00f);
    c[ImGuiCol_FrameBgActive]  = ImVec4(0.26f, 0.30f, 0.36f, 1.00f);
    c[ImGuiCol_Button]         = ImVec4(0.20f, 0.42f, 0.72f, 1.00f);
    c[ImGuiCol_ButtonHovered]  = ImVec4(0.26f, 0.50f, 0.82f, 1.00f);
    c[ImGuiCol_ButtonActive]   = ImVec4(0.16f, 0.36f, 0.64f, 1.00f);
    c[ImGuiCol_Header]         = ImVec4(0.20f, 0.42f, 0.72f, 0.65f);
    c[ImGuiCol_HeaderHovered]  = ImVec4(0.24f, 0.48f, 0.80f, 0.80f);
    c[ImGuiCol_HeaderActive]   = ImVec4(0.20f, 0.42f, 0.72f, 1.00f);
    c[ImGuiCol_Tab]            = ImVec4(0.14f, 0.16f, 0.20f, 1.00f);
    c[ImGuiCol_TabHovered]     = ImVec4(0.24f, 0.48f, 0.80f, 0.85f);
    c[ImGuiCol_TabSelected]    = ImVec4(0.20f, 0.42f, 0.72f, 1.00f);
}

void DrawUi(UiAppState& app) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->Pos);
    ImGui::SetNextWindowSize(vp->Size);

    constexpr ImGuiWindowFlags kRootFlags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;

    ImGui::Begin("Source Live Wallpaper Settings", nullptr, kRootFlags);

    // Top header bar
    ImGui::Text("Source Live Wallpaper Engine  v0.2");
    ImGui::SameLine(std::max(280.0f, ImGui::GetWindowWidth() - 250.0f));
    if (app.connected) {
        if (app.telemetry.paused) {
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.25f, 1.0f), "PAUSED (%s)", app.telemetry.pauseReasons.c_str());
        } else {
            ImGui::TextColored(ImVec4(0.35f, 0.88f, 0.45f, 1.0f), "RUNNING  %.1f/%u FPS",
                               app.telemetry.fps, app.telemetry.fpsCap);
        }
    } else {
        ImGui::TextColored(ImVec4(0.95f, 0.38f, 0.35f, 1.0f), "DISCONNECTED");
    }
    ImGui::Separator();

    if (!app.connected) {
        ImGui::Spacing();
        ImGui::TextWrapped("Unable to connect to slw-daemon over \\\\.\\pipe\\slw_ipc. "
                           "Start slw-daemon to configure your live wallpaper.");
        ImGui::Spacing();
        if (ImGui::Button("Reconnect", ImVec2(140, 32))) {
            app.TryConnect();
        }
        ImGui::SameLine();
        if (ImGui::Button("Launch slw-daemon", ImVec2(160, 32))) {
            if (LaunchDaemonProcess()) {
                app.SetStatus("Launched slw-daemon.exe; waiting to connect...", false);
                Sleep(400);
                app.TryConnect();
            } else {
                app.SetStatus("Failed to launch slw-daemon.exe", true);
            }
        }
    } else {
        const float footerHeight = 34.0f;
        ImGui::BeginChild("MainTabsRegion", ImVec2(0, -footerHeight), false);
        if (ImGui::BeginTabBar("SettingsTabs")) {
            // --- Tab 1: Maps ---
            if (ImGui::BeginTabItem("Maps")) {
                ImGui::Text("Active Map: %s   (Last Load: %.1f ms, Cache: %s)",
                            app.telemetry.currentMap.c_str(),
                            app.telemetry.lastLoadMs,
                            app.telemetry.lastLoadCacheHit ? "HIT" : "MISS");
                ImGui::Spacing();

                ImGui::SetNextItemWidth(-190.0f);
                ImGui::InputTextWithHint("##MapFilter", "Search maps (e.g. background01)...",
                                         app.mapFilter, sizeof(app.mapFilter));
                ImGui::SameLine();
                if (ImGui::Button("Refresh", ImVec2(80, 0))) {
                    app.RefreshAll();
                }
                ImGui::SameLine();
                const bool canLoad = !app.selectedMap.empty();
                if (!canLoad) ImGui::BeginDisabled();
                if (ImGui::Button("Load Map", ImVec2(95, 0))) {
                    app.SendLoadMap(app.selectedMap);
                }
                if (!canLoad) ImGui::EndDisabled();

                const std::string filterLower = ToLowerAscii(app.mapFilter);

                ImGui::BeginChild("MapListScroll", ImVec2(0, 0), true);
                if (app.maps.empty()) {
                    ImGui::TextDisabled("No maps reported yet. Waiting for VFS mount or check game_dir.");
                } else {
                    // Show HL2 background01..07 maps first for convenience
                    bool anyBg = false;
                    for (const auto& m : app.maps) {
                        const std::string ml = ToLowerAscii(m);
                        if (!ml.starts_with("background")) continue;
                        if (!filterLower.empty() && ml.find(filterLower) == std::string::npos) continue;
                        if (!anyBg) {
                            ImGui::TextColored(ImVec4(0.55f, 0.78f, 1.0f, 1.0f), "HL2 Background Maps");
                            anyBg = true;
                        }
                        const bool isSelected = (app.selectedMap == m);
                        const bool isActive = (app.telemetry.currentMap == m);
                        const std::string label = isActive ? (m + "  [Active]") : m;
                        if (ImGui::Selectable(label.c_str(), isSelected, ImGuiSelectableFlags_AllowDoubleClick)) {
                            app.selectedMap = m;
                            if (ImGui::IsMouseDoubleClicked(0)) {
                                app.SendLoadMap(m);
                            }
                        }
                    }
                    if (anyBg) {
                        ImGui::Spacing();
                        ImGui::Separator();
                        ImGui::TextColored(ImVec4(0.55f, 0.78f, 1.0f, 1.0f), "All Maps");
                    }
                    for (const auto& m : app.maps) {
                        const std::string ml = ToLowerAscii(m);
                        if (ml.starts_with("background")) continue;
                        if (!filterLower.empty() && ml.find(filterLower) == std::string::npos) continue;
                        const bool isSelected = (app.selectedMap == m);
                        const bool isActive = (app.telemetry.currentMap == m);
                        const std::string label = isActive ? (m + "  [Active]") : m;
                        if (ImGui::Selectable(label.c_str(), isSelected, ImGuiSelectableFlags_AllowDoubleClick)) {
                            app.selectedMap = m;
                            if (ImGui::IsMouseDoubleClicked(0)) {
                                app.SendLoadMap(m);
                            }
                        }
                    }
                }
                ImGui::EndChild();
                ImGui::EndTabItem();
            }

            // --- Tab 2: Display & Performance ---
            if (ImGui::BeginTabItem("Display & Performance")) {
                ImGui::Spacing();

                // Monitor selector
                std::string currentMonLabel = "Primary Monitor";
                if (app.monitorSelector == "span" || app.monitorSelector == "all") {
                    currentMonLabel = "Span All Monitors";
                } else if (!app.monitorSelector.empty() && app.monitorSelector != "primary") {
                    currentMonLabel = app.monitorSelector;
                    for (const auto& m : app.monitors) {
                        if (m.deviceName == app.monitorSelector) {
                            currentMonLabel = m.friendlyName;
                            break;
                        }
                    }
                }

                if (ImGui::BeginCombo("Target Monitor", currentMonLabel.c_str())) {
                    if (ImGui::Selectable("Primary Monitor", app.monitorSelector.empty() || app.monitorSelector == "primary")) {
                        app.monitorSelector.clear();
                    }
                    if (ImGui::Selectable("Span All Monitors", app.monitorSelector == "span" || app.monitorSelector == "all")) {
                        app.monitorSelector = "span";
                    }
                    ImGui::Separator();
                    for (const auto& m : app.monitors) {
                        const bool sel = (app.monitorSelector == m.deviceName);
                        if (ImGui::Selectable(m.friendlyName.c_str(), sel)) {
                            app.monitorSelector = m.deviceName;
                        }
                    }
                    ImGui::EndCombo();
                }

                ImGui::Text("FPS Cap:");
                ImGui::SameLine();
                ImGui::RadioButton("30 FPS", &app.fpsCapIndex, 0);
                ImGui::SameLine();
                ImGui::RadioButton("60 FPS", &app.fpsCapIndex, 1);

                ImGui::SliderFloat("Exposure", &app.exposure, 0.1f, 4.0f, "%.2f");
                ImGui::SameLine();
                if (ImGui::Button("Reset")) {
                    app.exposure = 1.0f;
                }

                ImGui::Checkbox("Pause automatically on battery power", &app.pauseOnBattery);
                ImGui::Checkbox("Enable persistent Disk Cache (Scene IR + VkPipelineCache)", &app.enableDiskCache);

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                if (ImGui::Button("Apply & Save Settings", ImVec2(180, 32))) {
                    app.SendApplySettings();
                }
                ImGui::SameLine();
                if (app.telemetry.paused) {
                    if (ImGui::Button("Resume Wallpaper", ImVec2(150, 32))) {
                        app.HandleAckResponse(app.client.SendRequest(slw::ipc::MsgType::Resume));
                        app.PollTelemetry();
                    }
                } else {
                    if (ImGui::Button("Pause Wallpaper", ImVec2(150, 32))) {
                        app.HandleAckResponse(app.client.SendRequest(slw::ipc::MsgType::Pause));
                        app.PollTelemetry();
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Clear Disk Cache", ImVec2(140, 32))) {
                    app.HandleAckResponse(app.client.SendRequest(slw::ipc::MsgType::ClearCache));
                }

                ImGui::EndTabItem();
            }

            // --- Tab 3: Camera ---
            if (ImGui::BeginTabItem("Camera")) {
                ImGui::Spacing();
                int camMode = app.useCameraOverride ? 1 : 0;
                ImGui::RadioButton("Map Scripted Camera (point_viewcontrol + env_zoom)", &camMode, 0);
                ImGui::RadioButton("Custom Static Camera Override", &camMode, 1);
                app.useCameraOverride = (camMode == 1);

                ImGui::Spacing();
                if (!app.useCameraOverride) ImGui::BeginDisabled();
                ImGui::DragFloat3("Origin (X, Y, Z)", app.camOrigin, 1.0f, -32768.0f, 32768.0f, "%.2f");
                ImGui::DragFloat3("Angles (Pitch, Yaw, Roll)", app.camAngles, 0.5f, -360.0f, 360.0f, "%.2f");
                ImGui::SliderFloat("4:3 Horizontal FOV", &app.camFov, 20.0f, 130.0f, "%.1f deg");
                if (!app.useCameraOverride) ImGui::EndDisabled();

                ImGui::Spacing();
                if (ImGui::Button("Apply Camera Mode", ImVec2(170, 32))) {
                    app.SendCameraMode();
                }
                ImGui::EndTabItem();
            }

            // --- Tab 4: Game & Telemetry ---
            if (ImGui::BeginTabItem("Game & Telemetry")) {
                ImGui::Spacing();
                ImGui::InputTextWithHint("Game Directory", "Leave blank to auto-detect HL2 via Steam",
                                         app.gameDirBuf, sizeof(app.gameDirBuf));
                if (ImGui::Button("Save Game Directory")) {
                    app.SendApplySettings();
                }
                ImGui::SameLine();
                if (ImGui::Button("Reload slw.toml")) {
                    app.HandleAckResponse(app.client.SendRequest(slw::ipc::MsgType::ReloadConfig));
                    app.RefreshAll();
                }

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
                ImGui::Text("Live Daemon Telemetry");

                if (ImGui::BeginTable("TelemetryTable", 2, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
                    auto row = [](const char* k, const std::string& v) {
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        ImGui::TextUnformatted(k);
                        ImGui::TableSetColumnIndex(1);
                        ImGui::TextUnformatted(v.c_str());
                    };
                    row("Daemon Version", app.client.DaemonVersion());
                    row("Desktop Host Mode", app.telemetry.desktopMode);
                    row("Active Monitor", app.telemetry.activeMonitor);
                    row("Current Map", app.telemetry.currentMap);
                    row("Last Map Load", std::format("{:.1f} ms ({})",
                                                     app.telemetry.lastLoadMs,
                                                     app.telemetry.lastLoadCacheHit ? "Cache HIT" : "Cache MISS"));
                    row("Frame Rate", std::format("{:.1f} / {} FPS", app.telemetry.fps, app.telemetry.fpsCap));
                    row("CPU Record / Wall", std::format("{:.3f} ms / {:.2f} ms",
                                                         app.telemetry.avgRecCpuMs, app.telemetry.avgWallMs));
                    row("Draw Calls", std::format("{}", app.telemetry.drawCalls));
                    row("Working Set RAM", std::format("{:.1f} MB", app.telemetry.ramMb));
                    row("Total Frames", std::format("{}", app.telemetry.totalFrames));
                    row("GPU Recoveries", std::format("{}", app.telemetry.recoveries));
                    row("State", app.telemetry.paused
                                     ? ("Paused (" + app.telemetry.pauseReasons + ")")
                                     : "Running");
                    ImGui::EndTable();
                }

                ImGui::EndTabItem();
            }

            ImGui::EndTabBar();
        }
        ImGui::EndChild();
    }

    // Bottom status bar
    ImGui::Separator();
    if (app.statusIsError) {
        ImGui::TextColored(ImVec4(0.95f, 0.42f, 0.38f, 1.0f), "%s", app.statusText.c_str());
    } else {
        ImGui::TextColored(ImVec4(0.72f, 0.82f, 0.92f, 1.0f), "%s", app.statusText.c_str());
    }

    ImGui::End();
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    const UiCliOptions cli = ParseCli();

    HANDLE singleMutex = nullptr;
    if (!cli.selfTest) {
        singleMutex = CreateMutexW(nullptr, TRUE, kUiSingleInstance);
        if (singleMutex && GetLastError() == ERROR_ALREADY_EXISTS) {
            if (HWND existing = FindWindowW(kUiWindowClass, nullptr)) {
                ShowWindow(existing, SW_RESTORE);
                SetForegroundWindow(existing);
            }
            CloseHandle(singleMutex);
            return 0;
        }
    }

    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = UiWndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = kUiWindowClass;
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowExW(
        0, kUiWindowClass, L"Source Live Wallpaper — Settings",
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, 760, 560,
        nullptr, nullptr, hInstance, nullptr);

    if (!hwnd) {
        UnregisterClassW(kUiWindowClass, hInstance);
        if (singleMutex) CloseHandle(singleMutex);
        return 1;
    }

    // Enable dark title bar on Windows 10/11 when supported.
    const BOOL darkMode = TRUE;
    DwmSetWindowAttribute(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &darkMode, sizeof(darkMode));

    if (!CreateDeviceD3D(hwnd)) {
        CleanupDeviceD3D();
        DestroyWindow(hwnd);
        UnregisterClassW(kUiWindowClass, hInstance);
        if (singleMutex) CloseHandle(singleMutex);
        return 1;
    }

    if (!cli.selfTest) {
        ShowWindow(hwnd, SW_SHOWDEFAULT);
        UpdateWindow(hwnd);
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr; // Keep portable directory clean; no imgui.ini clutter.
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ApplyDarkTheme();

    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_dx.device, g_dx.context);

    UiAppState app{};
    app.pipeName = cli.pipeName;
    app.TryConnect();

    bool done = false;
    int selfTestFrames = 0;
    while (!done) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
        }
        if (done) break;

        if (g_dx.resizeWidth != 0 && g_dx.resizeHeight != 0) {
            CleanupRenderTarget();
            g_dx.swapChain->ResizeBuffers(0, g_dx.resizeWidth, g_dx.resizeHeight, DXGI_FORMAT_UNKNOWN, 0);
            g_dx.resizeWidth = 0;
            g_dx.resizeHeight = 0;
            CreateRenderTarget();
        }

        if (app.connected) {
            const auto now = std::chrono::steady_clock::now();
            if (now - app.lastPollTime >= std::chrono::milliseconds(500)) {
                app.PollTelemetry();
            }
        }

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();

        DrawUi(app);

        ImGui::Render();
        const float clearColor[4] = { 0.09f, 0.10f, 0.12f, 1.0f };
        g_dx.context->OMSetRenderTargets(1, &g_dx.rtv, nullptr);
        g_dx.context->ClearRenderTargetView(g_dx.rtv, clearColor);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());

        g_dx.swapChain->Present(1, 0);

        if (cli.selfTest && ++selfTestFrames >= 3) {
            done = true;
        }
    }

    app.client.Disconnect();
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    CleanupDeviceD3D();
    DestroyWindow(hwnd);
    UnregisterClassW(kUiWindowClass, hInstance);
    if (singleMutex) {
        ReleaseMutex(singleMutex);
        CloseHandle(singleMutex);
    }
    return 0;
}
