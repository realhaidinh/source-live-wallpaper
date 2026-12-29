#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/core/file_util.hpp"
#include "slw/core/string_util.hpp"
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
#include <chrono>
#include <cstring>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <vector>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace {

constexpr wchar_t k_ui_window_class[] = L"SlwUiWindowClass";
constexpr wchar_t k_ui_single_instance[] = L"Local\\SlwUiSingleInstance";

struct Dx11State {
    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    IDXGISwapChain* swap_chain = nullptr;
    ID3D11RenderTargetView* rtv = nullptr;
    UINT resize_width = 0;
    UINT resize_height = 0;
    bool occluded = false;
};

Dx11State g_dx{};

void cleanup_render_target() {
    if (g_dx.rtv) {
        g_dx.rtv->Release();
        g_dx.rtv = nullptr;
    }
}

void create_render_target() {
    cleanup_render_target();
    ID3D11Texture2D* back_buffer = nullptr;
    if (SUCCEEDED(g_dx.swap_chain->GetBuffer(0, IID_PPV_ARGS(&back_buffer))) && back_buffer) {
        g_dx.device->CreateRenderTargetView(back_buffer, nullptr, &g_dx.rtv);
        back_buffer->Release();
    }
}

bool create_device_d3d(HWND hwnd) {
    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount = 2;
    sd.BufferDesc.Width = 0;
    sd.BufferDesc.Height = 0;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator = 60;
    sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.Flags = 0;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.SampleDesc.Quality = 0;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;

    UINT create_flags = 0;
    D3D_FEATURE_LEVEL feature_level{};
    const D3D_FEATURE_LEVEL levels[2] = { D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0 };
    HRESULT res = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, create_flags, levels, 2,
                                                D3D11_SDK_VERSION, &sd, &g_dx.swap_chain, &g_dx.device, &feature_level,
                                                &g_dx.context);
    if (res == DXGI_ERROR_UNSUPPORTED) {
        res = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, create_flags, levels, 2,
                                            D3D11_SDK_VERSION, &sd, &g_dx.swap_chain, &g_dx.device, &feature_level,
                                            &g_dx.context);
    }
    if (FAILED(res)) return false;

    create_render_target();
    return g_dx.rtv != nullptr;
}

void cleanup_device_d3d() {
    cleanup_render_target();
    if (g_dx.swap_chain) {
        g_dx.swap_chain->Release();
        g_dx.swap_chain = nullptr;
    }
    if (g_dx.context) {
        g_dx.context->Release();
        g_dx.context = nullptr;
    }
    if (g_dx.device) {
        g_dx.device->Release();
        g_dx.device = nullptr;
    }
}

LRESULT WINAPI ui_wnd_proc(HWND hwnd, UINT msg, WPARAM w_param, LPARAM l_param) {
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, w_param, l_param)) {
        return true;
    }
    switch (msg) {
    case WM_SIZE:
        if (w_param == SIZE_MINIMIZED) return 0;
        g_dx.resize_width = LOWORD(l_param);
        g_dx.resize_height = HIWORD(l_param);
        return 0;
    case WM_SYSCOMMAND:
        if ((w_param & 0xfff0) == SC_KEYMENU) return 0;
        break;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, w_param, l_param);
}

std::filesystem::path exe_directory() {
    wchar_t exe_path[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
    return std::filesystem::path(exe_path).parent_path();
}

bool launch_daemon_process() {
    const std::filesystem::path daemon_exe = exe_directory() / "slw-daemon.exe";
    if (!slw::util::file_exists_nothrow(daemon_exe)) return false;

    std::wstring cmd_line = L"\"" + daemon_exe.wstring() + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(daemon_exe.c_str(), cmd_line.data(), nullptr, nullptr, FALSE, 0, nullptr,
                        exe_directory().c_str(), &si, &pi)) {
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

struct UiCliOptions {
    std::wstring pipe_name = slw::ipc::k_default_pipe_name;
    bool self_test = false;
};

UiCliOptions parse_cli() {
    UiCliOptions opt{};
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return opt;
    for (int i = 1; i < argc; ++i) {
        if (wcscmp(argv[i], L"--ipc-pipe") == 0 && i + 1 < argc) {
            opt.pipe_name = argv[++i];
        } else if (wcscmp(argv[i], L"--self-test") == 0) {
            opt.self_test = true;
        }
    }
    LocalFree(argv);
    return opt;
}

struct UiAppState {
    slw::ipc::PipeClient client;
    std::wstring pipe_name = slw::ipc::k_default_pipe_name;

    bool connected = false;
    slw::Config config{};
    slw::ipc::TelemetryPayload telemetry{};
    std::vector<slw::ipc::GameEntry> games;
    std::string selected_game;
    std::string selected_game_dir;
    std::vector<std::string> maps;
    std::vector<std::string> maps_lower;
    std::vector<std::string> maps_active_label;
    std::vector<slw::ipc::MonitorEntry> monitors;

    // Editable UI fields
    char map_filter[128]{};
    std::string selected_map;
    int fps_cap_index = 0; // 0 = 30, 1 = 60, 2 = uncapped (0)
    float exposure = 1.0f;
    bool pause_when_occluded = true;
    bool pause_on_battery = true;
    bool enable_disk_cache = true;
    bool enable_audio = true;
    float audio_volume = 0.5f;
    float audio_ambience_volume = 1.0f;
    float audio_music_volume = 0.8f;
    float audio_sfx_volume = 1.0f;
    float audio_dialogue_volume = 1.0f;
    slw::AudioOutputMode audio_output_mode = slw::AudioOutputMode::Headphones;
    slw::AcousticsQuality audio_acoustics_quality = slw::AcousticsQuality::High;
    bool auto_mute_other_audio = true;
    bool mute_when_paused = true;
    std::string monitor_selector;
    char game_dir_buf[512]{};

    bool use_camera_override = false;
    float cam_origin[3]{ 0.0f, 0.0f, 0.0f };
    float cam_angles[3]{ 0.0f, 0.0f, 0.0f };
    float cam_fov = 75.0f;
    slw::GraphicsConfig edit_graphics{};

    std::string status_text = "Connecting to slw-daemon...";
    bool status_is_error = false;
    bool dirty = true;
    std::vector<std::byte> last_telemetry_payload;
    std::chrono::steady_clock::time_point last_poll_time{};
    bool waiting_for_launch_connect = false;
    std::chrono::steady_clock::time_point launch_connect_deadline{};
    std::chrono::steady_clock::time_point next_launch_retry{};

    void set_status(std::string msg, bool is_err = false) {
        status_text = std::move(msg);
        status_is_error = is_err;
        dirty = true;
    }

    void sync_editors_from_config() {
        selected_map = config.map;
        fps_cap_index = (config.fps_cap == 0u) ? 2 : (config.fps_cap == 60u ? 1 : 0);
        exposure = config.exposure;
        pause_when_occluded = config.pause_when_occluded;
        pause_on_battery = config.pause_on_battery;
        enable_disk_cache = config.enable_disk_cache;
        enable_audio = config.enable_audio;
        audio_volume = config.audio_volume;
        audio_ambience_volume = config.audio_ambience_volume;
        audio_music_volume = config.audio_music_volume;
        audio_sfx_volume = config.audio_sfx_volume;
        audio_dialogue_volume = config.audio_dialogue_volume;
        audio_output_mode = config.audio_output_mode;
        audio_acoustics_quality = config.audio_acoustics_quality;
        auto_mute_other_audio = config.auto_mute_other_audio;
        mute_when_paused = config.mute_when_paused;
        monitor_selector = config.monitor;
        const std::string gd = config.game_dir.generic_string();
        const size_t copy_len = std::min(gd.size(), sizeof(game_dir_buf) - 1u);
        std::memcpy(game_dir_buf, gd.data(), copy_len);
        game_dir_buf[copy_len] = '\0';

        use_camera_override = config.camera_override.has_value();
        if (config.camera_override.has_value()) {
            cam_origin[0] = config.camera_override->origin.x;
            cam_origin[1] = config.camera_override->origin.y;
            cam_origin[2] = config.camera_override->origin.z;
            cam_angles[0] = config.camera_override->angles.x;
            cam_angles[1] = config.camera_override->angles.y;
            cam_angles[2] = config.camera_override->angles.z;
            cam_fov = config.camera_override->fov;
        }
        edit_graphics = config.graphics;
    }

    std::pair<uint32_t, uint32_t> active_monitor_dimensions() const noexcept {
        if (monitor_selector == "span" || monitor_selector == "all") {
            const int vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            const int vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
            if (vw > 0 && vh > 0) return { static_cast<uint32_t>(vw), static_cast<uint32_t>(vh) };
        }
        if (!monitor_selector.empty() && monitor_selector != "primary") {
            for (const auto& m : monitors) {
                if (m.device_name == monitor_selector && m.width > 0 && m.height > 0) {
                    return { m.width, m.height };
                }
            }
        }
        for (const auto& m : monitors) {
            if (m.is_primary && m.width > 0 && m.height > 0) {
                return { m.width, m.height };
            }
        }
        const int sw = GetSystemMetrics(SM_CXSCREEN);
        const int sh = GetSystemMetrics(SM_CYSCREEN);
        if (sw > 0 && sh > 0) return { static_cast<uint32_t>(sw), static_cast<uint32_t>(sh) };
        return { 1920u, 1080u };
    }

    void request_games() {
        if (!connected) return;
        if (auto r = client.send_request(slw::ipc::MsgType::ListGames);
            r && r->msg_type == slw::ipc::MsgType::GameList) {
            if (auto gl = slw::ipc::deserialize_game_list(r->payload)) {
                games = std::move(*gl);
                dirty = true;
            }
        }
    }

    void request_maps_for_game(std::string_view game_id, std::string_view game_dir) {
        if (!connected) return;
        const auto payload =
            slw::ipc::serialize_list_maps(slw::ipc::ListMapsPayload{ std::string(game_id), std::string(game_dir) });
        if (auto r = client.send_request(slw::ipc::MsgType::ListMaps, payload);
            r && r->msg_type == slw::ipc::MsgType::MapList) {
            if (auto ml = slw::ipc::deserialize_map_list(r->payload)) {
                maps = std::move(*ml);
                maps_lower.clear();
                maps_active_label.clear();
                maps_lower.reserve(maps.size());
                maps_active_label.reserve(maps.size());
                for (const auto& m : maps) {
                    maps_lower.push_back(slw::util::to_lower_ascii(m));
                    maps_active_label.push_back(m + "  [Active]");
                }
                dirty = true;
            }
        }
    }

    std::string game_display_name(std::string_view game_id) const {
        if (game_id.empty()) return "Auto-detect";
        for (const auto& g : games) {
            if (slw::util::equals_ignore_case(g.id, game_id)) {
                return g.display_name;
            }
        }
        return std::string(game_id);
    }

    bool refresh_all() {
        if (!connected) return false;

        if (auto r = client.send_request(slw::ipc::MsgType::GetConfig);
            r && r->msg_type == slw::ipc::MsgType::ConfigData) {
            if (auto cfg = slw::ipc::deserialize_config_data(r->payload)) {
                config = std::move(*cfg);
                sync_editors_from_config();
            }
        } else if (!r) {
            connected = false;
            set_status("Disconnected from daemon: " + r.error().message, true);
            return false;
        }

        if (auto r = client.send_request(slw::ipc::MsgType::ListMonitors);
            r && r->msg_type == slw::ipc::MsgType::MonitorList) {
            if (auto mons = slw::ipc::deserialize_monitor_list(r->payload)) {
                monitors = std::move(*mons);
            }
        }

        poll_telemetry();
        if (!connected) return false;

        request_games();

        auto find_game = [&](std::string_view id) -> const slw::ipc::GameEntry* {
            if (id.empty()) return nullptr;
            for (const auto& g : games) {
                if (slw::util::equals_ignore_case(g.id, id)) return &g;
            }
            return nullptr;
        };

        if (const auto* cur = find_game(selected_game)) {
            selected_game = cur->id;
            selected_game_dir = cur->game_dir;
        } else if (const auto* active = find_game(telemetry.current_game)) {
            selected_game = active->id;
            selected_game_dir = active->game_dir;
        } else if (!games.empty()) {
            selected_game = games.front().id;
            selected_game_dir = games.front().game_dir;
        } else {
            selected_game = telemetry.current_game;
            selected_game_dir = telemetry.current_game_dir;
        }

        request_maps_for_game(selected_game, selected_game_dir);
        dirty = true;
        return true;
    }

    void poll_telemetry() {
        if (!connected) return;
        auto r = client.send_request(slw::ipc::MsgType::QueryTelemetry);
        if (!r) {
            connected = false;
            set_status("Lost connection to slw-daemon", true);
            return;
        }
        if (r->msg_type == slw::ipc::MsgType::Telemetry && r->payload != last_telemetry_payload) {
            if (auto t = slw::ipc::deserialize_telemetry(r->payload)) {
                telemetry = std::move(*t);
                last_telemetry_payload = std::move(r->payload);
                dirty = true;
            }
        }
        last_poll_time = std::chrono::steady_clock::now();
    }

    bool try_connect(uint32_t timeout_ms = 1000u) {
        if (auto r = client.connect(pipe_name, timeout_ms); !r) {
            connected = false;
            set_status("slw-daemon is not running (" + r.error().message + ")", true);
            return false;
        }
        connected = true;
        waiting_for_launch_connect = false;
        set_status("Connected to slw-daemon v" + client.daemon_version(), false);
        refresh_all();
        return true;
    }

    void begin_launch_connect_wait() {
        const auto now = std::chrono::steady_clock::now();
        waiting_for_launch_connect = true;
        launch_connect_deadline = now + std::chrono::seconds(5);
        next_launch_retry = now + std::chrono::milliseconds(40);
        set_status("Launched slw-daemon.exe; waiting to connect...", false);
    }

    void poll_launch_connect() {
        if (!waiting_for_launch_connect || connected) return;
        const auto now = std::chrono::steady_clock::now();
        if (now < next_launch_retry) return;
        if (auto r = client.connect(pipe_name, 25u); r) {
            connected = true;
            waiting_for_launch_connect = false;
            set_status("Connected to slw-daemon v" + client.daemon_version(), false);
            refresh_all();
            return;
        }
        if (now >= launch_connect_deadline) {
            waiting_for_launch_connect = false;
            set_status("Timed out waiting for slw-daemon.exe to start", true);
            return;
        }
        next_launch_retry = now + std::chrono::milliseconds(40);
    }

    void handle_ack_response(const slw::Result<slw::ipc::Frame>& r) {
        if (!r) {
            connected = false;
            set_status("IPC error: " + r.error().message, true);
            return;
        }
        if (r->msg_type == slw::ipc::MsgType::Ack) {
            if (auto a = slw::ipc::deserialize_ack(r->payload)) {
                set_status(a->message, false);
            } else {
                set_status("OK", false);
            }
        } else if (r->msg_type == slw::ipc::MsgType::Error) {
            if (auto e = slw::ipc::deserialize_error(r->payload)) {
                set_status("Error: " + e->message, true);
            } else {
                set_status("Daemon returned error", true);
            }
        }
    }

    void send_load_map(const std::string& map_name) {
        const auto payload =
            slw::ipc::serialize_load_map(slw::ipc::LoadMapPayload{ map_name, true, selected_game, selected_game_dir });
        const auto response = client.send_request(slw::ipc::MsgType::LoadMap, payload);
        handle_ack_response(response);
        if (response && response->msg_type == slw::ipc::MsgType::Ack) {
            const std::string_view dir =
                selected_game == "custom" ? std::string_view(selected_game_dir) : std::string_view{};
            const size_t len = dir.copy(game_dir_buf, sizeof(game_dir_buf) - 1u);
            game_dir_buf[len] = '\0';
        }
        poll_telemetry();
    }

    void send_apply_settings() {
        const uint32_t fps = (fps_cap_index == 2) ? 0u : (fps_cap_index == 1 ? 60u : 30u);
        {
            const auto p = slw::ipc::serialize_set_fps_cap(slw::ipc::SetFpsCapPayload{ fps, true });
            handle_ack_response(client.send_request(slw::ipc::MsgType::SetFpsCap, p));
            if (!connected) return;
        }
        {
            slw::ipc::SetSettingsPayload sp{};
            sp.exposure = exposure;
            sp.pause_when_occluded = pause_when_occluded;
            sp.pause_on_battery = pause_on_battery;
            sp.monitor = monitor_selector;
            sp.enable_disk_cache = enable_disk_cache;
            sp.game_dir = game_dir_buf;
            sp.persist = true;
            const auto p = slw::ipc::serialize_set_settings(sp);
            handle_ack_response(client.send_request(slw::ipc::MsgType::SetSettings, p));
        }
        if (connected) {
            request_games();
            request_maps_for_game(selected_game, selected_game_dir);
        }
        poll_telemetry();
    }

    void send_camera_mode() {
        slw::ipc::SetCameraModePayload cp{};
        cp.use_override = use_camera_override;
        cp.origin = { cam_origin[0], cam_origin[1], cam_origin[2] };
        cp.angles = { cam_angles[0], cam_angles[1], cam_angles[2] };
        cp.fov = cam_fov;
        cp.persist = true;
        const auto p = slw::ipc::serialize_set_camera_mode(cp);
        handle_ack_response(client.send_request(slw::ipc::MsgType::SetCameraMode, p));
    }

    void send_apply_graphics() {
        slw::ipc::SetGraphicsPayload gp{};
        gp.graphics = edit_graphics;
        gp.persist = true;
        const auto p = slw::ipc::serialize_set_graphics(gp);
        const auto resp = client.send_request(slw::ipc::MsgType::SetGraphics, p);
        if (resp && resp->msg_type == slw::ipc::MsgType::Ack) {
            config.graphics = edit_graphics;
        }
        handle_ack_response(resp);
        poll_telemetry();
    }

    void send_apply_audio() {
        slw::ipc::SetAudioPayload ap{};
        ap.enable_audio = enable_audio;
        ap.audio_volume = std::clamp(audio_volume, 0.0f, 1.0f);
        ap.auto_mute_other_audio = auto_mute_other_audio;
        ap.mute_when_paused = mute_when_paused;
        ap.audio_ambience_volume = std::clamp(audio_ambience_volume, 0.0f, 1.0f);
        ap.audio_music_volume = std::clamp(audio_music_volume, 0.0f, 1.0f);
        ap.audio_sfx_volume = std::clamp(audio_sfx_volume, 0.0f, 1.0f);
        ap.audio_dialogue_volume = std::clamp(audio_dialogue_volume, 0.0f, 1.0f);
        ap.audio_output_mode = audio_output_mode;
        ap.audio_acoustics_quality = audio_acoustics_quality;
        ap.persist = true;
        const auto p = slw::ipc::serialize_set_audio(ap);
        const auto resp = client.send_request(slw::ipc::MsgType::SetAudio, p);
        if (resp && resp->msg_type == slw::ipc::MsgType::Ack) {
            config.enable_audio = ap.enable_audio;
            config.audio_volume = ap.audio_volume;
            config.auto_mute_other_audio = ap.auto_mute_other_audio;
            config.mute_when_paused = ap.mute_when_paused;
            config.audio_ambience_volume = ap.audio_ambience_volume;
            config.audio_music_volume = ap.audio_music_volume;
            config.audio_sfx_volume = ap.audio_sfx_volume;
            config.audio_dialogue_volume = ap.audio_dialogue_volume;
            config.audio_output_mode = ap.audio_output_mode;
            config.audio_acoustics_quality = ap.audio_acoustics_quality;
        }
        handle_ack_response(resp);
    }
};

// Classic Half-Life 2 / Source Engine VGUI2 Options dialog styling (SourceScheme.res palette)
void apply_vgui2_theme() {
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 0.0f;
    style.ChildRounding = 0.0f;
    style.FrameRounding = 0.0f;
    style.PopupRounding = 0.0f;
    style.ScrollbarRounding = 0.0f;
    style.GrabRounding = 0.0f;
    style.TabRounding = 0.0f;

    style.WindowBorderSize = 1.0f;
    style.ChildBorderSize = 1.0f;
    style.PopupBorderSize = 1.0f;
    style.FrameBorderSize = 1.0f;
    style.TabBorderSize = 1.0f;
    style.TabBarBorderSize = 1.0f;
    style.TabBarOverlineSize = 2.0f;

    style.WindowPadding = ImVec2(14.0f, 12.0f);
    style.FramePadding = ImVec2(8.0f, 4.0f);
    style.ItemSpacing = ImVec2(8.0f, 7.0f);
    style.CellPadding = ImVec2(8.0f, 5.0f);

    ImVec4* c = style.Colors;
    c[ImGuiCol_Text] = ImVec4(0.847f, 0.871f, 0.827f, 1.00f);         // #D8DED3 VGUI2 sage off-white
    c[ImGuiCol_TextDisabled] = ImVec4(0.541f, 0.580f, 0.514f, 1.00f); // #8A9483
    c[ImGuiCol_WindowBg] = ImVec4(0.275f, 0.306f, 0.251f, 1.00f);     // #464E40 olive-charcoal dialog chrome
    c[ImGuiCol_ChildBg] = ImVec4(0.220f, 0.247f, 0.200f, 1.00f);      // #383F33 inset panel surface
    c[ImGuiCol_PopupBg] = ImVec4(0.196f, 0.220f, 0.176f, 1.00f);      // #32382D dropdown menu
    c[ImGuiCol_Border] = ImVec4(0.455f, 0.494f, 0.424f, 0.90f);       // #747E6C crisp 1px bevel edge
    c[ImGuiCol_BorderShadow] = ImVec4(0.106f, 0.122f, 0.094f, 0.90f); // #1B1F18
    c[ImGuiCol_FrameBg] = ImVec4(0.149f, 0.169f, 0.133f, 1.00f);      // #262B22 recessed input/combo well
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.192f, 0.220f, 0.173f, 1.00f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.239f, 0.275f, 0.216f, 1.00f);
    c[ImGuiCol_TitleBg] = ImVec4(0.200f, 0.224f, 0.184f, 1.00f);
    c[ImGuiCol_TitleBgActive] = ImVec4(0.247f, 0.278f, 0.224f, 1.00f);
    c[ImGuiCol_MenuBarBg] = ImVec4(0.220f, 0.247f, 0.200f, 1.00f);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0.157f, 0.176f, 0.141f, 1.00f);
    c[ImGuiCol_ScrollbarGrab] = ImVec4(0.345f, 0.388f, 0.314f, 1.00f);
    c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.431f, 0.482f, 0.392f, 1.00f);
    c[ImGuiCol_ScrollbarGrabActive] = ImVec4(0.769f, 0.710f, 0.314f, 1.00f);
    c[ImGuiCol_CheckMark] = ImVec4(0.769f, 0.710f, 0.314f, 1.00f);        // #C4B550 HL2 gold
    c[ImGuiCol_SliderGrab] = ImVec4(0.769f, 0.710f, 0.314f, 1.00f);       // #C4B550
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.839f, 0.773f, 0.369f, 1.00f); // #D6C55E
    c[ImGuiCol_Button] = ImVec4(0.302f, 0.341f, 0.271f, 1.00f);           // #4D5745 VGUI2 button
    c[ImGuiCol_ButtonHovered] = ImVec4(0.376f, 0.424f, 0.337f, 1.00f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.247f, 0.282f, 0.220f, 1.00f);
    c[ImGuiCol_Header] = ImVec4(0.365f, 0.412f, 0.302f, 0.85f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.553f, 0.514f, 0.247f, 0.90f); // HL2 amber-olive hover
    c[ImGuiCol_HeaderActive] = ImVec4(0.659f, 0.604f, 0.271f, 1.00f);  // HL2 gold selection
    c[ImGuiCol_Separator] = ImVec4(0.412f, 0.451f, 0.380f, 0.90f);
    c[ImGuiCol_SeparatorHovered] = ImVec4(0.769f, 0.710f, 0.314f, 0.85f);
    c[ImGuiCol_SeparatorActive] = ImVec4(0.839f, 0.773f, 0.369f, 1.00f);
    c[ImGuiCol_Tab] = ImVec4(0.227f, 0.255f, 0.208f, 1.00f);                 // recessed inactive tab
    c[ImGuiCol_TabHovered] = ImVec4(0.353f, 0.396f, 0.314f, 1.00f);
    c[ImGuiCol_TabSelected] = ImVec4(0.275f, 0.306f, 0.251f, 1.00f);         // raised active tab
    c[ImGuiCol_TabSelectedOverline] = ImVec4(0.769f, 0.710f, 0.314f, 1.00f); // gold top accent
    c[ImGuiCol_TableHeaderBg] = ImVec4(0.196f, 0.220f, 0.176f, 1.00f);
    c[ImGuiCol_TableBorderStrong] = ImVec4(0.380f, 0.420f, 0.349f, 1.00f);
    c[ImGuiCol_TableBorderLight] = ImVec4(0.310f, 0.345f, 0.282f, 0.75f);
    c[ImGuiCol_TableRowBg] = ImVec4(0.165f, 0.188f, 0.149f, 1.00f);
    c[ImGuiCol_TableRowBgAlt] = ImVec4(0.192f, 0.216f, 0.173f, 1.00f);
}

constexpr ImVec4 k_vgui_gold = ImVec4(0.839f, 0.773f, 0.369f, 1.00f);
constexpr ImVec4 k_vgui_muted = ImVec4(0.678f, 0.718f, 0.647f, 1.00f);

void draw_ui(UiAppState& app) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->Pos);
    ImGui::SetNextWindowSize(vp->Size);

    constexpr ImGuiWindowFlags k_root_flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                              ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;

    ImGui::Begin("Source Live Wallpaper Settings", nullptr, k_root_flags);

    // Top header bar
    ImGui::Text("Source Live Wallpaper Engine  v0.2");
    ImGui::SameLine(std::max(280.0f, ImGui::GetWindowWidth() - 250.0f));
    if (app.connected) {
        if (app.telemetry.paused) {
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.25f, 1.0f), "PAUSED (%s)", app.telemetry.pause_reasons.c_str());
        } else if (app.telemetry.fps_cap == 0u) {
            ImGui::TextColored(ImVec4(0.35f, 0.88f, 0.45f, 1.0f), "RUNNING  %.1f FPS (Uncapped)", app.telemetry.fps);
        } else {
            ImGui::TextColored(ImVec4(0.35f, 0.88f, 0.45f, 1.0f), "RUNNING  %.1f/%u FPS", app.telemetry.fps,
                               app.telemetry.fps_cap);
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
            app.try_connect();
        }
        ImGui::SameLine();
        if (ImGui::Button("Launch slw-daemon", ImVec2(160, 32))) {
            if (launch_daemon_process()) {
                app.begin_launch_connect_wait();
            } else {
                app.set_status("Failed to launch slw-daemon.exe", true);
            }
        }
    } else {
        const float footer_height = 34.0f;
        ImGui::BeginChild("MainTabsRegion", ImVec2(0, -footer_height), false);
        if (ImGui::BeginTabBar("SettingsTabs")) {
            // --- Tab 1: Maps ---
            if (ImGui::BeginTabItem("Maps")) {
                if (!app.telemetry.current_game.empty()) {
                    const std::string active_game_label = app.game_display_name(app.telemetry.current_game);
                    ImGui::Text("Active Map: %s [%s]   (Last Load: %.1f ms, Cache: %s)",
                                app.telemetry.current_map.c_str(), active_game_label.c_str(),
                                app.telemetry.last_load_ms, app.telemetry.last_load_cache_hit ? "HIT" : "MISS");
                } else {
                    ImGui::Text("Active Map: %s   (Last Load: %.1f ms, Cache: %s)", app.telemetry.current_map.c_str(),
                                app.telemetry.last_load_ms, app.telemetry.last_load_cache_hit ? "HIT" : "MISS");
                }
                ImGui::Spacing();

                const std::string current_game_label = app.game_display_name(app.selected_game);
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("Game");
                ImGui::SameLine();
                ImGui::SetNextItemWidth(-1.0f);
                if (ImGui::BeginCombo("##GamePicker", current_game_label.c_str())) {
                    if (app.games.empty()) {
                        ImGui::Selectable("Auto-detect", true);
                    } else {
                        for (size_t i = 0; i < app.games.size(); ++i) {
                            const auto& g = app.games[i];
                            const bool is_sel = slw::util::equals_ignore_case(app.selected_game, g.id) &&
                                                app.selected_game_dir == g.game_dir;
                            ImGui::PushID(static_cast<int>(i));
                            if (ImGui::Selectable(g.display_name.c_str(), is_sel)) {
                                if (!is_sel) {
                                    app.selected_game = g.id;
                                    app.selected_game_dir = g.game_dir;
                                    app.selected_map.clear();
                                    app.request_maps_for_game(app.selected_game, app.selected_game_dir);
                                }
                            }
                            if (is_sel) {
                                ImGui::SetItemDefaultFocus();
                            }
                            ImGui::PopID();
                        }
                    }
                    ImGui::EndCombo();
                }

                ImGui::SetNextItemWidth(-190.0f);
                ImGui::InputTextWithHint("##MapFilter", "Search maps (e.g. background01, ep1_, ep2_)...",
                                         app.map_filter, sizeof(app.map_filter));
                ImGui::SameLine();
                if (ImGui::Button("Refresh", ImVec2(80, 0))) {
                    app.refresh_all();
                }
                ImGui::SameLine();
                const bool can_load = !app.selected_map.empty();
                if (!can_load) ImGui::BeginDisabled();
                if (ImGui::Button("Load Map", ImVec2(95, 0))) {
                    app.send_load_map(app.selected_map);
                }
                if (!can_load) ImGui::EndDisabled();

                const std::string filter_lower = slw::util::to_lower_ascii(app.map_filter);

                ImGui::BeginChild("MapListScroll", ImVec2(0, 0), true);
                if (app.maps.empty()) {
                    ImGui::TextDisabled("No maps reported yet. Waiting for VFS mount or check game_dir.");
                } else {
                    const bool is_active_game =
                        (!app.telemetry.current_game.empty() &&
                         slw::util::equals_ignore_case(app.selected_game, app.telemetry.current_game)) ||
                        (app.selected_game.empty() && app.telemetry.current_game.empty());

                    auto draw_group = [&](const char* header, auto&& pred, bool add_sep) {
                        bool any = false;
                        for (size_t i = 0; i < app.maps.size(); ++i) {
                            const auto& m = app.maps[i];
                            const auto& ml = app.maps_lower[i];
                            if (!pred(ml)) continue;
                            if (!filter_lower.empty() && ml.find(filter_lower) == std::string::npos) continue;
                            if (!any) {
                                if (add_sep) {
                                    ImGui::Spacing();
                                    ImGui::Separator();
                                }
                                ImGui::TextColored(k_vgui_gold, "%s", header);
                                any = true;
                            }
                            const bool is_selected = (app.selected_map == m);
                            const bool is_active = is_active_game && (app.telemetry.current_map == m);
                            const std::string& label = is_active ? app.maps_active_label[i] : m;
                            if (ImGui::Selectable(label.c_str(), is_selected, ImGuiSelectableFlags_AllowDoubleClick)) {
                                app.selected_map = m;
                                if (ImGui::IsMouseDoubleClicked(0)) {
                                    app.send_load_map(m);
                                }
                            }
                        }
                        return any;
                    };

                    const bool is_hl2_game =
                        app.selected_game.empty() || slw::util::equals_ignore_case(app.selected_game, "hl2");
                    if (is_hl2_game) {
                        auto is_bg_map = [](const std::string& ml) {
                            return ml.starts_with("background") || ml.starts_with("ep1_background") ||
                                   ml.starts_with("ep2_background") || ml.starts_with("lostcoast:background");
                        };
                        auto is_ep1_map = [](const std::string& ml) {
                            return ml.starts_with("ep1_") || ml.starts_with("episodic:");
                        };
                        auto is_ep2_map = [](const std::string& ml) {
                            return ml.starts_with("ep2_") || ml.starts_with("ep2:");
                        };
                        auto is_lc_map = [](const std::string& ml) {
                            return ml.starts_with("lostcoast:") || ml == "d2_lostcoast" || ml == "vst_lostcoast" ||
                                   ml == "test_hardware";
                        };

                        bool shown = draw_group("Background Maps", is_bg_map, false);
                        shown |= draw_group(
                            "Half-Life 2",
                            [&](const std::string& ml) {
                                return !is_bg_map(ml) && !is_ep1_map(ml) && !is_ep2_map(ml) && !is_lc_map(ml);
                            },
                            shown);
                        shown |= draw_group(
                            "Episode One", [&](const std::string& ml) { return !is_bg_map(ml) && is_ep1_map(ml); },
                            shown);
                        shown |= draw_group(
                            "Episode Two", [&](const std::string& ml) { return !is_bg_map(ml) && is_ep2_map(ml); },
                            shown);
                        (void)draw_group(
                            "Lost Coast", [&](const std::string& ml) { return !is_bg_map(ml) && is_lc_map(ml); },
                            shown);
                    } else {
                        auto is_bg_map = [](const std::string& ml) {
                            return ml.starts_with("background");
                        };
                        const char* main_header =
                            slw::util::equals_ignore_case(app.selected_game, "bms") ? "Black Mesa" : "Maps";
                        bool shown = draw_group("Background Maps", is_bg_map, false);
                        (void)draw_group(main_header, [&](const std::string& ml) { return !is_bg_map(ml); }, shown);
                    }
                }
                ImGui::EndChild();
                ImGui::EndTabItem();
            }

            // --- Tab 2: Display & Performance ---
            if (ImGui::BeginTabItem("Display & Performance")) {
                ImGui::Spacing();

                // Monitor selector
                std::string current_mon_label = "Primary Monitor";
                if (app.monitor_selector == "span" || app.monitor_selector == "all") {
                    current_mon_label = "Span All Monitors";
                } else if (!app.monitor_selector.empty() && app.monitor_selector != "primary") {
                    current_mon_label = app.monitor_selector;
                    for (const auto& m : app.monitors) {
                        if (m.device_name == app.monitor_selector) {
                            current_mon_label = m.friendly_name;
                            break;
                        }
                    }
                }

                if (ImGui::BeginCombo("Target Monitor", current_mon_label.c_str())) {
                    if (ImGui::Selectable("Primary Monitor",
                                          app.monitor_selector.empty() || app.monitor_selector == "primary")) {
                        app.monitor_selector.clear();
                    }
                    if (ImGui::Selectable("Span All Monitors",
                                          app.monitor_selector == "span" || app.monitor_selector == "all")) {
                        app.monitor_selector = "span";
                    }
                    ImGui::Separator();
                    for (const auto& m : app.monitors) {
                        const bool sel = (app.monitor_selector == m.device_name);
                        if (ImGui::Selectable(m.friendly_name.c_str(), sel)) {
                            app.monitor_selector = m.device_name;
                        }
                    }
                    ImGui::EndCombo();
                }

                ImGui::Text("FPS Cap:");
                ImGui::SameLine();
                ImGui::RadioButton("30 FPS", &app.fps_cap_index, 0);
                ImGui::SameLine();
                ImGui::RadioButton("60 FPS", &app.fps_cap_index, 1);
                ImGui::SameLine();
                ImGui::RadioButton("Uncapped", &app.fps_cap_index, 2);

                ImGui::SliderFloat("Exposure", &app.exposure, 0.1f, 4.0f, "%.2f");
                ImGui::SameLine();
                if (ImGui::Button("Reset")) {
                    app.exposure = 1.0f;
                }

                ImGui::Checkbox("Pause automatically when covered by maximized/fullscreen windows",
                                &app.pause_when_occluded);
                ImGui::Checkbox("Pause automatically on battery power", &app.pause_on_battery);
                ImGui::Checkbox("Enable persistent Disk Cache (Scene IR + VkPipelineCache)", &app.enable_disk_cache);

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                if (ImGui::Button("Apply & Save Settings", ImVec2(180, 32))) {
                    app.send_apply_settings();
                }
                ImGui::SameLine();
                if (app.telemetry.paused) {
                    if (ImGui::Button("Resume Wallpaper", ImVec2(150, 32))) {
                        app.handle_ack_response(app.client.send_request(slw::ipc::MsgType::Resume));
                        app.poll_telemetry();
                    }
                } else {
                    if (ImGui::Button("Pause Wallpaper", ImVec2(150, 32))) {
                        app.handle_ack_response(app.client.send_request(slw::ipc::MsgType::Pause));
                        app.poll_telemetry();
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Clear Disk Cache", ImVec2(140, 32))) {
                    app.handle_ack_response(app.client.send_request(slw::ipc::MsgType::ClearCache));
                }

                ImGui::EndTabItem();
            }

            // --- Tab 3: Graphics (Source Engine VGUI2 Video Advanced layout) ---
            if (ImGui::BeginTabItem("Graphics")) {
                ImGui::Spacing();
                const auto [mon_w, mon_h] = app.active_monitor_dimensions();
                const slw::QualityPreset cur_preset = slw::detect_graphics_preset(app.edit_graphics);
                const bool has_unsaved = (app.edit_graphics != app.config.graphics);

                static constexpr const char* k_preset_names[] = { "Low", "Medium", "High", "Custom" };
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("Quality Preset");
                ImGui::SameLine(180.0f);
                ImGui::SetNextItemWidth(220.0f);
                if (ImGui::BeginCombo("##QualityPreset", k_preset_names[static_cast<size_t>(cur_preset)])) {
                    for (int i = 0; i < 3; ++i) {
                        const auto p = static_cast<slw::QualityPreset>(i);
                        if (ImGui::Selectable(k_preset_names[i], cur_preset == p)) {
                            app.edit_graphics = slw::graphics_preset_config(p);
                        }
                    }
                    ImGui::EndCombo();
                }
                if (has_unsaved) {
                    ImGui::SameLine();
                    ImGui::TextColored(k_vgui_gold, "* Unsaved changes");
                }

                ImGui::Spacing();

                // Group 1: Display & Filtering
                ImGui::TextColored(k_vgui_gold, "DISPLAY & FILTERING");
                ImGui::BeginChild("VguiDisplayGroup", ImVec2(0, 126.0f), ImGuiChildFlags_Borders);
                if (ImGui::BeginTable("VguiDisplayTable", 2, ImGuiTableFlags_SizingStretchProp)) {
                    ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, 210.0f);
                    ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);

                    // Resolution
                    const std::string native_label = std::format("Native ({} x {})", mon_w, mon_h);
                    const char* res_labels[5] = {
                        native_label.c_str(), "1440p (2560 x 1440)", "1080p (1920 x 1080)",
                        "900p (1600 x 900)",  "720p (1280 x 720)",
                    };
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Resolution");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo("##Resolution",
                                          res_labels[static_cast<size_t>(app.edit_graphics.resolution)])) {
                        for (int i = 0; i < 5; ++i) {
                            const auto val = static_cast<slw::ResolutionTarget>(i);
                            if (ImGui::Selectable(res_labels[i], app.edit_graphics.resolution == val)) {
                                app.edit_graphics.resolution = val;
                            }
                        }
                        ImGui::EndCombo();
                    }

                    // Anti-Aliasing
                    static constexpr const char* k_aa_labels[] = {
                        "None",
                        "2x MSAA",
                        "4x MSAA",
                        "Edge AA (Fast 1x)",
                    };
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Antialiasing mode");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo("##AntiAliasing",
                                          k_aa_labels[static_cast<size_t>(app.edit_graphics.anti_aliasing)])) {
                        for (int i = 0; i < 4; ++i) {
                            const auto val = static_cast<slw::AntiAliasingMode>(i);
                            if (ImGui::Selectable(k_aa_labels[i], app.edit_graphics.anti_aliasing == val)) {
                                app.edit_graphics.anti_aliasing = val;
                            }
                        }
                        ImGui::EndCombo();
                    }

                    // Texture Filtering
                    static constexpr const char* k_filter_labels[] = {
                        "Bilinear", "Trilinear", "Anisotropic 4x", "Anisotropic 8x", "Anisotropic 16x",
                    };
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Filtering mode");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo("##TextureFilter",
                                          k_filter_labels[static_cast<size_t>(app.edit_graphics.texture_filtering)])) {
                        for (int i = 0; i < 5; ++i) {
                            const auto val = static_cast<slw::TextureFilterMode>(i);
                            if (ImGui::Selectable(k_filter_labels[i], app.edit_graphics.texture_filtering == val)) {
                                app.edit_graphics.texture_filtering = val;
                            }
                        }
                        ImGui::EndCombo();
                    }

                    ImGui::EndTable();
                }
                ImGui::EndChild();

                ImGui::Spacing();

                // Group 2: Detail Levels
                ImGui::TextColored(k_vgui_gold, "DETAIL LEVELS");
                ImGui::BeginChild("VguiDetailGroup", ImVec2(0, 324.0f), ImGuiChildFlags_Borders);
                if (ImGui::BeginTable("VguiDetailTable", 2, ImGuiTableFlags_SizingStretchProp)) {
                    ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, 210.0f);
                    ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);

                    static constexpr const char* k_lvl_labels[] = { "Low", "Medium", "High" };
                    auto draw_level_row = [&](const char* label, const char* id, slw::QualityLevel& field) {
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted(label);
                        ImGui::TableSetColumnIndex(1);
                        ImGui::SetNextItemWidth(-1.0f);
                        if (ImGui::BeginCombo(id, k_lvl_labels[static_cast<size_t>(field)])) {
                            for (int i = 0; i < 3; ++i) {
                                const auto val = static_cast<slw::QualityLevel>(i);
                                if (ImGui::Selectable(k_lvl_labels[i], field == val)) {
                                    field = val;
                                }
                            }
                            ImGui::EndCombo();
                        }
                    };

                    draw_level_row("Model detail", "##ModelDetail", app.edit_graphics.model_detail);
                    draw_level_row("Lighting detail", "##LightingDetail", app.edit_graphics.lighting_detail);

                    static constexpr const char* k_water_labels[] = {
                        "Simple reflections",
                        "Reflect world",
                        "Reflect all",
                        "Ray Traced",
                    };
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Water detail");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo("##WaterDetail",
                                          k_water_labels[static_cast<size_t>(app.edit_graphics.water_detail)])) {
                        for (int i = 0; i < 4; ++i) {
                            const auto val = static_cast<slw::WaterDetail>(i);
                            if (ImGui::Selectable(k_water_labels[i], app.edit_graphics.water_detail == val)) {
                                app.edit_graphics.water_detail = val;
                            }
                        }
                        ImGui::EndCombo();
                    }

                    static constexpr const char* k_water_refl_labels[] = {
                        "Medium (Half-Res)",
                        "High (Full-Res)",
                    };
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Reflection quality");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo(
                            "##WaterReflQuality",
                            k_water_refl_labels[static_cast<size_t>(app.edit_graphics.water_reflection_quality)])) {
                        for (int i = 0; i < 2; ++i) {
                            const auto val = static_cast<slw::WaterReflectionQuality>(i);
                            if (ImGui::Selectable(k_water_refl_labels[i],
                                                  app.edit_graphics.water_reflection_quality == val)) {
                                app.edit_graphics.water_reflection_quality = val;
                            }
                        }
                        ImGui::EndCombo();
                    }

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("RT material reflections");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::Checkbox("##RtMatRefl", &app.edit_graphics.rt_material_reflections);

                    static constexpr const char* k_ddgi_labels[] = {
                        "Off",
                        "Low",
                        "High",
                    };
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Global Illumination (DDGI)");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo("##DdgiQuality",
                                          k_ddgi_labels[static_cast<size_t>(app.edit_graphics.ddgi_quality)])) {
                        for (int i = 0; i < 3; ++i) {
                            const auto val = static_cast<slw::DdgiQuality>(i);
                            if (ImGui::Selectable(k_ddgi_labels[i], app.edit_graphics.ddgi_quality == val)) {
                                app.edit_graphics.ddgi_quality = val;
                            }
                        }
                        ImGui::EndCombo();
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Hardware ray-traced dynamic diffuse GI. Requires a Vulkan ray-tracing GPU; "
                                          "falls back automatically otherwise.");
                    }

                    draw_level_row("Particle / effect detail", "##ParticleDetail", app.edit_graphics.particle_detail);

                    static constexpr const char* k_shadow_labels[] = {
                        "Off",
                        "Contact",
                        "Dynamic (2-Cascade CSM)",
                        "High (3-Cascade CSM 4K)",
                        "RT Contact (Ray Traced)",
                    };
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Shadow detail");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo("##ShadowDetail",
                                          k_shadow_labels[static_cast<size_t>(app.edit_graphics.shadow_quality)])) {
                        for (int i = 0; i < 5; ++i) {
                            const auto val = static_cast<slw::ShadowQuality>(i);
                            if (ImGui::Selectable(k_shadow_labels[i], app.edit_graphics.shadow_quality == val)) {
                                app.edit_graphics.shadow_quality = val;
                            }
                        }
                        ImGui::EndCombo();
                    }

                    static constexpr const char* k_vol_labels[] = {
                        "Off",
                        "Screen-space godrays",
                        "Froxel 3D volumetrics",
                    };
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("Volumetric lighting");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-1.0f);
                    if (ImGui::BeginCombo("##VolumetricQuality",
                                          k_vol_labels[static_cast<size_t>(app.edit_graphics.volumetric_quality)])) {
                        for (int i = 0; i < 3; ++i) {
                            const auto val = static_cast<slw::VolumetricQuality>(i);
                            if (ImGui::Selectable(k_vol_labels[i], app.edit_graphics.volumetric_quality == val)) {
                                app.edit_graphics.volumetric_quality = val;
                            }
                        }
                        ImGui::EndCombo();
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Froxel 3D volumetrics pair best with Dynamic or High shadows.");
                    }

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("HDR bloom");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::Checkbox("##EnableBloom", &app.edit_graphics.enable_bloom);

                    ImGui::EndTable();
                }
                ImGui::EndChild();

                ImGui::Spacing();

                // Live internal render target readout
                const auto [rw, rh] = slw::resolve_internal_resolution(mon_w, mon_h, app.edit_graphics.resolution);
                const char* scale_mode = (rw > mon_w || rh > mon_h)
                                             ? "Supersampling"
                                             : ((rw != mon_w || rh != mon_h) ? "Stretched" : "Native 1:1");
                ImGui::TextColored(k_vgui_muted, "Render Target: %u x %u   ->   Display: %u x %u   (%s)", rw, rh, mon_w,
                                   mon_h, scale_mode);

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                // Classic Source VGUI2 bottom-right action strip
                const float btn_strip_w = 130.0f + 8.0f + 110.0f;
                const float avail_w = ImGui::GetContentRegionAvail().x;
                if (avail_w > btn_strip_w) {
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (avail_w - btn_strip_w));
                }
                if (ImGui::Button("Use Defaults", ImVec2(130.0f, 28.0f))) {
                    app.edit_graphics = slw::graphics_preset_config(slw::QualityPreset::High);
                }
                ImGui::SameLine();
                if (ImGui::Button("Apply", ImVec2(110.0f, 28.0f))) {
                    app.send_apply_graphics();
                }

                ImGui::EndTabItem();
            }

            // --- Tab 4: Audio ---
            if (ImGui::BeginTabItem("Audio")) {
                ImGui::Spacing();
                ImGui::TextColored(k_vgui_gold, "SOURCE MAP AUDIO");
                ImGui::BeginChild("VguiAudioGroup", ImVec2(0, 315.0f), ImGuiChildFlags_Borders);
                ImGui::Checkbox("Enable Audio (Soundscapes, Ambient, NPCs & Dialogue)", &app.enable_audio);

                if (!app.enable_audio) ImGui::BeginDisabled();
                auto pct_slider = [](const char* label, float& val) {
                    float pct = val * 100.0f;
                    if (ImGui::SliderFloat(label, &pct, 0.0f, 100.0f, "%.0f%%")) {
                        val = std::clamp(pct / 100.0f, 0.0f, 1.0f);
                    }
                };
                pct_slider("Master Volume", app.audio_volume);
                pct_slider("Ambience", app.audio_ambience_volume);
                pct_slider("Music", app.audio_music_volume);
                pct_slider("NPC / SFX", app.audio_sfx_volume);
                pct_slider("Dialogue", app.audio_dialogue_volume);

                ImGui::Spacing();
                const char* output_modes[] = { "Headphones (Binaural HRTF)", "Speakers (Stereo)" };
                int om_idx = static_cast<int>(app.audio_output_mode);
                if (ImGui::Combo("Output Mode", &om_idx, output_modes, 2)) {
                    app.audio_output_mode = static_cast<slw::AudioOutputMode>(om_idx);
                }

                const char* acoustics_modes[] = { "Off (Dry Stereo)", "Low (Direct + Reflections)",
                                                  "High (Embree Direct + Reflections + Pathing)" };
                int aq_idx = static_cast<int>(app.audio_acoustics_quality);
                if (ImGui::Combo("Acoustics Quality", &aq_idx, acoustics_modes, 3)) {
                    app.audio_acoustics_quality = static_cast<slw::AcousticsQuality>(aq_idx);
                }

                ImGui::Spacing();
                ImGui::Checkbox("Auto-mute when other apps play audio (WASAPI)", &app.auto_mute_other_audio);
                ImGui::Checkbox("Auto-mute when wallpaper is paused", &app.mute_when_paused);
                const char* backend_str =
                    app.telemetry.steam_audio_active
                        ? (app.telemetry.embree_active ? "Steam Audio (Embree)" : "Steam Audio (Default)")
                        : "Dry Stereo";
                ImGui::TextDisabled("Status: %s | Probes: %u%s | Voices: %u", backend_str, app.telemetry.probe_count,
                                    app.telemetry.probe_bake_in_progress ? " (baking)" : "",
                                    app.telemetry.audio_active_voices);
                if (!app.enable_audio) ImGui::EndDisabled();
                ImGui::EndChild();

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                const float btn_strip_w = 130.0f + 8.0f + 110.0f;
                const float avail_w = ImGui::GetContentRegionAvail().x;
                if (avail_w > btn_strip_w) {
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (avail_w - btn_strip_w));
                }
                if (ImGui::Button("Use Defaults", ImVec2(130.0f, 28.0f))) {
                    app.enable_audio = true;
                    app.audio_volume = 0.5f;
                    app.audio_ambience_volume = 1.0f;
                    app.audio_music_volume = 0.8f;
                    app.audio_sfx_volume = 1.0f;
                    app.audio_dialogue_volume = 1.0f;
                    app.audio_output_mode = slw::AudioOutputMode::Headphones;
                    app.audio_acoustics_quality = slw::AcousticsQuality::High;
                    app.auto_mute_other_audio = true;
                    app.mute_when_paused = true;
                }
                ImGui::SameLine();
                if (ImGui::Button("Apply", ImVec2(110.0f, 28.0f))) {
                    app.send_apply_audio();
                }

                ImGui::EndTabItem();
            }

            // --- Tab 5: Camera ---
            if (ImGui::BeginTabItem("Camera")) {
                ImGui::Spacing();
                int cam_mode = app.use_camera_override ? 1 : 0;
                ImGui::RadioButton("Map Scripted Camera (point_viewcontrol + env_zoom)", &cam_mode, 0);
                ImGui::RadioButton("Custom Static Camera Override", &cam_mode, 1);
                app.use_camera_override = (cam_mode == 1);

                ImGui::Spacing();
                if (!app.use_camera_override) ImGui::BeginDisabled();
                ImGui::DragFloat3("Origin (X, Y, Z)", app.cam_origin, 1.0f, -32768.0f, 32768.0f, "%.2f");
                ImGui::DragFloat3("Angles (Pitch, Yaw, Roll)", app.cam_angles, 0.5f, -360.0f, 360.0f, "%.2f");
                ImGui::SliderFloat("4:3 Horizontal FOV", &app.cam_fov, 20.0f, 130.0f, "%.1f deg");
                if (!app.use_camera_override) ImGui::EndDisabled();

                ImGui::Spacing();
                if (ImGui::Button("Apply Camera Mode", ImVec2(170, 32))) {
                    app.send_camera_mode();
                }
                ImGui::EndTabItem();
            }

            // --- Tab 4: Game & Telemetry ---
            if (ImGui::BeginTabItem("Game & Telemetry")) {
                ImGui::Spacing();
                ImGui::InputTextWithHint("Game Directory", "Leave blank to auto-detect via Steam", app.game_dir_buf,
                                         sizeof(app.game_dir_buf));
                if (ImGui::Button("Save Game Directory")) {
                    app.send_apply_settings();
                }
                ImGui::SameLine();
                if (ImGui::Button("Reload slw.toml")) {
                    app.handle_ack_response(app.client.send_request(slw::ipc::MsgType::ReloadConfig));
                    app.refresh_all();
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
                    row("Daemon Version", app.client.daemon_version());
                    row("Desktop Host Mode", app.telemetry.desktop_mode);
                    row("Active Monitor", app.telemetry.active_monitor);
                    row("Current Map", app.telemetry.current_map);
                    row("Last Map Load", std::format("{:.1f} ms ({})", app.telemetry.last_load_ms,
                                                     app.telemetry.last_load_cache_hit ? "Cache HIT" : "Cache MISS"));
                    row("Frame Rate", app.telemetry.fps_cap == 0u
                                          ? std::format("{:.1f} FPS (Uncapped)", app.telemetry.fps)
                                          : std::format("{:.1f} / {} FPS", app.telemetry.fps, app.telemetry.fps_cap));
                    row("CPU Record / Wall",
                        std::format("{:.3f} ms / {:.2f} ms", app.telemetry.avg_rec_cpu_ms, app.telemetry.avg_wall_ms));
                    row("Draw Calls", std::format("{}", app.telemetry.draw_calls));
                    row("Working Set RAM", std::format("{:.1f} MB", app.telemetry.ram_mb));
                    row("Total Frames", std::format("{}", app.telemetry.total_frames));
                    row("GPU Recoveries", std::format("{}", app.telemetry.recoveries));
                    row("State", app.telemetry.paused ? ("Paused (" + app.telemetry.pause_reasons + ")") : "Running");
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
    if (app.status_is_error) {
        ImGui::TextColored(ImVec4(0.95f, 0.42f, 0.38f, 1.0f), "%s", app.status_text.c_str());
    } else {
        ImGui::TextColored(k_vgui_muted, "%s", app.status_text.c_str());
    }

    ImGui::End();
}

} // namespace

int WINAPI wWinMain(HINSTANCE h_instance, HINSTANCE, PWSTR, int) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    const UiCliOptions cli = parse_cli();

    HANDLE single_mutex = nullptr;
    if (!cli.self_test) {
        single_mutex = CreateMutexW(nullptr, TRUE, k_ui_single_instance);
        if (single_mutex && GetLastError() == ERROR_ALREADY_EXISTS) {
            if (HWND existing = FindWindowW(k_ui_window_class, nullptr)) {
                ShowWindow(existing, SW_RESTORE);
                SetForegroundWindow(existing);
            }
            CloseHandle(single_mutex);
            return 0;
        }
    }

    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = ui_wnd_proc;
    wc.hInstance = h_instance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = k_ui_window_class;
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowExW(0, k_ui_window_class, L"Source Live Wallpaper — Options", WS_OVERLAPPEDWINDOW,
                                CW_USEDEFAULT, CW_USEDEFAULT, 780, 640, nullptr, nullptr, h_instance, nullptr);

    if (!hwnd) {
        UnregisterClassW(k_ui_window_class, h_instance);
        if (single_mutex) CloseHandle(single_mutex);
        return 1;
    }

    // Enable dark title bar on Windows 10/11 when supported.
    const BOOL dark_mode = TRUE;
    DwmSetWindowAttribute(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark_mode, sizeof(dark_mode));

    if (!create_device_d3d(hwnd)) {
        cleanup_device_d3d();
        DestroyWindow(hwnd);
        UnregisterClassW(k_ui_window_class, h_instance);
        if (single_mutex) CloseHandle(single_mutex);
        return 1;
    }

    if (!cli.self_test) {
        ShowWindow(hwnd, SW_SHOWDEFAULT);
        UpdateWindow(hwnd);
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr; // Keep portable directory clean; no imgui.ini clutter.
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    apply_vgui2_theme();

    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_dx.device, g_dx.context);

    UiAppState app{};
    app.pipe_name = cli.pipe_name;
    app.try_connect();

    bool done = false;
    int self_test_frames = 0;
    int pending_frames = 3;
    while (!done) {
        MSG msg{};
        bool had_input_msg = false;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
            had_input_msg = true;
        }
        if (done) break;

        if (had_input_msg) {
            pending_frames = std::max(pending_frames, 3);
        }

        const bool is_minimized = !cli.self_test && (IsIconic(hwnd) != FALSE);

        // Probe occlusion recovery immediately when window messages arrive (e.g. restore/Alt-Tab).
        if (!cli.self_test && g_dx.occluded && !is_minimized && had_input_msg) {
            if (g_dx.swap_chain->Present(0, DXGI_PRESENT_TEST) != DXGI_STATUS_OCCLUDED) {
                g_dx.occluded = false;
                pending_frames = std::max(pending_frames, 2);
            }
        }

        // Sleep until Win32 input or the next telemetry/occlusion tick instead of spinning when idle.
        if (!cli.self_test && (is_minimized || g_dx.occluded || pending_frames == 0)) {
            DWORD timeout_ms = INFINITE;
            if (!is_minimized) {
                if (g_dx.occluded) {
                    timeout_ms = 250u;
                } else if (app.connected) {
                    const auto now = std::chrono::steady_clock::now();
                    const auto elapsed =
                        std::chrono::duration_cast<std::chrono::milliseconds>(now - app.last_poll_time);
                    const auto remaining = std::chrono::milliseconds(500) - elapsed;
                    timeout_ms = (remaining.count() > 0) ? static_cast<DWORD>(remaining.count()) : 0u;
                } else if (app.waiting_for_launch_connect) {
                    const auto now = std::chrono::steady_clock::now();
                    const auto remaining =
                        std::chrono::duration_cast<std::chrono::milliseconds>(app.next_launch_retry - now);
                    timeout_ms = (remaining.count() > 0) ? static_cast<DWORD>(remaining.count()) : 0u;
                }
                if (io.WantTextInput) {
                    timeout_ms = std::min<DWORD>(timeout_ms, 250u);
                }
            }

            if (timeout_ms > 0u) {
                const DWORD wait_res =
                    MsgWaitForMultipleObjectsEx(0, nullptr, timeout_ms, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
                if (wait_res == WAIT_OBJECT_0) {
                    continue;
                }
            }

            if (g_dx.occluded) {
                if (g_dx.swap_chain->Present(0, DXGI_PRESENT_TEST) != DXGI_STATUS_OCCLUDED) {
                    g_dx.occluded = false;
                    pending_frames = std::max(pending_frames, 2);
                } else {
                    continue;
                }
            }

            if (!is_minimized) {
                if (app.connected) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - app.last_poll_time >= std::chrono::milliseconds(500)) {
                        app.poll_telemetry();
                    }
                } else if (app.waiting_for_launch_connect) {
                    app.poll_launch_connect();
                }
            }

            if (app.dirty) {
                pending_frames = std::max(pending_frames, 2);
            } else if (io.WantTextInput) {
                pending_frames = std::max(pending_frames, 1);
            }

            if (pending_frames == 0) {
                continue;
            }
        }

        if (is_minimized) {
            continue;
        }

        if (g_dx.resize_width != 0 && g_dx.resize_height != 0) {
            cleanup_render_target();
            const HRESULT rz =
                g_dx.swap_chain->ResizeBuffers(0, g_dx.resize_width, g_dx.resize_height, DXGI_FORMAT_UNKNOWN, 0);
            g_dx.resize_width = 0;
            g_dx.resize_height = 0;
            if (SUCCEEDED(rz)) {
                create_render_target();
                pending_frames = std::max(pending_frames, 3);
            } else {
                done = true;
                break;
            }
        }

        if (app.connected) {
            const auto now = std::chrono::steady_clock::now();
            if (now - app.last_poll_time >= std::chrono::milliseconds(500)) {
                app.poll_telemetry();
            }
        } else if (app.waiting_for_launch_connect) {
            app.poll_launch_connect();
        }

        app.dirty = false;

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();

        draw_ui(app);

        ImGui::Render();
        const float clear_color[4] = { 0.275f, 0.306f, 0.251f, 1.0f };
        g_dx.context->OMSetRenderTargets(1, &g_dx.rtv, nullptr);
        g_dx.context->ClearRenderTargetView(g_dx.rtv, clear_color);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());

        const HRESULT present_res = g_dx.swap_chain->Present(1, 0);
        if (!cli.self_test && present_res == DXGI_STATUS_OCCLUDED) {
            g_dx.occluded = true;
            pending_frames = 0;
        } else {
            g_dx.occluded = false;
            if (app.dirty || ImGui::IsAnyMouseDown()) {
                pending_frames = std::max(pending_frames, 2);
            } else if (pending_frames > 0) {
                --pending_frames;
            }
        }

        if (cli.self_test && ++self_test_frames >= 3) {
            done = true;
        }
    }

    app.client.disconnect();
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    cleanup_device_d3d();
    DestroyWindow(hwnd);
    UnregisterClassW(k_ui_window_class, h_instance);
    if (single_mutex) {
        ReleaseMutex(single_mutex);
        CloseHandle(single_mutex);
    }
    return 0;
}
