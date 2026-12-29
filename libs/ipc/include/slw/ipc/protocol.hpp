#pragma once

#include "slw/core/config.hpp"
#include "slw/core/error.hpp"

#include <glm/vec3.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw::ipc {

// UI and daemon require identical layouts. Bump this when changing a payload.
inline constexpr uint32_t k_protocol_version = 4u;
inline constexpr uint32_t k_max_payload_bytes = 1024u * 1024u; // 1 MiB cap (Spec v3.1 Section 10)
inline constexpr size_t k_frame_header_bytes = 8u;
inline constexpr wchar_t k_default_pipe_name[] = L"\\\\.\\pipe\\slw_ipc";

enum class MsgType : uint16_t {
    Hello = 1,
    HelloAck = 2,
    Ping = 3,
    Pong = 4,
    LoadMap = 10,
    SetFpsCap = 11,
    SetCameraMode = 12,
    Pause = 13,
    Resume = 14,
    QueryTelemetry = 15,
    Telemetry = 16,
    GetConfig = 20,
    ConfigData = 21,
    SetSettings = 22,
    ListMaps = 23,
    MapList = 24,
    ListMonitors = 25,
    MonitorList = 26,
    ClearCache = 27,
    ReloadConfig = 28,
    SetGraphics = 29,
    SetAudio = 30,
    ListGames = 31,
    GameList = 32,
    Ack = 100,
    Error = 101,
};

enum MsgFlags : uint16_t {
    k_flag_none = 0x0000u,
    k_flag_response = 0x0001u,
    k_flag_error = 0x0002u,
};

// Little-endian wire header: [u32 length (max 1 MiB)][u16 msg_type][u16 flags]
struct FrameHeader {
    uint32_t length = 0;
    MsgType msg_type = MsgType::Ping;
    uint16_t flags = k_flag_none;
};

struct Frame {
    MsgType msg_type = MsgType::Ping;
    uint16_t flags = k_flag_none;
    std::vector<std::byte> payload;
};

// Frame encoding / decoding (little-endian)
[[nodiscard]] Result<std::vector<std::byte>> encode_frame(MsgType type, std::span<const std::byte> payload = {},
                                                          uint16_t flags = k_flag_none);

[[nodiscard]] Result<FrameHeader> decode_frame_header(std::span<const std::byte> header_bytes);
[[nodiscard]] Result<Frame> decode_frame(std::span<const std::byte> frame_bytes);

// Payload structs
struct HelloPayload {
    uint32_t protocol_version = k_protocol_version;
};

struct HelloAckPayload {
    uint32_t protocol_version = k_protocol_version;
    std::string daemon_version;
};

struct LoadMapPayload {
    std::string map_name;
    bool persist = true;
    std::string game;
    std::string game_dir;
};

struct ListMapsPayload {
    std::string game;
    std::string game_dir;
};

struct GameEntry {
    std::string id;
    std::string display_name;
    std::string game_dir;
    bool is_custom = false;
};

struct SetFpsCapPayload {
    uint32_t fps_cap = 30;
    bool persist = true;
};

struct SetCameraModePayload {
    bool use_override = false;
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f };
    float fov = 75.0f;
    bool persist = true;
};

struct SetSettingsPayload {
    float exposure = 1.0f;
    bool pause_on_battery = true;
    std::string monitor;
    bool enable_disk_cache = true;
    std::string game_dir;
    bool persist = true;
    bool pause_when_occluded = true;
};

struct SetGraphicsPayload {
    GraphicsConfig graphics{};
    bool persist = true;
};

struct SetAudioPayload {
    bool enable_audio = true;
    float audio_volume = 0.5f;
    bool auto_mute_other_audio = true;
    bool mute_when_paused = true;
    bool persist = true;
    float audio_ambience_volume = 1.0f;
    float audio_music_volume = 0.8f;
    float audio_sfx_volume = 1.0f;
    float audio_dialogue_volume = 1.0f;
    AudioOutputMode audio_output_mode = AudioOutputMode::Headphones;
    AcousticsQuality audio_acoustics_quality = AcousticsQuality::High;
};

struct TelemetryPayload {
    double fps = 0.0;
    uint32_t fps_cap = 30;
    double avg_rec_cpu_ms = 0.0;
    double avg_wall_ms = 0.0;
    double ram_mb = 0.0;
    uint32_t draw_calls = 0;
    uint64_t total_frames = 0;
    uint64_t recoveries = 0;
    bool paused = false;
    std::string pause_reasons;
    std::string current_map;
    std::string active_monitor;
    std::string desktop_mode;
    float last_load_ms = 0.0f;
    bool last_load_cache_hit = false;
    bool steam_audio_active = false;
    bool embree_active = false;
    bool probe_bake_in_progress = false;
    uint32_t probe_count = 0;
    uint32_t audio_active_voices = 0;
    std::string current_game;
    std::string current_game_dir;
};

struct MonitorEntry {
    uint32_t index = 0;
    std::string device_name;
    std::string friendly_name;
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool is_primary = false;
};

struct AckPayload {
    std::string message;
};

struct ErrorPayload {
    uint32_t error_code = 0;
    std::string message;
};

// Payload serializers / deserializers
[[nodiscard]] std::vector<std::byte> serialize_hello(const HelloPayload& p);
[[nodiscard]] Result<HelloPayload> deserialize_hello(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_hello_ack(const HelloAckPayload& p);
[[nodiscard]] Result<HelloAckPayload> deserialize_hello_ack(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_load_map(const LoadMapPayload& p);
[[nodiscard]] Result<LoadMapPayload> deserialize_load_map(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_set_fps_cap(const SetFpsCapPayload& p);
[[nodiscard]] Result<SetFpsCapPayload> deserialize_set_fps_cap(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_set_camera_mode(const SetCameraModePayload& p);
[[nodiscard]] Result<SetCameraModePayload> deserialize_set_camera_mode(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_set_settings(const SetSettingsPayload& p);
[[nodiscard]] Result<SetSettingsPayload> deserialize_set_settings(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_set_graphics(const SetGraphicsPayload& p);
[[nodiscard]] Result<SetGraphicsPayload> deserialize_set_graphics(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_set_audio(const SetAudioPayload& p);
[[nodiscard]] Result<SetAudioPayload> deserialize_set_audio(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_telemetry(const TelemetryPayload& p);
[[nodiscard]] Result<TelemetryPayload> deserialize_telemetry(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_config_data(const Config& cfg);
[[nodiscard]] Result<Config> deserialize_config_data(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_game_list(const std::vector<GameEntry>& games);
[[nodiscard]] Result<std::vector<GameEntry>> deserialize_game_list(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_list_maps(const ListMapsPayload& p);
[[nodiscard]] Result<ListMapsPayload> deserialize_list_maps(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_map_list(const std::vector<std::string>& maps);
[[nodiscard]] Result<std::vector<std::string>> deserialize_map_list(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_monitor_list(const std::vector<MonitorEntry>& monitors);
[[nodiscard]] Result<std::vector<MonitorEntry>> deserialize_monitor_list(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_ack(const AckPayload& p);
[[nodiscard]] Result<AckPayload> deserialize_ack(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> serialize_error(const ErrorPayload& p);
[[nodiscard]] Result<ErrorPayload> deserialize_error(std::span<const std::byte> bytes);

} // namespace slw::ipc
