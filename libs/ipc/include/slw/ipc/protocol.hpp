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

inline constexpr uint32_t kProtocolVersion = 1u;
inline constexpr uint32_t kMaxPayloadBytes = 1024u * 1024u; // 1 MiB cap (Spec v3.1 Section 10)
inline constexpr size_t   kFrameHeaderBytes = 8u;
inline constexpr wchar_t  kDefaultPipeName[] = L"\\\\.\\pipe\\slw_ipc";

enum class MsgType : uint16_t {
    Hello          = 1,
    HelloAck       = 2,
    Ping           = 3,
    Pong           = 4,
    LoadMap        = 10,
    SetFpsCap      = 11,
    SetCameraMode  = 12,
    Pause          = 13,
    Resume         = 14,
    QueryTelemetry = 15,
    Telemetry      = 16,
    GetConfig      = 20,
    ConfigData     = 21,
    SetSettings    = 22,
    ListMaps       = 23,
    MapList        = 24,
    ListMonitors   = 25,
    MonitorList    = 26,
    ClearCache     = 27,
    ReloadConfig   = 28,
    Ack            = 100,
    Error          = 101,
};

enum MsgFlags : uint16_t {
    kFlagNone     = 0x0000u,
    kFlagResponse = 0x0001u,
    kFlagError    = 0x0002u,
};

// Little-endian wire header: [u32 length (max 1 MiB)][u16 msgType][u16 flags]
struct FrameHeader {
    uint32_t length = 0;
    MsgType msgType = MsgType::Ping;
    uint16_t flags = kFlagNone;
};

struct Frame {
    MsgType msgType = MsgType::Ping;
    uint16_t flags = kFlagNone;
    std::vector<std::byte> payload;
};

// Frame encoding / decoding (little-endian)
[[nodiscard]] Result<std::vector<std::byte>> EncodeFrame(
    MsgType type,
    std::span<const std::byte> payload = {},
    uint16_t flags = kFlagNone);

[[nodiscard]] Result<FrameHeader> DecodeFrameHeader(std::span<const std::byte> headerBytes);
[[nodiscard]] Result<Frame> DecodeFrame(std::span<const std::byte> frameBytes);

// Payload structs
struct HelloPayload {
    uint32_t protocolVersion = kProtocolVersion;
};

struct HelloAckPayload {
    uint32_t protocolVersion = kProtocolVersion;
    std::string daemonVersion;
};

struct LoadMapPayload {
    std::string mapName;
    bool persist = true;
};

struct SetFpsCapPayload {
    uint32_t fpsCap = 30;
    bool persist = true;
};

struct SetCameraModePayload {
    bool useOverride = false;
    glm::vec3 origin{ 0.0f };
    glm::vec3 angles{ 0.0f };
    float fov = 75.0f;
    bool persist = true;
};

struct SetSettingsPayload {
    float exposure = 1.0f;
    bool pauseOnBattery = true;
    std::string monitor;
    bool enableDiskCache = true;
    std::string gameDir;
    bool persist = true;
};

struct TelemetryPayload {
    double fps = 0.0;
    uint32_t fpsCap = 30;
    double avgRecCpuMs = 0.0;
    double avgWallMs = 0.0;
    double ramMb = 0.0;
    uint32_t drawCalls = 0;
    uint64_t totalFrames = 0;
    uint64_t recoveries = 0;
    bool paused = false;
    std::string pauseReasons;
    std::string currentMap;
    std::string activeMonitor;
    std::string desktopMode;
    float lastLoadMs = 0.0f;
    bool lastLoadCacheHit = false;
};

struct MonitorEntry {
    uint32_t index = 0;
    std::string deviceName;
    std::string friendlyName;
    int32_t x = 0;
    int32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool isPrimary = false;
};

struct AckPayload {
    std::string message;
};

struct ErrorPayload {
    uint32_t errorCode = 0;
    std::string message;
};

// Payload serializers / deserializers
[[nodiscard]] std::vector<std::byte> SerializeHello(const HelloPayload& p);
[[nodiscard]] Result<HelloPayload> DeserializeHello(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeHelloAck(const HelloAckPayload& p);
[[nodiscard]] Result<HelloAckPayload> DeserializeHelloAck(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeLoadMap(const LoadMapPayload& p);
[[nodiscard]] Result<LoadMapPayload> DeserializeLoadMap(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeSetFpsCap(const SetFpsCapPayload& p);
[[nodiscard]] Result<SetFpsCapPayload> DeserializeSetFpsCap(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeSetCameraMode(const SetCameraModePayload& p);
[[nodiscard]] Result<SetCameraModePayload> DeserializeSetCameraMode(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeSetSettings(const SetSettingsPayload& p);
[[nodiscard]] Result<SetSettingsPayload> DeserializeSetSettings(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeTelemetry(const TelemetryPayload& p);
[[nodiscard]] Result<TelemetryPayload> DeserializeTelemetry(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeConfigData(const Config& cfg);
[[nodiscard]] Result<Config> DeserializeConfigData(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeMapList(const std::vector<std::string>& maps);
[[nodiscard]] Result<std::vector<std::string>> DeserializeMapList(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeMonitorList(const std::vector<MonitorEntry>& monitors);
[[nodiscard]] Result<std::vector<MonitorEntry>> DeserializeMonitorList(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeAck(const AckPayload& p);
[[nodiscard]] Result<AckPayload> DeserializeAck(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte> SerializeError(const ErrorPayload& p);
[[nodiscard]] Result<ErrorPayload> DeserializeError(std::span<const std::byte> bytes);

} // namespace slw::ipc
