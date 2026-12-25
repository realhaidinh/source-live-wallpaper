#include "slw/ipc/protocol.hpp"

#include <cstring>
#include <type_traits>

namespace slw::ipc {

namespace {

constexpr uint32_t kMaxListEntries = 16384u;
constexpr uint32_t kMaxStrBytes    = 65536u;

class Writer {
public:
    template <typename T>
    void Pod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }

    void Bool(bool b) { Pod(static_cast<uint8_t>(b ? 1u : 0u)); }

    void String(std::string_view s) {
        const uint32_t len = static_cast<uint32_t>(s.size());
        Pod(len);
        if (len > 0) {
            const auto* p = reinterpret_cast<const std::byte*>(s.data());
            buf.insert(buf.end(), p, p + len);
        }
    }

    std::vector<std::byte> buf;
};

class Reader {
public:
    explicit Reader(std::span<const std::byte> d) noexcept : data(d) {}

    [[nodiscard]] size_t Remaining() const noexcept { return data.size() - pos; }
    [[nodiscard]] bool AtEnd() const noexcept { return pos == data.size(); }

    template <typename T>
    [[nodiscard]] bool Pod(T& out) noexcept {
        static_assert(std::is_trivially_copyable_v<T>);
        if (Remaining() < sizeof(T)) return false;
        std::memcpy(&out, data.data() + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    [[nodiscard]] bool Bool(bool& out) noexcept {
        uint8_t v = 0;
        if (!Pod(v)) return false;
        out = (v != 0u);
        return true;
    }

    [[nodiscard]] bool String(std::string& out) {
        uint32_t len = 0;
        if (!Pod(len) || len > kMaxStrBytes || Remaining() < len) return false;
        out.resize(len);
        if (len > 0) {
            std::memcpy(out.data(), data.data() + pos, len);
            pos += len;
        }
        return true;
    }

private:
    std::span<const std::byte> data;
    size_t pos = 0;
};

} // namespace

Result<std::vector<std::byte>> EncodeFrame(
    MsgType type,
    std::span<const std::byte> payload,
    uint16_t flags) {
    if (payload.size() > kMaxPayloadBytes) {
        return MakeError(ErrorCode::OutOfBounds, "IPC payload exceeds 1 MiB limit ({} bytes)", payload.size());
    }
    std::vector<std::byte> out;
    out.resize(kFrameHeaderBytes + payload.size());

    const uint32_t len = static_cast<uint32_t>(payload.size());
    const uint16_t rawType = static_cast<uint16_t>(type);
    std::memcpy(out.data() + 0, &len, sizeof(len));
    std::memcpy(out.data() + 4, &rawType, sizeof(rawType));
    std::memcpy(out.data() + 6, &flags, sizeof(flags));
    if (!payload.empty()) {
        std::memcpy(out.data() + kFrameHeaderBytes, payload.data(), payload.size());
    }
    return out;
}

Result<FrameHeader> DecodeFrameHeader(std::span<const std::byte> headerBytes) {
    if (headerBytes.size() < kFrameHeaderBytes) {
        return MakeError(ErrorCode::OutOfBounds, "Truncated IPC frame header");
    }
    FrameHeader hdr{};
    uint16_t rawType = 0;
    std::memcpy(&hdr.length, headerBytes.data() + 0, sizeof(hdr.length));
    std::memcpy(&rawType, headerBytes.data() + 4, sizeof(rawType));
    std::memcpy(&hdr.flags, headerBytes.data() + 6, sizeof(hdr.flags));
    if (hdr.length > kMaxPayloadBytes) {
        return MakeError(ErrorCode::OutOfBounds, "IPC frame length {} exceeds 1 MiB cap", hdr.length);
    }
    hdr.msgType = static_cast<MsgType>(rawType);
    return hdr;
}

Result<Frame> DecodeFrame(std::span<const std::byte> frameBytes) {
    auto hdrRes = DecodeFrameHeader(frameBytes);
    if (!hdrRes) return std::unexpected(hdrRes.error());

    if (frameBytes.size() < kFrameHeaderBytes + hdrRes->length) {
        return MakeError(ErrorCode::OutOfBounds, "Truncated IPC frame payload");
    }
    Frame f{};
    f.msgType = hdrRes->msgType;
    f.flags = hdrRes->flags;
    f.payload.assign(
        frameBytes.begin() + static_cast<std::ptrdiff_t>(kFrameHeaderBytes),
        frameBytes.begin() + static_cast<std::ptrdiff_t>(kFrameHeaderBytes + hdrRes->length));
    return f;
}

std::vector<std::byte> SerializeHello(const HelloPayload& p) {
    Writer w;
    w.Pod(p.protocolVersion);
    return std::move(w.buf);
}

Result<HelloPayload> DeserializeHello(std::span<const std::byte> bytes) {
    Reader r(bytes);
    HelloPayload p{};
    if (!r.Pod(p.protocolVersion) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid Hello payload");
    }
    return p;
}

std::vector<std::byte> SerializeHelloAck(const HelloAckPayload& p) {
    Writer w;
    w.Pod(p.protocolVersion);
    w.String(p.daemonVersion);
    return std::move(w.buf);
}

Result<HelloAckPayload> DeserializeHelloAck(std::span<const std::byte> bytes) {
    Reader r(bytes);
    HelloAckPayload p{};
    if (!r.Pod(p.protocolVersion) || !r.String(p.daemonVersion) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid HelloAck payload");
    }
    return p;
}

std::vector<std::byte> SerializeLoadMap(const LoadMapPayload& p) {
    Writer w;
    w.String(p.mapName);
    w.Bool(p.persist);
    return std::move(w.buf);
}

Result<LoadMapPayload> DeserializeLoadMap(std::span<const std::byte> bytes) {
    Reader r(bytes);
    LoadMapPayload p{};
    if (!r.String(p.mapName) || !r.Bool(p.persist) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid LoadMap payload");
    }
    return p;
}

std::vector<std::byte> SerializeSetFpsCap(const SetFpsCapPayload& p) {
    Writer w;
    w.Pod(p.fpsCap);
    w.Bool(p.persist);
    return std::move(w.buf);
}

Result<SetFpsCapPayload> DeserializeSetFpsCap(std::span<const std::byte> bytes) {
    Reader r(bytes);
    SetFpsCapPayload p{};
    if (!r.Pod(p.fpsCap) || !r.Bool(p.persist) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid SetFpsCap payload");
    }
    return p;
}

std::vector<std::byte> SerializeSetCameraMode(const SetCameraModePayload& p) {
    Writer w;
    w.Bool(p.useOverride);
    w.Pod(p.origin);
    w.Pod(p.angles);
    w.Pod(p.fov);
    w.Bool(p.persist);
    return std::move(w.buf);
}

Result<SetCameraModePayload> DeserializeSetCameraMode(std::span<const std::byte> bytes) {
    Reader r(bytes);
    SetCameraModePayload p{};
    if (!r.Bool(p.useOverride) || !r.Pod(p.origin) || !r.Pod(p.angles) ||
        !r.Pod(p.fov) || !r.Bool(p.persist) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid SetCameraMode payload");
    }
    return p;
}

std::vector<std::byte> SerializeSetSettings(const SetSettingsPayload& p) {
    Writer w;
    w.Pod(p.exposure);
    w.Bool(p.pauseOnBattery);
    w.String(p.monitor);
    w.Bool(p.enableDiskCache);
    w.String(p.gameDir);
    w.Bool(p.persist);
    return std::move(w.buf);
}

Result<SetSettingsPayload> DeserializeSetSettings(std::span<const std::byte> bytes) {
    Reader r(bytes);
    SetSettingsPayload p{};
    if (!r.Pod(p.exposure) || !r.Bool(p.pauseOnBattery) || !r.String(p.monitor) ||
        !r.Bool(p.enableDiskCache) || !r.String(p.gameDir) || !r.Bool(p.persist) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid SetSettings payload");
    }
    return p;
}

std::vector<std::byte> SerializeTelemetry(const TelemetryPayload& p) {
    Writer w;
    w.Pod(p.fps);
    w.Pod(p.fpsCap);
    w.Pod(p.avgRecCpuMs);
    w.Pod(p.avgWallMs);
    w.Pod(p.ramMb);
    w.Pod(p.drawCalls);
    w.Pod(p.totalFrames);
    w.Pod(p.recoveries);
    w.Bool(p.paused);
    w.String(p.pauseReasons);
    w.String(p.currentMap);
    w.String(p.activeMonitor);
    w.String(p.desktopMode);
    w.Pod(p.lastLoadMs);
    w.Bool(p.lastLoadCacheHit);
    return std::move(w.buf);
}

Result<TelemetryPayload> DeserializeTelemetry(std::span<const std::byte> bytes) {
    Reader r(bytes);
    TelemetryPayload p{};
    if (!r.Pod(p.fps) || !r.Pod(p.fpsCap) || !r.Pod(p.avgRecCpuMs) || !r.Pod(p.avgWallMs) ||
        !r.Pod(p.ramMb) || !r.Pod(p.drawCalls) || !r.Pod(p.totalFrames) || !r.Pod(p.recoveries) ||
        !r.Bool(p.paused) || !r.String(p.pauseReasons) || !r.String(p.currentMap) ||
        !r.String(p.activeMonitor) || !r.String(p.desktopMode) ||
        !r.Pod(p.lastLoadMs) || !r.Bool(p.lastLoadCacheHit) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid Telemetry payload");
    }
    return p;
}

std::vector<std::byte> SerializeConfigData(const Config& cfg) {
    Writer w;
    w.String(cfg.gameDir.generic_string());
    w.String(cfg.map);
    w.Pod(cfg.fpsCap);
    w.Pod(cfg.exposure);
    w.Bool(cfg.pauseOnBattery);
    w.String(cfg.monitor);
    w.Bool(cfg.enableDiskCache);
    w.String(cfg.cacheDir.generic_string());
    w.Bool(cfg.cameraOverride.has_value());
    if (cfg.cameraOverride.has_value()) {
        w.Pod(cfg.cameraOverride->origin);
        w.Pod(cfg.cameraOverride->angles);
        w.Pod(cfg.cameraOverride->fov);
    }
    return std::move(w.buf);
}

Result<Config> DeserializeConfigData(std::span<const std::byte> bytes) {
    Reader r(bytes);
    Config cfg{};
    std::string gameDirStr;
    std::string cacheDirStr;
    bool hasCam = false;
    if (!r.String(gameDirStr) || !r.String(cfg.map) || !r.Pod(cfg.fpsCap) || !r.Pod(cfg.exposure) ||
        !r.Bool(cfg.pauseOnBattery) || !r.String(cfg.monitor) || !r.Bool(cfg.enableDiskCache) ||
        !r.String(cacheDirStr) || !r.Bool(hasCam)) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid ConfigData payload");
    }
    cfg.gameDir = std::filesystem::path(gameDirStr);
    cfg.cacheDir = std::filesystem::path(cacheDirStr);
    if (hasCam) {
        CameraOverride cam{};
        if (!r.Pod(cam.origin) || !r.Pod(cam.angles) || !r.Pod(cam.fov)) {
            return MakeError(ErrorCode::InvalidFormat, "Invalid camera override in ConfigData");
        }
        cfg.cameraOverride = cam;
    }
    if (!r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Trailing bytes in ConfigData");
    }
    return cfg;
}

std::vector<std::byte> SerializeMapList(const std::vector<std::string>& maps) {
    Writer w;
    const uint32_t count = static_cast<uint32_t>(maps.size());
    w.Pod(count);
    for (const auto& m : maps) {
        w.String(m);
    }
    return std::move(w.buf);
}

Result<std::vector<std::string>> DeserializeMapList(std::span<const std::byte> bytes) {
    Reader r(bytes);
    uint32_t count = 0;
    if (!r.Pod(count) || count > kMaxListEntries) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid MapList count");
    }
    std::vector<std::string> out(count);
    for (auto& m : out) {
        if (!r.String(m)) {
            return MakeError(ErrorCode::InvalidFormat, "Invalid MapList entry");
        }
    }
    if (!r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Trailing bytes in MapList");
    }
    return out;
}

std::vector<std::byte> SerializeMonitorList(const std::vector<MonitorEntry>& monitors) {
    Writer w;
    const uint32_t count = static_cast<uint32_t>(monitors.size());
    w.Pod(count);
    for (const auto& m : monitors) {
        w.Pod(m.index);
        w.String(m.deviceName);
        w.String(m.friendlyName);
        w.Pod(m.x);
        w.Pod(m.y);
        w.Pod(m.width);
        w.Pod(m.height);
        w.Bool(m.isPrimary);
    }
    return std::move(w.buf);
}

Result<std::vector<MonitorEntry>> DeserializeMonitorList(std::span<const std::byte> bytes) {
    Reader r(bytes);
    uint32_t count = 0;
    if (!r.Pod(count) || count > 256u) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid MonitorList count");
    }
    std::vector<MonitorEntry> out(count);
    for (auto& m : out) {
        if (!r.Pod(m.index) || !r.String(m.deviceName) || !r.String(m.friendlyName) ||
            !r.Pod(m.x) || !r.Pod(m.y) || !r.Pod(m.width) || !r.Pod(m.height) ||
            !r.Bool(m.isPrimary)) {
            return MakeError(ErrorCode::InvalidFormat, "Invalid MonitorList entry");
        }
    }
    if (!r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Trailing bytes in MonitorList");
    }
    return out;
}

std::vector<std::byte> SerializeAck(const AckPayload& p) {
    Writer w;
    w.String(p.message);
    return std::move(w.buf);
}

Result<AckPayload> DeserializeAck(std::span<const std::byte> bytes) {
    Reader r(bytes);
    AckPayload p{};
    if (!r.String(p.message) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid Ack payload");
    }
    return p;
}

std::vector<std::byte> SerializeError(const ErrorPayload& p) {
    Writer w;
    w.Pod(p.errorCode);
    w.String(p.message);
    return std::move(w.buf);
}

Result<ErrorPayload> DeserializeError(std::span<const std::byte> bytes) {
    Reader r(bytes);
    ErrorPayload p{};
    if (!r.Pod(p.errorCode) || !r.String(p.message) || !r.AtEnd()) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid Error payload");
    }
    return p;
}

} // namespace slw::ipc
