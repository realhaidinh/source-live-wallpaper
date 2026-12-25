#pragma once

#include "slw/core/error.hpp"
#include "slw/ipc/protocol.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace slw::ipc {

// Win32 Named Pipe server restricted to the current local user SID (Spec v3.1 Section 10).
// Handles protocol handshake (Hello -> HelloAck) automatically, then dispatches framed requests.
class PipeServer {
public:
    using RequestHandler = std::function<Frame(const Frame&)>;

    PipeServer();
    ~PipeServer();

    PipeServer(const PipeServer&) = delete;
    PipeServer& operator=(const PipeServer&) = delete;

    [[nodiscard]] VoidResult Start(
        RequestHandler handler,
        std::wstring_view pipeName = kDefaultPipeName,
        std::string daemonVersion = "0.2.0");

    void Stop();

    [[nodiscard]] bool IsRunning() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

// Win32 Named Pipe client with automatic protocol handshake (Hello -> HelloAck).
class PipeClient {
public:
    PipeClient();
    ~PipeClient();

    PipeClient(const PipeClient&) = delete;
    PipeClient& operator=(const PipeClient&) = delete;

    [[nodiscard]] VoidResult Connect(
        std::wstring_view pipeName = kDefaultPipeName,
        uint32_t timeoutMs = 2000u);

    void Disconnect();

    [[nodiscard]] bool IsConnected() const noexcept;
    [[nodiscard]] const std::string& DaemonVersion() const noexcept;

    [[nodiscard]] Result<Frame> SendRequest(
        MsgType type,
        std::span<const std::byte> payload = {});

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace slw::ipc
