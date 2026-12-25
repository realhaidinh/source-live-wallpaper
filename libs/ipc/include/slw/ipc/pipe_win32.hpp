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

    [[nodiscard]] VoidResult start(RequestHandler handler, std::wstring_view pipe_name = k_default_pipe_name,
                                   std::string daemon_version = "0.2.0");

    void stop();

    [[nodiscard]] bool is_running() const noexcept;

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

    [[nodiscard]] VoidResult connect(std::wstring_view pipe_name = k_default_pipe_name, uint32_t timeout_ms = 2000u);

    void disconnect();

    [[nodiscard]] bool is_connected() const noexcept;
    [[nodiscard]] const std::string& daemon_version() const noexcept;

    [[nodiscard]] Result<Frame> send_request(MsgType type, std::span<const std::byte> payload = {});

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace slw::ipc
