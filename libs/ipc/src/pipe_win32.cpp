#include "slw/ipc/pipe_win32.hpp"

#include "slw/core/log.hpp"

#include <windows.h>

#include <sddl.h>

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

namespace slw::ipc {

namespace {

// Builds a SECURITY_DESCRIPTOR granting Generic All ONLY to the current process user SID.
// Caller must LocalFree(*out_sd) when done.
bool build_current_user_only_security_descriptor(PSECURITY_DESCRIPTOR* out_sd) {
    *out_sd = nullptr;
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
        return false;
    }

    DWORD needed = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &needed);
    if (needed == 0) {
        CloseHandle(token);
        return false;
    }
    std::vector<uint8_t> buf(needed);
    if (!GetTokenInformation(token, TokenUser, buf.data(), needed, &needed)) {
        CloseHandle(token);
        return false;
    }
    CloseHandle(token);

    const auto* token_user = reinterpret_cast<const TOKEN_USER*>(buf.data());
    LPWSTR sid_str = nullptr;
    if (!ConvertSidToStringSidW(token_user->User.Sid, &sid_str)) {
        return false;
    }

    // DACL: Protected (P), Allow Generic All (GA) exclusively to current user SID.
    std::wstring sddl = L"D:P(A;;GA;;;";
    sddl += sid_str;
    sddl += L")";
    LocalFree(sid_str);

    return ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, out_sd, nullptr) == TRUE;
}

bool read_exact_overlapped(HANDLE pipe, HANDLE stop_event, HANDLE io_event, void* dst, size_t total_bytes,
                           DWORD timeout_ms) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t read_so_far = 0;
    while (read_so_far < total_bytes) {
        ResetEvent(io_event);
        OVERLAPPED ov{};
        ov.hEvent = io_event;
        const DWORD to_read = static_cast<DWORD>(total_bytes - read_so_far);
        DWORD got = 0;
        const BOOL ok = ReadFile(pipe, out + read_so_far, to_read, &got, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                return false;
            }
            HANDLE waits[2] = { io_event, stop_event };
            const DWORD wr = WaitForMultipleObjects(2, waits, FALSE, timeout_ms);
            if (wr != WAIT_OBJECT_0) {
                CancelIoEx(pipe, &ov);
                DWORD dummy = 0;
                GetOverlappedResult(pipe, &ov, &dummy, TRUE);
                return false;
            }
            if (!GetOverlappedResult(pipe, &ov, &got, FALSE)) {
                return false;
            }
        }
        if (got == 0) return false;
        read_so_far += got;
    }
    return true;
}

bool write_exact_overlapped(HANDLE pipe, HANDLE stop_event, HANDLE io_event, const void* src, size_t total_bytes) {
    const auto* in = static_cast<const uint8_t*>(src);
    size_t written_so_far = 0;
    while (written_so_far < total_bytes) {
        ResetEvent(io_event);
        OVERLAPPED ov{};
        ov.hEvent = io_event;
        const DWORD to_write = static_cast<DWORD>(total_bytes - written_so_far);
        DWORD put = 0;
        const BOOL ok = WriteFile(pipe, in + written_so_far, to_write, &put, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                return false;
            }
            HANDLE waits[2] = { io_event, stop_event };
            const DWORD wr = WaitForMultipleObjects(2, waits, FALSE, 5000);
            if (wr != WAIT_OBJECT_0) {
                CancelIoEx(pipe, &ov);
                DWORD dummy = 0;
                GetOverlappedResult(pipe, &ov, &dummy, TRUE);
                return false;
            }
            if (!GetOverlappedResult(pipe, &ov, &put, FALSE)) {
                return false;
            }
        }
        if (put == 0) return false;
        written_so_far += put;
    }
    return true;
}

bool read_exact_sync(HANDLE pipe, void* dst, size_t total_bytes) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t read_so_far = 0;
    while (read_so_far < total_bytes) {
        DWORD got = 0;
        if (!ReadFile(pipe, out + read_so_far, static_cast<DWORD>(total_bytes - read_so_far), &got, nullptr) ||
            got == 0) {
            return false;
        }
        read_so_far += got;
    }
    return true;
}

bool write_exact_sync(HANDLE pipe, const void* src, size_t total_bytes) {
    const auto* in = static_cast<const uint8_t*>(src);
    size_t written_so_far = 0;
    while (written_so_far < total_bytes) {
        DWORD put = 0;
        if (!WriteFile(pipe, in + written_so_far, static_cast<DWORD>(total_bytes - written_so_far), &put, nullptr) ||
            put == 0) {
            return false;
        }
        written_so_far += put;
    }
    return true;
}

} // namespace

struct PipeServer::Impl {
    std::wstring pipe_name;
    std::string daemon_version;
    RequestHandler handler;
    HANDLE stop_event = nullptr;
    HANDLE ready_event = nullptr;
    std::atomic<bool> running{ false };
    std::jthread thread;

    void run_loop() {
        HANDLE io_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!io_event) {
            running.store(false, std::memory_order_release);
            return;
        }

        PSECURITY_DESCRIPTOR sd = nullptr;
        SECURITY_ATTRIBUTES sa{};
        SECURITY_ATTRIBUTES* sa_ptr = nullptr;
        if (build_current_user_only_security_descriptor(&sd)) {
            sa.nLength = sizeof(sa);
            sa.lpSecurityDescriptor = sd;
            sa.bInheritHandle = FALSE;
            sa_ptr = &sa;
        } else {
            log::warn("IPC: Failed to build current-user-only DACL (Win32 error {})", GetLastError());
        }

        while (WaitForSingleObject(stop_event, 0) != WAIT_OBJECT_0) {
            HANDLE pipe = CreateNamedPipeW(pipe_name.c_str(), PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
                                           PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                                           PIPE_UNLIMITED_INSTANCES, 64 * 1024, 64 * 1024, 0, sa_ptr);

            if (pipe == INVALID_HANDLE_VALUE) {
                log::warn("IPC: CreateNamedPipeW failed (Win32 error {})", GetLastError());
                if (ready_event) SetEvent(ready_event);
                WaitForSingleObject(stop_event, 250);
                continue;
            }
            if (ready_event) SetEvent(ready_event);

            ResetEvent(io_event);
            OVERLAPPED ov{};
            ov.hEvent = io_event;
            BOOL connected = ConnectNamedPipe(pipe, &ov);
            if (!connected) {
                const DWORD err = GetLastError();
                if (err == ERROR_PIPE_CONNECTED) {
                    connected = TRUE;
                } else if (err == ERROR_IO_PENDING) {
                    HANDLE waits[2] = { io_event, stop_event };
                    const DWORD wr = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
                    if (wr == WAIT_OBJECT_0) {
                        DWORD dummy = 0;
                        connected = GetOverlappedResult(pipe, &ov, &dummy, FALSE);
                    } else {
                        CancelIoEx(pipe, &ov);
                        DWORD dummy = 0;
                        GetOverlappedResult(pipe, &ov, &dummy, TRUE);
                        CloseHandle(pipe);
                        break;
                    }
                }
            }

            if (connected) {
                serve_client(pipe, io_event);
                FlushFileBuffers(pipe);
                DisconnectNamedPipe(pipe);
            }
            CloseHandle(pipe);
        }

        if (sd) LocalFree(sd);
        CloseHandle(io_event);
        running.store(false, std::memory_order_release);
    }

    void serve_client(HANDLE pipe, HANDLE io_event) {
        bool handshaked = false;

        while (WaitForSingleObject(stop_event, 0) != WAIT_OBJECT_0) {
            std::byte hdr_buf[k_frame_header_bytes]{};
            // Wait indefinitely between requests (wakes on stop_event or client disconnect)
            // so dragging/pausing slw-ui never drops the IPC connection.
            if (!read_exact_overlapped(pipe, stop_event, io_event, hdr_buf, k_frame_header_bytes, INFINITE)) {
                return;
            }
            auto hdr_res = decode_frame_header(hdr_buf);
            if (!hdr_res) {
                return;
            }

            Frame req{};
            req.msg_type = hdr_res->msg_type;
            req.flags = hdr_res->flags;
            req.payload.resize(hdr_res->length);
            if (hdr_res->length > 0) {
                if (!read_exact_overlapped(pipe, stop_event, io_event, req.payload.data(), hdr_res->length, 5000)) {
                    return;
                }
            }

            Frame resp{};
            if (!handshaked) {
                if (req.msg_type != MsgType::Hello) {
                    resp.msg_type = MsgType::Error;
                    resp.flags = k_flag_response | k_flag_error;
                    resp.payload = serialize_error(ErrorPayload{ static_cast<uint32_t>(ErrorCode::InvalidFormat),
                                                                 "Protocol handshake (Hello) required first" });
                } else {
                    auto hello_res = deserialize_hello(req.payload);
                    if (!hello_res || hello_res->protocol_version != k_protocol_version) {
                        resp.msg_type = MsgType::Error;
                        resp.flags = k_flag_response | k_flag_error;
                        resp.payload = serialize_error(ErrorPayload{
                            static_cast<uint32_t>(ErrorCode::UnsupportedFeature), "Unsupported IPC protocol version" });
                    } else {
                        handshaked = true;
                        resp.msg_type = MsgType::HelloAck;
                        resp.flags = k_flag_response;
                        resp.payload = serialize_hello_ack(HelloAckPayload{ k_protocol_version, daemon_version });
                    }
                }
            } else if (req.msg_type == MsgType::Ping) {
                resp.msg_type = MsgType::Pong;
                resp.flags = k_flag_response;
            } else if (handler) {
                resp = handler(req);
                resp.flags |= k_flag_response;
            } else {
                resp.msg_type = MsgType::Error;
                resp.flags = k_flag_response | k_flag_error;
                resp.payload = serialize_error(
                    ErrorPayload{ static_cast<uint32_t>(ErrorCode::Internal), "No IPC request handler registered" });
            }

            auto encoded = encode_frame(resp.msg_type, resp.payload, resp.flags);
            if (!encoded) return;
            if (!write_exact_overlapped(pipe, stop_event, io_event, encoded->data(), encoded->size())) {
                return;
            }
        }
    }
};

PipeServer::PipeServer() : m_impl(std::make_unique<Impl>()) {}
PipeServer::~PipeServer() {
    stop();
}

VoidResult PipeServer::start(RequestHandler handler, std::wstring_view pipe_name, std::string daemon_version) {
    stop();
    m_impl->pipe_name.assign(pipe_name);
    m_impl->daemon_version = std::move(daemon_version);
    m_impl->handler = std::move(handler);
    m_impl->stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    m_impl->ready_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!m_impl->stop_event || !m_impl->ready_event) {
        stop();
        return make_error(ErrorCode::HostError, "CreateEventW failed for IPC server");
    }
    m_impl->running.store(true, std::memory_order_release);
    m_impl->thread = std::jthread([this](std::stop_token) { m_impl->run_loop(); });
    WaitForSingleObject(m_impl->ready_event, 2000);
    return {};
}

void PipeServer::stop() {
    if (!m_impl) return;
    if (m_impl->stop_event) {
        SetEvent(m_impl->stop_event);
    }
    if (m_impl->thread.joinable()) {
        m_impl->thread.join();
    }
    if (m_impl->stop_event) {
        CloseHandle(m_impl->stop_event);
        m_impl->stop_event = nullptr;
    }
    if (m_impl->ready_event) {
        CloseHandle(m_impl->ready_event);
        m_impl->ready_event = nullptr;
    }
    m_impl->handler = nullptr;
    m_impl->running.store(false, std::memory_order_release);
}

bool PipeServer::is_running() const noexcept {
    return m_impl && m_impl->running.load(std::memory_order_acquire);
}

struct PipeClient::Impl {
    HANDLE pipe = INVALID_HANDLE_VALUE;
    std::string daemon_version;
};

PipeClient::PipeClient() : m_impl(std::make_unique<Impl>()) {}
PipeClient::~PipeClient() {
    disconnect();
}

VoidResult PipeClient::connect(std::wstring_view pipe_name, uint32_t timeout_ms) {
    disconnect();
    std::wstring name(pipe_name);

    const ULONGLONG deadline = GetTickCount64() + timeout_ms;
    HANDLE h = INVALID_HANDLE_VALUE;
    for (;;) {
        h = CreateFileW(name.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            break;
        }
        const DWORD err = GetLastError();
        if (err != ERROR_PIPE_BUSY) {
            return make_error(ErrorCode::IoError, "Unable to connect to IPC pipe (Win32 error {})", err);
        }
        const ULONGLONG now = GetTickCount64();
        if (now >= deadline) {
            return make_error(ErrorCode::IoError, "Timed out waiting for IPC pipe");
        }
        WaitNamedPipeW(name.c_str(), static_cast<DWORD>(deadline - now));
    }

    m_impl->pipe = h;

    // Protocol version handshake
    const auto hello_bytes = serialize_hello(HelloPayload{ k_protocol_version });
    auto resp = send_request(MsgType::Hello, hello_bytes);
    if (!resp) {
        disconnect();
        return std::unexpected(resp.error());
    }
    if (resp->msg_type != MsgType::HelloAck) {
        std::string reason = "Handshake rejected";
        if (resp->msg_type == MsgType::Error) {
            if (auto err = deserialize_error(resp->payload)) reason = err->message;
        }
        disconnect();
        return make_error(ErrorCode::UnsupportedFeature, "IPC handshake failed: {}", reason);
    }
    auto ack = deserialize_hello_ack(resp->payload);
    if (!ack || ack->protocol_version != k_protocol_version) {
        disconnect();
        return make_error(ErrorCode::UnsupportedFeature, "IPC protocol version mismatch");
    }
    m_impl->daemon_version = std::move(ack->daemon_version);
    return {};
}

void PipeClient::disconnect() {
    if (!m_impl) return;
    if (m_impl->pipe != INVALID_HANDLE_VALUE) {
        CloseHandle(m_impl->pipe);
        m_impl->pipe = INVALID_HANDLE_VALUE;
    }
    m_impl->daemon_version.clear();
}

bool PipeClient::is_connected() const noexcept {
    return m_impl && m_impl->pipe != INVALID_HANDLE_VALUE;
}

const std::string& PipeClient::daemon_version() const noexcept {
    static const std::string k_empty;
    return m_impl ? m_impl->daemon_version : k_empty;
}

Result<Frame> PipeClient::send_request(MsgType type, std::span<const std::byte> payload) {
    if (!is_connected()) {
        return make_error(ErrorCode::IoError, "IPC client is not connected");
    }
    auto encoded = encode_frame(type, payload, k_flag_none);
    if (!encoded) return std::unexpected(encoded.error());

    if (!write_exact_sync(m_impl->pipe, encoded->data(), encoded->size())) {
        disconnect();
        return make_error(ErrorCode::IoError, "Failed to write IPC request frame");
    }

    std::byte hdr_buf[k_frame_header_bytes]{};
    if (!read_exact_sync(m_impl->pipe, hdr_buf, k_frame_header_bytes)) {
        disconnect();
        return make_error(ErrorCode::IoError, "Failed to read IPC response header");
    }
    auto hdr_res = decode_frame_header(hdr_buf);
    if (!hdr_res) {
        disconnect();
        return std::unexpected(hdr_res.error());
    }

    Frame resp{};
    resp.msg_type = hdr_res->msg_type;
    resp.flags = hdr_res->flags;
    resp.payload.resize(hdr_res->length);
    if (hdr_res->length > 0) {
        if (!read_exact_sync(m_impl->pipe, resp.payload.data(), hdr_res->length)) {
            disconnect();
            return make_error(ErrorCode::IoError, "Failed to read IPC response payload");
        }
    }
    return resp;
}

} // namespace slw::ipc
