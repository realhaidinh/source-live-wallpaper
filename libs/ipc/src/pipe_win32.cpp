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
// Caller must LocalFree(*outSd) when done.
bool BuildCurrentUserOnlySecurityDescriptor(PSECURITY_DESCRIPTOR* outSd) {
    *outSd = nullptr;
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

    const auto* tokenUser = reinterpret_cast<const TOKEN_USER*>(buf.data());
    LPWSTR sidStr = nullptr;
    if (!ConvertSidToStringSidW(tokenUser->User.Sid, &sidStr)) {
        return false;
    }

    // DACL: Protected (P), Allow Generic All (GA) exclusively to current user SID.
    std::wstring sddl = L"D:P(A;;GA;;;";
    sddl += sidStr;
    sddl += L")";
    LocalFree(sidStr);

    return ConvertStringSecurityDescriptorToSecurityDescriptorW(
               sddl.c_str(), SDDL_REVISION_1, outSd, nullptr) == TRUE;
}

bool ReadExactOverlapped(HANDLE pipe, HANDLE stopEvent, HANDLE ioEvent, void* dst, size_t totalBytes, DWORD timeoutMs) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t readSoFar = 0;
    while (readSoFar < totalBytes) {
        ResetEvent(ioEvent);
        OVERLAPPED ov{};
        ov.hEvent = ioEvent;
        const DWORD toRead = static_cast<DWORD>(totalBytes - readSoFar);
        DWORD got = 0;
        const BOOL ok = ReadFile(pipe, out + readSoFar, toRead, &got, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                return false;
            }
            HANDLE waits[2] = { ioEvent, stopEvent };
            const DWORD wr = WaitForMultipleObjects(2, waits, FALSE, timeoutMs);
            if (wr != WAIT_OBJECT_0) {
                CancelIoEx(pipe, &ov);
                return false;
            }
            if (!GetOverlappedResult(pipe, &ov, &got, FALSE)) {
                return false;
            }
        }
        if (got == 0) return false;
        readSoFar += got;
    }
    return true;
}

bool WriteExactOverlapped(HANDLE pipe, HANDLE stopEvent, HANDLE ioEvent, const void* src, size_t totalBytes) {
    const auto* in = static_cast<const uint8_t*>(src);
    size_t writtenSoFar = 0;
    while (writtenSoFar < totalBytes) {
        ResetEvent(ioEvent);
        OVERLAPPED ov{};
        ov.hEvent = ioEvent;
        const DWORD toWrite = static_cast<DWORD>(totalBytes - writtenSoFar);
        DWORD put = 0;
        const BOOL ok = WriteFile(pipe, in + writtenSoFar, toWrite, &put, &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                return false;
            }
            HANDLE waits[2] = { ioEvent, stopEvent };
            const DWORD wr = WaitForMultipleObjects(2, waits, FALSE, 5000);
            if (wr != WAIT_OBJECT_0) {
                CancelIoEx(pipe, &ov);
                return false;
            }
            if (!GetOverlappedResult(pipe, &ov, &put, FALSE)) {
                return false;
            }
        }
        if (put == 0) return false;
        writtenSoFar += put;
    }
    return true;
}

bool ReadExactSync(HANDLE pipe, void* dst, size_t totalBytes) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t readSoFar = 0;
    while (readSoFar < totalBytes) {
        DWORD got = 0;
        if (!ReadFile(pipe, out + readSoFar, static_cast<DWORD>(totalBytes - readSoFar), &got, nullptr) || got == 0) {
            return false;
        }
        readSoFar += got;
    }
    return true;
}

bool WriteExactSync(HANDLE pipe, const void* src, size_t totalBytes) {
    const auto* in = static_cast<const uint8_t*>(src);
    size_t writtenSoFar = 0;
    while (writtenSoFar < totalBytes) {
        DWORD put = 0;
        if (!WriteFile(pipe, in + writtenSoFar, static_cast<DWORD>(totalBytes - writtenSoFar), &put, nullptr) || put == 0) {
            return false;
        }
        writtenSoFar += put;
    }
    return true;
}

} // namespace

struct PipeServer::Impl {
    std::wstring pipeName;
    std::string daemonVersion;
    RequestHandler handler;
    HANDLE stopEvent = nullptr;
    HANDLE readyEvent = nullptr;
    std::atomic<bool> running{ false };
    std::jthread thread;

    void RunLoop() {
        HANDLE ioEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ioEvent) {
            running.store(false, std::memory_order_release);
            return;
        }

        PSECURITY_DESCRIPTOR sd = nullptr;
        SECURITY_ATTRIBUTES sa{};
        SECURITY_ATTRIBUTES* saPtr = nullptr;
        if (BuildCurrentUserOnlySecurityDescriptor(&sd)) {
            sa.nLength = sizeof(sa);
            sa.lpSecurityDescriptor = sd;
            sa.bInheritHandle = FALSE;
            saPtr = &sa;
        } else {
            log::Warn("IPC: Failed to build current-user-only DACL (Win32 error {})", GetLastError());
        }

        while (WaitForSingleObject(stopEvent, 0) != WAIT_OBJECT_0) {
            HANDLE pipe = CreateNamedPipeW(
                pipeName.c_str(),
                PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                64 * 1024,
                64 * 1024,
                0,
                saPtr);

            if (pipe == INVALID_HANDLE_VALUE) {
                log::Warn("IPC: CreateNamedPipeW failed (Win32 error {})", GetLastError());
                if (readyEvent) SetEvent(readyEvent);
                WaitForSingleObject(stopEvent, 250);
                continue;
            }
            if (readyEvent) SetEvent(readyEvent);

            ResetEvent(ioEvent);
            OVERLAPPED ov{};
            ov.hEvent = ioEvent;
            BOOL connected = ConnectNamedPipe(pipe, &ov);
            if (!connected) {
                const DWORD err = GetLastError();
                if (err == ERROR_PIPE_CONNECTED) {
                    connected = TRUE;
                } else if (err == ERROR_IO_PENDING) {
                    HANDLE waits[2] = { ioEvent, stopEvent };
                    const DWORD wr = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
                    if (wr == WAIT_OBJECT_0) {
                        DWORD dummy = 0;
                        connected = GetOverlappedResult(pipe, &ov, &dummy, FALSE);
                    } else {
                        CancelIoEx(pipe, &ov);
                        CloseHandle(pipe);
                        break;
                    }
                }
            }

            if (connected) {
                ServeClient(pipe, ioEvent);
                FlushFileBuffers(pipe);
                DisconnectNamedPipe(pipe);
            }
            CloseHandle(pipe);
        }

        if (sd) LocalFree(sd);
        CloseHandle(ioEvent);
        running.store(false, std::memory_order_release);
    }

    void ServeClient(HANDLE pipe, HANDLE ioEvent) {
        bool handshaked = false;

        while (WaitForSingleObject(stopEvent, 0) != WAIT_OBJECT_0) {
            std::byte hdrBuf[kFrameHeaderBytes]{};
            // Wait indefinitely between requests (wakes on stopEvent or client disconnect)
            // so dragging/pausing slw-ui never drops the IPC connection.
            if (!ReadExactOverlapped(pipe, stopEvent, ioEvent, hdrBuf, kFrameHeaderBytes, INFINITE)) {
                return;
            }
            auto hdrRes = DecodeFrameHeader(hdrBuf);
            if (!hdrRes) {
                return;
            }

            Frame req{};
            req.msgType = hdrRes->msgType;
            req.flags = hdrRes->flags;
            req.payload.resize(hdrRes->length);
            if (hdrRes->length > 0) {
                if (!ReadExactOverlapped(pipe, stopEvent, ioEvent, req.payload.data(), hdrRes->length, 5000)) {
                    return;
                }
            }

            Frame resp{};
            if (!handshaked) {
                if (req.msgType != MsgType::Hello) {
                    resp.msgType = MsgType::Error;
                    resp.flags = kFlagResponse | kFlagError;
                    resp.payload = SerializeError(ErrorPayload{
                        static_cast<uint32_t>(ErrorCode::InvalidFormat),
                        "Protocol handshake (Hello) required first"
                    });
                } else {
                    auto helloRes = DeserializeHello(req.payload);
                    if (!helloRes || helloRes->protocolVersion != kProtocolVersion) {
                        resp.msgType = MsgType::Error;
                        resp.flags = kFlagResponse | kFlagError;
                        resp.payload = SerializeError(ErrorPayload{
                            static_cast<uint32_t>(ErrorCode::UnsupportedFeature),
                            "Unsupported IPC protocol version"
                        });
                    } else {
                        handshaked = true;
                        resp.msgType = MsgType::HelloAck;
                        resp.flags = kFlagResponse;
                        resp.payload = SerializeHelloAck(HelloAckPayload{ kProtocolVersion, daemonVersion });
                    }
                }
            } else if (req.msgType == MsgType::Ping) {
                resp.msgType = MsgType::Pong;
                resp.flags = kFlagResponse;
            } else if (handler) {
                resp = handler(req);
                resp.flags |= kFlagResponse;
            } else {
                resp.msgType = MsgType::Error;
                resp.flags = kFlagResponse | kFlagError;
                resp.payload = SerializeError(ErrorPayload{
                    static_cast<uint32_t>(ErrorCode::Internal),
                    "No IPC request handler registered"
                });
            }

            auto encoded = EncodeFrame(resp.msgType, resp.payload, resp.flags);
            if (!encoded) return;
            if (!WriteExactOverlapped(pipe, stopEvent, ioEvent, encoded->data(), encoded->size())) {
                return;
            }
        }
    }
};

PipeServer::PipeServer() : m_impl(std::make_unique<Impl>()) {}
PipeServer::~PipeServer() { Stop(); }

VoidResult PipeServer::Start(
    RequestHandler handler,
    std::wstring_view pipeName,
    std::string daemonVersion) {
    Stop();
    m_impl->pipeName.assign(pipeName);
    m_impl->daemonVersion = std::move(daemonVersion);
    m_impl->handler = std::move(handler);
    m_impl->stopEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    m_impl->readyEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!m_impl->stopEvent || !m_impl->readyEvent) {
        Stop();
        return MakeError(ErrorCode::HostError, "CreateEventW failed for IPC server");
    }
    m_impl->running.store(true, std::memory_order_release);
    m_impl->thread = std::jthread([this](std::stop_token) { m_impl->RunLoop(); });
    WaitForSingleObject(m_impl->readyEvent, 2000);
    return {};
}

void PipeServer::Stop() {
    if (!m_impl) return;
    if (m_impl->stopEvent) {
        SetEvent(m_impl->stopEvent);
    }
    if (m_impl->thread.joinable()) {
        m_impl->thread.join();
    }
    if (m_impl->stopEvent) {
        CloseHandle(m_impl->stopEvent);
        m_impl->stopEvent = nullptr;
    }
    if (m_impl->readyEvent) {
        CloseHandle(m_impl->readyEvent);
        m_impl->readyEvent = nullptr;
    }
    m_impl->running.store(false, std::memory_order_release);
}

bool PipeServer::IsRunning() const noexcept {
    return m_impl && m_impl->running.load(std::memory_order_acquire);
}

struct PipeClient::Impl {
    HANDLE pipe = INVALID_HANDLE_VALUE;
    std::string daemonVersion;
};

PipeClient::PipeClient() : m_impl(std::make_unique<Impl>()) {}
PipeClient::~PipeClient() { Disconnect(); }

VoidResult PipeClient::Connect(std::wstring_view pipeName, uint32_t timeoutMs) {
    Disconnect();
    std::wstring name(pipeName);

    const ULONGLONG deadline = GetTickCount64() + timeoutMs;
    HANDLE h = INVALID_HANDLE_VALUE;
    for (;;) {
        h = CreateFileW(
            name.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            0,
            nullptr,
            OPEN_EXISTING,
            0,
            nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            break;
        }
        const DWORD err = GetLastError();
        if (err != ERROR_PIPE_BUSY) {
            return MakeError(ErrorCode::IoError, "Unable to connect to IPC pipe (Win32 error {})", err);
        }
        const ULONGLONG now = GetTickCount64();
        if (now >= deadline) {
            return MakeError(ErrorCode::IoError, "Timed out waiting for IPC pipe");
        }
        WaitNamedPipeW(name.c_str(), static_cast<DWORD>(deadline - now));
    }

    m_impl->pipe = h;

    // Protocol version handshake
    const auto helloBytes = SerializeHello(HelloPayload{ kProtocolVersion });
    auto resp = SendRequest(MsgType::Hello, helloBytes);
    if (!resp) {
        Disconnect();
        return std::unexpected(resp.error());
    }
    if (resp->msgType != MsgType::HelloAck) {
        std::string reason = "Handshake rejected";
        if (resp->msgType == MsgType::Error) {
            if (auto err = DeserializeError(resp->payload)) reason = err->message;
        }
        Disconnect();
        return MakeError(ErrorCode::UnsupportedFeature, "IPC handshake failed: {}", reason);
    }
    auto ack = DeserializeHelloAck(resp->payload);
    if (!ack || ack->protocolVersion != kProtocolVersion) {
        Disconnect();
        return MakeError(ErrorCode::UnsupportedFeature, "IPC protocol version mismatch");
    }
    m_impl->daemonVersion = std::move(ack->daemonVersion);
    return {};
}

void PipeClient::Disconnect() {
    if (!m_impl) return;
    if (m_impl->pipe != INVALID_HANDLE_VALUE) {
        CloseHandle(m_impl->pipe);
        m_impl->pipe = INVALID_HANDLE_VALUE;
    }
    m_impl->daemonVersion.clear();
}

bool PipeClient::IsConnected() const noexcept {
    return m_impl && m_impl->pipe != INVALID_HANDLE_VALUE;
}

const std::string& PipeClient::DaemonVersion() const noexcept {
    static const std::string kEmpty;
    return m_impl ? m_impl->daemonVersion : kEmpty;
}

Result<Frame> PipeClient::SendRequest(MsgType type, std::span<const std::byte> payload) {
    if (!IsConnected()) {
        return MakeError(ErrorCode::IoError, "IPC client is not connected");
    }
    auto encoded = EncodeFrame(type, payload, kFlagNone);
    if (!encoded) return std::unexpected(encoded.error());

    if (!WriteExactSync(m_impl->pipe, encoded->data(), encoded->size())) {
        Disconnect();
        return MakeError(ErrorCode::IoError, "Failed to write IPC request frame");
    }

    std::byte hdrBuf[kFrameHeaderBytes]{};
    if (!ReadExactSync(m_impl->pipe, hdrBuf, kFrameHeaderBytes)) {
        Disconnect();
        return MakeError(ErrorCode::IoError, "Failed to read IPC response header");
    }
    auto hdrRes = DecodeFrameHeader(hdrBuf);
    if (!hdrRes) {
        Disconnect();
        return std::unexpected(hdrRes.error());
    }

    Frame resp{};
    resp.msgType = hdrRes->msgType;
    resp.flags = hdrRes->flags;
    resp.payload.resize(hdrRes->length);
    if (hdrRes->length > 0) {
        if (!ReadExactSync(m_impl->pipe, resp.payload.data(), hdrRes->length)) {
            Disconnect();
            return MakeError(ErrorCode::IoError, "Failed to read IPC response payload");
        }
    }
    return resp;
}

} // namespace slw::ipc
