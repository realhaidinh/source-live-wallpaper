#pragma once

#include "slw/core/error.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>

namespace slw {
class ThreadPool;
}

namespace slw::vfs {

// Thread-safe positional read-only file handle interface.
// Implementations must allow concurrent read_at() calls from multiple threads on the same instance.
class IPositionalFile {
public:
    virtual ~IPositionalFile() = default;

    IPositionalFile(const IPositionalFile&) = delete;
    IPositionalFile& operator=(const IPositionalFile&) = delete;

    [[nodiscard]] virtual VoidResult read_at(uint64_t offset, std::span<std::byte> destination) const = 0;

protected:
    IPositionalFile() = default;
};

// Describes one positional disk read into a caller-owned destination buffer.
struct BatchDiskReadOp {
    uint32_t file_index = 0;  // index into unique_files
    uint64_t offset = 0;      // byte offset within the file
    std::span<std::byte> dst; // destination buffer (must stay alive until execute_batch_reads returns)
};

// Cross-platform async/positional file I/O backend interface.
// Platform implementations (Win32 IOCP, POSIX pread, portable fstream) live in separate TUs selected by CMake.
class IAsyncIoBackend {
public:
    virtual ~IAsyncIoBackend() = default;

    IAsyncIoBackend(const IAsyncIoBackend&) = delete;
    IAsyncIoBackend& operator=(const IAsyncIoBackend&) = delete;

    [[nodiscard]] virtual std::string_view backend_name() const noexcept = 0;

    [[nodiscard]] virtual Result<std::shared_ptr<IPositionalFile>>
    open_positional(const std::filesystem::path& path) const = 0;

    // Executes a batch of positional disk reads concurrently using already-opened IPositionalFile handles.
    // prepare_dst(op_index) is called immediately before issuing each read (on a worker thread when pool != nullptr)
    // and returns the destination slice to fill; returning an empty span skips the read and completes immediately.
    // on_complete(op_index, result) is invoked as each read finishes (concurrently on ThreadPool workers when
    // pool != nullptr, or on the calling thread when pool == nullptr).
    // All reads are guaranteed complete (or failed) before this method returns.
    virtual void execute_batch_reads(std::span<const std::shared_ptr<IPositionalFile>> files,
                                     std::span<const BatchDiskReadOp> ops, uint32_t max_in_flight,
                                     const std::function<std::span<std::byte>(size_t op_index)>& prepare_dst,
                                     const std::function<void(size_t op_index, VoidResult)>& on_complete,
                                     ThreadPool* pool = nullptr) const = 0;

protected:
    IAsyncIoBackend() = default;
};

// Returns the process-wide default platform async I/O backend ("win32-iocp", "posix-pread", or "portable-fstream").
[[nodiscard]] const IAsyncIoBackend& default_async_io_backend() noexcept;

} // namespace slw::vfs
