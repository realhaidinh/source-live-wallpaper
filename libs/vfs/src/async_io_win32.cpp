#include "slw/vfs/async_io.hpp"
#include "slw/core/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace slw::vfs {

namespace {

constexpr uint32_t k_max_read_chunk_bytes = 0x40000000u; // 1 GiB per ReadFile call
constexpr ULONG_PTR k_iocp_shutdown_key = ~static_cast<ULONG_PTR>(0);

struct ThreadLocalEvent {
    HANDLE handle = nullptr;

    ThreadLocalEvent() noexcept { handle = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
    ~ThreadLocalEvent() noexcept {
        if (handle != nullptr) {
            CloseHandle(handle);
        }
    }

    ThreadLocalEvent(const ThreadLocalEvent&) = delete;
    ThreadLocalEvent& operator=(const ThreadLocalEvent&) = delete;
};

HANDLE get_thread_local_event() noexcept {
    thread_local ThreadLocalEvent tls_event;
    return tls_event.handle;
}

HANDLE open_overlapped_read_handle(const std::filesystem::path& path) noexcept {
    return CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
}

class Win32PositionalFile final : public IPositionalFile {
public:
    Win32PositionalFile(HANDLE handle, std::filesystem::path path, bool bound_to_iocp,
                        bool skip_port_on_success) noexcept
        : m_handle(handle), m_path(std::move(path)), m_bound_to_iocp(bound_to_iocp),
          m_skip_port_on_success(skip_port_on_success) {}

    ~Win32PositionalFile() noexcept override {
        if (m_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(m_handle);
        }
    }

    [[nodiscard]] HANDLE raw_handle() const noexcept { return m_handle; }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return m_path; }
    [[nodiscard]] bool is_bound_to_iocp() const noexcept { return m_bound_to_iocp; }
    [[nodiscard]] bool skips_port_on_success() const noexcept { return m_skip_port_on_success; }

    VoidResult read_at(uint64_t offset, std::span<std::byte> destination) const override {
        if (destination.empty()) return {};
        if (m_handle == INVALID_HANDLE_VALUE) {
            return make_error(ErrorCode::IoError, "Win32PositionalFile handle is invalid");
        }

        const HANDLE ev = get_thread_local_event();
        if (ev == nullptr) {
            return make_error(ErrorCode::IoError, "Failed to create thread-local OVERLAPPED event");
        }
        // Setting bit 0 of OVERLAPPED.hEvent prevents Win32 from posting a completion packet
        // to the associated IOCP, keeping single positional reads 100% lock-free and isolated.
        const HANDLE masked_event =
            m_bound_to_iocp ? reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(ev) | 1ull) : ev;

        size_t bytes_done = 0;
        uint64_t cur_offset = offset;
        while (bytes_done < destination.size()) {
            const DWORD chunk = static_cast<DWORD>(
                std::min<size_t>(destination.size() - bytes_done, static_cast<size_t>(k_max_read_chunk_bytes)));
            ResetEvent(ev);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(cur_offset & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(cur_offset >> 32u);
            ov.hEvent = masked_event;

            DWORD transferred = 0;
            const BOOL ok = ReadFile(m_handle, destination.data() + bytes_done, chunk, &transferred, &ov);
            if (!ok) {
                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    if (!GetOverlappedResult(m_handle, &ov, &transferred, TRUE)) {
                        const DWORD ov_err = GetLastError();
                        if (ov_err == ERROR_HANDLE_EOF) {
                            return make_error(ErrorCode::OutOfBounds, "Unexpected EOF reading '{}' at offset {}",
                                              m_path.string(), cur_offset);
                        }
                        return make_error(ErrorCode::IoError, "GetOverlappedResult failed for '{}' (Win32 error {})",
                                          m_path.string(), ov_err);
                    }
                } else if (err == ERROR_HANDLE_EOF) {
                    return make_error(ErrorCode::OutOfBounds, "Unexpected EOF reading '{}' at offset {}",
                                      m_path.string(), cur_offset);
                } else {
                    return make_error(ErrorCode::IoError, "ReadFile failed for '{}' (Win32 error {})", m_path.string(),
                                      err);
                }
            }

            if (transferred == 0u) {
                return make_error(ErrorCode::OutOfBounds, "Truncated read for '{}' at offset {} ({} of {} bytes)",
                                  m_path.string(), cur_offset, bytes_done, destination.size());
            }
            bytes_done += transferred;
            cur_offset += transferred;
        }

        return {};
    }

private:
    HANDLE m_handle = INVALID_HANDLE_VALUE;
    std::filesystem::path m_path;
    bool m_bound_to_iocp = false;
    bool m_skip_port_on_success = false;
};

class Win32IocpBackend final : public IAsyncIoBackend {
public:
    // NumberOfConcurrentThreads = 0 allows all ThreadPool workers to submit and dequeue concurrently.
    Win32IocpBackend() noexcept { m_iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 0); }

    ~Win32IocpBackend() noexcept override {
        if (m_iocp != nullptr) {
            CloseHandle(m_iocp);
        }
    }

    std::string_view backend_name() const noexcept override { return "win32-iocp"; }

    Result<std::shared_ptr<IPositionalFile>> open_positional(const std::filesystem::path& path) const override {
        const HANDLE h = open_overlapped_read_handle(path);
        if (h == INVALID_HANDLE_VALUE) {
            return make_error(ErrorCode::IoError, "Failed to open file '{}' (Win32 error {})", path.string(),
                              GetLastError());
        }
        bool bound = false;
        bool skip_on_success = false;
        if (m_iocp != nullptr) {
            if (CreateIoCompletionPort(h, m_iocp, 0, 0) != nullptr) {
                bound = true;
                skip_on_success =
                    SetFileCompletionNotificationModes(h, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS |
                                                              FILE_SKIP_SET_EVENT_ON_HANDLE) != FALSE;
            }
        }
        return std::static_pointer_cast<IPositionalFile>(
            std::make_shared<Win32PositionalFile>(h, path, bound, skip_on_success));
    }

    void execute_batch_reads(std::span<const std::shared_ptr<IPositionalFile>> files,
                             std::span<const BatchDiskReadOp> ops, uint32_t max_in_flight,
                             const std::function<std::span<std::byte>(size_t op_index)>& prepare_dst,
                             const std::function<void(size_t op_index, VoidResult)>& on_complete,
                             ThreadPool* pool) const override {
        if (ops.empty()) return;

        // Fallback if IOCP creation failed.
        if (m_iocp == nullptr) {
            auto run_one = [&](size_t i) {
                const auto& op = ops[i];
                const auto dst = prepare_dst ? prepare_dst(i) : op.dst;
                if (dst.empty()) {
                    on_complete(i, {});
                } else if (op.file_index >= files.size() || !files[op.file_index]) {
                    on_complete(i, make_error(ErrorCode::IoError, "Invalid file handle in batch read"));
                } else {
                    on_complete(i, files[op.file_index]->read_at(op.offset, dst));
                }
            };
            if (pool != nullptr) {
                pool->parallel_for(static_cast<uint32_t>(ops.size()), 1u, JobPriority::Background,
                                   [&](uint32_t begin, uint32_t end) {
                                       for (uint32_t i = begin; i < end; ++i) run_one(i);
                                   });
            } else {
                for (size_t i = 0; i < ops.size(); ++i) run_one(i);
            }
            return;
        }

        // Isolate concurrent batch callers on the shared IOCP while all ThreadPool workers
        // inside a batch execute lock-free in parallel.
        std::scoped_lock iocp_lock(m_iocp_mutex);

        // OVERLAPPED must remain the first member so lpOverlapped casts cleanly back to Slot*.
        // Dedicated 1:1 Slot per op eliminates slot-pool locking and guarantees OVERLAPPED stability.
        struct Slot {
            OVERLAPPED ov{};
            size_t op_index = 0;
            uint32_t file_index = 0;
            uint64_t cur_offset = 0;
            size_t bytes_done = 0;
            std::span<std::byte> dst;
        };

        std::vector<Slot> slots(ops.size());
        const size_t qd_limit = std::max<size_t>(1u, static_cast<size_t>(max_in_flight));
        const uint32_t worker_count =
            (pool != nullptr)
                ? std::max<uint32_t>(1u, std::min<uint32_t>(pool->worker_count(), static_cast<uint32_t>(ops.size())))
                : 1u;

        std::atomic<size_t> next_op{ 0 };
        std::atomic<size_t> pending_iocp{ 0 };
        std::atomic<size_t> remaining_ops{ ops.size() };

        auto signal_all_done = [&]() {
            if (worker_count > 1u) {
                for (uint32_t w = 0; w < worker_count; ++w) {
                    PostQueuedCompletionStatus(m_iocp, 0, k_iocp_shutdown_key, nullptr);
                }
            }
        };

        auto finish_op = [&](size_t op_i, VoidResult res) {
            on_complete(op_i, std::move(res));
            if (remaining_ops.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                signal_all_done();
            }
        };

        auto issue_read = [&](size_t op_i) {
            Slot& slot = slots[op_i];
            const auto* wf = static_cast<const Win32PositionalFile*>(files[slot.file_index].get());
            const HANDLE handle = wf->raw_handle();
            const bool skip_on_success = wf->skips_port_on_success();

            while (true) {
                const DWORD chunk = static_cast<DWORD>(
                    std::min<size_t>(slot.dst.size() - slot.bytes_done, static_cast<size_t>(k_max_read_chunk_bytes)));
                slot.ov = OVERLAPPED{};
                slot.ov.Offset = static_cast<DWORD>(slot.cur_offset & 0xFFFFFFFFull);
                slot.ov.OffsetHigh = static_cast<DWORD>(slot.cur_offset >> 32u);

                // Increment pending_iocp BEFORE ReadFile so another worker dequeuing an immediate
                // async completion can never underflow pending_iocp.
                pending_iocp.fetch_add(1u, std::memory_order_acq_rel);

                DWORD sync_bytes = 0;
                const BOOL ok = ReadFile(handle, slot.dst.data() + slot.bytes_done, chunk, &sync_bytes, &slot.ov);
                if (ok) {
                    if (!skip_on_success) {
                        // Completion packet will be delivered to m_iocp; do not touch slot again here.
                        return;
                    }
                    // Completed synchronously from OS page cache without queueing to IOCP.
                    pending_iocp.fetch_sub(1u, std::memory_order_acq_rel);
                    if (sync_bytes == 0u) {
                        finish_op(op_i,
                                  make_error(ErrorCode::OutOfBounds, "Truncated sync IOCP read for '{}' at offset {}",
                                             wf->path().string(), slot.cur_offset));
                        return;
                    }
                    slot.bytes_done += sync_bytes;
                    slot.cur_offset += sync_bytes;
                    if (slot.bytes_done >= slot.dst.size()) {
                        finish_op(op_i, {});
                        return;
                    }
                    continue;
                }

                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    // Async read in flight on m_iocp; do not touch slot again here.
                    return;
                }

                // Immediate error (no IOCP packet will arrive).
                pending_iocp.fetch_sub(1u, std::memory_order_acq_rel);
                if (err == ERROR_HANDLE_EOF) {
                    finish_op(op_i, make_error(ErrorCode::OutOfBounds, "Unexpected EOF reading '{}' at offset {}",
                                               wf->path().string(), slot.cur_offset));
                } else {
                    finish_op(op_i, make_error(ErrorCode::IoError, "ReadFile (IOCP) failed for '{}' (Win32 error {})",
                                               wf->path().string(), err));
                }
                return;
            }
        };

        auto worker_loop = [&]() {
            constexpr ULONG k_dequeue_batch = 8u;
            OVERLAPPED_ENTRY entries[k_dequeue_batch];

            while (remaining_ops.load(std::memory_order_acquire) > 0u) {
                // Submit new reads while under the queue-depth cap. Warm cache hits complete inline
                // on this worker thread without ever touching m_iocp.
                if (pending_iocp.load(std::memory_order_relaxed) < qd_limit) {
                    const size_t op_i = next_op.fetch_add(1u, std::memory_order_relaxed);
                    if (op_i < ops.size()) {
                        const BatchDiskReadOp& op = ops[op_i];
                        const auto dst = prepare_dst ? prepare_dst(op_i) : op.dst;
                        if (dst.empty()) {
                            finish_op(op_i, {});
                            continue;
                        }
                        if (op.file_index >= files.size() || !files[op.file_index]) {
                            finish_op(op_i, make_error(ErrorCode::IoError, "Missing file handle in IOCP batch read"));
                            continue;
                        }
                        const auto* wf = static_cast<const Win32PositionalFile*>(files[op.file_index].get());
                        if (!wf->is_bound_to_iocp()) {
                            finish_op(op_i, wf->read_at(op.offset, dst));
                            continue;
                        }

                        Slot& slot = slots[op_i];
                        slot.op_index = op_i;
                        slot.file_index = op.file_index;
                        slot.cur_offset = op.offset;
                        slot.bytes_done = 0;
                        slot.dst = dst;
                        issue_read(op_i);
                        continue;
                    }
                }

                if (remaining_ops.load(std::memory_order_acquire) == 0u) {
                    break;
                }

                // Wait for async disk completions (or shutdown sentinel when all ops finish).
                ULONG removed = 0;
                const BOOL got = GetQueuedCompletionStatusEx(m_iocp, entries, k_dequeue_batch, &removed, INFINITE, FALSE);
                if (!got) {
                    break;
                }

                bool saw_shutdown = false;
                for (ULONG k = 0; k < removed; ++k) {
                    if (entries[k].lpCompletionKey == k_iocp_shutdown_key || entries[k].lpOverlapped == nullptr) {
                        saw_shutdown = true;
                        continue;
                    }
                    auto* slot = reinterpret_cast<Slot*>(entries[k].lpOverlapped);
                    pending_iocp.fetch_sub(1u, std::memory_order_acq_rel);

                    const auto* wf = static_cast<const Win32PositionalFile*>(files[slot->file_index].get());
                    DWORD transferred = 0;
                    const BOOL res_ok = GetOverlappedResult(wf->raw_handle(), &slot->ov, &transferred, FALSE);
                    if (!res_ok) {
                        const DWORD ov_err = GetLastError();
                        if (ov_err == ERROR_HANDLE_EOF) {
                            finish_op(slot->op_index,
                                      make_error(ErrorCode::OutOfBounds, "Unexpected EOF reading '{}' at offset {}",
                                                 wf->path().string(), slot->cur_offset));
                        } else {
                            finish_op(slot->op_index,
                                      make_error(ErrorCode::IoError, "IOCP ReadFile failed for '{}' (Win32 error {})",
                                                 wf->path().string(), ov_err));
                        }
                        continue;
                    }

                    if (transferred == 0u) {
                        finish_op(slot->op_index,
                                  make_error(ErrorCode::OutOfBounds, "Truncated IOCP read for '{}' at offset {}",
                                             wf->path().string(), slot->cur_offset));
                        continue;
                    }

                    slot->bytes_done += transferred;
                    slot->cur_offset += transferred;
                    if (slot->bytes_done < slot->dst.size()) {
                        issue_read(slot->op_index);
                    } else {
                        finish_op(slot->op_index, {});
                    }
                }
                if (saw_shutdown && remaining_ops.load(std::memory_order_acquire) == 0u) {
                    break;
                }
            }
        };

        if (pool != nullptr && worker_count > 1u) {
            pool->parallel_for(worker_count, 1u, JobPriority::Background,
                               [&](uint32_t, uint32_t) { worker_loop(); });
        } else {
            worker_loop();
        }

        // Drain any unread shutdown sentinel packets before releasing m_iocp_mutex.
        OVERLAPPED_ENTRY drain_buf[32];
        for (;;) {
            ULONG drained = 0;
            if (!GetQueuedCompletionStatusEx(m_iocp, drain_buf, 32u, &drained, 0u, FALSE) || drained == 0u) {
                break;
            }
        }
    }

private:
    HANDLE m_iocp = nullptr;
    mutable std::mutex m_iocp_mutex;
};

} // namespace

const IAsyncIoBackend& default_async_io_backend() noexcept {
    static const Win32IocpBackend k_backend{};
    return k_backend;
}

} // namespace slw::vfs
