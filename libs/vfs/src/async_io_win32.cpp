#include "slw/vfs/async_io.hpp"

#include <algorithm>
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
    Win32PositionalFile(HANDLE handle, std::filesystem::path path) noexcept
        : m_handle(handle), m_path(std::move(path)) {}

    ~Win32PositionalFile() noexcept override {
        if (m_handle != INVALID_HANDLE_VALUE) {
            CloseHandle(m_handle);
        }
    }

    VoidResult read_at(uint64_t offset, std::span<std::byte> destination) const override {
        if (destination.empty()) return {};
        if (m_handle == INVALID_HANDLE_VALUE) {
            return make_error(ErrorCode::IoError, "Win32PositionalFile handle is invalid");
        }

        const HANDLE ev = get_thread_local_event();
        if (ev == nullptr) {
            return make_error(ErrorCode::IoError, "Failed to create thread-local OVERLAPPED event");
        }

        size_t bytes_done = 0;
        uint64_t cur_offset = offset;
        while (bytes_done < destination.size()) {
            const DWORD chunk = static_cast<DWORD>(
                std::min<size_t>(destination.size() - bytes_done, static_cast<size_t>(k_max_read_chunk_bytes)));
            ResetEvent(ev);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(cur_offset & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(cur_offset >> 32u);
            ov.hEvent = ev;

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
};

class Win32IocpBackend final : public IAsyncIoBackend {
public:
    std::string_view backend_name() const noexcept override { return "win32-iocp"; }

    Result<std::shared_ptr<IPositionalFile>> open_positional(const std::filesystem::path& path) const override {
        const HANDLE h = open_overlapped_read_handle(path);
        if (h == INVALID_HANDLE_VALUE) {
            return make_error(ErrorCode::IoError, "Failed to open file '{}' (Win32 error {})", path.string(),
                              GetLastError());
        }
        return std::static_pointer_cast<IPositionalFile>(std::make_shared<Win32PositionalFile>(h, path));
    }

    void execute_batch_reads(std::span<const std::filesystem::path> unique_files,
                             std::span<const BatchDiskReadOp> ops, uint32_t max_in_flight,
                             const std::function<void(size_t op_index, VoidResult)>& on_complete) const override {
        if (ops.empty()) return;

        const HANDLE iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (iocp == nullptr) {
            std::vector<std::shared_ptr<IPositionalFile>> fallback_files(unique_files.size());
            std::vector<Error> open_errors(unique_files.size());
            for (size_t i = 0; i < unique_files.size(); ++i) {
                auto r = open_positional(unique_files[i]);
                if (r) {
                    fallback_files[i] = std::move(*r);
                } else {
                    open_errors[i] = std::move(r.error());
                }
            }
            for (size_t i = 0; i < ops.size(); ++i) {
                const auto& op = ops[i];
                if (op.dst.empty()) {
                    on_complete(i, {});
                } else if (op.file_index >= fallback_files.size() || !fallback_files[op.file_index]) {
                    on_complete(i, std::unexpected(op.file_index < open_errors.size()
                                                       ? open_errors[op.file_index]
                                                       : Error{ ErrorCode::IoError, "Invalid file index in batch read" }));
                } else {
                    on_complete(i, fallback_files[op.file_index]->read_at(op.offset, op.dst));
                }
            }
            return;
        }

        struct OpenFile {
            HANDLE handle = INVALID_HANDLE_VALUE;
            bool skip_port_on_success = false;
            DWORD open_error = 0;
        };
        std::vector<OpenFile> files(unique_files.size());
        for (size_t i = 0; i < unique_files.size(); ++i) {
            const HANDLE h = open_overlapped_read_handle(unique_files[i]);
            if (h == INVALID_HANDLE_VALUE) {
                files[i].open_error = GetLastError();
                continue;
            }
            if (CreateIoCompletionPort(h, iocp, static_cast<ULONG_PTR>(i), 0) == nullptr) {
                files[i].open_error = GetLastError();
                CloseHandle(h);
                continue;
            }
            files[i].handle = h;
            files[i].skip_port_on_success =
                SetFileCompletionNotificationModes(h, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS |
                                                          FILE_SKIP_SET_EVENT_ON_HANDLE) != FALSE;
        }

        // OVERLAPPED must remain the first member so lpOverlapped casts cleanly back to Slot*.
        struct Slot {
            OVERLAPPED ov{};
            size_t op_index = 0;
            uint32_t file_index = 0;
            uint64_t cur_offset = 0;
            size_t bytes_done = 0;
        };

        const size_t slot_count =
            std::max<size_t>(1u, std::min<size_t>(std::max<uint32_t>(1u, max_in_flight), ops.size()));
        std::vector<Slot> slots(slot_count);
        std::vector<uint32_t> free_slots;
        free_slots.reserve(slot_count);
        for (size_t i = 0; i < slot_count; ++i) {
            free_slots.push_back(static_cast<uint32_t>(i));
        }

        size_t next_op = 0;
        size_t in_flight = 0;

        auto issue_read = [&](uint32_t slot_idx) {
            Slot& slot = slots[slot_idx];
            const BatchDiskReadOp& op = ops[slot.op_index];
            const OpenFile& f = files[slot.file_index];

            while (true) {
                const DWORD chunk = static_cast<DWORD>(
                    std::min<size_t>(op.dst.size() - slot.bytes_done, static_cast<size_t>(k_max_read_chunk_bytes)));
                slot.ov = OVERLAPPED{};
                slot.ov.Offset = static_cast<DWORD>(slot.cur_offset & 0xFFFFFFFFull);
                slot.ov.OffsetHigh = static_cast<DWORD>(slot.cur_offset >> 32u);

                DWORD sync_bytes = 0;
                const BOOL ok = ReadFile(f.handle, op.dst.data() + slot.bytes_done, chunk, &sync_bytes, &slot.ov);
                if (ok) {
                    if (!f.skip_port_on_success) {
                        ++in_flight;
                        return;
                    }
                    if (sync_bytes == 0u) {
                        const size_t op_i = slot.op_index;
                        free_slots.push_back(slot_idx);
                        on_complete(op_i,
                                    make_error(ErrorCode::OutOfBounds, "Truncated sync IOCP read for '{}' at offset {}",
                                               unique_files[slot.file_index].string(), slot.cur_offset));
                        return;
                    }
                    slot.bytes_done += sync_bytes;
                    slot.cur_offset += sync_bytes;
                    if (slot.bytes_done >= op.dst.size()) {
                        const size_t op_i = slot.op_index;
                        free_slots.push_back(slot_idx);
                        on_complete(op_i, {});
                        return;
                    }
                    continue;
                }

                const DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    ++in_flight;
                    return;
                }
                const size_t op_i = slot.op_index;
                const uint64_t err_off = slot.cur_offset;
                const uint32_t fi = slot.file_index;
                free_slots.push_back(slot_idx);
                if (err == ERROR_HANDLE_EOF) {
                    on_complete(op_i, make_error(ErrorCode::OutOfBounds, "Unexpected EOF reading '{}' at offset {}",
                                                 unique_files[fi].string(), err_off));
                } else {
                    on_complete(op_i, make_error(ErrorCode::IoError, "ReadFile (IOCP) failed for '{}' (Win32 error {})",
                                                 unique_files[fi].string(), err));
                }
                return;
            }
        };

        constexpr ULONG k_max_dequeue_batch = 32u;
        OVERLAPPED_ENTRY entries[k_max_dequeue_batch];

        while (next_op < ops.size() || in_flight > 0u) {
            while (next_op < ops.size() && !free_slots.empty()) {
                const size_t op_i = next_op++;
                const BatchDiskReadOp& op = ops[op_i];
                if (op.dst.empty()) {
                    on_complete(op_i, {});
                    continue;
                }
                if (op.file_index >= files.size() || files[op.file_index].handle == INVALID_HANDLE_VALUE) {
                    const DWORD open_err = (op.file_index < files.size()) ? files[op.file_index].open_error : 0u;
                    const std::string path_str =
                        (op.file_index < unique_files.size()) ? unique_files[op.file_index].string() : "<invalid>";
                    on_complete(op_i, make_error(ErrorCode::IoError, "Failed to open '{}' for IOCP read (Win32 error {})",
                                                 path_str, open_err));
                    continue;
                }

                const uint32_t slot_idx = free_slots.back();
                free_slots.pop_back();
                Slot& slot = slots[slot_idx];
                slot.op_index = op_i;
                slot.file_index = op.file_index;
                slot.cur_offset = op.offset;
                slot.bytes_done = 0;
                issue_read(slot_idx);
            }

            if (in_flight == 0u) continue;

            ULONG removed = 0;
            const BOOL got = GetQueuedCompletionStatusEx(iocp, entries, k_max_dequeue_batch, &removed, INFINITE, FALSE);
            if (!got) {
                const DWORD err = GetLastError();
                for (const auto& f : files) {
                    if (f.handle != INVALID_HANDLE_VALUE) CancelIoEx(f.handle, nullptr);
                }
                while (in_flight > 0u) {
                    ULONG drain = 0;
                    if (!GetQueuedCompletionStatusEx(iocp, entries, k_max_dequeue_batch, &drain, 5000u, FALSE) ||
                        drain == 0u) {
                        break;
                    }
                    for (ULONG k = 0; k < drain; ++k) {
                        if (entries[k].lpOverlapped == nullptr) continue;
                        auto* slot = reinterpret_cast<Slot*>(entries[k].lpOverlapped);
                        --in_flight;
                        on_complete(slot->op_index,
                                    make_error(ErrorCode::IoError, "IOCP wait aborted (Win32 error {})", err));
                    }
                }
                break;
            }

            for (ULONG k = 0; k < removed; ++k) {
                if (entries[k].lpOverlapped == nullptr) continue;
                auto* slot = reinterpret_cast<Slot*>(entries[k].lpOverlapped);
                const uint32_t slot_idx = static_cast<uint32_t>(slot - slots.data());
                --in_flight;

                const OpenFile& f = files[slot->file_index];
                DWORD transferred = 0;
                const BOOL res_ok = GetOverlappedResult(f.handle, &slot->ov, &transferred, FALSE);
                if (!res_ok) {
                    const DWORD ov_err = GetLastError();
                    const size_t op_i = slot->op_index;
                    const uint64_t err_off = slot->cur_offset;
                    const uint32_t fi = slot->file_index;
                    free_slots.push_back(slot_idx);
                    if (ov_err == ERROR_HANDLE_EOF) {
                        on_complete(op_i, make_error(ErrorCode::OutOfBounds, "Unexpected EOF reading '{}' at offset {}",
                                                     unique_files[fi].string(), err_off));
                    } else {
                        on_complete(op_i,
                                    make_error(ErrorCode::IoError, "IOCP ReadFile failed for '{}' (Win32 error {})",
                                               unique_files[fi].string(), ov_err));
                    }
                    continue;
                }

                if (transferred == 0u) {
                    const size_t op_i = slot->op_index;
                    const uint64_t err_off = slot->cur_offset;
                    const uint32_t fi = slot->file_index;
                    free_slots.push_back(slot_idx);
                    on_complete(op_i, make_error(ErrorCode::OutOfBounds, "Truncated IOCP read for '{}' at offset {}",
                                                 unique_files[fi].string(), err_off));
                    continue;
                }

                slot->bytes_done += transferred;
                slot->cur_offset += transferred;
                const BatchDiskReadOp& op = ops[slot->op_index];
                if (slot->bytes_done < op.dst.size()) {
                    issue_read(slot_idx);
                } else {
                    const size_t op_i = slot->op_index;
                    free_slots.push_back(slot_idx);
                    on_complete(op_i, {});
                }
            }
        }

        for (const auto& f : files) {
            if (f.handle != INVALID_HANDLE_VALUE) {
                CloseHandle(f.handle);
            }
        }
        CloseHandle(iocp);
    }
};

} // namespace

const IAsyncIoBackend& default_async_io_backend() noexcept {
    static const Win32IocpBackend k_backend{};
    return k_backend;
}

} // namespace slw::vfs
