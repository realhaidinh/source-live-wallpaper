#include "slw/vfs/async_io.hpp"
#include "slw/core/thread_pool.hpp"

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

namespace slw::vfs {

namespace {

class PosixPositionalFile final : public IPositionalFile {
public:
    PosixPositionalFile(int fd, std::filesystem::path path) noexcept : m_fd(fd), m_path(std::move(path)) {}

    ~PosixPositionalFile() noexcept override {
        if (m_fd >= 0) {
            ::close(m_fd);
        }
    }

    VoidResult read_at(uint64_t offset, std::span<std::byte> destination) const override {
        if (destination.empty()) return {};
        if (m_fd < 0) {
            return make_error(ErrorCode::IoError, "PosixPositionalFile descriptor is invalid");
        }

        size_t bytes_done = 0;
        uint64_t cur_offset = offset;
        while (bytes_done < destination.size()) {
            const ssize_t n = ::pread(m_fd, destination.data() + bytes_done, destination.size() - bytes_done,
                                      static_cast<off_t>(cur_offset));
            if (n < 0) {
                if (errno == EINTR) continue;
                return make_error(ErrorCode::IoError, "pread failed for '{}' (errno {})", m_path.string(), errno);
            }
            if (n == 0) {
                return make_error(ErrorCode::OutOfBounds, "Unexpected EOF reading '{}' at offset {}", m_path.string(),
                                  cur_offset);
            }
            bytes_done += static_cast<size_t>(n);
            cur_offset += static_cast<uint64_t>(n);
        }
        return {};
    }

private:
    int m_fd = -1;
    std::filesystem::path m_path;
};

class PosixPreadBackend final : public IAsyncIoBackend {
public:
    std::string_view backend_name() const noexcept override { return "posix-pread"; }

    Result<std::shared_ptr<IPositionalFile>> open_positional(const std::filesystem::path& path) const override {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return make_error(ErrorCode::IoError, "Failed to open file '{}' (errno {})", path.string(), errno);
        }
        return std::static_pointer_cast<IPositionalFile>(std::make_shared<PosixPositionalFile>(fd, path));
    }

    void execute_batch_reads(std::span<const std::shared_ptr<IPositionalFile>> files,
                             std::span<const BatchDiskReadOp> ops, uint32_t /*max_in_flight*/,
                             const std::function<std::span<std::byte>(size_t op_index)>& prepare_dst,
                             const std::function<void(size_t op_index, VoidResult)>& on_complete,
                             ThreadPool* pool) const override {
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
    }
};

} // namespace

const IAsyncIoBackend& default_async_io_backend() noexcept {
    static const PosixPreadBackend k_backend{};
    return k_backend;
}

} // namespace slw::vfs
