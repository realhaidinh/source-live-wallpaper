#include "slw/vfs/async_io.hpp"

#include <fstream>
#include <mutex>
#include <vector>

namespace slw::vfs {

namespace {

class PortablePositionalFile final : public IPositionalFile {
public:
    PortablePositionalFile(std::ifstream file, std::filesystem::path path)
        : m_file(std::move(file)), m_path(std::move(path)) {}

    VoidResult read_at(uint64_t offset, std::span<std::byte> destination) const override {
        if (destination.empty()) return {};
        std::scoped_lock lock(m_mutex);
        m_file.clear();
        m_file.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        m_file.read(reinterpret_cast<char*>(destination.data()), static_cast<std::streamsize>(destination.size()));
        if (!m_file || static_cast<size_t>(m_file.gcount()) != destination.size()) {
            return make_error(ErrorCode::OutOfBounds, "Truncated read for '{}' at offset {} ({} bytes)",
                              m_path.string(), offset, destination.size());
        }
        return {};
    }

private:
    mutable std::ifstream m_file;
    std::filesystem::path m_path;
    mutable std::mutex m_mutex;
};

class PortableFstreamBackend final : public IAsyncIoBackend {
public:
    std::string_view backend_name() const noexcept override { return "portable-fstream"; }

    Result<std::shared_ptr<IPositionalFile>> open_positional(const std::filesystem::path& path) const override {
        std::ifstream file(path, std::ios::in | std::ios::binary);
        if (!file.is_open()) {
            return make_error(ErrorCode::IoError, "Failed to open file '{}'", path.string());
        }
        return std::static_pointer_cast<IPositionalFile>(
            std::make_shared<PortablePositionalFile>(std::move(file), path));
    }

    void execute_batch_reads(std::span<const std::shared_ptr<IPositionalFile>> files,
                             std::span<const BatchDiskReadOp> ops, uint32_t /*max_in_flight*/,
                             const std::function<void(size_t op_index, VoidResult)>& on_complete) const override {
        for (size_t i = 0; i < ops.size(); ++i) {
            const auto& op = ops[i];
            if (op.dst.empty()) {
                on_complete(i, {});
            } else if (op.file_index >= files.size() || !files[op.file_index]) {
                on_complete(i, make_error(ErrorCode::IoError, "Invalid file handle in batch read"));
            } else {
                on_complete(i, files[op.file_index]->read_at(op.offset, op.dst));
            }
        }
    }
};

} // namespace

const IAsyncIoBackend& default_async_io_backend() noexcept {
    static const PortableFstreamBackend k_backend{};
    return k_backend;
}

} // namespace slw::vfs
