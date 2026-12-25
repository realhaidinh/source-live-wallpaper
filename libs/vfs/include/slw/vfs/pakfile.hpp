#pragma once

#include "slw/core/error.hpp"
#include "slw/core/hash.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::vfs {

// Reads embedded BSP Lump 40 ZIP pakfiles.
// Supports Stored (0), Deflate (8) via miniz, and LZMA (Method 14) via liblzma.
class PakfileArchive {
public:
    PakfileArchive();
    ~PakfileArchive();

    PakfileArchive(const PakfileArchive&) = delete;
    PakfileArchive& operator=(const PakfileArchive&) = delete;

    // Takes ownership of raw ZIP bytes (e.g. extracted from BSP Lump 40).
    [[nodiscard]] static Result<std::unique_ptr<PakfileArchive>> open_from_memory(std::vector<std::byte> zip_bytes);

    // Non-owning view over external buffer (caller must keep buffer alive; ideal for fuzzing).
    [[nodiscard]] static Result<std::unique_ptr<PakfileArchive>> open_non_owning(std::span<const std::byte> zip_bytes);

    [[nodiscard]] size_t file_count() const noexcept { return m_entries.size(); }
    [[nodiscard]] bool contains(std::string_view normalized_path) const noexcept;
    [[nodiscard]] Result<std::vector<std::byte>> read_file(std::string_view normalized_path) const;

    void for_each_file(const std::function<void(std::string_view)>& callback) const;

private:
    struct EntryMeta {
        uint32_t zip_index = 0;
        uint16_t method = 0;
        uint32_t crc32 = 0;
        uint64_t comp_size = 0;
        uint64_t uncomp_size = 0;
        uint64_t local_header_offset = 0;
    };

    struct ZipState;

    [[nodiscard]] VoidResult init_from_span(std::span<const std::byte> view);
    [[nodiscard]] Result<std::vector<std::byte>> read_method14(std::string_view normalized_path,
                                                               const EntryMeta& meta) const;

    std::vector<std::byte> m_owned_bytes;
    std::span<const std::byte> m_view;
    std::unique_ptr<ZipState> m_zip;
    mutable std::mutex m_zip_mutex;
    std::unordered_map<std::string, EntryMeta, slw::util::TransparentStringHash, std::equal_to<>> m_entries;
};

} // namespace slw::vfs
