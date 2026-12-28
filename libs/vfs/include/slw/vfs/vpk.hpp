#pragma once

#include "slw/core/error.hpp"
#include "slw/core/hash.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::vfs {

class IPositionalFile;

using TransparentStringHash = slw::util::TransparentStringHash;

struct VpkEntry {
    uint32_t crc32 = 0;
    uint16_t preload_bytes = 0;
    uint16_t archive_index = 0;
    uint32_t entry_offset = 0;
    uint32_t entry_length = 0;
    size_t preload_offset_in_tree = 0;
};

struct VpkReadPlan {
    std::shared_ptr<IPositionalFile> disk_file; // null if payload is fully preloaded or in-memory
    uint64_t disk_offset = 0;
    uint32_t disk_length = 0;
    uint32_t expected_crc32 = 0;
    uint64_t total_size = 0;
    std::span<const std::byte> preload_slice;
    std::span<const std::byte> in_memory_body;
};

class VpkArchive {
public:
    static constexpr uint32_t k_signature = 0x55AA1234u;
    static constexpr uint16_t k_embedded_archive_index = 0x7FFFu;

    // Opens a VPK v1/v2 directory archive from disk (e.g. hl2_misc_dir.vpk or single-file .vpk).
    // Loads only the header and directory tree into RAM; payload is read on demand.
    [[nodiscard]] static Result<std::unique_ptr<VpkArchive>> open(const std::filesystem::path& dir_vpk_path);

    // Parses a VPK v1/v2 directory (and optional embedded data) directly from memory.
    // Intended for unit testing and fuzzing.
    [[nodiscard]] static Result<std::unique_ptr<VpkArchive>> parse_from_memory(std::span<const std::byte> bytes,
                                                                               std::filesystem::path dir_vpk_path = {});

    [[nodiscard]] uint32_t version() const noexcept { return m_version; }
    [[nodiscard]] size_t file_count() const noexcept { return m_entries.size(); }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return m_dir_vpk_path; }

    // Expects an already normalized virtual path (lowercase, '/'-separated).
    [[nodiscard]] bool contains(std::string_view normalized_path) const noexcept;
    [[nodiscard]] Result<VpkReadPlan> plan_read(std::string_view normalized_path) const;
    [[nodiscard]] Result<std::vector<std::byte>> read_file(std::string_view normalized_path) const;

    void for_each_file(const std::function<void(std::string_view)>& callback) const;

private:
    [[nodiscard]] Result<std::shared_ptr<IPositionalFile>> get_or_open_chunk_file(uint16_t archive_index) const;
    [[nodiscard]] VoidResult read_archive_bytes(uint16_t archive_index, uint64_t offset,
                                                std::span<std::byte> destination) const;
    [[nodiscard]] std::filesystem::path resolve_chunk_path(uint16_t archive_index) const;
    [[nodiscard]] VoidResult parse_tree(std::span<const std::byte> tree_bytes);

    uint32_t m_version = 0;
    uint64_t m_embedded_data_offset = 0;
    std::filesystem::path m_dir_vpk_path;
    std::filesystem::path m_chunk_base_path; // e.g. ".../hl2_misc" for "hl2_misc_dir.vpk"
    std::vector<std::byte> m_tree_buffer;    // holds directory tree + inline preload bytes
    std::vector<std::byte> m_in_memory_full; // populated only by parse_from_memory()
    std::unordered_map<std::string, VpkEntry, TransparentStringHash, std::equal_to<>> m_entries;
    // Keep chunk handles open for this mount. Platform IPositionalFile uses lock-free
    // positional reads (FILE_FLAG_OVERLAPPED on Windows, pread on POSIX).
    mutable std::mutex m_streams_mutex;
    mutable std::unordered_map<uint16_t, std::shared_ptr<IPositionalFile>> m_streams;
};

} // namespace slw::vfs
