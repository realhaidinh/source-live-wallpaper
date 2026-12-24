#pragma once

#include "slw/core/error.hpp"
#include "slw/vfs/vpk.hpp" // TransparentStringHash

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
    [[nodiscard]] static Result<std::unique_ptr<PakfileArchive>> OpenFromMemory(std::vector<std::byte> zipBytes);

    // Non-owning view over external buffer (caller must keep buffer alive; ideal for fuzzing).
    [[nodiscard]] static Result<std::unique_ptr<PakfileArchive>> OpenNonOwning(std::span<const std::byte> zipBytes);

    [[nodiscard]] size_t FileCount() const noexcept { return m_entries.size(); }
    [[nodiscard]] bool Contains(std::string_view normalizedPath) const noexcept;
    [[nodiscard]] Result<std::vector<std::byte>> ReadFile(std::string_view normalizedPath) const;

    void ForEachFile(const std::function<void(std::string_view)>& callback) const;

private:
    struct EntryMeta {
        uint32_t zipIndex = 0;
        uint16_t method = 0;
        uint32_t crc32 = 0;
        uint64_t compSize = 0;
        uint64_t uncompSize = 0;
        uint64_t localHeaderOffset = 0;
    };

    struct ZipState;

    [[nodiscard]] VoidResult InitFromSpan(std::span<const std::byte> view);
    [[nodiscard]] Result<std::vector<std::byte>> ReadMethod14(
        std::string_view normalizedPath,
        const EntryMeta& meta) const;

    std::vector<std::byte> m_ownedBytes;
    std::span<const std::byte> m_view;
    std::unique_ptr<ZipState> m_zip;
    mutable std::mutex m_zipMutex;
    std::unordered_map<std::string, EntryMeta, TransparentStringHash, std::equal_to<>> m_entries;
};

} // namespace slw::vfs
