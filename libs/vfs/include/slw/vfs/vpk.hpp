#pragma once

#include "slw/core/error.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace slw::vfs {

struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct VpkEntry {
    uint32_t crc32 = 0;
    uint16_t preloadBytes = 0;
    uint16_t archiveIndex = 0;
    uint32_t entryOffset = 0;
    uint32_t entryLength = 0;
    size_t preloadOffsetInTree = 0;
};

class VpkArchive {
public:
    static constexpr uint32_t kSignature = 0x55AA1234u;
    static constexpr uint16_t kEmbeddedArchiveIndex = 0x7FFFu;

    // Opens a VPK v1/v2 directory archive from disk (e.g. hl2_misc_dir.vpk or single-file .vpk).
    // Loads only the header and directory tree into RAM; payload is read on demand.
    [[nodiscard]] static Result<std::unique_ptr<VpkArchive>> Open(const std::filesystem::path& dirVpkPath);

    // Parses a VPK v1/v2 directory (and optional embedded data) directly from memory.
    // Intended for unit testing and fuzzing.
    [[nodiscard]] static Result<std::unique_ptr<VpkArchive>> ParseFromMemory(
        std::span<const std::byte> bytes,
        std::filesystem::path dirVpkPath = {});

    [[nodiscard]] uint32_t Version() const noexcept { return m_version; }
    [[nodiscard]] size_t FileCount() const noexcept { return m_entries.size(); }
    [[nodiscard]] const std::filesystem::path& Path() const noexcept { return m_dirVpkPath; }

    // Expects an already normalized virtual path (lowercase, '/'-separated).
    [[nodiscard]] bool Contains(std::string_view normalizedPath) const noexcept;
    [[nodiscard]] Result<std::vector<std::byte>> ReadFile(std::string_view normalizedPath) const;

    void ForEachFile(const std::function<void(std::string_view)>& callback) const;

private:
    [[nodiscard]] std::filesystem::path ResolveChunkPath(uint16_t archiveIndex) const;
    [[nodiscard]] VoidResult ParseTree(std::span<const std::byte> treeBytes);

    uint32_t m_version = 0;
    uint64_t m_embeddedDataOffset = 0;
    std::filesystem::path m_dirVpkPath;
    std::filesystem::path m_chunkBasePath; // e.g. ".../hl2_misc" for "hl2_misc_dir.vpk"
    std::vector<std::byte> m_treeBuffer;   // holds directory tree + inline preload bytes
    std::vector<std::byte> m_inMemoryFull; // populated only by ParseFromMemory()
    std::unordered_map<std::string, VpkEntry, TransparentStringHash, std::equal_to<>> m_entries;
};

} // namespace slw::vfs
