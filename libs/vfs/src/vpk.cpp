#include "slw/vfs/vpk.hpp"
#include "slw/vfs/vfs.hpp"

#include <miniz.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>

namespace slw::vfs {

namespace {

constexpr size_t kVpkHeaderV1Size = 12;
constexpr size_t kVpkHeaderV2Size = 28;
constexpr size_t kVpkEntryMetaSize = 18; // u32 crc + u16 preload + u16 archIdx + u32 ofs + u32 len + u16 term
constexpr size_t kMaxVpkTreeSize = 128ull * 1024ull * 1024ull;
constexpr size_t kMaxVpkFileSize = 256ull * 1024ull * 1024ull;

uint16_t ReadU16LE(std::span<const std::byte> s, size_t offset) noexcept {
    const auto b0 = std::to_integer<uint16_t>(s[offset]);
    const auto b1 = std::to_integer<uint16_t>(s[offset + 1]);
    return static_cast<uint16_t>(b0 | static_cast<uint16_t>(b1 << 8u));
}

uint32_t ReadU32LE(std::span<const std::byte> s, size_t offset) noexcept {
    const auto b0 = std::to_integer<uint32_t>(s[offset]);
    const auto b1 = std::to_integer<uint32_t>(s[offset + 1]);
    const auto b2 = std::to_integer<uint32_t>(s[offset + 2]);
    const auto b3 = std::to_integer<uint32_t>(s[offset + 3]);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

Result<std::string_view> ReadCString(std::span<const std::byte> s, size_t& pos) {
    if (pos >= s.size()) {
        return MakeError(ErrorCode::OutOfBounds, "Unexpected EOF while reading VPK string at offset {}", pos);
    }
    const size_t start = pos;
    while (pos < s.size() && s[pos] != std::byte{ 0 }) {
        ++pos;
    }
    if (pos >= s.size()) {
        return MakeError(ErrorCode::InvalidFormat, "Unterminated VPK string starting at offset {}", start);
    }
    const size_t len = pos - start;
    ++pos; // consume null terminator
    return std::string_view(reinterpret_cast<const char*>(s.data() + start), len);
}

std::filesystem::path ComputeChunkBasePath(const std::filesystem::path& dirVpkPath) {
    if (dirVpkPath.empty()) {
        return {};
    }
    std::string stem = dirVpkPath.stem().string();
    std::string lowerStem = stem;
    std::transform(lowerStem.begin(), lowerStem.end(), lowerStem.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (lowerStem.ends_with("_dir") && stem.size() > 4) {
        stem.resize(stem.size() - 4);
    }
    return dirVpkPath.parent_path() / stem;
}

} // namespace

VoidResult VpkArchive::ParseTree(std::span<const std::byte> treeBytes) {
    size_t pos = 0;

    while (true) {
        auto extRes = ReadCString(treeBytes, pos);
        if (!extRes) return std::unexpected(extRes.error());
        const std::string_view ext = *extRes;
        if (ext.empty()) {
            break; // End of VPK directory tree
        }

        while (true) {
            auto dirRes = ReadCString(treeBytes, pos);
            if (!dirRes) return std::unexpected(dirRes.error());
            const std::string_view dir = *dirRes;
            if (dir.empty()) {
                break; // End of paths for this extension
            }

            while (true) {
                auto nameRes = ReadCString(treeBytes, pos);
                if (!nameRes) return std::unexpected(nameRes.error());
                const std::string_view name = *nameRes;
                if (name.empty()) {
                    break; // End of files in this directory
                }

                if (kVpkEntryMetaSize > treeBytes.size() - pos) {
                    return MakeError(ErrorCode::OutOfBounds, "VPK entry metadata truncated at offset {}", pos);
                }

                VpkEntry entry{};
                entry.crc32 = ReadU32LE(treeBytes, pos + 0);
                entry.preloadBytes = ReadU16LE(treeBytes, pos + 4);
                entry.archiveIndex = ReadU16LE(treeBytes, pos + 6);
                entry.entryOffset = ReadU32LE(treeBytes, pos + 8);
                entry.entryLength = ReadU32LE(treeBytes, pos + 12);
                const uint16_t terminator = ReadU16LE(treeBytes, pos + 16);
                pos += kVpkEntryMetaSize;

                if (terminator != 0xFFFFu) {
                    return MakeError(
                        ErrorCode::InvalidFormat,
                        "Invalid VPK entry terminator 0x{:04X} (expected 0xFFFF)",
                        terminator);
                }

                if (entry.preloadBytes > treeBytes.size() - pos) {
                    return MakeError(
                        ErrorCode::OutOfBounds,
                        "VPK preload bytes ({}) exceed directory tree bounds",
                        entry.preloadBytes);
                }
                entry.preloadOffsetInTree = pos;
                pos += entry.preloadBytes;

                // Assemble raw path: VPK uses a single space " " to indicate empty directory or extension.
                std::string rawPath;
                const bool hasDir = (dir != " ");
                const bool hasExt = (ext != " ");
                rawPath.reserve((hasDir ? dir.size() + 1u : 0u) + name.size() + (hasExt ? ext.size() + 1u : 0u));
                if (hasDir) {
                    rawPath.append(dir);
                    rawPath.push_back('/');
                }
                rawPath.append(name);
                if (hasExt) {
                    rawPath.push_back('.');
                    rawPath.append(ext);
                }

                auto normPath = NormalizeVirtualPath(rawPath);
                if (!normPath) {
                    // Skip unsafe/malformed path entries without aborting valid archives?
                    // Rejecting traversal in untrusted VPK is safer; return error.
                    return MakeError(
                        ErrorCode::InvalidFormat,
                        "Unsafe virtual path inside VPK: '{}' ({})",
                        rawPath,
                        normPath.error().message);
                }

                m_entries.insert_or_assign(std::move(*normPath), entry);
            }
        }
    }

    return {};
}

Result<std::unique_ptr<VpkArchive>> VpkArchive::Open(const std::filesystem::path& dirVpkPath) {
    std::ifstream ifs(dirVpkPath, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return MakeError(ErrorCode::IoError, "Unable to open VPK file: {}", dirVpkPath.string());
    }

    ifs.seekg(0, std::ios::end);
    const std::streamoff fileSizeOff = ifs.tellg();
    if (fileSizeOff < static_cast<std::streamoff>(kVpkHeaderV1Size)) {
        return MakeError(ErrorCode::OutOfBounds, "VPK file too small: {}", dirVpkPath.string());
    }
    const uint64_t fileSize = static_cast<uint64_t>(fileSizeOff);
    ifs.seekg(0, std::ios::beg);

    std::byte headerBuf[kVpkHeaderV2Size]{};
    ifs.read(reinterpret_cast<char*>(headerBuf), kVpkHeaderV1Size);
    if (!ifs) {
        return MakeError(ErrorCode::IoError, "Failed to read VPK header: {}", dirVpkPath.string());
    }

    std::span<const std::byte> hdrSpan(headerBuf, kVpkHeaderV1Size);
    const uint32_t signature = ReadU32LE(hdrSpan, 0);
    const uint32_t version = ReadU32LE(hdrSpan, 4);
    const uint32_t treeSize = ReadU32LE(hdrSpan, 8);

    if (signature != kSignature) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid VPK signature 0x{:08X}", signature);
    }

    size_t headerSize = 0;
    if (version == 1) {
        headerSize = kVpkHeaderV1Size;
    } else if (version == 2) {
        headerSize = kVpkHeaderV2Size;
        if (fileSize < kVpkHeaderV2Size) {
            return MakeError(ErrorCode::OutOfBounds, "VPK v2 file smaller than 28-byte header");
        }
        ifs.read(reinterpret_cast<char*>(headerBuf + kVpkHeaderV1Size), kVpkHeaderV2Size - kVpkHeaderV1Size);
        if (!ifs) {
            return MakeError(ErrorCode::IoError, "Failed to read VPK v2 extended header");
        }
    } else {
        return MakeError(ErrorCode::UnsupportedFeature, "Unsupported VPK version {}", version);
    }

    if (treeSize > kMaxVpkTreeSize || static_cast<uint64_t>(treeSize) > fileSize - headerSize) {
        return MakeError(ErrorCode::OutOfBounds, "VPK tree size {} exceeds file bounds", treeSize);
    }

    auto archive = std::make_unique<VpkArchive>();
    archive->m_version = version;
    archive->m_dirVpkPath = dirVpkPath;
    archive->m_chunkBasePath = ComputeChunkBasePath(dirVpkPath);
    archive->m_embeddedDataOffset = static_cast<uint64_t>(headerSize) + static_cast<uint64_t>(treeSize);
    archive->m_treeBuffer.resize(treeSize);

    if (treeSize > 0) {
        ifs.read(reinterpret_cast<char*>(archive->m_treeBuffer.data()), static_cast<std::streamsize>(treeSize));
        if (!ifs) {
            return MakeError(ErrorCode::IoError, "Failed to read VPK directory tree");
        }
    }

    if (auto res = archive->ParseTree(archive->m_treeBuffer); !res) {
        return std::unexpected(res.error());
    }

    return archive;
}

Result<std::unique_ptr<VpkArchive>> VpkArchive::ParseFromMemory(
    std::span<const std::byte> bytes,
    std::filesystem::path dirVpkPath) {

    if (bytes.size() < kVpkHeaderV1Size) {
        return MakeError(ErrorCode::OutOfBounds, "VPK buffer smaller than 12-byte header");
    }

    const uint32_t signature = ReadU32LE(bytes, 0);
    const uint32_t version = ReadU32LE(bytes, 4);
    const uint32_t treeSize = ReadU32LE(bytes, 8);

    if (signature != kSignature) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid VPK signature 0x{:08X}", signature);
    }

    size_t headerSize = 0;
    if (version == 1) {
        headerSize = kVpkHeaderV1Size;
    } else if (version == 2) {
        headerSize = kVpkHeaderV2Size;
        if (bytes.size() < kVpkHeaderV2Size) {
            return MakeError(ErrorCode::OutOfBounds, "VPK v2 buffer smaller than 28-byte header");
        }
    } else {
        return MakeError(ErrorCode::UnsupportedFeature, "Unsupported VPK version {}", version);
    }

    if (treeSize > kMaxVpkTreeSize || static_cast<size_t>(treeSize) > bytes.size() - headerSize) {
        return MakeError(ErrorCode::OutOfBounds, "VPK tree size {} exceeds buffer bounds", treeSize);
    }

    auto archive = std::make_unique<VpkArchive>();
    archive->m_version = version;
    archive->m_dirVpkPath = std::move(dirVpkPath);
    archive->m_chunkBasePath = ComputeChunkBasePath(archive->m_dirVpkPath);
    archive->m_embeddedDataOffset = static_cast<uint64_t>(headerSize) + static_cast<uint64_t>(treeSize);

    archive->m_treeBuffer.assign(bytes.data() + headerSize, bytes.data() + headerSize + treeSize);
    archive->m_inMemoryFull.assign(bytes.begin(), bytes.end());

    if (auto res = archive->ParseTree(archive->m_treeBuffer); !res) {
        return std::unexpected(res.error());
    }

    return archive;
}

bool VpkArchive::Contains(std::string_view normalizedPath) const noexcept {
    return m_entries.find(normalizedPath) != m_entries.end();
}

std::filesystem::path VpkArchive::ResolveChunkPath(uint16_t archiveIndex) const {
    return std::filesystem::path(std::format("{}_{:03d}.vpk", m_chunkBasePath.string(), archiveIndex));
}

Result<std::vector<std::byte>> VpkArchive::ReadFile(std::string_view normalizedPath) const {
    auto it = m_entries.find(normalizedPath);
    if (it == m_entries.end()) {
        return MakeError(ErrorCode::IoError, "File not found in VPK: {}", normalizedPath);
    }

    const VpkEntry& entry = it->second;
    const uint64_t totalSize = static_cast<uint64_t>(entry.preloadBytes) + static_cast<uint64_t>(entry.entryLength);
    if (totalSize > kMaxVpkFileSize) {
        return MakeError(ErrorCode::OutOfBounds, "VPK entry '{}' exceeds max file size ({} bytes)", normalizedPath, totalSize);
    }

    std::vector<std::byte> out(static_cast<size_t>(totalSize));

    if (entry.preloadBytes > 0) {
        std::memcpy(out.data(), m_treeBuffer.data() + entry.preloadOffsetInTree, entry.preloadBytes);
    }

    if (entry.entryLength > 0) {
        if (entry.archiveIndex == kEmbeddedArchiveIndex) {
            const uint64_t offset = m_embeddedDataOffset + static_cast<uint64_t>(entry.entryOffset);
            if (!m_inMemoryFull.empty()) {
                if (offset > m_inMemoryFull.size() || entry.entryLength > m_inMemoryFull.size() - offset) {
                    return MakeError(ErrorCode::OutOfBounds, "VPK embedded entry '{}' out of bounds", normalizedPath);
                }
                std::memcpy(
                    out.data() + entry.preloadBytes,
                    m_inMemoryFull.data() + static_cast<size_t>(offset),
                    entry.entryLength);
            } else {
                std::ifstream ifs(m_dirVpkPath, std::ios::in | std::ios::binary);
                if (!ifs.is_open()) {
                    return MakeError(ErrorCode::IoError, "Failed to open VPK for embedded read: {}", m_dirVpkPath.string());
                }
                ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
                ifs.read(
                    reinterpret_cast<char*>(out.data() + entry.preloadBytes),
                    static_cast<std::streamsize>(entry.entryLength));
                if (!ifs || static_cast<uint32_t>(ifs.gcount()) != entry.entryLength) {
                    return MakeError(ErrorCode::OutOfBounds, "VPK embedded read truncated for '{}'", normalizedPath);
                }
            }
        } else {
            if (m_chunkBasePath.empty()) {
                return MakeError(
                    ErrorCode::IoError,
                    "VPK entry '{}' references external archive {} but no disk path is set",
                    normalizedPath,
                    entry.archiveIndex);
            }
            const auto chunkPath = ResolveChunkPath(entry.archiveIndex);
            std::ifstream ifs(chunkPath, std::ios::in | std::ios::binary);
            if (!ifs.is_open()) {
                return MakeError(ErrorCode::IoError, "Failed to open VPK chunk: {}", chunkPath.string());
            }
            ifs.seekg(static_cast<std::streamoff>(entry.entryOffset), std::ios::beg);
            ifs.read(
                reinterpret_cast<char*>(out.data() + entry.preloadBytes),
                static_cast<std::streamsize>(entry.entryLength));
            if (!ifs || static_cast<uint32_t>(ifs.gcount()) != entry.entryLength) {
                return MakeError(ErrorCode::OutOfBounds, "VPK chunk read truncated for '{}'", normalizedPath);
            }
        }
    }

    if (entry.crc32 != 0 && !out.empty()) {
        const mz_ulong computed = mz_crc32(
            MZ_CRC32_INIT,
            reinterpret_cast<const unsigned char*>(out.data()),
            out.size());
        if (static_cast<uint32_t>(computed) != entry.crc32) {
            return MakeError(
                ErrorCode::InvalidFormat,
                "VPK CRC32 mismatch for '{}': got 0x{:08X}, expected 0x{:08X}",
                normalizedPath,
                static_cast<uint32_t>(computed),
                entry.crc32);
        }
    }

    return out;
}

void VpkArchive::ForEachFile(const std::function<void(std::string_view)>& callback) const {
    for (const auto& [path, _] : m_entries) {
        callback(path);
    }
}

} // namespace slw::vfs
