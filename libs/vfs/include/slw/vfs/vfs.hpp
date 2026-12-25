#pragma once

#include "slw/core/error.hpp"
#include "slw/vfs/pakfile.hpp"
#include "slw/vfs/vpk.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

namespace slw::vfs {

using MountSourceId = uint64_t;

enum class MountLayerKind : uint8_t {
    UserOverride = 0,
    BspPakfile   = 1,
    GameVpk      = 2,
    GameLooseDir = 3,
};

struct ReadFileResult {
    std::vector<std::byte> data;
    MountSourceId sourceId = 0;
    MountLayerKind layerKind = MountLayerKind::GameLooseDir;
};

// Normalizes virtual paths to lowercase '/'-separated relative paths.
// Rejects absolute paths, drive letters, and '..' traversal segments (Spec v3.1 Section 6.2).
[[nodiscard]] Result<std::string> NormalizeVirtualPath(std::string_view rawPath);

// Thread-safe multi-layer Virtual File System (Spec v3.1 Section 6.2):
// Search priority order:
//   1. User Override Directories
//   2. Active BSP Pakfile (Lump 40) - mounted/unmounted per LoadMap
//   3. Game SearchPaths from gameinfo.txt (VPK v1/v2 & loose directories in declaration order)
class FileSystem {
public:
    FileSystem() = default;
    ~FileSystem() = default;

    FileSystem(const FileSystem&) = delete;
    FileSystem& operator=(const FileSystem&) = delete;

    // Layer 1: User Override Directories (highest priority)
    MountSourceId AddUserOverrideDir(std::filesystem::path dir);
    void ClearUserOverrideDirs();

    // Layer 2: Active BSP Pakfile (replaces and unmounts any previously mounted pakfile)
    [[nodiscard]] Result<MountSourceId> MountPakfile(std::vector<std::byte> zipBytes);
    void UnmountPakfile();
    [[nodiscard]] MountSourceId ActivePakfileSourceId() const noexcept;

    // Layer 3: Game mounts (from gameinfo.txt or manual)
    [[nodiscard]] VoidResult MountGameDirectory(const std::filesystem::path& gameDir);
    [[nodiscard]] Result<MountSourceId> AddGameVpk(const std::filesystem::path& dirVpkPath);
    MountSourceId AddGameVpkArchive(std::shared_ptr<VpkArchive> archive);
    MountSourceId AddGameLooseDir(std::filesystem::path dir);
    void ClearGameMounts();

    // Concurrent-safe queries (virtualPath is normalized internally)
    [[nodiscard]] bool Exists(std::string_view virtualPath) const;
    [[nodiscard]] Result<ReadFileResult> ReadFile(std::string_view virtualPath) const;

    // Enumerates sorted, deduplicated normalized virtual paths matching prefix and optional extension
    // (e.g. ListFiles("maps/", ".bsp")). Scans override dirs and game mounts (VPK + loose dirs).
    [[nodiscard]] std::vector<std::string> ListFiles(
        std::string_view prefix,
        std::string_view extension = {},
        bool includePakfile = false) const;

    // Computes a deterministic 64-bit fingerprint covering mount sources (VPK sizes/mtimes,
    // override dirs, and targetVirtualPath size/mtime) for disk cache invalidation (Spec Section 6.5).
    [[nodiscard]] uint64_t ComputeMountFingerprint(std::string_view targetVirtualPath) const;

    [[nodiscard]] size_t GameMountCount() const noexcept;

private:
    struct DirMount {
        MountSourceId sourceId = 0;
        std::filesystem::path root;
    };

    struct PakMount {
        MountSourceId sourceId = 0;
        std::shared_ptr<PakfileArchive> archive;
    };

    struct GameMount {
        MountSourceId sourceId = 0;
        MountLayerKind kind = MountLayerKind::GameLooseDir;
        std::filesystem::path dirRoot;
        std::shared_ptr<VpkArchive> vpk;
    };

    MountSourceId NextSourceId() noexcept {
        return m_nextSourceId.fetch_add(1, std::memory_order_relaxed);
    }

    mutable std::shared_mutex m_mutex;
    std::atomic<MountSourceId> m_nextSourceId{ 1 };
    std::vector<DirMount> m_overrideDirs;
    PakMount m_activePak{};
    std::vector<GameMount> m_gameMounts;
};

} // namespace slw::vfs
