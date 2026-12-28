#pragma once

#include "slw/core/error.hpp"
#include "slw/vfs/pakfile.hpp"
#include "slw/vfs/vpk.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw {
class ThreadPool;
}

namespace slw::vfs {

using MountSourceId = uint64_t;

enum class MountLayerKind : uint8_t {
    UserOverride = 0,
    BspPakfile = 1,
    GameVpk = 2,
    GameLooseDir = 3,
};

struct ReadFileResult {
    std::vector<std::byte> data;
    MountSourceId source_id = 0;
    MountLayerKind layer_kind = MountLayerKind::GameLooseDir;
};

// Normalizes virtual paths to lowercase '/'-separated relative paths.
// Rejects absolute paths, drive letters, and '..' traversal segments (Spec v3.1 Section 6.2).
[[nodiscard]] Result<std::string> normalize_virtual_path(std::string_view raw_path);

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
    MountSourceId add_user_override_dir(std::filesystem::path dir);
    void clear_user_override_dirs();

    // Layer 2: Active BSP Pakfile (replaces and unmounts any previously mounted pakfile)
    [[nodiscard]] Result<MountSourceId> mount_pakfile(std::vector<std::byte> zip_bytes);
    void unmount_pakfile();
    [[nodiscard]] MountSourceId active_pakfile_source_id() const noexcept;

    // Layer 3: Game mounts (from gameinfo.txt or manual)
    [[nodiscard]] VoidResult mount_game_directory(const std::filesystem::path& game_dir);
    [[nodiscard]] Result<MountSourceId> add_game_vpk(const std::filesystem::path& dir_vpk_path);
    MountSourceId add_game_vpk_archive(std::shared_ptr<VpkArchive> archive);
    MountSourceId add_game_loose_dir(std::filesystem::path dir);
    void clear_game_mounts();

    // Concurrent-safe queries (virtual_path is normalized internally)
    [[nodiscard]] bool exists(std::string_view virtual_path) const;
    [[nodiscard]] Result<ReadFileResult> read_file(std::string_view virtual_path) const;

    // Batch-reads multiple virtual paths using async OS I/O (Win32 IOCP on Windows) to overlap
    // disk reads with CRC verification and caller processing on optional ThreadPool.
    // Must be called from a non-worker thread when pool != nullptr.
    void read_files_batch(std::span<const std::string> virtual_paths,
                          const std::function<void(size_t index, Result<ReadFileResult>)>& on_complete,
                          ThreadPool* pool = nullptr) const;

    // Enumerates sorted, deduplicated normalized virtual paths matching prefix and optional extension
    // (e.g. list_files("maps/", ".bsp")). Scans override dirs and game mounts (VPK + loose dirs).
    [[nodiscard]] std::vector<std::string> list_files(std::string_view prefix, std::string_view extension = {},
                                                      bool include_pakfile = false) const;

    // Computes a deterministic 64-bit fingerprint covering mount sources (VPK sizes/mtimes,
    // override dirs, and target_virtual_path size/mtime) for disk cache invalidation (Spec Section 6.5).
    [[nodiscard]] uint64_t compute_mount_fingerprint(std::string_view target_virtual_path) const;

    [[nodiscard]] size_t game_mount_count() const noexcept;

private:
    struct DirMount {
        MountSourceId source_id = 0;
        std::filesystem::path root;
    };

    struct PakMount {
        MountSourceId source_id = 0;
        std::shared_ptr<PakfileArchive> archive;
    };

    struct LooseDirIndex;

    struct GameMount {
        MountSourceId source_id = 0;
        MountLayerKind kind = MountLayerKind::GameLooseDir;
        std::filesystem::path dir_root;
        std::shared_ptr<VpkArchive> vpk;
        std::shared_ptr<LooseDirIndex> dir_index;
    };

    MountSourceId next_source_id() noexcept { return m_next_source_id.fetch_add(1, std::memory_order_relaxed); }

    mutable std::shared_mutex m_mutex;
    std::atomic<MountSourceId> m_next_source_id{ 1 };
    std::vector<DirMount> m_override_dirs;
    PakMount m_active_pak{};
    std::vector<GameMount> m_game_mounts;
};

} // namespace slw::vfs
