#pragma once

#include "slw/core/error.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/vfs/vfs.hpp"

#include <cstdint>
#include <filesystem>
#include <string_view>

namespace slw::scene {

inline constexpr uint32_t kSceneCacheMagic   = 0x43574C53u; // "SLWC"
inline constexpr uint32_t kSceneCacheVersion = 2u;

struct SceneCacheStats {
    bool cacheHit = false;
    uint64_t cacheBytes = 0;
    uint64_t sourceFingerprint = 0;
};

// Returns a deterministic hash of SceneBuildOptions for cache key matching.
[[nodiscard]] uint32_t HashBuildOptions(const SceneBuildOptions& options) noexcept;

// Returns the sanitized disk cache file path for a given map name inside cacheDir.
[[nodiscard]] std::filesystem::path SceneCachePathForMap(
    const std::filesystem::path& cacheDir,
    std::string_view mapName);

// Serializes WorldScene IR to disk atomically (write .tmp then rename).
[[nodiscard]] VoidResult SaveSceneCache(
    const std::filesystem::path& cachePath,
    const WorldScene& scene,
    uint64_t sourceFingerprint,
    const SceneBuildOptions& options = {});

// Loads and validates a cached WorldScene IR from disk.
// Fails with InvalidFormat / OutOfBounds / IoError if missing, corrupt, or key-mismatched.
[[nodiscard]] Result<WorldScene> LoadSceneCache(
    const std::filesystem::path& cachePath,
    uint64_t expectedFingerprint,
    const SceneBuildOptions& expectedOptions = {});

// High-level cached map loader (Spec v3.1 Section 6.5):
// Checks disk cache keyed by cache format version, VFS mount fingerprint (BSP/VPK sizes & mtimes,
// override dirs), and build options. On miss, builds via LoadWorldSceneFromVfs and writes cache.
[[nodiscard]] Result<WorldScene> LoadWorldSceneCached(
    vfs::FileSystem& vfs,
    std::string_view mapNameOrPath,
    const std::filesystem::path& cacheDir,
    const SceneBuildOptions& options = {},
    SceneCacheStats* outStats = nullptr);

// Removes all .slwcache and pipeline_cache.bin files in cacheDir. Returns number of files removed.
[[nodiscard]] Result<uint32_t> ClearDiskCache(const std::filesystem::path& cacheDir);

} // namespace slw::scene
