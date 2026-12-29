#pragma once

#include "slw/core/error.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/vfs/vfs.hpp"

#include <cstdint>
#include <filesystem>
#include <string_view>

namespace slw::scene {

inline constexpr uint32_t k_scene_cache_magic = 0x43574C53u; // "SLWC"
inline constexpr uint32_t k_scene_cache_version = 21u;

struct SceneCacheStats {
    bool cache_hit = false;
    uint64_t cache_bytes = 0;
    uint64_t source_fingerprint = 0;
};

// Returns a deterministic hash of SceneBuildOptions for cache key matching.
[[nodiscard]] uint32_t hash_build_options(const SceneBuildOptions& options) noexcept;

// Returns the sanitized disk cache file path for a given map name inside cache_dir.
[[nodiscard]] std::filesystem::path scene_cache_path_for_map(const std::filesystem::path& cache_dir,
                                                             std::string_view map_name);

// Returns the companion enhancement sidecar cache file path (<stem>.enh.slwcache) inside cache_dir.
[[nodiscard]] std::filesystem::path enhancement_cache_path_for_map(const std::filesystem::path& cache_dir,
                                                                   std::string_view map_name);

// Serializes WorldScene IR to disk atomically (write .tmp then rename).
[[nodiscard]] VoidResult save_scene_cache(const std::filesystem::path& cache_path, const WorldScene& scene,
                                          uint64_t source_fingerprint, const SceneBuildOptions& options = {});

// Loads and validates a cached WorldScene IR from disk.
// Fails with InvalidFormat / OutOfBounds / IoError if missing, corrupt, or key-mismatched.
[[nodiscard]] Result<WorldScene> load_scene_cache(const std::filesystem::path& cache_path,
                                                  uint64_t expected_fingerprint,
                                                  const SceneBuildOptions& expected_options = {});

// High-level cached map loader (Spec v3.1 Section 6.5):
// Checks disk cache keyed by cache format version, VFS mount fingerprint (BSP/VPK sizes & mtimes,
// override dirs), and build options. On miss, builds via load_world_scene_from_vfs and optionally writes cache
// (set write_on_miss = false to defer save_scene_cache() to a background thread after GPU upload).
[[nodiscard]] Result<WorldScene> load_world_scene_cached(vfs::FileSystem& vfs, std::string_view map_name_or_path,
                                                         const std::filesystem::path& cache_dir,
                                                         const SceneBuildOptions& options = {},
                                                         SceneCacheStats* out_stats = nullptr,
                                                         std::string_view cache_key = {}, bool write_on_miss = true);

// Removes all .slwcache and pipeline_cache.bin files in cache_dir. Returns number of files removed.
[[nodiscard]] Result<uint32_t> clear_disk_cache(const std::filesystem::path& cache_dir);

} // namespace slw::scene
