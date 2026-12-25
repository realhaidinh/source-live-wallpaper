#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/vfs/vfs.hpp"

#include <cstdint>
#include <string_view>

namespace slw {
class ThreadPool;
}

namespace slw::scene {

struct SceneBuildOptions {
    bool decode_textures = true;
    uint32_t initial_lightmap_atlas_size = 1024;
    uint32_t max_lightmap_atlas_size = 4096;
    bool hide_window_imposter = true; // windowimposter proxies in background04 are portal stand-ins
    // Optional non-owning thread pool for parallel cold-load asset decoding (VTF, MDL, VHV, skeletons).
    // Ignored safely if null or if called from inside a worker thread.
    ThreadPool* thread_pool = nullptr;
};

// Builds a GPU-ready WorldScene IR from a parsed BspFile and mounted VFS (with map pakfile mounted).
[[nodiscard]] Result<WorldScene> build_world_scene(const formats::BspFile& bsp, const vfs::FileSystem& vfs,
                                                   std::string_view map_name, const SceneBuildOptions& options = {});

// Convenience pipeline: reads BSP from VFS, mounts its Lump 40 pakfile, parses BSP, and builds WorldScene.
[[nodiscard]] Result<WorldScene> load_world_scene_from_vfs(vfs::FileSystem& vfs, std::string_view map_name_or_path,
                                                           const SceneBuildOptions& options = {});

} // namespace slw::scene
