#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/vfs/vfs.hpp"

#include <cstdint>
#include <string_view>

namespace slw::scene {

struct SceneBuildOptions {
    bool decodeTextures = true;
    uint32_t initialLightmapAtlasSize = 1024;
    uint32_t maxLightmapAtlasSize = 4096;
    bool hideWindowImposter = true; // windowimposter proxies in background04 are portal stand-ins
};

// Builds a GPU-ready WorldScene IR from a parsed BspFile and mounted VFS (with map pakfile mounted).
[[nodiscard]] Result<WorldScene> BuildWorldScene(
    const formats::BspFile& bsp,
    const vfs::FileSystem& vfs,
    std::string_view mapName,
    const SceneBuildOptions& options = {});

// Convenience pipeline: reads BSP from VFS, mounts its Lump 40 pakfile, parses BSP, and builds WorldScene.
[[nodiscard]] Result<WorldScene> LoadWorldSceneFromVfs(
    vfs::FileSystem& vfs,
    std::string_view mapNameOrPath,
    const SceneBuildOptions& options = {});

} // namespace slw::scene
