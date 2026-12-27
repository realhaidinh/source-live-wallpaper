#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/mdl.hpp"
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
    // Optional caller-owned output. Reuse the probe tree on cold loads and
    // reconstruct it from cached geometry on warm loads. Not a cache key.
    geometry::TriangleBvh* solid_world_bvh = nullptr;
};

// Builds a GPU-ready WorldScene IR from a parsed BspFile and mounted VFS (with map pakfile mounted).
[[nodiscard]] Result<WorldScene> build_world_scene(const formats::BspFile& bsp, const vfs::FileSystem& vfs,
                                                   std::string_view map_name, const SceneBuildOptions& options = {});

// Convenience pipeline: reads BSP from VFS, mounts its Lump 40 pakfile, parses BSP, and builds WorldScene.
[[nodiscard]] Result<WorldScene> load_world_scene_from_vfs(vfs::FileSystem& vfs, std::string_view map_name_or_path,
                                                           const SceneBuildOptions& options = {});

// Populates PropBatch eyeball/mouth fields from a ParsedStaticModel mesh and its SceneMaterial.
inline void apply_eyeball_or_mouth_meta(PropBatch& pb, const SceneMaterial& mat, const formats::ParsedStaticModel& model,
                                        const formats::ModelMesh& mesh) noexcept {
    if ((mat.shader == formats::ShaderKind::Eyes || mat.shader == formats::ShaderKind::EyeRefract) &&
        mesh.eyeball_index >= 0 && static_cast<size_t>(mesh.eyeball_index) < model.eyeballs.size()) {
        const auto& eb = model.eyeballs[static_cast<size_t>(mesh.eyeball_index)];
        pb.has_eyeball_meta = true;
        pb.eye_bone_index = eb.bone;
        pb.eye_origin_local = eb.org_model;
        pb.eye_up_local = eb.up_model;
        pb.eye_forward_local = eb.forward_model;
        pb.eye_radius =
            (mat.shader == formats::ShaderKind::EyeRefract && mat.eyeball_radius > 0.05f) ? mat.eyeball_radius : eb.radius;
        pb.eye_iris_scale = eb.iris_scale;
    } else if (mat.shader == formats::ShaderKind::Teeth && !model.mouths.empty()) {
        const auto& mouth = model.mouths[0];
        pb.eye_bone_index = mouth.bone;
        pb.eye_forward_local = mouth.forward_model;
    }
}

} // namespace slw::scene
