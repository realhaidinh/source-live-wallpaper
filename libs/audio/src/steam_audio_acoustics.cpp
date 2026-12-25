#include "slw/audio/steam_audio_acoustics.hpp"

#include "slw/core/hash.hpp"
#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"
#include "slw/formats/bsp_types.hpp"
#include "slw/formats/vmt.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace slw::audio {

namespace {

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
IPLVector3 to_ipl_v(IplVec3 v) noexcept {
    return IPLVector3{ v.x, v.y, v.z };
}

IPLCoordinateSpace3 make_ipl_coords(const glm::vec3& pos_src, const glm::vec3& fwd_src,
                                    const glm::vec3& up_src) noexcept {
    const glm::vec3 fwd = (glm::length(fwd_src) > 1e-4f) ? glm::normalize(fwd_src) : glm::vec3(1.0f, 0.0f, 0.0f);
    glm::vec3 up = (glm::length(up_src) > 1e-4f) ? glm::normalize(up_src) : glm::vec3(0.0f, 0.0f, 1.0f);
    glm::vec3 right = glm::cross(fwd, up);
    if (glm::length(right) < 1e-4f) {
        right = glm::vec3(0.0f, -1.0f, 0.0f);
    } else {
        right = glm::normalize(right);
    }
    up = glm::normalize(glm::cross(right, fwd));

    IPLCoordinateSpace3 cs{};
    cs.origin = to_ipl_v(to_ipl_pos(pos_src));
    cs.ahead = to_ipl_v(to_ipl_dir(fwd));
    cs.up = to_ipl_v(to_ipl_dir(up));
    cs.right = to_ipl_v(to_ipl_dir(right));
    return cs;
}

struct BakeProgressCtx {
    const SteamAudioApi* api = nullptr;
    IPLContext ctx = nullptr;
    std::atomic<bool>* cancel = nullptr;
};

void IPLCALL path_bake_progress_cb(IPLfloat32 /*progress*/, void* user_data) {
    auto* c = static_cast<BakeProgressCtx*>(user_data);
    if (c && c->cancel && c->cancel->load(std::memory_order_relaxed) && c->api && c->api->path_baker_cancel_bake) {
        c->api->path_baker_cancel_bake(c->ctx);
    }
}
#endif

constexpr uint32_t k_surf_sky2d = 0x0002u;
constexpr uint32_t k_surf_sky = 0x0004u;
constexpr uint32_t k_surf_nodraw = 0x0080u;
constexpr uint32_t k_surf_hint = 0x0100u;
constexpr uint32_t k_surf_skip = 0x0200u;
constexpr uint32_t k_surf_trigger = 0x1000u;

bool should_skip_material_for_acoustics(std::string_view mat_name, uint32_t surf_flags) noexcept {
    if ((surf_flags &
         (k_surf_sky2d | k_surf_sky | k_surf_nodraw | k_surf_hint | k_surf_skip | k_surf_trigger)) != 0u) {
        return true;
    }
    const std::string lower = util::to_lower_ascii(mat_name);
    if (lower.starts_with("tools/") || lower.find("toolsnodraw") != std::string::npos ||
        lower.find("toolsclip") != std::string::npos || lower.find("toolsskybox") != std::string::npos ||
        lower.find("toolstrigger") != std::string::npos) {
        return true;
    }
    return false;
}

} // namespace

AcousticMaterialCoeffs acoustic_material_for_preset(formats::AcousticMaterialPreset preset) noexcept {
    using P = formats::AcousticMaterialPreset;
    switch (preset) {
    case P::Concrete:
        return { { 0.05f, 0.07f, 0.08f }, 0.05f, { 0.015f, 0.002f, 0.001f } };
    case P::Brick:
        return { { 0.03f, 0.04f, 0.07f }, 0.05f, { 0.015f, 0.002f, 0.001f } };
    case P::Metal:
        return { { 0.20f, 0.07f, 0.06f }, 0.05f, { 0.200f, 0.025f, 0.010f } };
    case P::Wood:
        return { { 0.11f, 0.07f, 0.06f }, 0.05f, { 0.070f, 0.014f, 0.005f } };
    case P::Glass:
        return { { 0.06f, 0.03f, 0.02f }, 0.05f, { 0.060f, 0.044f, 0.011f } };
    case P::Plaster:
        return { { 0.12f, 0.06f, 0.04f }, 0.05f, { 0.056f, 0.056f, 0.004f } };
    case P::Dirt:
        return { { 0.15f, 0.25f, 0.40f }, 0.10f, { 0.020f, 0.005f, 0.002f } };
    case P::Grass:
        return { { 0.15f, 0.35f, 0.65f }, 0.15f, { 0.020f, 0.005f, 0.002f } };
    case P::Carpet:
        return { { 0.24f, 0.69f, 0.73f }, 0.05f, { 0.020f, 0.005f, 0.003f } };
    case P::Gravel:
        return { { 0.25f, 0.60f, 0.65f }, 0.15f, { 0.020f, 0.005f, 0.002f } };
    case P::Water:
        return { { 0.01f, 0.02f, 0.03f }, 0.02f, { 0.050f, 0.020f, 0.010f } };
    case P::Generic:
    default:
        return { { 0.10f, 0.20f, 0.30f }, 0.05f, { 0.100f, 0.050f, 0.030f } };
    }
}

AcousticMeshData build_bsp_acoustic_mesh(const formats::BspFile& bsp, const vfs::FileSystem& vfs,
                                         const formats::SurfacePropertyTable& surface_props) {
    AcousticMeshData out{};
    if (bsp.models.empty() || bsp.vertices.empty() || bsp.faces.empty()) {
        return out;
    }

    // Pre-populate the 12 acoustic material presets (indexed by static_cast<int32_t>(AcousticMaterialPreset))
    out.materials.resize(12u);
    for (uint8_t i = 0; i < 12u; ++i) {
        out.materials[i] = acoustic_material_for_preset(static_cast<formats::AcousticMaterialPreset>(i));
    }

    // Cache material_name -> AcousticMaterialPreset
    std::unordered_map<std::string, int32_t, util::TransparentStringHash, std::equal_to<>> mat_preset_cache;
    auto resolve_face_mat_idx = [&](const formats::BspFace& face) -> int32_t {
        const std::string_view mat_name = bsp.get_face_material_name(face);
        if (mat_name.empty()) return 0;
        const std::string lower = util::to_lower_ascii(mat_name);
        if (auto it = mat_preset_cache.find(lower); it != mat_preset_cache.end()) {
            return it->second;
        }
        formats::AcousticMaterialPreset preset = formats::AcousticMaterialPreset::Generic;
        if (auto vmt = formats::load_and_resolve_vmt(vfs, lower, 4u)) {
            if (!vmt->surface_prop.empty()) {
                preset = surface_props.resolve_acoustic_preset(vmt->surface_prop);
            }
        }
        const int32_t idx = static_cast<int32_t>(preset);
        mat_preset_cache.emplace(lower, idx);
        return idx;
    };

    const auto& world_model = bsp.models[0];
    const uint32_t first_face = static_cast<uint32_t>(std::max(0, world_model.first_face));
    const uint32_t num_faces = static_cast<uint32_t>(std::max(0, world_model.num_faces));

    std::vector<glm::vec3> face_verts;
    for (uint32_t fi = 0; fi < num_faces; ++fi) {
        const uint32_t face_idx = first_face + fi;
        if (face_idx >= bsp.faces.size()) break;
        const auto& face = bsp.faces[face_idx];

        uint32_t surf_flags = 0u;
        if (face.tex_info >= 0 && static_cast<size_t>(face.tex_info) < bsp.tex_info.size()) {
            surf_flags = bsp.tex_info[static_cast<size_t>(face.tex_info)].flags;
        }
        const std::string_view mat_name = bsp.get_face_material_name(face);
        if (should_skip_material_for_acoustics(mat_name, surf_flags)) continue;
        if (face.num_edges < 3 || face.first_edge < 0) continue;

        face_verts.clear();
        for (int32_t e = 0; e < face.num_edges; ++e) {
            const size_t se_idx = static_cast<size_t>(face.first_edge) + static_cast<size_t>(e);
            if (se_idx >= bsp.surf_edges.size()) break;
            const int32_t se = bsp.surf_edges[se_idx];
            const size_t edge_idx = (se >= 0) ? static_cast<size_t>(se) : static_cast<size_t>(-static_cast<int64_t>(se));
            if (edge_idx >= bsp.edges.size()) break;
            const uint16_t vi = (se >= 0) ? bsp.edges[edge_idx].v0 : bsp.edges[edge_idx].v1;
            if (vi >= bsp.vertices.size()) break;
            face_verts.push_back(bsp.vertices[vi]);
        }
        if (face_verts.size() < 3u) continue;

        const int32_t mat_idx = resolve_face_mat_idx(face);

        // Displacement face
        if (face.disp_info >= 0 && static_cast<size_t>(face.disp_info) < bsp.disp_infos.size() &&
            face_verts.size() == 4u) {
            const auto& di = bsp.disp_infos[static_cast<size_t>(face.disp_info)];
            if (di.power >= 2 && di.power <= 4) {
                const uint32_t side = (1u << static_cast<uint32_t>(di.power)) + 1u;
                const size_t vert_count = static_cast<size_t>(side) * static_cast<size_t>(side);
                if (di.disp_vert_start >= 0 &&
                    static_cast<size_t>(di.disp_vert_start) + vert_count <= bsp.disp_verts.size()) {
                    // Align corner 0 to di.start_position
                    size_t best_corner = 0;
                    float best_d2 = std::numeric_limits<float>::max();
                    for (size_t c = 0; c < 4u; ++c) {
                        const glm::vec3 d = face_verts[c] - di.start_position;
                        const float d2 = glm::dot(d, d);
                        if (d2 < best_d2) {
                            best_d2 = d2;
                            best_corner = c;
                        }
                    }
                    const glm::vec3 c0 = face_verts[(best_corner + 0) % 4];
                    const glm::vec3 c1 = face_verts[(best_corner + 1) % 4];
                    const glm::vec3 c2 = face_verts[(best_corner + 2) % 4];
                    const glm::vec3 c3 = face_verts[(best_corner + 3) % 4];

                    const uint32_t base_v = static_cast<uint32_t>(out.vertices_source.size());
                    const float inv_n = 1.0f / static_cast<float>(side - 1u);
                    for (uint32_t r = 0; r < side; ++r) {
                        const float v = static_cast<float>(r) * inv_n;
                        const glm::vec3 left = glm::mix(c0, c1, v);
                        const glm::vec3 right = glm::mix(c3, c2, v);
                        for (uint32_t col = 0; col < side; ++col) {
                            const float u = static_cast<float>(col) * inv_n;
                            const auto& dv = bsp.disp_verts[static_cast<size_t>(di.disp_vert_start) + r * side + col];
                            out.vertices_source.push_back(glm::mix(left, right, u) + dv.vec * dv.dist);
                        }
                    }
                    for (uint32_t r = 0; r + 1u < side; ++r) {
                        for (uint32_t col = 0; col + 1u < side; ++col) {
                            const uint32_t i00 = base_v + r * side + col;
                            const uint32_t i10 = base_v + (r + 1u) * side + col;
                            const uint32_t i11 = base_v + (r + 1u) * side + col + 1u;
                            const uint32_t i01 = base_v + r * side + col + 1u;
                            out.indices.push_back(i00);
                            out.indices.push_back(i10);
                            out.indices.push_back(i11);
                            out.material_indices.push_back(mat_idx);
                            out.indices.push_back(i00);
                            out.indices.push_back(i11);
                            out.indices.push_back(i01);
                            out.material_indices.push_back(mat_idx);
                        }
                    }
                    continue;
                }
            }
        }

        // Standard planar brush polygon fan triangulation
        const uint32_t base_v = static_cast<uint32_t>(out.vertices_source.size());
        for (const auto& p : face_verts) {
            out.vertices_source.push_back(p);
        }
        for (uint32_t k = 1u; k + 1u < static_cast<uint32_t>(face_verts.size()); ++k) {
            out.indices.push_back(base_v);
            out.indices.push_back(base_v + k);
            out.indices.push_back(base_v + k + 1u);
            out.material_indices.push_back(mat_idx);
        }
    }

    // Deterministic geometry hash for probe cache keying
    uint64_t h = util::k_fnv1a_64_basis;
    h = util::fnv1a_64_update_u64(h, out.vertices_source.size());
    h = util::fnv1a_64_update_u64(h, out.indices.size());
    const size_t stride = std::max<size_t>(1u, out.vertices_source.size() / 256u);
    for (size_t i = 0; i < out.vertices_source.size(); i += stride) {
        const auto bytes = std::as_bytes(std::span<const glm::vec3>(&out.vertices_source[i], 1u));
        h = util::fnv1a_64_update(h, bytes);
    }
    out.geometry_hash = h;
    return out;
}

SteamAudioAcoustics::~SteamAudioAcoustics() {
    shutdown();
}

VoidResult SteamAudioAcoustics::init(const SteamAudioApi* api, const AcousticsInitParams& params) {
    shutdown();

#ifndef SLW_HAS_STEAM_AUDIO_HEADERS
    (void)api;
    (void)params;
    return make_error(ErrorCode::UnsupportedFeature, "Steam Audio headers disabled");
#else
    if (!api || !api->is_loaded()) {
        return make_error(ErrorCode::InvalidFormat, "SteamAudioApi is not loaded");
    }
    m_api = api;
    m_params = params;
    m_quality.store(params.quality, std::memory_order_release);

    IPLContextSettings ctx_settings{};
    ctx_settings.version = STEAMAUDIO_VERSION;
    if (m_api->context_create(&ctx_settings, &m_context) != IPL_STATUS_SUCCESS || !m_context) {
        return make_error(ErrorCode::Internal, "iplContextCreate failed");
    }

    // Try Intel Embree ray-tracing backend unless explicitly disabled
    m_embree_active = false;
    if (!params.force_default_raytracer) {
        IPLEmbreeDeviceSettings embree_settings{};
        if (m_api->embree_device_create(m_context, &embree_settings, &m_embree) == IPL_STATUS_SUCCESS && m_embree) {
            m_embree_active = true;
        } else {
            log::warn("Steam Audio Embree device failed to initialize; falling back to default ray tracer");
            m_embree = nullptr;
        }
    }

    IPLSceneSettings scene_settings{};
    scene_settings.type = m_embree_active ? IPL_SCENETYPE_EMBREE : IPL_SCENETYPE_DEFAULT;
    scene_settings.embreeDevice = m_embree;
    if (m_api->scene_create(m_context, &scene_settings, &m_scene) != IPL_STATUS_SUCCESS || !m_scene) {
        shutdown();
        return make_error(ErrorCode::Internal, "iplSceneCreate failed");
    }

    IPLAudioSettings audio_settings{};
    audio_settings.samplingRate = static_cast<IPLint32>(params.sample_rate);
    audio_settings.frameSize = static_cast<IPLint32>(params.frame_size);

    IPLHRTFSettings hrtf_settings{};
    hrtf_settings.type = IPL_HRTFTYPE_DEFAULT;
    hrtf_settings.volume = 1.0f;
    if (m_api->hrtf_create(m_context, &audio_settings, &hrtf_settings, &m_hrtf) != IPL_STATUS_SUCCESS || !m_hrtf) {
        shutdown();
        return make_error(ErrorCode::Internal, "iplHRTFCreate failed");
    }

    const bool is_high = (params.quality == AcousticsQuality::High);
    IPLSimulationSettings sim_settings{};
    sim_settings.flags = static_cast<IPLSimulationFlags>(
        IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS |
        (is_high ? IPL_SIMULATIONFLAGS_PATHING : 0));
    sim_settings.sceneType = scene_settings.type;
    sim_settings.reflectionType = IPL_REFLECTIONEFFECTTYPE_PARAMETRIC;
    m_max_occlusion_samples = is_high ? 64 : 16;
    m_max_num_rays = is_high ? 4096 : 1024;
    m_max_duration = is_high ? 2.0f : 1.0f;
    m_max_order = is_high ? 2 : 1;
    m_pathing_enabled = is_high;

    sim_settings.maxNumOcclusionSamples = m_max_occlusion_samples;
    sim_settings.maxNumRays = m_max_num_rays;
    sim_settings.numDiffuseSamples = 32;
    sim_settings.maxDuration = m_max_duration;
    sim_settings.maxOrder = m_max_order;
    sim_settings.maxNumSources = static_cast<IPLint32>(k_max_acoustic_sources + 1u);
    sim_settings.numThreads = is_high ? 2 : 1;
    sim_settings.numVisSamples = is_high ? 16 : 0;
    sim_settings.samplingRate = audio_settings.samplingRate;
    sim_settings.frameSize = audio_settings.frameSize;

    if (m_api->simulator_create(m_context, &sim_settings, &m_simulator) != IPL_STATUS_SUCCESS || !m_simulator) {
        shutdown();
        return make_error(ErrorCode::Internal, "iplSimulatorCreate failed");
    }
    m_api->simulator_set_scene(m_simulator, m_scene);

    // Voice sources only run direct (+ optional pathing); reflections run exclusively on m_reverb_source.
    // Sources are added dynamically in worker_loop() so inactive slots never enter Steam Audio with zeroed inputs.
    IPLSourceSettings src_settings{};
    src_settings.flags = static_cast<IPLSimulationFlags>(
        IPL_SIMULATIONFLAGS_DIRECT | (is_high ? IPL_SIMULATIONFLAGS_PATHING : 0));
    m_active_sim_source_count = 0u;
    for (uint32_t i = 0; i < k_max_acoustic_sources; ++i) {
        if (m_api->source_create(m_simulator, &src_settings, &m_sim_sources[i]) != IPL_STATUS_SUCCESS) {
            shutdown();
            return make_error(ErrorCode::Internal, "iplSourceCreate failed");
        }
    }

    IPLSourceSettings rev_settings{};
    rev_settings.flags = IPL_SIMULATIONFLAGS_REFLECTIONS;
    if (m_api->source_create(m_simulator, &rev_settings, &m_reverb_source) == IPL_STATUS_SUCCESS && m_reverb_source) {
        m_api->source_add(m_reverb_source, m_simulator);
    }

    m_api->simulator_commit(m_simulator);
    m_initialized = true;
    return {};
#endif
}

VoidResult SteamAudioAcoustics::set_static_mesh(const AcousticMeshData& mesh) {
#ifndef SLW_HAS_STEAM_AUDIO_HEADERS
    (void)mesh;
    return make_error(ErrorCode::UnsupportedFeature, "Steam Audio headers disabled");
#else
    if (!m_initialized || !m_api || !m_scene) {
        return make_error(ErrorCode::InvalidFormat, "SteamAudioAcoustics not initialized");
    }

    if (m_static_mesh) {
        m_api->static_mesh_remove(m_static_mesh, m_scene);
        m_api->static_mesh_release(&m_static_mesh);
        m_static_mesh = nullptr;
    }

    if (mesh.vertices_source.empty() || mesh.indices.size() < 3u) {
        m_api->scene_commit(m_scene);
        m_api->simulator_commit(m_simulator);
        return {};
    }

    std::vector<IPLVector3> ipl_verts(mesh.vertices_source.size());
    for (size_t i = 0; i < mesh.vertices_source.size(); ++i) {
        ipl_verts[i] = to_ipl_v(to_ipl_pos(mesh.vertices_source[i]));
    }

    const size_t tri_count = mesh.indices.size() / 3u;
    std::vector<IPLTriangle> ipl_tris(tri_count);
    std::vector<IPLint32> ipl_mat_indices(tri_count, 0);
    for (size_t t = 0; t < tri_count; ++t) {
        ipl_tris[t].indices[0] = static_cast<IPLint32>(mesh.indices[t * 3u + 0u]);
        ipl_tris[t].indices[1] = static_cast<IPLint32>(mesh.indices[t * 3u + 1u]);
        ipl_tris[t].indices[2] = static_cast<IPLint32>(mesh.indices[t * 3u + 2u]);
        if (t < mesh.material_indices.size()) {
            ipl_mat_indices[t] = static_cast<IPLint32>(mesh.material_indices[t]);
        }
    }

    std::vector<IPLMaterial> ipl_mats;
    if (mesh.materials.empty()) {
        const auto def = acoustic_material_for_preset(formats::AcousticMaterialPreset::Generic);
        IPLMaterial m{};
        std::memcpy(m.absorption, def.absorption.data(), sizeof(m.absorption));
        m.scattering = def.scattering;
        std::memcpy(m.transmission, def.transmission.data(), sizeof(m.transmission));
        ipl_mats.push_back(m);
    } else {
        ipl_mats.resize(mesh.materials.size());
        for (size_t i = 0; i < mesh.materials.size(); ++i) {
            std::memcpy(ipl_mats[i].absorption, mesh.materials[i].absorption.data(), sizeof(ipl_mats[i].absorption));
            ipl_mats[i].scattering = mesh.materials[i].scattering;
            std::memcpy(ipl_mats[i].transmission, mesh.materials[i].transmission.data(),
                        sizeof(ipl_mats[i].transmission));
        }
    }

    IPLStaticMeshSettings sm_settings{};
    sm_settings.numVertices = static_cast<IPLint32>(ipl_verts.size());
    sm_settings.numTriangles = static_cast<IPLint32>(ipl_tris.size());
    sm_settings.numMaterials = static_cast<IPLint32>(ipl_mats.size());
    sm_settings.vertices = ipl_verts.data();
    sm_settings.triangles = ipl_tris.data();
    sm_settings.materialIndices = ipl_mat_indices.data();
    sm_settings.materials = ipl_mats.data();

    if (m_api->static_mesh_create(m_scene, &sm_settings, &m_static_mesh) != IPL_STATUS_SUCCESS || !m_static_mesh) {
        return make_error(ErrorCode::Internal, "iplStaticMeshCreate failed");
    }
    m_api->static_mesh_add(m_static_mesh, m_scene);
    m_api->scene_commit(m_scene);
    m_api->simulator_set_scene(m_simulator, m_scene);
    m_api->simulator_commit(m_simulator);
    return {};
#endif
}

VoidResult SteamAudioAcoustics::load_or_bake_probes(const AcousticMeshData& mesh, std::atomic<bool>& cancel_flag) {
#ifndef SLW_HAS_STEAM_AUDIO_HEADERS
    (void)mesh;
    (void)cancel_flag;
    return make_error(ErrorCode::UnsupportedFeature, "Steam Audio headers disabled");
#else
    if (!m_initialized || !m_api || !m_context || !m_scene || !m_simulator) {
        return make_error(ErrorCode::InvalidFormat, "SteamAudioAcoustics not initialized");
    }
    if (m_params.quality != AcousticsQuality::High) {
        return {};
    }

    m_loaded_probes_from_cache = false;
    if (m_probe_batch) {
        m_api->simulator_remove_probe_batch(m_simulator, m_probe_batch);
        m_api->probe_batch_release(&m_probe_batch);
        m_probe_batch = nullptr;
        m_probe_count.store(0u, std::memory_order_relaxed);
    }

    std::filesystem::path cache_file;
    if (!m_params.cache_dir.empty() && !m_params.map_stem.empty()) {
        cache_file = m_params.cache_dir / "acoustics" /
                     std::format("{}_r{}_{:016x}_v1.iplp", m_params.map_stem, m_params.map_revision,
                                 mesh.geometry_hash);
    }

    // 1. Try loading from disk cache (strict 64 MiB cap)
    constexpr size_t k_max_cache_bytes = 64ull * 1024ull * 1024ull;
    std::error_code exist_ec;
    if (!cache_file.empty() && std::filesystem::exists(cache_file, exist_ec) && !exist_ec) {
        std::error_code ec;
        const auto fsize = std::filesystem::file_size(cache_file, ec);
        if (!ec && fsize > 0 && fsize <= k_max_cache_bytes) {
            std::ifstream ifs(cache_file, std::ios::binary);
            std::vector<IPLbyte> buf(static_cast<size_t>(fsize));
            if (ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(fsize))) {
                IPLSerializedObjectSettings so_settings{};
                so_settings.data = buf.data();
                so_settings.size = buf.size();
                IPLSerializedObject so = nullptr;
                if (m_api->serialized_object_create(m_context, &so_settings, &so) == IPL_STATUS_SUCCESS && so) {
                    IPLProbeBatch batch = nullptr;
                    if (m_api->probe_batch_load(m_context, so, &batch) == IPL_STATUS_SUCCESS && batch) {
                        const IPLint32 np = m_api->probe_batch_get_num_probes(batch);
                        if (np > 0) {
                            m_api->probe_batch_commit(batch);
                            m_probe_batch = batch;
                            m_probe_count.store(static_cast<uint32_t>(np), std::memory_order_relaxed);
                            m_loaded_probes_from_cache = true;
                            m_api->simulator_add_probe_batch(m_simulator, m_probe_batch);
                            m_api->simulator_commit(m_simulator);
                            m_api->serialized_object_release(&so);
                            return {};
                        }
                        m_api->probe_batch_release(&batch);
                    }
                    m_api->serialized_object_release(&so);
                }
            }
        }
        log::warn("Acoustic probe cache '{}' was corrupt or empty; regenerating", cache_file.string());
    }

    if (cancel_flag.load(std::memory_order_relaxed) || mesh.vertices_source.empty()) {
        return {};
    }

    // 2. Generate probes over mesh bounding box
    m_probe_bake_in_progress.store(true, std::memory_order_relaxed);
    struct BakeGuard {
        std::atomic<bool>& flag;
        ~BakeGuard() { flag.store(false, std::memory_order_relaxed); }
    } guard{ m_probe_bake_in_progress };

    glm::vec3 bmin(std::numeric_limits<float>::max());
    glm::vec3 bmax(std::numeric_limits<float>::lowest());
    for (const auto& v : mesh.vertices_source) {
        const auto iv = to_ipl_pos(v);
        bmin = glm::min(bmin, glm::vec3(iv.x, iv.y, iv.z));
        bmax = glm::max(bmax, glm::vec3(iv.x, iv.y, iv.z));
    }
    const glm::vec3 center = 0.5f * (bmin + bmax);
    const glm::vec3 extent = glm::max(bmax - bmin, glm::vec3(2.0f));

    IPLProbeArray probe_array = nullptr;
    if (m_api->probe_array_create(m_context, &probe_array) != IPL_STATUS_SUCCESS || !probe_array) {
        return make_error(ErrorCode::Internal, "iplProbeArrayCreate failed");
    }

    IPLProbeGenerationParams gen{};
    gen.type = IPL_PROBEGENERATIONTYPE_UNIFORMFLOOR;
    gen.spacing = 3.0f;
    gen.height = 1.5f;
    // Steam Audio maps the unit cube [0, 1]^3 via transform -> [bmin, bmin + extent]
    std::memset(&gen.transform, 0, sizeof(gen.transform));
    gen.transform.elements[0][0] = extent.x;
    gen.transform.elements[1][1] = extent.y;
    gen.transform.elements[2][2] = extent.z;
    gen.transform.elements[3][3] = 1.0f;
    gen.transform.elements[0][3] = bmin.x;
    gen.transform.elements[1][3] = bmin.y;
    gen.transform.elements[2][3] = bmin.z;
    m_api->probe_array_generate_probes(probe_array, m_scene, &gen);

    IPLProbeBatch batch = nullptr;
    if (m_api->probe_batch_create(m_context, &batch) != IPL_STATUS_SUCCESS || !batch) {
        m_api->probe_array_release(&probe_array);
        return make_error(ErrorCode::Internal, "iplProbeBatchCreate failed");
    }

    m_used_fallback_probes = false;
    const IPLint32 generated = m_api->probe_array_get_num_probes(probe_array);
    if (generated > 0) {
        const uint32_t stride =
            (static_cast<uint32_t>(generated) > k_max_probes)
                ? ((static_cast<uint32_t>(generated) + k_max_probes - 1u) / k_max_probes)
                : 1u;
        for (IPLint32 i = 0; i < generated; i += static_cast<IPLint32>(stride)) {
            IPLSphere probe = m_api->probe_array_get_probe(probe_array, i);
            m_api->probe_batch_add_probe(batch, probe);
        }
    } else {
        m_used_fallback_probes = true;
        // Fallback interior probes for synthetic / un-floored meshes
        for (int ix = -1; ix <= 1; ++ix) {
            for (int iz = -1; iz <= 1; ++iz) {
                IPLSphere probe{};
                probe.center = IPLVector3{ center.x + static_cast<float>(ix) * (extent.x * 0.25f), center.y,
                                           center.z + static_cast<float>(iz) * (extent.z * 0.25f) };
                probe.radius = 2.0f;
                m_api->probe_batch_add_probe(batch, probe);
            }
        }
    }
    m_api->probe_array_release(&probe_array);
    m_api->probe_batch_commit(batch);

    if (cancel_flag.load(std::memory_order_relaxed)) {
        m_api->probe_batch_release(&batch);
        return {};
    }

    // 3. Bake pathing visibility graph (cancellable via progress callback)
    IPLPathBakeParams bake_params{};
    bake_params.scene = m_scene;
    bake_params.probeBatch = batch;
    bake_params.identifier.type = IPL_BAKEDDATATYPE_PATHING;
    bake_params.identifier.variation = IPL_BAKEDDATAVARIATION_DYNAMIC;
    bake_params.numSamples = 16;
    bake_params.radius = 0.5f;
    bake_params.threshold = 0.5f;
    bake_params.visRange = 50.0f;
    bake_params.pathRange = 100.0f;
    bake_params.numThreads = 2;

    BakeProgressCtx pctx{ m_api, m_context, &cancel_flag };
    m_api->path_baker_bake(m_context, &bake_params, &path_bake_progress_cb, &pctx);

    if (cancel_flag.load(std::memory_order_relaxed)) {
        m_api->probe_batch_release(&batch);
        return {};
    }

    m_api->probe_batch_commit(batch);
    const IPLint32 final_count = m_api->probe_batch_get_num_probes(batch);
    m_probe_batch = batch;
    m_probe_count.store(static_cast<uint32_t>(std::max(0, final_count)), std::memory_order_relaxed);
    m_api->simulator_add_probe_batch(m_simulator, m_probe_batch);
    m_api->simulator_commit(m_simulator);

    // 4. Persist baked probe batch to disk cache atomically
    if (!cache_file.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cache_file.parent_path(), ec);
        IPLSerializedObjectSettings so_settings{};
        IPLSerializedObject so = nullptr;
        if (m_api->serialized_object_create(m_context, &so_settings, &so) == IPL_STATUS_SUCCESS && so) {
            m_api->probe_batch_save(m_probe_batch, so);
            const IPLsize sz = m_api->serialized_object_get_size(so);
            const IPLbyte* data = m_api->serialized_object_get_data(so);
            if (data && sz > 0 && sz <= k_max_cache_bytes) {
                const auto tmp = cache_file.string() + ".tmp";
                std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
                if (ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(sz))) {
                    ofs.close();
                    std::filesystem::rename(tmp, cache_file, ec);
                    if (ec) {
                        std::filesystem::copy_file(tmp, cache_file, std::filesystem::copy_options::overwrite_existing,
                                                   ec);
                        std::filesystem::remove(tmp, ec);
                    }
                }
            }
            m_api->serialized_object_release(&so);
        }
    }

    return {};
#endif
}

float SteamAudioAcoustics::evaluate_direct_occlusion_sync(const glm::vec3& listener_source,
                                                          const glm::vec3& source_pos_source) {
#ifndef SLW_HAS_STEAM_AUDIO_HEADERS
    (void)listener_source;
    (void)source_pos_source;
    return 1.0f;
#else
    // Caller invariant: must not run concurrently with worker_loop() (unsynchronized m_simulator / m_active_sim_source_count).
    if (!m_initialized || !m_api || !m_simulator || !m_sim_sources[0] || m_worker.joinable()) {
        return 1.0f;
    }

    IPLSimulationSharedInputs shared{};
    shared.listener = make_ipl_coords(listener_source, { 1, 0, 0 }, { 0, 0, 1 });
    m_api->simulator_set_shared_inputs(m_simulator, IPL_SIMULATIONFLAGS_DIRECT, &shared);

    IPLSimulationInputs in{};
    in.flags = IPL_SIMULATIONFLAGS_DIRECT;
    in.directFlags = static_cast<IPLDirectSimulationFlags>(IPL_DIRECTSIMULATIONFLAGS_OCCLUSION |
                                                           IPL_DIRECTSIMULATIONFLAGS_TRANSMISSION |
                                                           IPL_DIRECTSIMULATIONFLAGS_AIRABSORPTION);
    in.source = make_ipl_coords(source_pos_source, { 1, 0, 0 }, { 0, 0, 1 });
    in.occlusionType = IPL_OCCLUSIONTYPE_VOLUMETRIC;
    in.occlusionRadius = (m_params.quality == AcousticsQuality::High) ? 0.5f : 0.35f;
    in.numOcclusionSamples = (m_params.quality == AcousticsQuality::High) ? 64 : 16;
    in.numTransmissionRays = 4;
    in.airAbsorptionModel.type = IPL_AIRABSORPTIONTYPE_DEFAULT;

    if (m_active_sim_source_count == 0u) {
        m_api->source_add(m_sim_sources[0], m_simulator);
        m_active_sim_source_count = 1u;
    }
    m_api->source_set_inputs(m_sim_sources[0], IPL_SIMULATIONFLAGS_DIRECT, &in);
    m_api->simulator_commit(m_simulator);
    m_api->simulator_run_direct(m_simulator);

    IPLSimulationOutputs out{};
    m_api->source_get_outputs(m_sim_sources[0], IPL_SIMULATIONFLAGS_DIRECT, &out);
    return std::clamp(out.direct.occlusion, 0.0f, 1.0f);
#endif
}

void SteamAudioAcoustics::submit_sim_input(const AcousticSimInput& input) {
    {
        std::lock_guard<std::mutex> lock(m_input_mutex);
        m_latest_input = input;
        m_has_new_input = true;
    }
    m_input_cv.notify_one();
}

bool SteamAudioAcoustics::try_read_sim_output(AcousticSimOutput& out) const noexcept {
    std::unique_lock<std::mutex> lock(m_output_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    out = m_latest_output;
    return true;
}

void SteamAudioAcoustics::start_worker() {
    if (!m_initialized || m_worker.joinable()) return;
    m_worker = std::jthread([this](std::stop_token st) { worker_loop(st); });
}

void SteamAudioAcoustics::stop_worker() {
    if (m_worker.joinable()) {
        m_worker.request_stop();
        m_input_cv.notify_all();
        m_worker.join();
    }
}

void SteamAudioAcoustics::worker_loop(std::stop_token st) {
#ifndef SLW_HAS_STEAM_AUDIO_HEADERS
    (void)st;
#else
    using Clock = std::chrono::steady_clock;
    auto last_refl = Clock::now() - std::chrono::seconds(1);

    while (!st.stop_requested()) {
        AcousticSimInput input{};
        {
            std::unique_lock<std::mutex> lock(m_input_mutex);
            m_input_cv.wait_for(lock, std::chrono::milliseconds(65),
                                [&]() { return st.stop_requested() || m_has_new_input; });
            if (st.stop_requested()) break;
            if (!m_has_new_input) continue;
            input = m_latest_input;
            m_has_new_input = false;
        }

        if (!m_initialized || !m_api || !m_simulator) break;

        const AcousticsQuality cur_q = m_quality.load(std::memory_order_acquire);
        if (cur_q == AcousticsQuality::Off) continue;
        const bool is_high = (cur_q == AcousticsQuality::High);
        const auto refl_interval = is_high ? std::chrono::milliseconds(75) : std::chrono::milliseconds(150);
        const bool has_probes =
            (is_high && m_pathing_enabled && m_probe_batch != nullptr && m_probe_count.load(std::memory_order_relaxed) > 0u);
        const auto now = Clock::now();
        const bool run_refl = (now - last_refl >= refl_interval);

        IPLSimulationSharedInputs shared{};
        shared.listener = make_ipl_coords(input.listener_pos, input.listener_forward, input.listener_up);
        shared.numRays = std::min(is_high ? 4096 : 1024, m_max_num_rays);
        shared.numBounces = is_high ? 8 : 4;
        shared.duration = std::min(is_high ? 2.0f : 1.0f, m_max_duration);
        shared.order = std::min(is_high ? 2 : 1, m_max_order);
        shared.irradianceMinDistance = 1.0f;

        IPLSimulationFlags active_flags = IPL_SIMULATIONFLAGS_DIRECT;
        if (run_refl) active_flags = static_cast<IPLSimulationFlags>(active_flags | IPL_SIMULATIONFLAGS_REFLECTIONS);
        if (has_probes) active_flags = static_cast<IPLSimulationFlags>(active_flags | IPL_SIMULATIONFLAGS_PATHING);
        m_api->simulator_set_shared_inputs(m_simulator, active_flags, &shared);

        const uint32_t count = std::min(input.source_count, k_max_acoustic_sources);
        while (m_active_sim_source_count < count) {
            m_api->source_add(m_sim_sources[m_active_sim_source_count], m_simulator);
            ++m_active_sim_source_count;
        }
        while (m_active_sim_source_count > count) {
            --m_active_sim_source_count;
            m_api->source_remove(m_sim_sources[m_active_sim_source_count], m_simulator);
        }

        for (uint32_t i = 0; i < count; ++i) {
            IPLSimulationInputs sin{};
            sin.flags = static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT |
                                                        (has_probes ? IPL_SIMULATIONFLAGS_PATHING : 0));
            sin.directFlags = static_cast<IPLDirectSimulationFlags>(IPL_DIRECTSIMULATIONFLAGS_OCCLUSION |
                                                                    IPL_DIRECTSIMULATIONFLAGS_TRANSMISSION |
                                                                    IPL_DIRECTSIMULATIONFLAGS_AIRABSORPTION);
            sin.source = make_ipl_coords(input.sources[i].pos_source, { 1, 0, 0 }, { 0, 0, 1 });
            sin.occlusionType = IPL_OCCLUSIONTYPE_VOLUMETRIC;
            sin.occlusionRadius = is_high ? 0.5f : 0.35f;
            sin.numOcclusionSamples = std::min(is_high ? 64 : 16, m_max_occlusion_samples);
            sin.numTransmissionRays = 4;
            sin.airAbsorptionModel.type = IPL_AIRABSORPTIONTYPE_DEFAULT;
            if (has_probes) {
                sin.pathingProbes = m_probe_batch;
                sin.visRadius = 0.5f;
                sin.visThreshold = 0.5f;
                sin.visRange = 50.0f;
                sin.pathingOrder = 1;
                sin.enableValidation = IPL_TRUE;
                sin.findAlternatePaths = IPL_TRUE;
            }
            m_api->source_set_inputs(m_sim_sources[i], sin.flags, &sin);
        }

        if (run_refl && m_reverb_source) {
            IPLSimulationInputs rin{};
            rin.flags = IPL_SIMULATIONFLAGS_REFLECTIONS;
            rin.source = shared.listener;
            rin.reverbScale[0] = 1.0f;
            rin.reverbScale[1] = 1.0f;
            rin.reverbScale[2] = 1.0f;
            m_api->source_set_inputs(m_reverb_source, IPL_SIMULATIONFLAGS_REFLECTIONS, &rin);
        }

        m_api->simulator_commit(m_simulator);
        m_api->simulator_run_direct(m_simulator);
        if (run_refl) {
            m_api->simulator_run_reflections(m_simulator);
            last_refl = now;
        }
        if (has_probes) {
            m_api->simulator_run_pathing(m_simulator);
        }

        AcousticSimOutput out{};
        out.voice_count = count;
        for (uint32_t i = 0; i < count; ++i) {
            IPLSimulationOutputs sout{};
            m_api->source_get_outputs(
                m_sim_sources[i],
                static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT |
                                                (has_probes ? IPL_SIMULATIONFLAGS_PATHING : 0)),
                &sout);
            auto& v = out.voices[i];
            v.voice_id = input.sources[i].voice_id;
            v.occlusion = std::clamp(sout.direct.occlusion, 0.0f, 1.0f);
            for (int b = 0; b < 3; ++b) {
                v.transmission[static_cast<size_t>(b)] = std::clamp(sout.direct.transmission[b], 0.0f, 1.0f);
                v.air_absorption[static_cast<size_t>(b)] = std::clamp(sout.direct.airAbsorption[b], 0.0f, 1.0f);
            }
            if (has_probes && sout.pathing.shCoeffs != nullptr) {
                v.has_path = true;
                for (int b = 0; b < 3; ++b) {
                    v.path_eq[static_cast<size_t>(b)] = std::clamp(sout.pathing.eqCoeffs[b], 0.0f, 1.0f);
                }
                for (int c = 0; c < 4; ++c) {
                    v.path_sh_coeffs[static_cast<size_t>(c)] = sout.pathing.shCoeffs[c];
                }
            }
        }

        if (m_reverb_source) {
            IPLSimulationOutputs rout{};
            m_api->source_get_outputs(m_reverb_source, IPL_SIMULATIONFLAGS_REFLECTIONS, &rout);
            out.has_reverb = true;
            for (int b = 0; b < 3; ++b) {
                out.reverb_times[static_cast<size_t>(b)] = std::clamp(rout.reflections.reverbTimes[b], 0.05f, 4.0f);
                out.reverb_eq[static_cast<size_t>(b)] = std::clamp(rout.reflections.eq[b], 0.0f, 1.0f);
            }
        }

        {
            std::lock_guard<std::mutex> lock(m_output_mutex);
            m_latest_output = out;
        }
    }
#endif
}

void SteamAudioAcoustics::shutdown() {
    stop_worker();

#ifdef SLW_HAS_STEAM_AUDIO_HEADERS
    if (m_api && m_api->is_loaded()) {
        if (m_reverb_source) {
            if (m_simulator) m_api->source_remove(m_reverb_source, m_simulator);
            m_api->source_release(&m_reverb_source);
            m_reverb_source = nullptr;
        }
        for (uint32_t i = 0; i < k_max_acoustic_sources; ++i) {
            auto& s = m_sim_sources[i];
            if (s) {
                if (m_simulator && i < m_active_sim_source_count) {
                    m_api->source_remove(s, m_simulator);
                }
                m_api->source_release(&s);
                s = nullptr;
            }
        }
        m_active_sim_source_count = 0u;
        if (m_probe_batch) {
            if (m_simulator) m_api->simulator_remove_probe_batch(m_simulator, m_probe_batch);
            m_api->probe_batch_release(&m_probe_batch);
            m_probe_batch = nullptr;
        }
        if (m_simulator) {
            m_api->simulator_commit(m_simulator);
            m_api->simulator_release(&m_simulator);
            m_simulator = nullptr;
        }
        if (m_hrtf) {
            m_api->hrtf_release(&m_hrtf);
            m_hrtf = nullptr;
        }
        if (m_static_mesh) {
            if (m_scene) m_api->static_mesh_remove(m_static_mesh, m_scene);
            m_api->static_mesh_release(&m_static_mesh);
            m_static_mesh = nullptr;
        }
        if (m_scene) {
            m_api->scene_release(&m_scene);
            m_scene = nullptr;
        }
        if (m_embree) {
            m_api->embree_device_release(&m_embree);
            m_embree = nullptr;
        }
        if (m_context) {
            m_api->context_release(&m_context);
            m_context = nullptr;
        }
    }
#endif

    m_api = nullptr;
    m_initialized = false;
    m_embree_active = false;
    m_loaded_probes_from_cache = false;
    m_used_fallback_probes = false;
    m_probe_count.store(0u, std::memory_order_relaxed);
    m_probe_bake_in_progress.store(false, std::memory_order_relaxed);
}

} // namespace slw::audio
