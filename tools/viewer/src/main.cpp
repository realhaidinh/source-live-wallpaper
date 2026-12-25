#include "slw/core/config.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"
#include "slw/renderer/renderer.hpp"
#include "slw/rhi/vulkan/vk_device.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/sim/sim_snapshot.hpp"
#include "slw/sim/sim_world.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <windows.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
    std::filesystem::path hl2Dir;
    std::filesystem::path configPath;
    std::string mapName;
    std::string previewModel;
    std::string previewSeq;
    float animTime = 0.0f;
    std::filesystem::path screenshotPath;
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t maxFrames = 0;
    uint32_t benchFrames = 0;
    uint32_t stressLights = 0;
    uint32_t stressEntities = 0;
    std::optional<float> exposure;
    bool hasMapArg = false;
    bool showHelp = false;
    bool noCull = false;
    bool noPvs = false;
    bool noSky3D = false;
    bool noLm = false;
    bool debugClusters = false;
    float simTime = 0.0f;
};

void PrintUsage() {
    std::printf(
        "Usage: slw-viewer [options]\n"
        "  --hl2-dir <path>      Path to Half-Life 2 'hl2' directory (auto-detected if omitted)\n"
        "  --map <name>          Map name (default: background05)\n"
        "  --preview-model <mdl> Preview a single animated MDL (M9 GPU skinning test)\n"
        "  --seq <name>          Sequence name for --preview-model\n"
        "  --anim-time <sec>     Animation timestamp in seconds for --screenshot\n"
        "  --sim-time <sec>      Step SimWorld for N seconds before --screenshot/--bench (M10 AI)\n"
        "  --config <path>       TOML config file (camera_override, exposure, game_dir, map)\n"
        "  --exposure <val>      Tonemap exposure multiplier (finite >= 0, default: 1.0)\n"
        "  --width <px>          Viewport width in [1, 16384] (default: 1280)\n"
        "  --height <px>         Viewport height in [1, 16384] (default: 720)\n"
        "  --screenshot <path>   Render offscreen frame to 24-bit BMP and exit\n"
        "  --bench <n>           Benchmark N offscreen frames with GPU timestamps and exit\n"
        "  --frames <n>          Exit cleanly after N presented frames\n"
        "  --no-cull             Disable backface culling (debug)\n"
        "  --no-pvs              Bypass PVS visibility check (debug)\n"
        "  --no-sky3d            Disable 3D skybox pass (debug)\n"
        "  --no-lm               Disable lightmap sampling (debug)\n"
        "  --debug-clusters      Overlay clustered light count heatmap\n"
        "  --stress-lights <n>   Spawn N animated dynamic point/spot lights (0..1024)\n"
        "  --stress-entities <m> Spawn M animated stress ECS entities (0..4096)\n"
        "  -h, --help            Show this help message and exit\n");
}

bool ParseUint32Strict(const char* text, uint32_t& outVal) {
    if (!text || text[0] == '\0' || text[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    outVal = static_cast<uint32_t>(v);
    return true;
}

bool ParseFloatStrict(const char* text, float& outVal) {
    if (!text || text[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    outVal = v;
    return true;
}

bool ParseArgs(int argc, char** argv, CliOptions& opt) {
    auto requireValue = [&](int& i, std::string_view flag) -> const char* {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "Missing value for %.*s\n", static_cast<int>(flag.size()), flag.data());
            PrintUsage();
            return nullptr;
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--hl2-dir") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            opt.hl2Dir = val;
        } else if (arg == "--map") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            opt.mapName = val;
            opt.hasMapArg = true;
        } else if (arg == "--preview-model") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            opt.previewModel = val;
        } else if (arg == "--seq") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            opt.previewSeq = val;
        } else if (arg == "--anim-time") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            if (!ParseFloatStrict(val, opt.animTime) || opt.animTime < 0.0f) {
                std::fprintf(stderr, "Invalid --anim-time value: '%s'\n", val);
                return false;
            }
        } else if (arg == "--sim-time") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            if (!ParseFloatStrict(val, opt.simTime) || opt.simTime < 0.0f) {
                std::fprintf(stderr, "Invalid --sim-time value: '%s'\n", val);
                return false;
            }
        } else if (arg == "--config") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            opt.configPath = val;
        } else if (arg == "--exposure") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            float e = 0.0f;
            if (!ParseFloatStrict(val, e) || e < 0.0f) {
                std::fprintf(stderr, "Invalid --exposure value: '%s' (expected finite >= 0)\n", val);
                return false;
            }
            opt.exposure = e;
        } else if (arg == "--width") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            if (!ParseUint32Strict(val, opt.width) || opt.width < 1 || opt.width > 16384) {
                std::fprintf(stderr, "Invalid --width value: '%s' (expected 1..16384)\n", val);
                return false;
            }
        } else if (arg == "--height") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            if (!ParseUint32Strict(val, opt.height) || opt.height < 1 || opt.height > 16384) {
                std::fprintf(stderr, "Invalid --height value: '%s' (expected 1..16384)\n", val);
                return false;
            }
        } else if (arg == "--screenshot") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            opt.screenshotPath = val;
        } else if (arg == "--bench") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            if (!ParseUint32Strict(val, opt.benchFrames) || opt.benchFrames < 1) {
                std::fprintf(stderr, "Invalid --bench value: '%s' (expected >= 1)\n", val);
                return false;
            }
        } else if (arg == "--frames") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            if (!ParseUint32Strict(val, opt.maxFrames)) {
                std::fprintf(stderr, "Invalid --frames value: '%s'\n", val);
                return false;
            }
        } else if (arg == "--no-cull") {
            opt.noCull = true;
        } else if (arg == "--no-pvs") {
            opt.noPvs = true;
        } else if (arg == "--no-sky3d") {
            opt.noSky3D = true;
        } else if (arg == "--no-lm") {
            opt.noLm = true;
        } else if (arg == "--debug-clusters") {
            opt.debugClusters = true;
        } else if (arg == "--stress-lights") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            if (!ParseUint32Strict(val, opt.stressLights) || opt.stressLights > 1024u) {
                std::fprintf(stderr, "Invalid --stress-lights value: '%s' (expected 0..1024)\n", val);
                return false;
            }
        } else if (arg == "--stress-entities") {
            const char* val = requireValue(i, arg);
            if (!val) return false;
            if (!ParseUint32Strict(val, opt.stressEntities) || opt.stressEntities > 4096u) {
                std::fprintf(stderr, "Invalid --stress-entities value: '%s' (expected 0..4096)\n", val);
                return false;
            }
        } else if (arg == "-h" || arg == "--help") {
            opt.showHelp = true;
            PrintUsage();
            return true;
        } else {
            std::fprintf(stderr, "Unknown argument: %.*s\n", static_cast<int>(arg.size()), arg.data());
            PrintUsage();
            return false;
        }
    }
    return true;
}

bool WriteBmp24(const std::filesystem::path& path, uint32_t width, uint32_t height, const std::vector<uint8_t>& bgra) {
    if (bgra.size() < static_cast<size_t>(width) * height * 4u) return false;
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    const uint32_t rowStride = ((width * 3u) + 3u) & ~3u;
    const uint32_t imageBytes = rowStride * height;
    const uint32_t fileSize = 54u + imageBytes;

    uint8_t hdr[54]{};
    hdr[0] = 'B'; hdr[1] = 'M';
    hdr[2] = static_cast<uint8_t>(fileSize & 0xFFu);
    hdr[3] = static_cast<uint8_t>((fileSize >> 8u) & 0xFFu);
    hdr[4] = static_cast<uint8_t>((fileSize >> 16u) & 0xFFu);
    hdr[5] = static_cast<uint8_t>((fileSize >> 24u) & 0xFFu);
    hdr[10] = 54;
    hdr[14] = 40;
    hdr[18] = static_cast<uint8_t>(width & 0xFFu);
    hdr[19] = static_cast<uint8_t>((width >> 8u) & 0xFFu);
    hdr[20] = static_cast<uint8_t>((width >> 16u) & 0xFFu);
    hdr[21] = static_cast<uint8_t>((width >> 24u) & 0xFFu);
    // Negative height = top-down BMP rows matching row 0 = top of screen
    const int32_t negH = -static_cast<int32_t>(height);
    hdr[22] = static_cast<uint8_t>(negH & 0xFF);
    hdr[23] = static_cast<uint8_t>((negH >> 8) & 0xFF);
    hdr[24] = static_cast<uint8_t>((negH >> 16) & 0xFF);
    hdr[25] = static_cast<uint8_t>((negH >> 24) & 0xFF);
    hdr[26] = 1;
    hdr[28] = 24;
    hdr[34] = static_cast<uint8_t>(imageBytes & 0xFFu);
    hdr[35] = static_cast<uint8_t>((imageBytes >> 8u) & 0xFFu);
    hdr[36] = static_cast<uint8_t>((imageBytes >> 16u) & 0xFFu);
    hdr[37] = static_cast<uint8_t>((imageBytes >> 24u) & 0xFFu);

    std::ofstream ofs(path, std::ios::out | std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));

    std::vector<uint8_t> row(rowStride, 0u);
    for (uint32_t y = 0; y < height; ++y) {
        const size_t srcRow = static_cast<size_t>(y) * width * 4u;
        for (uint32_t x = 0; x < width; ++x) {
            row[x * 3u + 0u] = bgra[srcRow + x * 4u + 0u]; // B
            row[x * 3u + 1u] = bgra[srcRow + x * 4u + 1u]; // G
            row[x * 3u + 2u] = bgra[srcRow + x * 4u + 2u]; // R
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(rowStride));
        if (!ofs) break;
    }

    const bool writeOk = ofs.good();
    ofs.close();
    if (!writeOk || ofs.fail()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return false;
    }
    return true;
}

struct ViewerState {
    bool running = true;
    bool resized = false;
    bool rightMouseDown = false;
    POINT lastMouse{};
    uint32_t width = 1280;
    uint32_t height = 720;
    slw::renderer::CameraParams* camera = nullptr;
};

LRESULT CALLBACK ViewerWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* st = reinterpret_cast<ViewerState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        st = static_cast<ViewerState*>(cs->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(st));
        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }

    if (st) {
        switch (msg) {
        case WM_CLOSE:
            st->running = false;
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            st->running = false;
            PostQuitMessage(0);
            return 0;
        case WM_SIZE:
            st->width = LOWORD(lParam);
            st->height = HIWORD(lParam);
            st->resized = true;
            return 0;
        case WM_KEYDOWN:
            if (wParam == VK_ESCAPE) {
                st->running = false;
                PostQuitMessage(0);
            }
            return 0;
        case WM_RBUTTONDOWN:
            st->rightMouseDown = true;
            GetCursorPos(&st->lastMouse);
            SetCapture(hwnd);
            return 0;
        case WM_RBUTTONUP:
            st->rightMouseDown = false;
            ReleaseCapture();
            return 0;
        case WM_KILLFOCUS:
        case WM_CAPTURECHANGED:
            st->rightMouseDown = false;
            return 0;
        case WM_MOUSEMOVE:
            if (st->rightMouseDown && st->camera) {
                POINT cur{};
                GetCursorPos(&cur);
                const float dx = static_cast<float>(cur.x - st->lastMouse.x);
                const float dy = static_cast<float>(cur.y - st->lastMouse.y);
                st->lastMouse = cur;
                st->camera->angles.y -= dx * 0.2f; // yaw left (+)
                st->camera->angles.x = std::clamp(st->camera->angles.x + dy * 0.2f, -89.0f, 89.0f);
            }
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace

int main(int argc, char** argv) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    slw::log::SetLevel(slw::log::Level::Info);

    CliOptions opt{};
    if (!ParseArgs(argc, argv, opt)) {
        return 1;
    }
    if (opt.showHelp) {
        return 0;
    }

    slw::Config cfg{};
    if (!opt.configPath.empty()) {
        auto cfgRes = slw::LoadConfigFile(opt.configPath);
        if (!cfgRes) {
            slw::log::Error("Failed to load config '{}': {}", opt.configPath.string(), cfgRes.error().message);
            return 1;
        }
        cfg = std::move(*cfgRes);
    }

    const std::string mapName = opt.hasMapArg ? opt.mapName : cfg.map;
    const float exposure = opt.exposure.value_or(cfg.exposure);

    std::filesystem::path hl2Dir = !opt.hl2Dir.empty() ? opt.hl2Dir : cfg.gameDir;
    if (hl2Dir.empty()) {
        auto found = slw::vfs::FindHl2GameDir();
        if (!found) {
            slw::log::Error("Unable to auto-detect HL2: {} (pass --hl2-dir)", found.error().message);
            return 1;
        }
        hl2Dir = *found;
    }

    slw::log::Info("slw-viewer (M3) | map='{}' | {}x{} | exposure={:.2f} | hl2='{}'",
                   mapName, opt.width, opt.height, exposure, hl2Dir.string());

    // Load WorldScene from VFS before opening Vulkan window
    slw::vfs::FileSystem vfs;
    if (auto r = vfs.MountGameDirectory(hl2Dir); !r) {
        slw::log::Error("MountGameDirectory failed: {}", r.error().message);
        return 1;
    }

    const auto loadStart = std::chrono::steady_clock::now();
    slw::Result<slw::scene::WorldScene> sceneRes = slw::scene::WorldScene{};
    if (!opt.previewModel.empty()) {
        auto mdlRes = slw::formats::LoadStaticModelFromVfs(vfs, opt.previewModel);
        auto skelRes = slw::formats::LoadModelSkeletonFromVfs(vfs, opt.previewModel, true);
        if (!mdlRes || !skelRes) {
            slw::log::Error("Failed to load preview model '{}': {}",
                            opt.previewModel, !mdlRes ? mdlRes.error().message : skelRes.error().message);
            return 1;
        }
        slw::scene::WorldScene sc{};
        sc.mapName = opt.previewModel;
        const uint32_t skelIdx = 0u;
        const uint32_t numBones = static_cast<uint32_t>(skelRes->bones.size());
        int32_t initSeq = 0;
        if (!opt.previewSeq.empty()) {
            const int32_t f = skelRes->FindSequence(opt.previewSeq);
            if (f >= 0) initSeq = f;
            else slw::log::Warn("Sequence '{}' not found in '{}'; using seq 0", opt.previewSeq, opt.previewModel);
        }
        sc.skeletons.push_back(std::move(*skelRes));
        sc.sunLight = slw::scene::SunLightInfo{ glm::normalize(glm::vec3(0.6f, -0.4f, 0.7f)), glm::vec3(1.0f, 0.98f, 0.95f), 0.9f };

        std::unordered_map<std::string, uint32_t> texCache;
        auto loadTex = [&](const std::string& rawPath) -> uint32_t {
            const std::string norm = slw::formats::NormalizeTextureVtfPath(rawPath);
            if (norm.empty()) return slw::scene::kInvalidIndex;
            if (auto it = texCache.find(norm); it != texCache.end()) return it->second;
            auto vtfFile = vfs.ReadFile(norm);
            if (!vtfFile) return slw::scene::kInvalidIndex;
            auto vtfRes = slw::formats::ParseVtf(vtfFile->data);
            if (!vtfRes) return slw::scene::kInvalidIndex;
            slw::scene::SceneTexture st{};
            st.vtfPath = norm;
            st.isSrgb = !vtfRes->isHdrLinear;
            st.decoded = true;
            st.texture = std::move(*vtfRes);
            const uint32_t idx = static_cast<uint32_t>(sc.textures.size());
            sc.textures.push_back(std::move(st));
            texCache.emplace(norm, idx);
            return idx;
        };

        glm::vec3 mins(std::numeric_limits<float>::max());
        glm::vec3 maxs(std::numeric_limits<float>::lowest());
        const std::array<glm::vec3, 6> studioCube = {
            glm::vec3(0.55f), glm::vec3(0.35f), glm::vec3(0.45f),
            glm::vec3(0.45f), glm::vec3(0.65f), glm::vec3(0.25f)
        };

        for (const auto& mesh : mdlRes->meshes) {
            if (mesh.subModelIndex != 0u || mesh.vertices.empty() || mesh.indices.empty()) continue;
            const int32_t texIdx = mdlRes->ResolveTextureIndex(0, mesh.skinRefIndex);
            const std::string vmtPath = slw::formats::ResolveModelMaterialVmtPath(vfs, *mdlRes, texIdx);
            slw::scene::SceneMaterial sm{};
            sm.vmtPath = vmtPath;
            sm.shader = slw::formats::ShaderKind::VertexLitGeneric;
            if (!vmtPath.empty()) {
                if (auto vmtRes = slw::formats::LoadAndResolveVmt(vfs, vmtPath)) {
                    sm.baseTextureIdx = loadTex(vmtRes->baseTexture);
                    sm.alphaTest = vmtRes->alphaTest;
                    sm.alphaTestReference = vmtRes->alphaTestReference;
                    sm.translucent = vmtRes->translucent;
                    sm.noCull = vmtRes->noCull;
                    sm.selfIllum = vmtRes->selfIllum;
                    sm.color = vmtRes->color;
                    sm.alpha = vmtRes->alpha;
                    if (sm.translucent) sm.passKind = slw::scene::RenderPassKind::Translucent;
                    else if (sm.alphaTest) sm.passKind = slw::scene::RenderPassKind::AlphaTest;
                }
            }
            const uint32_t matIdx = static_cast<uint32_t>(sc.materials.size());
            sc.materials.push_back(std::move(sm));

            const uint32_t vBase = static_cast<uint32_t>(sc.skinnedVertices.size());
            const uint32_t iBase = static_cast<uint32_t>(sc.skinnedIndices.size());
            glm::vec3 bMin(std::numeric_limits<float>::max());
            glm::vec3 bMax(std::numeric_limits<float>::lowest());
            for (const auto& mv : mesh.vertices) {
                slw::scene::SkinnedVertex sv{};
                sv.position = mv.position;
                sv.normal = mv.normal;
                sv.uv = mv.uv;
                const uint8_t nb = std::min<uint8_t>(mv.numBones, 3u);
                glm::vec4 w(0.0f);
                std::array<uint32_t, 4> bi{ 0u, 0u, 0u, 0u };
                float wSum = 0.0f;
                for (uint8_t k = 0; k < nb; ++k) {
                    const float wk = std::max(0.0f, mv.boneWeights[k]);
                    w[k] = wk;
                    wSum += wk;
                    bi[k] = (numBones > 0u) ? std::min<uint32_t>(mv.boneIndices[k], numBones - 1u) : 0u;
                }
                if (wSum > 1e-5f) w /= wSum;
                else { w = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f); bi = { 0u, 0u, 0u, 0u }; }
                sv.boneWeights = w;
                sv.boneIndices = bi;
                bMin = glm::min(bMin, sv.position);
                bMax = glm::max(bMax, sv.position);
                sc.skinnedVertices.push_back(sv);
            }
            for (uint32_t idx : mesh.indices) sc.skinnedIndices.push_back(vBase + idx);
            mins = glm::min(mins, bMin);
            maxs = glm::max(maxs, bMax);

            slw::scene::PropBatch pb{};
            pb.firstIndex = iBase;
            pb.indexCount = static_cast<uint32_t>(mesh.indices.size());
            pb.materialIndex = matIdx;
            pb.passKind = sc.materials[matIdx].passKind;
            pb.cluster = -1;
            pb.isSkinned = true;
            pb.skeletonIndex = skelIdx;
            pb.entityId = 0u;
            pb.boundsMin = bMin;
            pb.boundsMax = bMax;
            pb.sortCenter = 0.5f * (bMin + bMax);
            pb.ambientCube = studioCube;
            sc.propBatches.push_back(pb);
        }

        slw::scene::DynamicEntityMeta meta{};
        meta.entityId = 0u;
        meta.localMins = mins;
        meta.localMaxs = maxs;
        meta.initialVisible = true;
        meta.cluster = -1;
        meta.skeletonIndex = skelIdx;
        meta.initialSequence = initSeq;
        sc.dynamicEntities.push_back(meta);
        sc.dynamicPropCount = 1u;
        sc.skinnedPropCount = 1u;

        const glm::vec3 center = 0.5f * (mins + maxs);
        const float radius = std::max(16.0f, glm::length(maxs - mins) * 0.55f);
        slw::formats::ResolvedCamera cam{};
        cam.origin = center + glm::vec3(radius * 2.2f, -radius * 0.5f, radius * 0.2f);
        cam.angles = glm::vec3(5.0f, 167.0f, 0.0f);
        cam.fov43 = 50.0f;
        sc.initialCamera = cam;
        sceneRes = std::move(sc);
    } else {
        sceneRes = slw::scene::LoadWorldSceneFromVfs(vfs, mapName);
    }
    if (!sceneRes) {
        slw::log::Error("LoadWorldSceneFromVfs('{}') failed: {}", mapName, sceneRes.error().message);
        return 1;
    }
    const float loadMs = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - loadStart).count();
    slw::log::Info("Scene loaded in {:.1f} ms", loadMs);

    slw::renderer::CameraParams camera{};
    camera.debugNoCull = opt.noCull;
    camera.debugNoPvs = opt.noPvs;
    camera.debugNoSky3D = opt.noSky3D;
    camera.debugNoLightmap = opt.noLm;

    if (cfg.cameraOverride.has_value()) {
        camera.origin = cfg.cameraOverride->origin;
        camera.angles = cfg.cameraOverride->angles;
        camera.fov43 = cfg.cameraOverride->fov;
        slw::log::Info("Using TOML camera_override: origin=({:.1f},{:.1f},{:.1f}) angles=({:.1f},{:.1f},{:.1f}) fov43={:.1f}",
                       camera.origin.x, camera.origin.y, camera.origin.z,
                       camera.angles.x, camera.angles.y, camera.angles.z, camera.fov43);
    } else if (sceneRes->initialCamera.has_value()) {
        camera.origin = sceneRes->initialCamera->origin;
        camera.angles = sceneRes->initialCamera->angles;
        camera.fov43 = sceneRes->initialCamera->fov43;
        slw::log::Info("Using map initialCamera: origin=({:.1f},{:.1f},{:.1f}) angles=({:.1f},{:.1f},{:.1f}) fov43={:.1f}",
                       camera.origin.x, camera.origin.y, camera.origin.z,
                       camera.angles.x, camera.angles.y, camera.angles.z, camera.fov43);
    }

    // Create Win32 window (hidden if taking an offscreen screenshot)
    ViewerState state{};
    state.width = opt.width;
    state.height = opt.height;
    state.camera = &camera;

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    constexpr wchar_t kClassName[] = L"SlwViewerWindowClass";

    WNDCLASSEXW wc{ sizeof(WNDCLASSEXW) };
    wc.lpfnWndProc = &ViewerWndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = kClassName;
    RegisterClassExW(&wc);

    RECT rc{ 0, 0, static_cast<LONG>(state.width), static_cast<LONG>(state.height) };
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);

    const DWORD winStyle = opt.screenshotPath.empty() ? (WS_OVERLAPPEDWINDOW | WS_VISIBLE) : WS_OVERLAPPEDWINDOW;
    HWND hwnd = CreateWindowExW(
        0, kClassName, L"Source Live Wallpaper — M3 Viewer",
        winStyle,
        CW_USEDEFAULT, CW_USEDEFAULT,
        rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, hInst, &state);

    if (!hwnd) {
        slw::log::Error("CreateWindowExW failed");
        return 1;
    }

    slw::rhi::vk::VkDeviceContext rhi;
    slw::rhi::vk::DeviceCreateInfo devInfo{};
    devInfo.hwnd = hwnd;
    devInfo.width = state.width;
    devInfo.height = state.height;
#ifndef NDEBUG
    devInfo.enableValidation = true;
#endif

    if (auto res = rhi.Initialize(devInfo); !res) {
        slw::log::Error("RHI init failed: {}", res.error().message);
        return 1;
    }

    slw::renderer::WorldRenderer renderer;
    if (auto res = renderer.Initialize(rhi, std::filesystem::path(SLW_SHADER_DIR)); !res) {
        slw::log::Error("WorldRenderer init failed: {}", res.error().message);
        return 1;
    }

    if (auto res = renderer.UploadScene(*sceneRes); !res) {
        slw::log::Error("WorldRenderer UploadScene failed: {}", res.error().message);
        return 1;
    }

    // Optional local SimWorld for --stress-lights / --stress-entities / --sim-time
    const bool useLocalSim = (opt.stressLights > 0u || opt.stressEntities > 0u || opt.simTime > 0.0f);
    slw::sim::SimWorld simWorld;
    slw::sim::SimSnapshot simSnap{};
    std::vector<slw::renderer::DynamicDrawTransform> dynamicTransforms;
    std::vector<slw::renderer::DynamicSpriteState> dynamicSprites;
    std::vector<slw::renderer::DynamicLightState> dynamicLights;
    std::vector<slw::renderer::DynamicAnimState> dynamicAnims;
    if (useLocalSim) {
        slw::sim::NavCollisionBvh navBvh;
        {
            std::vector<glm::vec3> colPos;
            std::vector<uint32_t> colIdx;
            slw::scene::ExtractSolidWorldTriangles(*sceneRes, colPos, colIdx);
            navBvh.Build(colPos, colIdx);
        }
        std::vector<slw::sim::EntityBounds> entBounds;
        std::vector<slw::sim::EntitySkeletonBinding> skelBindings;
        entBounds.reserve(sceneRes->dynamicEntities.size());
        for (const auto& de : sceneRes->dynamicEntities) {
            entBounds.push_back(slw::sim::EntityBounds{ de.entityId, de.localMins, de.localMaxs });
            if (de.skeletonIndex != slw::scene::kInvalidIndex) {
                skelBindings.push_back(slw::sim::EntitySkeletonBinding{
                    de.entityId,
                    de.skeletonIndex,
                    de.initialSequence,
                    de.holdAnimation,
                    de.randomAnimation,
                    de.playbackRate
                });
            }
        }
        simWorld.Load(sceneRes->entities, entBounds);
        if (!sceneRes->skeletons.empty() && !skelBindings.empty()) {
            simWorld.SetSkeletonData(sceneRes->skeletons, skelBindings);
        }
        simWorld.SetNavigationData(sceneRes->navGraph, std::move(navBvh));

        const auto basis = slw::math::QAngleToBasis(camera.angles);
        const glm::vec3 stressCenter = camera.origin + basis.forward * 280.0f;
        if (opt.stressLights > 0u) simWorld.SpawnStressLights(opt.stressLights, stressCenter);
        if (opt.stressEntities > 0u) simWorld.SpawnStressEntities(opt.stressEntities, stressCenter);

        const uint32_t steps = std::max<uint32_t>(1u, static_cast<uint32_t>(std::round(opt.simTime / slw::sim::kSimDt)));
        for (uint32_t s = 0; s < steps; ++s) {
            simWorld.Step(slw::sim::kSimDt);
        }
        simWorld.WriteSnapshot(simSnap);
        slw::log::Info("SimWorld stepped {:.2f}s ({} ticks): activeNPCs={}, transforms={}, anims={}, lights={}",
                       simWorld.SimTime(), steps, simWorld.ActiveNpcCount(),
                       simSnap.transforms.size(), simSnap.anims.size(), simSnap.lights.size());
    }

    auto fillFromSnapshot = [&](const slw::sim::SimSnapshot& snap) {
        dynamicTransforms.resize(snap.transforms.size());
        for (size_t i = 0; i < snap.transforms.size(); ++i) {
            const auto& t = snap.transforms[i];
            dynamicTransforms[i] = slw::renderer::DynamicDrawTransform{
                t.entityId,
                slw::sim::InterpolateTransformMatrix(t, 1.0f),
                t.visible,
                t.bodyGroup,
                t.templateEntityId
            };
        }
        dynamicSprites.resize(snap.sprites.size());
        for (size_t i = 0; i < snap.sprites.size(); ++i) {
            const auto& sp = snap.sprites[i];
            dynamicSprites[i] = slw::renderer::DynamicSpriteState{
                sp.entityId, sp.currPos, sp.color, sp.alpha, sp.scale, sp.visible, sp.renderMode
            };
        }
        dynamicLights.resize(snap.lights.size());
        for (size_t i = 0; i < snap.lights.size(); ++i) {
            const auto& lt = snap.lights[i];
            dynamicLights[i] = slw::renderer::DynamicLightState{
                lt.currPos,
                lt.currDir,
                lt.linearColor,
                lt.currIntensity,
                lt.radius,
                lt.kind,
                lt.flags,
                lt.constantAttn,
                lt.linearAttn,
                lt.quadraticAttn,
                lt.stopDot,
                lt.stopDot2
            };
        }
        dynamicAnims.resize(snap.anims.size());
        for (size_t i = 0; i < snap.anims.size(); ++i) {
            const auto& an = snap.anims[i];
            slw::renderer::DynamicAnimState dst{};
            dst.entityId = an.entityId;
            dst.skeletonIndex = an.skeletonIndex;
            dst.eval.sequence = an.seq;
            dst.eval.prevSequence = an.prevSeq;
            dst.eval.cycle = an.currCycle;
            dst.eval.prevCycle = an.prevSeqCurrCycle;
            dst.eval.blendWeight = an.currBlendWeight;
            dst.eval.poseParamCount = an.poseParamCount;
            for (uint32_t p = 0; p < dst.eval.poseParamCount && p < slw::scene::kMaxPoseParams; ++p) {
                dst.eval.poseParams[p] = an.currPoseParams[p];
            }
            dynamicAnims[i] = dst;
        }
    };

    // Release CPU scene buffers once uploaded
    *sceneRes = {};
    vfs.UnmountPakfile();

    // Offscreen screenshot verification mode
    if (!opt.screenshotPath.empty()) {
        if (auto rtRes = renderer.ResizeTargets(opt.width, opt.height); !rtRes) {
            slw::log::Error("ResizeTargets failed: {}", rtRes.error().message);
            return 1;
        }

        slw::rhi::TextureDesc td{};
        td.width = opt.width;
        td.height = opt.height;
        td.format = rhi.SwapchainFormat(); // Matches tonemapPipe format
        td.samples = slw::rhi::SampleCount::Count1;
        td.usage = slw::rhi::kTextureUsageColorAttachment | slw::rhi::kTextureUsageTransferSrc;
        td.registerBindless = false;

        auto capTex = rhi.CreateTexture(td);
        if (!capTex) {
            slw::log::Error("Failed to create offscreen screenshot texture: {}", capTex.error().message);
            return 1;
        }
        const auto capInfo = rhi.GetVkTexture(*capTex);

        slw::renderer::AtmosphereParams atmo{};
        atmo.timeSeconds = opt.animTime > 0.0f ? opt.animTime : opt.simTime;
        atmo.debugClusters = opt.debugClusters;
        if (useLocalSim) {
            fillFromSnapshot(simSnap);
            atmo.sprites = dynamicSprites;
            atmo.hasLightsOverride = true;
            atmo.lights = dynamicLights;
            atmo.anims = dynamicAnims;
        }

        slw::VoidResult recordStatus{};
        auto drawRes = rhi.SubmitOneShot([&](VkCommandBuffer cmd) {
            slw::renderer::RenderTargetView rtv{};
            rtv.image = capInfo.image;
            rtv.view = capInfo.view;
            rtv.width = opt.width;
            rtv.height = opt.height;
            rtv.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            rtv.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            recordStatus = renderer.RecordFrame(
                cmd, rtv, camera, exposure,
                useLocalSim ? std::span<const slw::renderer::DynamicDrawTransform>(dynamicTransforms) : std::span<const slw::renderer::DynamicDrawTransform>{},
                nullptr, &atmo);
        });
        if (!drawRes || !recordStatus) {
            slw::log::Error("Offscreen render failed: {}",
                            !drawRes ? drawRes.error().message : recordStatus.error().message);
            rhi.DestroyTexture(*capTex);
            return 1;
        }

        std::vector<uint8_t> pixels;
        uint32_t w = 0, h = 0;
        if (auto rb = rhi.ReadbackTextureBgra8(*capTex, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, pixels, w, h); !rb) {
            slw::log::Error("Readback failed: {}", rb.error().message);
            rhi.DestroyTexture(*capTex);
            return 1;
        }
        rhi.DestroyTexture(*capTex);

        if (!WriteBmp24(opt.screenshotPath, w, h, pixels)) {
            slw::log::Error("Failed to write BMP '{}'", opt.screenshotPath.string());
            return 1;
        }

        const auto& st = renderer.LastStats();
        slw::log::Info("Saved screenshot '{}' ({}x{}) | drawCalls={} (worldOpq={}, worldA2C={}, worldTrans={}, water={}, sprites={}, sky3D={}, cubes={})",
                       opt.screenshotPath.string(), w, h, st.drawCalls,
                       st.visibleWorldOpaque, st.visibleWorldAlphaTest, st.visibleWorldTranslucent,
                       st.visibleWater, st.visibleSprites, st.visibleSky3D, st.uploadedCubemaps);

        renderer.Shutdown();
        rhi.Shutdown();
        return 0;
    }

    // Offscreen GPU/CPU benchmark mode (--bench <n>)
    if (opt.benchFrames > 0) {
        if (auto rtRes = renderer.ResizeTargets(opt.width, opt.height); !rtRes) {
            slw::log::Error("ResizeTargets failed: {}", rtRes.error().message);
            return 1;
        }

        slw::rhi::TextureDesc td{};
        td.width = opt.width;
        td.height = opt.height;
        td.format = rhi.SwapchainFormat();
        td.samples = slw::rhi::SampleCount::Count1;
        td.usage = slw::rhi::kTextureUsageColorAttachment;
        td.registerBindless = false;
        auto capTex = rhi.CreateTexture(td);
        if (!capTex) {
            slw::log::Error("Failed to create bench target texture: {}", capTex.error().message);
            return 1;
        }
        const auto capInfo = rhi.GetVkTexture(*capTex);

        VkDevice dev = rhi.RawDevice();
        const float periodNs = rhi.TimestampPeriodNs();
        const uint32_t validBits = rhi.TimestampValidBits();
        const uint64_t tsMask = (validBits >= 64u) ? ~0ull : ((validBits > 0u) ? ((1ull << validBits) - 1ull) : 0ull);
        VkQueryPool qp = VK_NULL_HANDLE;
        if (periodNs > 0.0f && validBits > 0u) {
            VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
            qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpInfo.queryCount = 7;
            const VkResult qpRes = vkCreateQueryPool(dev, &qpInfo, nullptr, &qp);
            if (qpRes != VK_SUCCESS) {
                slw::log::Warn("vkCreateQueryPool failed (VkResult {}); GPU timing unavailable", static_cast<int>(qpRes));
                qp = VK_NULL_HANDLE;
            }
        }

        const uint32_t warmup = 10;
        const uint32_t total = warmup + opt.benchFrames;
        double gpuCullL = 0.0, gpuRefl = 0.0, gpuP1Opq = 0.0, gpuP1Sky = 0.0, gpuP2 = 0.0, gpuP3 = 0.0, gpuTot = 0.0, gpuMax = 0.0;
        double cpuCull = 0.0, cpuP1 = 0.0, cpuP2 = 0.0, cpuP3 = 0.0, cpuTot = 0.0, cpuMax = 0.0;
        double wallMsSum = 0.0;
        uint32_t validGpu = 0;
        uint32_t completedFrames = 0;
        bool benchFailed = false;
        slw::renderer::FrameGpuQuery fq{ qp, 0 };

        for (uint32_t i = 0; i < total; ++i) {
            slw::renderer::AtmosphereParams atmo{};
            atmo.debugClusters = opt.debugClusters;
            atmo.timeSeconds = static_cast<float>(i) * (1.0f / 60.0f);
            atmo.deltaTimeSeconds = 1.0f / 60.0f;
            if (useLocalSim) {
                simWorld.Step(slw::sim::kSimDt);
                simWorld.WriteSnapshot(simSnap);
                fillFromSnapshot(simSnap);
                atmo.sprites = dynamicSprites;
                atmo.hasLightsOverride = true;
                atmo.lights = dynamicLights;
                atmo.anims = dynamicAnims;
            }
            slw::VoidResult recordStatus{};
            const auto t0 = std::chrono::steady_clock::now();
            auto drawRes = rhi.SubmitOneShot([&](VkCommandBuffer cmd) {
                slw::renderer::RenderTargetView rtv{};
                rtv.image = capInfo.image;
                rtv.view = capInfo.view;
                rtv.width = opt.width;
                rtv.height = opt.height;
                rtv.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                rtv.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                recordStatus = renderer.RecordFrame(
                    cmd, rtv, camera, exposure,
                    useLocalSim ? std::span<const slw::renderer::DynamicDrawTransform>(dynamicTransforms) : std::span<const slw::renderer::DynamicDrawTransform>{},
                    (qp != VK_NULL_HANDLE) ? &fq : nullptr, &atmo);
            });
            const auto t1 = std::chrono::steady_clock::now();
            if (!drawRes || !recordStatus) {
                slw::log::Error("Bench render failed: {}",
                                !drawRes ? drawRes.error().message : recordStatus.error().message);
                benchFailed = true;
                break;
            }
            if (i < warmup) continue;

            const auto& st = renderer.LastStats();
            cpuCull += st.cpuCullMs;
            cpuP1 += st.cpuPass1Ms;
            cpuP2 += st.cpuPass2Ms;
            cpuP3 += st.cpuPass3Ms;
            cpuTot += st.cpuTotalRecordMs;
            cpuMax = std::max(cpuMax, st.cpuTotalRecordMs);
            wallMsSum += std::chrono::duration<double, std::milli>(t1 - t0).count();
            completedFrames += 1u;

            if (qp != VK_NULL_HANDLE) {
                uint64_t ts[7]{};
                if (vkGetQueryPoolResults(dev, qp, 0, 7, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    const double toMs = static_cast<double>(periodNs) * 1e-6;
                    const double cullL = static_cast<double>((ts[1] - ts[0]) & tsMask) * toMs;
                    const double refl  = static_cast<double>((ts[2] - ts[1]) & tsMask) * toMs;
                    const double p1Opq = static_cast<double>((ts[3] - ts[2]) & tsMask) * toMs;
                    const double p1Sky = static_cast<double>((ts[4] - ts[3]) & tsMask) * toMs;
                    const double p2    = static_cast<double>((ts[5] - ts[4]) & tsMask) * toMs;
                    const double p3    = static_cast<double>((ts[6] - ts[5]) & tsMask) * toMs;
                    const double tot   = cullL + refl + p1Opq + p1Sky + p2 + p3;
                    gpuCullL += cullL; gpuRefl += refl; gpuP1Opq += p1Opq; gpuP1Sky += p1Sky; gpuP2 += p2; gpuP3 += p3; gpuTot += tot;
                    gpuMax = std::max(gpuMax, tot);
                    validGpu += 1u;
                }
            }
        }

        if (!benchFailed && completedFrames > 0u) {
            const double n = static_cast<double>(completedFrames);
            const auto& st = renderer.LastStats();
            if (validGpu > 0u) {
                const double gn = static_cast<double>(validGpu);
                slw::log::Info(
                    "BENCH '{}' ({}x{}, {} frames, stressL={}, stressE={}) | draws={} (pipeBinds={}, push={} B) | "
                    "CPU rec avg={:.3f}ms max={:.3f}ms (cull={:.3f}, p1={:.3f}, p2={:.3f}, p3={:.3f}) | "
                    "GPU avg={:.3f}ms max={:.3f}ms (cull_l={:.3f}, refl={:.3f}, p1_opq={:.3f}, p1_sky={:.3f}, p2_water_trans={:.3f}, p3_tone={:.3f}) | "
                    "sync_wall={:.3f}ms",
                    mapName, opt.width, opt.height, completedFrames, opt.stressLights, opt.stressEntities,
                    st.drawCalls, st.pipelineBinds, st.pushConstantBytes,
                    cpuTot / n, cpuMax, cpuCull / n, cpuP1 / n, cpuP2 / n, cpuP3 / n,
                    gpuTot / gn, gpuMax, gpuCullL / gn, gpuRefl / gn, gpuP1Opq / gn, gpuP1Sky / gn, gpuP2 / gn, gpuP3 / gn,
                    wallMsSum / n);
            } else {
                slw::log::Info(
                    "BENCH '{}' ({}x{}, {} frames, stressL={}, stressE={}) | draws={} (pipeBinds={}, push={} B) | "
                    "CPU rec avg={:.3f}ms max={:.3f}ms (cull={:.3f}, p1={:.3f}, p2={:.3f}, p3={:.3f}) | "
                    "GPU n/a | sync_wall={:.3f}ms",
                    mapName, opt.width, opt.height, completedFrames, opt.stressLights, opt.stressEntities,
                    st.drawCalls, st.pipelineBinds, st.pushConstantBytes,
                    cpuTot / n, cpuMax, cpuCull / n, cpuP1 / n, cpuP2 / n, cpuP3 / n,
                    wallMsSum / n);
            }
        }

        if (qp != VK_NULL_HANDLE) vkDestroyQueryPool(dev, qp, nullptr);
        rhi.DestroyTexture(*capTex);
        renderer.Shutdown();
        rhi.Shutdown();
        return benchFailed ? 1 : 0;
    }

    // Interactive render loop
    const auto animStart = std::chrono::steady_clock::now();
    auto prevTime = animStart;
    uint32_t frameCount = 0;

    while (state.running) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                state.running = false;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!state.running) break;

        const auto now = std::chrono::steady_clock::now();
        const float dt = std::min(std::chrono::duration<float>(now - prevTime).count(), 0.1f);
        prevTime = now;

        // Fly camera controls (WASD + Q/E + Shift)
        if (GetForegroundWindow() == hwnd) {
            const float speed = (GetAsyncKeyState(VK_SHIFT) & 0x8000) ? 900.0f : 300.0f;
            const auto basis = slw::math::QAngleToBasis(camera.angles);
            if (GetAsyncKeyState('W') & 0x8000) camera.origin += basis.forward * (speed * dt);
            if (GetAsyncKeyState('S') & 0x8000) camera.origin -= basis.forward * (speed * dt);
            if (GetAsyncKeyState('A') & 0x8000) camera.origin += basis.left * (speed * dt);
            if (GetAsyncKeyState('D') & 0x8000) camera.origin -= basis.left * (speed * dt);
            if (GetAsyncKeyState('E') & 0x8000) camera.origin.z += speed * dt;
            if (GetAsyncKeyState('Q') & 0x8000) camera.origin.z -= speed * dt;
        }

        if (state.resized) {
            state.resized = false;
            if (auto r = rhi.ResizeSwapchain(state.width, state.height); !r) {
                slw::log::Error("ResizeSwapchain failed: {}", r.error().message);
                break;
            }
            if (rhi.SwapchainWidth() > 0 && rhi.SwapchainHeight() > 0) {
                if (auto r = renderer.ResizeTargets(rhi.SwapchainWidth(), rhi.SwapchainHeight()); !r) {
                    slw::log::Error("ResizeTargets failed: {}", r.error().message);
                    break;
                }
            }
        }

        if (rhi.SwapchainWidth() == 0 || rhi.SwapchainHeight() == 0) {
            Sleep(16);
            continue;
        }
        if (auto r = renderer.ResizeTargets(rhi.SwapchainWidth(), rhi.SwapchainHeight()); !r) {
            slw::log::Error("ResizeTargets failed: {}", r.error().message);
            break;
        }

        slw::rhi::vk::FrameContext frame{};
        auto acq = rhi.BeginFrame(frame);
        if (!acq) {
            slw::log::Error("BeginFrame failed: {}", acq.error().message);
            break;
        }
        if (!*acq) {
            Sleep(16);
            continue;
        }

        slw::renderer::RenderTargetView rtv{};
        rtv.image = frame.swapchainImage;
        rtv.view = frame.swapchainView;
        rtv.width = frame.width;
        rtv.height = frame.height;
        rtv.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        rtv.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        slw::renderer::AtmosphereParams atmo{};
        atmo.timeSeconds = std::chrono::duration<float>(now - animStart).count();
        atmo.deltaTimeSeconds = dt;
        atmo.debugClusters = opt.debugClusters;
        if (useLocalSim) {
            simWorld.Step(dt);
            simWorld.WriteSnapshot(simSnap);
            fillFromSnapshot(simSnap);
            atmo.sprites = dynamicSprites;
            atmo.hasLightsOverride = true;
            atmo.lights = dynamicLights;
            atmo.anims = dynamicAnims;
        }
        if (auto rec = renderer.RecordFrame(
                frame.cmd, rtv, camera, exposure,
                useLocalSim ? std::span<const slw::renderer::DynamicDrawTransform>(dynamicTransforms) : std::span<const slw::renderer::DynamicDrawTransform>{},
                nullptr, &atmo); !rec) {
            slw::log::Error("RecordFrame failed: {}", rec.error().message);
            break;
        }

        if (auto p = rhi.EndFrameAndPresent(frame); !p) {
            slw::log::Error("EndFrameAndPresent failed: {}", p.error().message);
            break;
        }

        frameCount += 1u;
        if (opt.maxFrames > 0 && frameCount >= opt.maxFrames) {
            break;
        }
    }

    const auto& st = renderer.LastStats();
    slw::log::Info("slw-viewer exiting cleanly after {} frames (last drawCalls={}, opq={}, a2c={}, trans={}, sky3D={})",
                   frameCount, st.drawCalls, st.visibleWorldOpaque, st.visibleWorldAlphaTest,
                   st.visibleWorldTranslucent, st.visibleSky3D);

    renderer.Shutdown();
    rhi.Shutdown();
    return 0;
}
