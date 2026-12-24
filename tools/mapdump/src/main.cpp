#include "slw/core/log.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/entity.hpp"
#include "slw/formats/vmt.hpp"
#include "slw/formats/vtf.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
    std::filesystem::path hl2Dir;
    std::string mapName;
    bool allBackgrounds = false;
    bool verifyVtfDecode = false;
};

void PrintUsage() {
    std::printf(
        "Usage: slw-mapdump [options]\n"
        "  --hl2-dir <path>      Path to Half-Life 2 'hl2' directory (auto-detected if omitted)\n"
        "  --map <name>          Map name (e.g. background01 or maps/background01.bsp)\n"
        "  --all-backgrounds     Dump background01..background07\n"
        "  --verify-vtf-decode   Fully decode every referenced VTF (not just headers)\n");
}

bool ParseArgs(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--hl2-dir" && i + 1 < argc) {
            opt.hl2Dir = argv[++i];
        } else if (arg == "--map" && i + 1 < argc) {
            opt.mapName = argv[++i];
        } else if (arg == "--all-backgrounds") {
            opt.allBackgrounds = true;
        } else if (arg == "--verify-vtf-decode") {
            opt.verifyVtfDecode = true;
        } else if (arg == "-h" || arg == "--help") {
            PrintUsage();
            return false;
        } else {
            std::fprintf(stderr, "Unknown argument: %.*s\n", static_cast<int>(arg.size()), arg.data());
            PrintUsage();
            return false;
        }
    }
    if (!opt.allBackgrounds && opt.mapName.empty()) {
        opt.mapName = "background05";
    }
    return true;
}

std::string NormalizeMapPath(std::string_view name) {
    std::string s(name);
    std::replace(s.begin(), s.end(), '\\', '/');
    if (!s.starts_with("maps/")) s.insert(0, "maps/");
    if (!s.ends_with(".bsp")) s.append(".bsp");
    return s;
}

int DumpSingleMap(slw::vfs::FileSystem& vfs, const std::string& mapVirtualPath, bool verifyVtfDecode) {
    auto bspBytesRes = vfs.ReadFile(mapVirtualPath);
    if (!bspBytesRes) {
        std::fprintf(stderr, "[ERROR] Failed to read '%s': %s\n",
                     mapVirtualPath.c_str(), bspBytesRes.error().message.c_str());
        return 1;
    }

    auto bspRes = slw::formats::ParseBsp(bspBytesRes->data);
    if (!bspRes) {
        std::fprintf(stderr, "[ERROR] Failed to parse BSP '%s': %s\n",
                     mapVirtualPath.c_str(), bspRes.error().message.c_str());
        return 1;
    }
    const slw::formats::BspFile& bsp = *bspRes;

    // Extract & mount pakfile for this map
    auto pakRes = slw::formats::ExtractBspPakfile(bspBytesRes->data);
    size_t pakFileCount = 0;
    if (pakRes && !pakRes->empty()) {
        auto pakArchive = slw::vfs::PakfileArchive::OpenNonOwning(*pakRes);
        if (pakArchive) pakFileCount = (*pakArchive)->FileCount();
        if (auto m = vfs.MountPakfile(std::move(*pakRes)); !m) {
            std::fprintf(stderr, "[WARN] Failed to mount pakfile: %s\n", m.error().message.c_str());
        }
    } else {
        vfs.UnmountPakfile();
    }

    std::printf("======================================================================\n");
    std::printf("Map: %s\n", mapVirtualPath.c_str());
    std::printf("  BSP Version : %d (revision %d) | Lighting Pair: %s\n",
                bsp.version, bsp.mapRevision, bsp.usingHdr ? "HDR (58+53)" : "LDR (7+8)");
    std::printf("  Geometry    : models=%zu, faces=%zu, verts=%zu, disps=%zu, dispVerts=%zu\n",
                bsp.models.size(), bsp.faces.size(), bsp.vertices.size(),
                bsp.dispInfos.size(), bsp.dispVerts.size());
    std::printf("  Visibility  : nodes=%zu, leafs=%zu, clusters=%u, lightingSamples=%zu, pakEntries=%zu\n",
                bsp.nodes.size(), bsp.leafs.size(), bsp.visibility.numClusters,
                bsp.lighting.size(), pakFileCount);

    if (auto cam = slw::formats::ResolveInitialCamera(bsp.entities)) {
        const int32_t leaf = bsp.FindLeafForPoint(cam->origin);
        std::printf("  Camera      : origin=(%.2f, %.2f, %.2f) angles=(%.2f, %.2f, %.2f) fov43=%.1f (%s) leaf=%d\n",
                    cam->origin.x, cam->origin.y, cam->origin.z,
                    cam->angles.x, cam->angles.y, cam->angles.z,
                    cam->fov43, cam->fovFromEnvZoom ? "env_zoom" : "viewcontrol/default", leaf);
    } else {
        std::printf("  Camera      : <none>\n");
    }

    if (auto sky = slw::formats::ExtractSkyCamera(bsp.entities)) {
        std::printf("  3D Skybox   : origin=(%.1f, %.1f, %.1f) scale=%.1f fog=%s\n",
                    sky->origin.x, sky->origin.y, sky->origin.z,
                    sky->scale, sky->fogEnabled ? "on" : "off");
    } else {
        std::printf("  3D Skybox   : <none>\n");
    }

    const auto brushes = slw::formats::CollectRenderableBrushEntities(bsp.entities);
    size_t disabledBrushes = 0;
    for (const auto& b : brushes) {
        if (b.startDisabled) ++disabledBrushes;
    }
    std::printf("  Brushes     : %zu renderable (%zu StartDisabled=1)\n", brushes.size(), disabledBrushes);

    // Resolve all unique materials referenced by texDataStrings
    std::set<std::string> uniqueMats;
    for (const auto& s : bsp.texDataStrings) {
        if (!s.empty()) uniqueMats.insert(s);
    }

    std::map<std::string, size_t> resolvedShaderCounts;
    std::set<std::string> uniqueVtfPaths;
    size_t patchedCount = 0;
    size_t fallbackCount = 0;
    size_t missingVmts = 0;
    size_t alphaTestCount = 0;
    size_t translucentCount = 0;

    for (const auto& matName : uniqueMats) {
        auto vmtRes = slw::formats::LoadAndResolveVmt(vfs, matName);
        if (!vmtRes) {
            ++missingVmts;
            continue;
        }
        const auto& m = *vmtRes;
        resolvedShaderCounts[m.rawShaderName]++;
        if (m.wasPatched) ++patchedCount;
        if (m.usedFallback) ++fallbackCount;
        if (m.alphaTest) ++alphaTestCount;
        if (m.translucent) ++translucentCount;

        for (const auto& tex : { m.baseTexture, m.baseTexture2, m.hdrCompressedTexture,
                                 m.bumpMap, m.bumpMap2, m.envMapMask, m.refractTexture }) {
            if (!tex.empty()) uniqueVtfPaths.insert(tex);
        }
    }

    std::printf("  Materials   : %zu unique | %zu patched | %zu fallback | %zu missing | alphatest=%zu translucent=%zu\n",
                uniqueMats.size(), patchedCount, fallbackCount, missingVmts, alphaTestCount, translucentCount);
    std::printf("  Resolved Shaders:\n");
    for (const auto& [sh, cnt] : resolvedShaderCounts) {
        std::printf("    - %-28s : %zu\n", sh.c_str(), cnt);
    }

    std::map<std::string, size_t> vtfFormatCounts;
    size_t missingVtfs = 0;
    size_t decodeErrors = 0;

    for (const auto& vtfPath : uniqueVtfPaths) {
        auto rawVtf = vfs.ReadFile(vtfPath);
        if (!rawVtf) {
            ++missingVtfs;
            continue;
        }
        if (verifyVtfDecode) {
            auto parsed = slw::formats::ParseVtf(rawVtf->data);
            if (!parsed) {
                ++decodeErrors;
                vtfFormatCounts["<decode_error:" + parsed.error().message + ">"]++;
            } else {
                const std::string key = std::string(slw::formats::VtfImageFormatName(parsed->header.highResFormat)) +
                                        " -> " + std::string(slw::formats::GpuTextureFormatName(parsed->gpuFormat));
                vtfFormatCounts[key]++;
            }
        } else {
            auto hdr = slw::formats::InspectVtfHeader(rawVtf->data);
            if (!hdr) {
                ++decodeErrors;
            } else {
                const std::string key = std::string(slw::formats::VtfImageFormatName(hdr->highResFormat)) +
                                        " (v" + std::to_string(hdr->versionMajor) + "." +
                                        std::to_string(hdr->versionMinor) + ")";
                vtfFormatCounts[key]++;
            }
        }
    }

    std::printf("  VTF Textures: %zu unique | %zu missing | %zu errors\n",
                uniqueVtfPaths.size(), missingVtfs, decodeErrors);
    for (const auto& [fmt, cnt] : vtfFormatCounts) {
        std::printf("    - %-32s : %zu\n", fmt.c_str(), cnt);
    }

    vfs.UnmountPakfile();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    slw::log::SetLevel(slw::log::Level::Warn);

    CliOptions opt{};
    if (!ParseArgs(argc, argv, opt)) {
        return 1;
    }

    if (opt.hl2Dir.empty()) {
        auto found = slw::vfs::FindHl2GameDir();
        if (!found) {
            std::fprintf(stderr, "Unable to auto-detect HL2: %s\nPass --hl2-dir explicitly.\n",
                         found.error().message.c_str());
            return 1;
        }
        opt.hl2Dir = *found;
    }

    std::printf("HL2 Game Dir: %s\n", opt.hl2Dir.string().c_str());

    slw::vfs::FileSystem vfs;
    if (auto res = vfs.MountGameDirectory(opt.hl2Dir); !res) {
        std::fprintf(stderr, "Failed to mount game directory: %s\n", res.error().message.c_str());
        return 1;
    }

    std::vector<std::string> maps;
    if (opt.allBackgrounds) {
        for (int i = 1; i <= 7; ++i) {
            maps.push_back("maps/background0" + std::to_string(i) + ".bsp");
        }
    } else {
        maps.push_back(NormalizeMapPath(opt.mapName));
    }

    int failures = 0;
    for (const auto& m : maps) {
        failures += DumpSingleMap(vfs, m, opt.verifyVtfDecode);
    }
    return failures == 0 ? 0 : 1;
}
