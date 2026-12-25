#include "slw/core/log.hpp"
#include "slw/formats/ani.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct CliOptions {
    std::filesystem::path hl2Dir;
    std::vector<std::string> models;
    std::string mapName;
    bool allBackgroundProps = false;
    bool dumpBones = false;
    bool dumpSequences = false;
    bool verifyMath = true;
    int maxSeqPrint = 20;
};

void PrintUsage() {
    std::printf(
        "Usage: slw-mdldump [options]\n"
        "  --hl2-dir <path>        Path to Half-Life 2 'hl2' directory (auto-detected if omitted)\n"
        "  --model <path>          Virtual MDL path (repeatable, e.g. models/humans/group01/male_07.mdl)\n"
        "  --map <name>            Inspect all prop_dynamic / npc_* models referenced in a BSP map\n"
        "  --all-background-props  Inspect all prop_dynamic / npc_* models across background01..07\n"
        "  --bones                 Print full bone hierarchy\n"
        "  --sequences             Print sequence list (up to --max-seq)\n"
        "  --max-seq <n>           Max sequences to print per model (default: 20)\n");
}

bool ParseArgs(int argc, char** argv, CliOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--hl2-dir" && i + 1 < argc) {
            opt.hl2Dir = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            opt.models.emplace_back(argv[++i]);
        } else if (arg == "--map" && i + 1 < argc) {
            opt.mapName = argv[++i];
        } else if (arg == "--all-background-props") {
            opt.allBackgroundProps = true;
        } else if (arg == "--bones") {
            opt.dumpBones = true;
        } else if (arg == "--sequences") {
            opt.dumpSequences = true;
        } else if (arg == "--max-seq" && i + 1 < argc) {
            opt.maxSeqPrint = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "-h" || arg == "--help") {
            PrintUsage();
            return false;
        } else {
            std::fprintf(stderr, "Unknown argument: %.*s\n", static_cast<int>(arg.size()), arg.data());
            PrintUsage();
            return false;
        }
    }
    if (opt.models.empty() && opt.mapName.empty() && !opt.allBackgroundProps) {
        opt.models = {
            "models/humans/group01/male_07.mdl",
            "models/police.mdl",
            "models/combine_soldier.mdl",
            "models/crow.mdl",
            "models/gman.mdl",
        };
    }
    return true;
}

glm::mat4 TrsToMat4(const glm::vec3& pos, const glm::quat& rot) noexcept {
    glm::mat4 m = glm::mat4_cast(rot);
    m[3] = glm::vec4(pos, 1.0f);
    return m;
}

glm::mat4 PoseToBoneToMat4(const std::array<glm::vec4, 3>& rows) noexcept {
    // Convert row-major 3x4 to column-major glm::mat4
    glm::mat4 m(1.0f);
    for (int col = 0; col < 4; ++col) {
        m[col][0] = rows[0][col];
        m[col][1] = rows[1][col];
        m[col][2] = rows[2][col];
        m[col][3] = (col == 3) ? 1.0f : 0.0f;
    }
    return m;
}

int DumpModel(const slw::vfs::FileSystem& vfs, const std::string& modelPath, const CliOptions& opt) {
    auto skelRes = slw::formats::LoadModelSkeletonFromVfs(vfs, modelPath, true);
    if (!skelRes) {
        std::fprintf(stderr, "[ERROR] Failed to load skeleton '%s': %s\n",
                     modelPath.c_str(), skelRes.error().message.c_str());
        return 1;
    }
    const auto& skel = *skelRes;

    // Also verify VVD bone weights/indices bounds if .vvd/.vtx exist
    auto mdlRes = slw::formats::LoadStaticModelFromVfs(vfs, modelPath);
    uint32_t totalVerts = 0;
    uint32_t badBoneIdxVerts = 0;
    uint32_t badWeightVerts = 0;
    if (mdlRes) {
        for (const auto& mesh : mdlRes->meshes) {
            for (const auto& v : mesh.vertices) {
                ++totalVerts;
                float wSum = 0.0f;
                const uint8_t n = std::min<uint8_t>(v.numBones, 3u);
                for (uint8_t k = 0; k < n; ++k) {
                    wSum += v.boneWeights[k];
                    if (v.boneIndices[k] >= skel.bones.size()) {
                        ++badBoneIdxVerts;
                        break;
                    }
                }
                if (n > 0 && std::abs(wSum - 1.0f) > 0.02f) {
                    ++badWeightVerts;
                }
            }
        }
    }

    // Verify RadianEulerToQuat vs stored bone.quat and restWorld * poseToBone == Identity
    float maxQuatErr = 0.0f;
    float maxBindErr = 0.0f;
    std::vector<glm::mat4> restWorld(skel.bones.size(), glm::mat4(1.0f));
    for (size_t b = 0; b < skel.bones.size(); ++b) {
        const auto& bone = skel.bones[b];
        const glm::quat fromEuler = slw::formats::RadianEulerToQuat(bone.rot);
        const float dotVal = std::abs(glm::dot(fromEuler, bone.quat));
        const float qErr = 1.0f - std::min(1.0f, dotVal);
        if (qErr > maxQuatErr) maxQuatErr = qErr;

        const glm::mat4 localM = TrsToMat4(bone.pos, bone.quat);
        if (bone.parent >= 0 && static_cast<size_t>(bone.parent) < b) {
            restWorld[b] = restWorld[static_cast<size_t>(bone.parent)] * localM;
        } else {
            restWorld[b] = localM;
        }
        const glm::mat4 skinBind = restWorld[b] * PoseToBoneToMat4(bone.poseToBone);
        for (int c = 0; c < 4; ++c) {
            for (int r = 0; r < 3; ++r) {
                const float expected = (c == r) ? 1.0f : 0.0f;
                const float err = std::abs(skinBind[c][r] - expected);
                if (err > maxBindErr) maxBindErr = err;
            }
        }
    }

    uint32_t nonEmptyTracks = 0;
    uint32_t deltaAnims = 0;
    for (const auto& clip : skel.anims) {
        if (clip.IsDelta()) ++deltaAnims;
        nonEmptyTracks += static_cast<uint32_t>(clip.tracks.size());
    }

    std::printf("=== %s ===\n", skel.modelPath.c_str());
    std::printf("  Version: %d | Checksum: 0x%08X | Bones: %zu | PoseParams: %zu\n",
                skel.version, static_cast<uint32_t>(skel.checksum),
                skel.bones.size(), skel.poseParams.size());
    std::printf("  LocalAnims: %u | TotalAnims: %zu (delta=%u, tracks=%u, sectioned=%u, frameAnim=%u)\n",
                skel.localAnimCount, skel.anims.size(), deltaAnims, nonEmptyTracks,
                skel.sectionAnimCount, skel.frameAnimCount);
    std::printf("  LocalSeqs: %u | TotalSeqs: %zu | IncludeModels: %zu (merged=%u)\n",
                skel.localSeqCount, skel.sequences.size(),
                skel.includeModels.size(), skel.includedModelCount);
    if (!skel.animBlockFileName.empty()) {
        std::printf("  AnimBlockFile: '%s' (blocks=%u)\n",
                    skel.animBlockFileName.c_str(), skel.animBlockCount);
    }
    if (mdlRes) {
        std::printf("  MeshVerts: %u | BadBoneIdx: %u | BadWeightSum: %u\n",
                    totalVerts, badBoneIdxVerts, badWeightVerts);
    }
    std::printf("  MathVerify: max(1-|dot(eulerQ,boneQ)|)=%.6f | max|restWorld*poseToBone - I|=%.5f\n",
                maxQuatErr, maxBindErr);

    if (!skel.poseParams.empty()) {
        std::printf("  PoseParams: ");
        for (size_t i = 0; i < skel.poseParams.size(); ++i) {
            const auto& pp = skel.poseParams[i];
            std::printf("%s%s[%.1f..%.1f]", i > 0 ? ", " : "", pp.name.c_str(), pp.start, pp.end);
        }
        std::printf("\n");
    }

    if (opt.dumpBones) {
        for (size_t b = 0; b < skel.bones.size(); ++b) {
            const auto& bone = skel.bones[b];
            std::printf("    bone[%2zu] parent=%2d name='%s' pos=(%.2f,%.2f,%.2f)\n",
                        b, bone.parent, bone.name.c_str(), bone.pos.x, bone.pos.y, bone.pos.z);
        }
    }

    if (opt.dumpSequences) {
        const size_t limit = std::min(skel.sequences.size(), static_cast<size_t>(opt.maxSeqPrint));
        for (size_t s = 0; s < limit; ++s) {
            const auto& seq = skel.sequences[s];
            std::printf("    seq[%3zu] '%s' act='%s' grid=%dx%d dur=%.2fs loop=%d delta=%d al=%zu src='%s'\n",
                        s, seq.name.c_str(), seq.activityName.c_str(),
                        seq.groupSize[0], seq.groupSize[1],
                        skel.SequenceDuration(static_cast<int32_t>(s)),
                        skel.SequenceIsLooping(static_cast<int32_t>(s)) ? 1 : 0,
                        seq.IsDelta() ? 1 : 0,
                        seq.autoLayers.size(),
                        seq.sourceModel.c_str());
        }
        if (skel.sequences.size() > limit) {
            std::printf("    ... (%zu more sequences)\n", skel.sequences.size() - limit);
        }
    }

    return (badBoneIdxVerts > 0 || maxBindErr > 0.05f) ? 1 : 0;
}

void CollectModelsFromMap(slw::vfs::FileSystem& vfs, const std::string& mapName, std::set<std::string>& outModels) {
    std::string path = mapName;
    std::replace(path.begin(), path.end(), '\\', '/');
    if (!path.starts_with("maps/")) path.insert(0, "maps/");
    if (!path.ends_with(".bsp")) path.append(".bsp");

    auto bspFile = vfs.ReadFile(path);
    if (!bspFile) return;
    auto bspRes = slw::formats::ParseBsp(bspFile->data);
    if (!bspRes) return;
    for (const auto& ent : bspRes->entities.entities) {
        const std::string_view cls = ent.ClassName();
        if (cls == "prop_dynamic" || cls == "prop_dynamic_override" || cls.starts_with("npc_")) {
            const std::string_view mdl = ent.Model();
            if (!mdl.empty()) {
                std::string m(mdl);
                std::replace(m.begin(), m.end(), '\\', '/');
                outModels.insert(std::move(m));
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    CliOptions opt{};
    if (!ParseArgs(argc, argv, opt)) {
        return 1;
    }

    std::filesystem::path hl2Dir = opt.hl2Dir;
    if (hl2Dir.empty()) {
        auto disc = slw::vfs::FindHl2GameDir();
        if (!disc) {
            std::fprintf(stderr, "Failed to auto-detect HL2 install: %s\n", disc.error().message.c_str());
            return 1;
        }
        hl2Dir = *disc;
    }

    slw::vfs::FileSystem vfs;
    if (auto r = vfs.MountGameDirectory(hl2Dir); !r) {
        std::fprintf(stderr, "Failed to mount '%s': %s\n", hl2Dir.string().c_str(), r.error().message.c_str());
        return 1;
    }

    std::set<std::string> targets(opt.models.begin(), opt.models.end());
    if (!opt.mapName.empty()) {
        CollectModelsFromMap(vfs, opt.mapName, targets);
    }
    if (opt.allBackgroundProps) {
        for (int i = 1; i <= 7; ++i) {
            CollectModelsFromMap(vfs, "background0" + std::to_string(i), targets);
        }
    }

    int failures = 0;
    for (const auto& m : targets) {
        failures += DumpModel(vfs, m, opt);
    }

    std::printf("\nInspected %zu models (%d failures).\n", targets.size(), failures);
    return failures == 0 ? 0 : 1;
}
