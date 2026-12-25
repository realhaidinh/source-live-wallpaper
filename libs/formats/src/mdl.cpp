#include "slw/formats/mdl.hpp"
#include "slw/formats/vmt.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace slw::formats {

namespace {

template <typename T>
T ReadLE(std::span<const std::byte> data, size_t offset) noexcept {
    T val{};
    std::memcpy(&val, data.data() + offset, sizeof(T));
    return val;
}

bool HasRange(std::span<const std::byte> data, size_t offset, size_t length) noexcept {
    return offset <= data.size() && length <= data.size() - offset;
}

bool HasArrayRange(std::span<const std::byte> data, size_t offset, size_t count, size_t stride) noexcept {
    if (offset > data.size() || stride == 0) return false;
    return count <= (data.size() - offset) / stride;
}

std::string ReadCStrBounded(std::span<const std::byte> data, size_t offset, size_t maxLen = 260) {
    if (offset >= data.size()) return {};
    const size_t avail = std::min(maxLen, data.size() - offset);
    const char* p = reinterpret_cast<const char*>(data.data() + offset);
    const size_t n = strnlen(p, avail);
    return std::string(p, n);
}

// Source Engine VertexLitGeneric vertex color gamma 2.2 byte [0..255] -> linear float [0..1]
float Gamma22ByteToLinear(uint8_t c) noexcept {
    return std::pow(static_cast<float>(c) / 255.0f, 2.2f);
}

struct VvdVertexRaw {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 uv{ 0.0f };
    std::array<float, 3> boneWeights{ 1.0f, 0.0f, 0.0f };
    std::array<uint8_t, 3> boneIndices{ 0u, 0u, 0u };
    uint8_t numBones = 1u;
};

Result<std::vector<VvdVertexRaw>> ParseVvdLod0(
    std::span<const std::byte> vvdBytes,
    int32_t expectedChecksum) {

    constexpr size_t kVvdHeaderSize = 64;
    constexpr size_t kVvdVertexSize = 48;
    constexpr size_t kVvdFixupSize  = 12;

    if (!HasRange(vvdBytes, 0, kVvdHeaderSize)) {
        return MakeError(ErrorCode::OutOfBounds, "VVD buffer smaller than header");
    }
    if (std::memcmp(vvdBytes.data(), "IDSV", 4) != 0) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid VVD magic (expected IDSV)");
    }
    const int32_t version = ReadLE<int32_t>(vvdBytes, 4);
    if (version != 4) {
        return MakeError(ErrorCode::UnsupportedFeature, "Unsupported VVD version {}", version);
    }
    const int32_t checksum = ReadLE<int32_t>(vvdBytes, 8);
    if (expectedChecksum != 0 && checksum != expectedChecksum) {
        return MakeError(ErrorCode::InvalidFormat, "VVD checksum mismatch");
    }

    const int32_t numLod0Verts = ReadLE<int32_t>(vvdBytes, 16);
    const int32_t numFixups = ReadLE<int32_t>(vvdBytes, 48);
    const int32_t fixupStart = ReadLE<int32_t>(vvdBytes, 52);
    const int32_t vertStart = ReadLE<int32_t>(vvdBytes, 56);

    if (numLod0Verts < 0 || vertStart < 0 ||
        !HasArrayRange(vvdBytes, static_cast<size_t>(vertStart), static_cast<size_t>(numLod0Verts), kVvdVertexSize)) {
        return MakeError(ErrorCode::OutOfBounds, "VVD vertex array out of bounds");
    }

    auto readVert = [&](size_t idx) -> VvdVertexRaw {
        const size_t base = static_cast<size_t>(vertStart) + idx * kVvdVertexSize;
        VvdVertexRaw v{};
        // mstudioboneweight_t (16 bytes at offset 0): float weight[3], char bone[3], byte numbones
        v.boneWeights[0] = ReadLE<float>(vvdBytes, base + 0);
        v.boneWeights[1] = ReadLE<float>(vvdBytes, base + 4);
        v.boneWeights[2] = ReadLE<float>(vvdBytes, base + 8);
        v.boneIndices[0] = std::to_integer<uint8_t>(vvdBytes[base + 12]);
        v.boneIndices[1] = std::to_integer<uint8_t>(vvdBytes[base + 13]);
        v.boneIndices[2] = std::to_integer<uint8_t>(vvdBytes[base + 14]);
        v.numBones = std::min<uint8_t>(std::to_integer<uint8_t>(vvdBytes[base + 15]), 3u);
        v.position = glm::vec3(
            ReadLE<float>(vvdBytes, base + 16),
            ReadLE<float>(vvdBytes, base + 20),
            ReadLE<float>(vvdBytes, base + 24));
        v.normal = glm::vec3(
            ReadLE<float>(vvdBytes, base + 28),
            ReadLE<float>(vvdBytes, base + 32),
            ReadLE<float>(vvdBytes, base + 36));
        v.uv = glm::vec2(
            ReadLE<float>(vvdBytes, base + 40),
            ReadLE<float>(vvdBytes, base + 44));
        return v;
    };

    std::vector<VvdVertexRaw> out;
    if (numFixups == 0) {
        out.resize(static_cast<size_t>(numLod0Verts));
        for (int32_t i = 0; i < numLod0Verts; ++i) {
            out[static_cast<size_t>(i)] = readVert(static_cast<size_t>(i));
        }
        return out;
    }

    if (numFixups < 0 || fixupStart < 0 ||
        !HasArrayRange(vvdBytes, static_cast<size_t>(fixupStart), static_cast<size_t>(numFixups), kVvdFixupSize)) {
        return MakeError(ErrorCode::OutOfBounds, "VVD fixup table out of bounds");
    }

    out.reserve(static_cast<size_t>(numLod0Verts));
    for (int32_t f = 0; f < numFixups; ++f) {
        const size_t fo = static_cast<size_t>(fixupStart) + static_cast<size_t>(f) * kVvdFixupSize;
        const int32_t lod = ReadLE<int32_t>(vvdBytes, fo + 0);
        const int32_t srcId = ReadLE<int32_t>(vvdBytes, fo + 4);
        const int32_t count = ReadLE<int32_t>(vvdBytes, fo + 8);
        if (lod < 0 || srcId < 0 || count < 0) {
            return MakeError(ErrorCode::InvalidFormat, "VVD fixup {} has negative field", f);
        }
        if (static_cast<uint64_t>(srcId) + static_cast<uint64_t>(count) > static_cast<uint64_t>(numLod0Verts)) {
            return MakeError(ErrorCode::OutOfBounds, "VVD fixup range out of bounds");
        }
        if (static_cast<size_t>(count) > static_cast<size_t>(numLod0Verts) - out.size()) {
            return MakeError(ErrorCode::OutOfBounds, "VVD fixup cumulative vertex count exceeds numLod0Verts");
        }
        for (int32_t k = 0; k < count; ++k) {
            out.push_back(readVert(static_cast<size_t>(srcId + k)));
        }
    }
    return out;
}

} // namespace

int32_t ParsedStaticModel::ResolveTextureIndex(int32_t skinFamily, int32_t skinRefIndex) const noexcept {
    if (skinRefIndex < 0) return -1;
    if (numSkinRef > 0 && numSkinFamilies > 0 &&
        static_cast<uint32_t>(skinRefIndex) < numSkinRef) {
        const uint32_t fam = (skinFamily >= 0 && static_cast<uint32_t>(skinFamily) < numSkinFamilies)
                                 ? static_cast<uint32_t>(skinFamily)
                                 : 0u;
        const size_t idx = static_cast<size_t>(fam) * numSkinRef + static_cast<size_t>(skinRefIndex);
        if (idx < skinTable.size()) {
            const int16_t texIdx = skinTable[idx];
            if (texIdx >= 0 && static_cast<size_t>(texIdx) < textureNames.size()) {
                return texIdx;
            }
        }
    }
    if (static_cast<size_t>(skinRefIndex) < textureNames.size()) {
        return skinRefIndex;
    }
    return -1;
}

uint32_t ParsedStaticModel::ActiveSubModelForBodyGroup(uint32_t bodyGroup, uint32_t bodyPartIndex) const noexcept {
    if (bodyPartIndex >= bodyPartModelCounts.size() || bodyPartIndex >= bodyPartBaseValues.size()) {
        return 0u;
    }
    const uint32_t count = bodyPartModelCounts[bodyPartIndex];
    const uint32_t base = bodyPartBaseValues[bodyPartIndex];
    if (count <= 1u || base == 0u) return 0u;
    return (bodyGroup / base) % count;
}

Result<ParsedStaticModel> ParseStaticModel(
    std::string_view modelPath,
    std::span<const std::byte> mdlBytes,
    std::span<const std::byte> vvdBytes,
    std::span<const std::byte> vtxBytes) {

    constexpr size_t kMdlMinHeaderSize = 248;
    constexpr size_t kMdlTextureSize   = 64;
    constexpr size_t kMdlBodyPartSize  = 16;
    constexpr size_t kMdlModelSize     = 148;
    constexpr size_t kMdlMeshSize      = 116;

    if (!HasRange(mdlBytes, 0, kMdlMinHeaderSize)) {
        return MakeError(ErrorCode::OutOfBounds, "MDL buffer smaller than header");
    }
    if (std::memcmp(mdlBytes.data(), "IDST", 4) != 0) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid MDL magic (expected IDST)");
    }

    ParsedStaticModel model{};
    model.modelPath = std::string(modelPath);
    model.version = ReadLE<int32_t>(mdlBytes, 4);
    if (model.version < 44 || model.version > 49) {
        return MakeError(ErrorCode::UnsupportedFeature, "Unsupported MDL version {}", model.version);
    }
    model.checksum = ReadLE<int32_t>(mdlBytes, 8);
    model.flags = ReadLE<uint32_t>(mdlBytes, 152);

    // 1. Textures table
    const int32_t numTextures = ReadLE<int32_t>(mdlBytes, 204);
    const int32_t textureIdx = ReadLE<int32_t>(mdlBytes, 208);
    if (numTextures < 0 || textureIdx < 0 ||
        !HasArrayRange(mdlBytes, static_cast<size_t>(textureIdx), static_cast<size_t>(numTextures), kMdlTextureSize)) {
        return MakeError(ErrorCode::OutOfBounds, "MDL texture table out of bounds");
    }
    model.textureNames.reserve(static_cast<size_t>(numTextures));
    for (int32_t t = 0; t < numTextures; ++t) {
        const size_t entryOff = static_cast<size_t>(textureIdx) + static_cast<size_t>(t) * kMdlTextureSize;
        const int32_t nameOff = ReadLE<int32_t>(mdlBytes, entryOff);
        const int64_t absName = static_cast<int64_t>(entryOff) + nameOff;
        if (absName < 0 || static_cast<size_t>(absName) >= mdlBytes.size()) {
            model.textureNames.emplace_back();
        } else {
            model.textureNames.push_back(ReadCStrBounded(mdlBytes, static_cast<size_t>(absName)));
        }
    }

    // 2. cdMaterials search directories
    const int32_t numCdTex = ReadLE<int32_t>(mdlBytes, 212);
    const int32_t cdTexIdx = ReadLE<int32_t>(mdlBytes, 216);
    if (numCdTex > 0 && cdTexIdx >= 0 &&
        HasArrayRange(mdlBytes, static_cast<size_t>(cdTexIdx), static_cast<size_t>(numCdTex), 4u)) {
        model.cdMaterials.reserve(static_cast<size_t>(numCdTex));
        for (int32_t c = 0; c < numCdTex; ++c) {
            const int32_t strOff = ReadLE<int32_t>(mdlBytes, static_cast<size_t>(cdTexIdx) + static_cast<size_t>(c) * 4u);
            if (strOff >= 0 && static_cast<size_t>(strOff) < mdlBytes.size()) {
                model.cdMaterials.push_back(ReadCStrBounded(mdlBytes, static_cast<size_t>(strOff)));
            }
        }
    }

    // 3. Skin family table
    const int32_t numSkinRef = ReadLE<int32_t>(mdlBytes, 220);
    const int32_t numSkinFamilies = ReadLE<int32_t>(mdlBytes, 224);
    const int32_t skinIdx = ReadLE<int32_t>(mdlBytes, 228);
    if (numSkinRef > 0 && numSkinFamilies > 0 && skinIdx >= 0 &&
        static_cast<size_t>(numSkinRef) <= (mdlBytes.size() / 2u) / static_cast<size_t>(numSkinFamilies)) {
        const size_t totalEntries = static_cast<size_t>(numSkinRef) * static_cast<size_t>(numSkinFamilies);
        if (HasArrayRange(mdlBytes, static_cast<size_t>(skinIdx), totalEntries, 2u)) {
            model.numSkinRef = static_cast<uint32_t>(numSkinRef);
            model.numSkinFamilies = static_cast<uint32_t>(numSkinFamilies);
            model.skinTable.resize(totalEntries);
            for (size_t i = 0; i < totalEntries; ++i) {
                model.skinTable[i] = ReadLE<int16_t>(mdlBytes, static_cast<size_t>(skinIdx) + i * 2u);
            }
        }
    }

    // 4. Parse VVD LOD-0 vertex pool
    auto vvdRes = ParseVvdLod0(vvdBytes, model.checksum);
    if (!vvdRes) return std::unexpected(vvdRes.error());
    const std::vector<VvdVertexRaw>& vvdVerts = *vvdRes;

    // 5. Parse VTX header (packed FileHeader_t = 36 bytes)
    constexpr size_t kVtxHeaderSize     = 36;
    constexpr size_t kVtxBodyPartSize   = 8;
    constexpr size_t kVtxModelSize      = 8;
    constexpr size_t kVtxLodSize        = 12;
    constexpr size_t kVtxMeshSize       = 9;
    constexpr size_t kVtxStripGroupSize = 25;
    constexpr size_t kVtxVertexSize     = 9;
    constexpr size_t kVtxStripSize      = 27;

    if (!HasRange(vtxBytes, 0, kVtxHeaderSize)) {
        return MakeError(ErrorCode::OutOfBounds, "VTX buffer smaller than header");
    }
    const int32_t vtxVersion = ReadLE<int32_t>(vtxBytes, 0);
    if (vtxVersion != 7) {
        return MakeError(ErrorCode::UnsupportedFeature, "Unsupported VTX version {}", vtxVersion);
    }
    const int32_t vtxChecksum = ReadLE<int32_t>(vtxBytes, 16);
    if (model.checksum != 0 && vtxChecksum != model.checksum) {
        return MakeError(ErrorCode::InvalidFormat, "VTX checksum mismatch");
    }
    const int32_t vtxNumBodyParts = ReadLE<int32_t>(vtxBytes, 28);
    const int32_t vtxBpOffset = ReadLE<int32_t>(vtxBytes, 32);

    // 6. Walk MDL bodyparts (model 0) in lockstep with VTX bodyparts (model 0, LOD 0)
    const int32_t mdlNumBodyParts = ReadLE<int32_t>(mdlBytes, 232);
    const int32_t mdlBpOffset = ReadLE<int32_t>(mdlBytes, 236);
    if (mdlNumBodyParts < 0 || vtxNumBodyParts < 0 || mdlBpOffset < 0 || vtxBpOffset < 0) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid bodypart count/offset");
    }

    const int32_t bpCount = std::min(mdlNumBodyParts, vtxNumBodyParts);
    uint32_t globalVhvMeshIdx = 0;

    for (int32_t bp = 0; bp < bpCount; ++bp) {
        const size_t mdlBpOff = static_cast<size_t>(mdlBpOffset) + static_cast<size_t>(bp) * kMdlBodyPartSize;
        const size_t vtxBpOff = static_cast<size_t>(vtxBpOffset) + static_cast<size_t>(bp) * kVtxBodyPartSize;
        if (!HasRange(mdlBytes, mdlBpOff, kMdlBodyPartSize) ||
            !HasRange(vtxBytes, vtxBpOff, kVtxBodyPartSize)) {
            break;
        }

        const int32_t mdlNumModels = ReadLE<int32_t>(mdlBytes, mdlBpOff + 4);
        const int32_t mdlBase = ReadLE<int32_t>(mdlBytes, mdlBpOff + 8);
        const int32_t mdlModelOffRel = ReadLE<int32_t>(mdlBytes, mdlBpOff + 12);
        const int32_t vtxNumModels = ReadLE<int32_t>(vtxBytes, vtxBpOff + 0);
        const int32_t vtxModelOffRel = ReadLE<int32_t>(vtxBytes, vtxBpOff + 4);
        if (mdlNumModels <= 0 || vtxNumModels <= 0) {
            model.bodyPartBaseValues.push_back(1u);
            model.bodyPartModelCounts.push_back(0u);
            continue;
        }
        const int32_t subModelCount = std::min(mdlNumModels, vtxNumModels);
        model.bodyPartBaseValues.push_back(mdlBase > 0 ? static_cast<uint32_t>(mdlBase) : 0u);
        model.bodyPartModelCounts.push_back(static_cast<uint32_t>(subModelCount));

        for (int32_t sub = 0; sub < subModelCount; ++sub) {
            const int64_t mdlModelOff = static_cast<int64_t>(mdlBpOff) + mdlModelOffRel + static_cast<int64_t>(sub) * kMdlModelSize;
            const int64_t vtxModelOff = static_cast<int64_t>(vtxBpOff) + vtxModelOffRel + static_cast<int64_t>(sub) * kVtxModelSize;
            if (mdlModelOff < 0 || vtxModelOff < 0 ||
                !HasRange(mdlBytes, static_cast<size_t>(mdlModelOff), kMdlModelSize) ||
                !HasRange(vtxBytes, static_cast<size_t>(vtxModelOff), kVtxModelSize)) {
                break;
            }

            const int32_t mdlNumMeshes = ReadLE<int32_t>(mdlBytes, static_cast<size_t>(mdlModelOff) + 72);
            const int32_t mdlMeshOffRel = ReadLE<int32_t>(mdlBytes, static_cast<size_t>(mdlModelOff) + 76);
            const int32_t mdlVertByteIdx = ReadLE<int32_t>(mdlBytes, static_cast<size_t>(mdlModelOff) + 84);
            const int64_t modelBaseVert = (mdlVertByteIdx >= 0) ? (static_cast<int64_t>(mdlVertByteIdx) / 48) : 0;

            const int32_t vtxNumLods = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(vtxModelOff) + 0);
            const int32_t vtxLodOffRel = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(vtxModelOff) + 4);
            if (mdlNumMeshes <= 0 || vtxNumLods <= 0) continue;

            const int64_t vtxLod0Off = vtxModelOff + vtxLodOffRel;
            if (vtxLod0Off < 0 || !HasRange(vtxBytes, static_cast<size_t>(vtxLod0Off), kVtxLodSize)) {
                continue;
            }

            const int32_t vtxNumMeshes = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(vtxLod0Off) + 0);
            const int32_t vtxMeshOffRel = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(vtxLod0Off) + 4);
            const int32_t meshCount = std::min(mdlNumMeshes, vtxNumMeshes);

            for (int32_t m = 0; m < meshCount; ++m) {
                const uint32_t thisVhvMeshIdx = (sub == 0) ? globalVhvMeshIdx++ : UINT32_MAX;
                const int64_t mdlMeshOff = mdlModelOff + mdlMeshOffRel + static_cast<int64_t>(m) * kMdlMeshSize;
                const int64_t vtxMeshOff = vtxLod0Off + vtxMeshOffRel + static_cast<int64_t>(m) * kVtxMeshSize;
                if (mdlMeshOff < 0 || vtxMeshOff < 0 ||
                    !HasRange(mdlBytes, static_cast<size_t>(mdlMeshOff), kMdlMeshSize) ||
                    !HasRange(vtxBytes, static_cast<size_t>(vtxMeshOff), kVtxMeshSize)) {
                    break;
                }

                const int32_t skinRef = ReadLE<int32_t>(mdlBytes, static_cast<size_t>(mdlMeshOff) + 0);
                const int32_t meshVertOff = ReadLE<int32_t>(mdlBytes, static_cast<size_t>(mdlMeshOff) + 12);

                const int32_t numStripGroups = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(vtxMeshOff) + 0);
                const int32_t sgOffRel = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(vtxMeshOff) + 4);

                ModelMesh outMesh{};
                outMesh.skinRefIndex = skinRef;
                outMesh.bodyPartIndex = static_cast<uint32_t>(bp);
                outMesh.subModelIndex = static_cast<uint32_t>(sub);

            for (int32_t sg = 0; sg < numStripGroups; ++sg) {
                const int64_t sgOff = vtxMeshOff + sgOffRel + static_cast<int64_t>(sg) * kVtxStripGroupSize;
                if (sgOff < 0 || !HasRange(vtxBytes, static_cast<size_t>(sgOff), kVtxStripGroupSize)) {
                    continue;
                }

                const int32_t sgNumVerts   = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(sgOff) + 0);
                const int32_t sgVertOffRel = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(sgOff) + 4);
                const int32_t sgNumIdx     = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(sgOff) + 8);
                const int32_t sgIdxOffRel  = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(sgOff) + 12);
                const int32_t sgNumStrips  = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(sgOff) + 16);
                const int32_t sgStripRel   = ReadLE<int32_t>(vtxBytes, static_cast<size_t>(sgOff) + 20);

                if (sgNumVerts <= 0 || sgNumIdx <= 0 || sgNumStrips <= 0) continue;

                const int64_t vertsBase = sgOff + sgVertOffRel;
                const int64_t idxBase   = sgOff + sgIdxOffRel;
                const int64_t stripBase = sgOff + sgStripRel;
                if (vertsBase < 0 || idxBase < 0 || stripBase < 0 ||
                    !HasArrayRange(vtxBytes, static_cast<size_t>(vertsBase), static_cast<size_t>(sgNumVerts), kVtxVertexSize) ||
                    !HasArrayRange(vtxBytes, static_cast<size_t>(idxBase), static_cast<size_t>(sgNumIdx), 2u) ||
                    !HasArrayRange(vtxBytes, static_cast<size_t>(stripBase), static_cast<size_t>(sgNumStrips), kVtxStripSize)) {
                    continue;
                }

                const uint32_t localVertBase = static_cast<uint32_t>(outMesh.vertices.size());
                outMesh.vertices.reserve(outMesh.vertices.size() + static_cast<size_t>(sgNumVerts));
                std::vector<uint8_t> vertValid(static_cast<size_t>(sgNumVerts), 0u);

                for (int32_t vi = 0; vi < sgNumVerts; ++vi) {
                    const size_t vo = static_cast<size_t>(vertsBase) + static_cast<size_t>(vi) * kVtxVertexSize;
                    const uint16_t origMeshVertId = ReadLE<uint16_t>(vtxBytes, vo + 4);
                    const int64_t vvdIdx = modelBaseVert + meshVertOff + static_cast<int64_t>(origMeshVertId);
                    ModelVertex mv{};
                    mv.vhvMeshIndex = thisVhvMeshIdx;
                    mv.vhvVertexIndex = origMeshVertId;
                    if (vvdIdx >= 0 && static_cast<size_t>(vvdIdx) < vvdVerts.size()) {
                        const auto& srcV = vvdVerts[static_cast<size_t>(vvdIdx)];
                        mv.position = srcV.position;
                        mv.normal = srcV.normal;
                        mv.uv = srcV.uv;
                        mv.boneWeights = srcV.boneWeights;
                        mv.boneIndices = srcV.boneIndices;
                        mv.numBones = srcV.numBones;
                        vertValid[static_cast<size_t>(vi)] = 1u;
                    }
                    outMesh.vertices.push_back(mv);
                }

                auto emitTri = [&](uint16_t localA, uint16_t localB, uint16_t localC) {
                    if (localA >= static_cast<uint32_t>(sgNumVerts) ||
                        localB >= static_cast<uint32_t>(sgNumVerts) ||
                        localC >= static_cast<uint32_t>(sgNumVerts)) {
                        return;
                    }
                    if (!vertValid[localA] || !vertValid[localB] || !vertValid[localC]) {
                        return;
                    }
                    if (localA == localB || localB == localC || localA == localC) {
                        return;
                    }
                    const uint32_t ia = localVertBase + localA;
                    uint32_t ib = localVertBase + localB;
                    uint32_t ic = localVertBase + localC;

                    // Source VTX triangles are CW; align outward CCW using average vertex normal.
                    const glm::vec3& pa = outMesh.vertices[ia].position;
                    const glm::vec3& pb = outMesh.vertices[ib].position;
                    const glm::vec3& pc = outMesh.vertices[ic].position;
                    const glm::vec3 triCross = glm::cross(pb - pa, pc - pa);
                    const glm::vec3 avgN = outMesh.vertices[ia].normal + outMesh.vertices[ib].normal + outMesh.vertices[ic].normal;
                    if (glm::dot(triCross, avgN) < 0.0f) {
                        std::swap(ib, ic);
                    }

                    outMesh.indices.push_back(ia);
                    outMesh.indices.push_back(ib);
                    outMesh.indices.push_back(ic);
                };

                for (int32_t s = 0; s < sgNumStrips; ++s) {
                    const size_t so = static_cast<size_t>(stripBase) + static_cast<size_t>(s) * kVtxStripSize;
                    const int32_t stripNumIdx = ReadLE<int32_t>(vtxBytes, so + 0);
                    const int32_t stripIdxOff = ReadLE<int32_t>(vtxBytes, so + 4);
                    // OptimizedModel::StripHeader_t (#pragma pack(1)): numBones at 16..17, flags at 18.
                    const uint8_t stripFlags  = std::to_integer<uint8_t>(vtxBytes[so + 18]);
                    if (stripNumIdx < 3 || stripIdxOff < 0 ||
                        static_cast<uint64_t>(stripIdxOff) + static_cast<uint64_t>(stripNumIdx) > static_cast<uint64_t>(sgNumIdx)) {
                        continue;
                    }

                    auto readSgIdx = [&](int32_t k) -> uint16_t {
                        return ReadLE<uint16_t>(vtxBytes, static_cast<size_t>(idxBase) + static_cast<size_t>(stripIdxOff + k) * 2u);
                    };

                    if ((stripFlags & 0x02u) != 0u) {
                        // STRIP_IS_TRISTRIP
                        for (int32_t k = 0; k + 2 < stripNumIdx; ++k) {
                            const uint16_t a = readSgIdx(k);
                            const uint16_t b = readSgIdx(k + 1);
                            const uint16_t c = readSgIdx(k + 2);
                            if ((k & 1) == 0) emitTri(a, b, c);
                            else emitTri(a, c, b);
                        }
                    } else {
                        // STRIP_IS_TRILIST (0x01)
                        for (int32_t k = 0; k + 2 < stripNumIdx; k += 3) {
                            emitTri(readSgIdx(k), readSgIdx(k + 1), readSgIdx(k + 2));
                        }
                    }
                }
            }

            if (!outMesh.indices.empty()) {
                model.meshes.push_back(std::move(outMesh));
            }
        }
        }
    }

    return model;
}

Result<ParsedStaticModel> LoadStaticModelFromVfs(
    const vfs::FileSystem& vfs,
    std::string_view modelPath) {

    std::string base(modelPath);
    std::replace(base.begin(), base.end(), '\\', '/');
    if (base.size() >= 4) {
        const std::string_view tail(base.data() + base.size() - 4, 4);
        if ((tail[0] == '.') &&
            (tail[1] == 'm' || tail[1] == 'M') &&
            (tail[2] == 'd' || tail[2] == 'D') &&
            (tail[3] == 'l' || tail[3] == 'L')) {
            base.resize(base.size() - 4);
        }
    }

    const std::string mdlPath = base + ".mdl";
    const std::string vvdPath = base + ".vvd";
    const std::string vtxPath = base + ".dx90.vtx";

    auto mdlFile = vfs.ReadFile(mdlPath);
    if (!mdlFile) return std::unexpected(mdlFile.error());
    auto vvdFile = vfs.ReadFile(vvdPath);
    if (!vvdFile) return std::unexpected(vvdFile.error());
    auto vtxFile = vfs.ReadFile(vtxPath);
    if (!vtxFile) {
        vtxFile = vfs.ReadFile(base + ".vtx");
        if (!vtxFile) return std::unexpected(vtxFile.error());
    }

    return ParseStaticModel(mdlPath, mdlFile->data, vvdFile->data, vtxFile->data);
}

Result<VhvFile> ParseVhv(std::span<const std::byte> vhvBytes) {
    constexpr size_t kVhvHeaderSize = 40;
    constexpr size_t kVhvMeshSize   = 28;

    if (!HasRange(vhvBytes, 0, kVhvHeaderSize)) {
        return MakeError(ErrorCode::OutOfBounds, "VHV buffer smaller than header");
    }

    VhvFile out{};
    out.version = ReadLE<int32_t>(vhvBytes, 0);
    if (out.version != 2) {
        return MakeError(ErrorCode::UnsupportedFeature, "Unsupported VHV version {}", out.version);
    }
    out.checksum = ReadLE<int32_t>(vhvBytes, 4);
    const int32_t vertexFlags = ReadLE<int32_t>(vhvBytes, 8);
    const int32_t vertexSize  = ReadLE<int32_t>(vhvBytes, 12);
    const int32_t numMeshes   = ReadLE<int32_t>(vhvBytes, 20);

    if ((vertexFlags & 0x04) == 0 || vertexSize != 4 || numMeshes < 0) {
        return MakeError(ErrorCode::UnsupportedFeature,
                         "Unsupported VHV vertex layout (flags={}, size={}, meshes={})",
                         vertexFlags, vertexSize, numMeshes);
    }
    if (!HasArrayRange(vhvBytes, kVhvHeaderSize, static_cast<size_t>(numMeshes), kVhvMeshSize)) {
        return MakeError(ErrorCode::OutOfBounds, "VHV mesh table out of bounds");
    }

    out.meshColors.reserve(static_cast<size_t>(numMeshes));
    for (int32_t m = 0; m < numMeshes; ++m) {
        const size_t mo = kVhvHeaderSize + static_cast<size_t>(m) * kVhvMeshSize;
        const int32_t lod = ReadLE<int32_t>(vhvBytes, mo + 0);
        const int32_t count = ReadLE<int32_t>(vhvBytes, mo + 4);
        const int32_t offset = ReadLE<int32_t>(vhvBytes, mo + 8);
        if (lod != 0) continue;
        if (count < 0 || offset < 0 ||
            !HasArrayRange(vhvBytes, static_cast<size_t>(offset), static_cast<size_t>(count), 4u)) {
            return MakeError(ErrorCode::OutOfBounds, "VHV mesh {} vertex color array out of bounds", m);
        }

        // Source stores BGRA8888 vertex lighting colors in gamma 2.2 space scaled by OVERBRIGHT (2.0);
        // in linear space, pow((c / 255) * 2.0, 2.2) = pow(c / 255, 2.2) * 4.5947934f.
        constexpr float kLinearOverbrightScale = 4.5947934f;
        std::vector<glm::vec3> colors(static_cast<size_t>(count));
        for (int32_t i = 0; i < count; ++i) {
            const size_t co = static_cast<size_t>(offset) + static_cast<size_t>(i) * 4u;
            const uint8_t b = std::to_integer<uint8_t>(vhvBytes[co + 0]);
            const uint8_t g = std::to_integer<uint8_t>(vhvBytes[co + 1]);
            const uint8_t r = std::to_integer<uint8_t>(vhvBytes[co + 2]);
            colors[static_cast<size_t>(i)] = glm::vec3(
                Gamma22ByteToLinear(r) * kLinearOverbrightScale,
                Gamma22ByteToLinear(g) * kLinearOverbrightScale,
                Gamma22ByteToLinear(b) * kLinearOverbrightScale);
        }
        out.meshColors.push_back(std::move(colors));
    }

    return out;
}

std::string ResolveModelMaterialVmtPath(
    const vfs::FileSystem& vfs,
    const ParsedStaticModel& model,
    int32_t textureIndex) {

    if (textureIndex < 0 || static_cast<size_t>(textureIndex) >= model.textureNames.size()) {
        return {};
    }
    const std::string& texName = model.textureNames[static_cast<size_t>(textureIndex)];
    if (texName.empty()) return {};

    for (const std::string& dir : model.cdMaterials) {
        std::string combined = dir;
        std::replace(combined.begin(), combined.end(), '\\', '/');
        if (!combined.empty() && combined.back() != '/') combined.push_back('/');
        combined += texName;
        auto norm = NormalizeMaterialVmtPath(combined);
        if (norm && vfs.Exists(*norm)) {
            return *norm;
        }
    }

    auto direct = NormalizeMaterialVmtPath(texName);
    if (direct && vfs.Exists(*direct)) {
        return *direct;
    }
    return {};
}

} // namespace slw::formats
