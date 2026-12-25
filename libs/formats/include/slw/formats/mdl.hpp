#pragma once

#include "slw/core/error.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/vec2.hpp>
#include <glm/vec3.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

struct ModelVertex {
    glm::vec3 position{ 0.0f };
    glm::vec3 normal{ 0.0f, 0.0f, 1.0f };
    glm::vec2 uv{ 0.0f };
    std::array<float, 3> boneWeights{ 1.0f, 0.0f, 0.0f };
    std::array<uint8_t, 3> boneIndices{ 0u, 0u, 0u };
    uint8_t numBones = 1u;
    uint32_t vhvMeshIndex = 0;
    uint32_t vhvVertexIndex = 0;
};

struct ModelMesh {
    int32_t skinRefIndex = 0; // Index into skin family row -> texture index
    uint32_t bodyPartIndex = 0;
    uint32_t subModelIndex = 0;
    std::vector<ModelVertex> vertices;
    std::vector<uint32_t> indices; // Triangle list, outward CCW winding
};

struct ParsedStaticModel {
    std::string modelPath;
    int32_t version = 0;
    int32_t checksum = 0;
    uint32_t flags = 0;

    std::vector<std::string> textureNames;
    std::vector<std::string> cdMaterials;
    uint32_t numSkinRef = 0;
    uint32_t numSkinFamilies = 0;
    std::vector<int16_t> skinTable; // [family * numSkinRef + skinRef] -> texture index
    std::vector<uint32_t> bodyPartBaseValues; // Multiplier base per bodypart for SetBodyGroup decoding
    std::vector<uint32_t> bodyPartModelCounts;

    std::vector<ModelMesh> meshes;

    // Resolves the material index into textureNames for a given skin family & skinRefIndex.
    [[nodiscard]] int32_t ResolveTextureIndex(int32_t skinFamily, int32_t skinRefIndex) const noexcept;

    // Returns the active sub-model index for bodyPartIndex given Source packed bodyGroup value.
    [[nodiscard]] uint32_t ActiveSubModelForBodyGroup(uint32_t bodyGroup, uint32_t bodyPartIndex) const noexcept;
};

// Parsed Source 1 Hardware Vertex Colors (.vhv v2, e.g. sp_hdr_<id>.vhv / sp_<id>.vhv).
struct VhvFile {
    int32_t version = 0;
    int32_t checksum = 0;
    // Per LOD-0 mesh vertex colors (linearized RGB from BGRA8888, alpha discarded).
    std::vector<std::vector<glm::vec3>> meshColors;
};

// Parses a standalone .mdl + .vvd + .dx90.vtx triad (bind pose, LOD 0, bodypart model 0).
[[nodiscard]] Result<ParsedStaticModel> ParseStaticModel(
    std::string_view modelPath,
    std::span<const std::byte> mdlBytes,
    std::span<const std::byte> vvdBytes,
    std::span<const std::byte> vtxBytes);

// Loads .mdl, .vvd, and .dx90.vtx from the mounted VFS and parses LOD-0 geometry.
[[nodiscard]] Result<ParsedStaticModel> LoadStaticModelFromVfs(
    const vfs::FileSystem& vfs,
    std::string_view modelPath);

// Parses a Source 1 .vhv v2 vertex-lighting file (strict bounds checking).
[[nodiscard]] Result<VhvFile> ParseVhv(std::span<const std::byte> vhvBytes);

// Finds the first existing VMT virtual path for a model texture index using cdMaterials.
[[nodiscard]] std::string ResolveModelMaterialVmtPath(
    const vfs::FileSystem& vfs,
    const ParsedStaticModel& model,
    int32_t textureIndex);

} // namespace slw::formats
