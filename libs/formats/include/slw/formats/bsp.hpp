#pragma once

#include "slw/core/error.hpp"
#include "slw/formats/bsp_types.hpp"
#include "slw/formats/entity.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace slw::formats {

struct BspHeaderInfo {
    int32_t version = 0;
    int32_t mapRevision = 0;
    std::array<BspLumpEntry, kBspLumpCount> lumps{};
};

// Decompressed PVS cluster visibility matrix (Spec v3.1 Section 7.3).
struct BspVisibility {
    uint32_t numClusters = 0;
    uint32_t rowBytes = 0;
    std::vector<uint8_t> pvsBits; // numClusters * rowBytes

    [[nodiscard]] bool IsEmpty() const noexcept {
        return numClusters == 0 || pvsBits.empty();
    }

    // Returns true if targetCluster is potentially visible from viewerCluster.
    // Out-of-range or negative clusters conservatively return true (camera outside world).
    [[nodiscard]] bool IsClusterVisible(int32_t viewerCluster, int32_t targetCluster) const noexcept;
};

struct BspParseOptions {
    bool preferHdr = true;
    size_t maxLumpBytes = 128ull * 1024ull * 1024ull;
    size_t maxPvsTableBytes = 64ull * 1024ull * 1024ull;
};

struct BspFile {
    int32_t version = 0;
    int32_t mapRevision = 0;
    bool usingHdr = false; // True when LUMP_FACES_HDR (58) + LUMP_LIGHTING_HDR (53) were selected as a pair

    EntityList entities;
    std::vector<BspPlane> planes;
    std::vector<BspTexData> texData;
    std::vector<std::string> texDataStrings; // Resolved material paths indexed by texData.nameStringTableId
    std::vector<glm::vec3> vertices;
    std::vector<BspNode> nodes;
    std::vector<BspTexInfo> texInfo;
    std::vector<BspFace> faces;              // From LUMP_FACES_HDR (58) if usingHdr, else LUMP_FACES (7)
    std::vector<ColorRGBExp32> lighting;     // From LUMP_LIGHTING_HDR (53) if usingHdr, else LUMP_LIGHTING (8)
    std::vector<BspLeaf> leafs;
    std::vector<BspEdge> edges;
    std::vector<int32_t> surfEdges;
    std::vector<BspModel> models;            // models[0] = worldspawn, models[1..N] = brush entities
    std::vector<uint16_t> leafFaces;
    std::vector<BspDispInfo> dispInfos;
    std::vector<BspDispVert> dispVerts;
    BspVisibility visibility;

    // M5: Static props & model lighting (GameLump 'sprp', WorldLights, LeafAmbientCubes)
    std::vector<std::string> staticPropDict;
    std::vector<BspStaticProp> staticProps;
    std::vector<BspWorldLight> worldLights;
    std::vector<BspLeafAmbientIndex> leafAmbientIndex;
    std::vector<BspAmbientSample> leafAmbientSamples;

    // Raw byte range of LUMP_PAKFILE (40) inside the original BSP buffer (if present).
    uint32_t pakfileOffset = 0;
    uint32_t pakfileLength = 0;

    // Traverses the BSP tree starting at models[0].headNode to find the leaf containing 'point'.
    // Returns -1 if the BSP has no leaves or tree is invalid/cyclic.
    [[nodiscard]] int32_t FindLeafForPoint(const glm::vec3& point) const noexcept;

    // Samples the 6-sided linear HDR ambient cube (+X, -X, +Y, -Y, +Z, -Z) at 'point'.
    [[nodiscard]] std::array<glm::vec3, 6> SampleAmbientCube(const glm::vec3& point) const noexcept;

    // Resolves material name for a face via texInfo -> texData -> texDataStrings (empty if invalid).
    [[nodiscard]] std::string_view GetFaceMaterialName(const BspFace& face) const noexcept;
};

// Validates VBSP magic, header bounds, and parses the 64-lump directory.
[[nodiscard]] Result<BspHeaderInfo> InspectBspHeader(std::span<const std::byte> data);

// Extracts raw ZIP bytes from LUMP_PAKFILE (40) for mounting via vfs::FileSystem::MountPakfile().
// Returns empty vector if the BSP has no pakfile lump.
[[nodiscard]] Result<std::vector<std::byte>> ExtractBspPakfile(std::span<const std::byte> bspBytes);

// Full Source 1 VBSP parser with strict bounds checking, LZMA lump decompression,
// synchronized HDR/LDR lump pair selection, RLE PVS expansion, and entity parsing.
[[nodiscard]] Result<BspFile> ParseBsp(
    std::span<const std::byte> bspBytes,
    const BspParseOptions& options = {});

} // namespace slw::formats
