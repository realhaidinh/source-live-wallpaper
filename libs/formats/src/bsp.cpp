#include "slw/formats/bsp.hpp"
#include "slw/vfs/lzma.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cstring>
#include <limits>

namespace slw::formats {

namespace {

constexpr size_t kBspHeaderSize = 4 + 4 + kBspLumpCount * 16 + 4; // 1036 bytes
constexpr int32_t kMinSupportedBspVersion = 19;
constexpr int32_t kMaxSupportedBspVersion = 21;

constexpr size_t kDiskPlaneSize    = 20;
constexpr size_t kDiskTexDataSize  = 32;
constexpr size_t kDiskVertexSize   = 12;
constexpr size_t kDiskNodeSize     = 32;
constexpr size_t kDiskTexInfoSize  = 72;
constexpr size_t kDiskFaceSize     = 56;
constexpr size_t kDiskLightingSize = 4;
constexpr size_t kDiskLeafV19Size  = 56;
constexpr size_t kDiskLeafV20Size  = 32;
constexpr size_t kDiskEdgeSize     = 4;
constexpr size_t kDiskSurfEdgeSize = 4;
constexpr size_t kDiskModelSize    = 48;
constexpr size_t kDiskLeafFaceSize = 2;
constexpr size_t kDiskDispInfoSize = 176;
constexpr size_t kDiskDispVertSize = 20;

template <typename T>
T ReadLE(std::span<const std::byte> s, size_t offset) noexcept {
    T val{};
    std::memcpy(&val, s.data() + offset, sizeof(T));
    return val;
}

struct LumpDataView {
    std::span<const std::byte> bytes;
    std::vector<std::byte> ownedDecompressed;
    int32_t version = 0;
};

Result<LumpDataView> ExtractLumpData(
    std::span<const std::byte> bspBytes,
    const BspHeaderInfo& header,
    BspLump lumpId,
    size_t maxLumpBytes) {

    const auto idx = static_cast<size_t>(lumpId);
    const BspLumpEntry& entry = header.lumps[idx];
    LumpDataView out{};
    out.version = entry.version;

    if (entry.fileLength == 0) {
        return out;
    }
    if (entry.fileOffset < 0 || entry.fileLength < 0) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "BSP lump {} has negative offset ({}) or length ({})",
            idx,
            entry.fileOffset,
            entry.fileLength);
    }

    const size_t ofs = static_cast<size_t>(entry.fileOffset);
    const size_t len = static_cast<size_t>(entry.fileLength);
    if (ofs > bspBytes.size() || len > bspBytes.size() - ofs) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "BSP lump {} (offset {}, length {}) exceeds file size {}",
            idx,
            ofs,
            len,
            bspBytes.size());
    }

    std::span<const std::byte> raw = bspBytes.subspan(ofs, len);

    // Check for Source Engine LZMA-compressed lump header ("LZMA" magic, 17-byte header).
    // Pakfile (lump 40) is a ZIP archive and never LZMA-lump-wrapped.
    if (lumpId != BspLump::Pakfile && raw.size() >= 17 && std::memcmp(raw.data(), "LZMA", 4) == 0) {
        auto decompressed = slw::vfs::DecompressSourceLzmaLump(raw, maxLumpBytes);
        if (!decompressed) {
            return MakeError(
                ErrorCode::InvalidFormat,
                "Failed to decompress LZMA BSP lump {}: {}",
                idx,
                decompressed.error().message);
        }
        out.ownedDecompressed = std::move(*decompressed);
        out.bytes = out.ownedDecompressed;
        return out;
    }

    if (raw.size() > maxLumpBytes) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "BSP lump {} size ({} bytes) exceeds limit ({} bytes)",
            idx,
            raw.size(),
            maxLumpBytes);
    }

    out.bytes = raw;
    return out;
}

VoidResult CheckDivisible(std::span<const std::byte> bytes, size_t stride, std::string_view name) {
    if (bytes.size() % stride != 0) {
        return MakeError(
            ErrorCode::InvalidFormat,
            "BSP lump '{}' byte length {} is not a multiple of record size {}",
            name,
            bytes.size(),
            stride);
    }
    return {};
}

Result<BspVisibility> ParseVisibilityLump(std::span<const std::byte> bytes, size_t maxPvsTableBytes) {
    BspVisibility vis{};
    if (bytes.empty()) {
        return vis;
    }
    if (bytes.size() < 4) {
        return MakeError(ErrorCode::OutOfBounds, "Visibility lump truncated before numclusters");
    }

    const int32_t rawClusters = ReadLE<int32_t>(bytes, 0);
    if (rawClusters < 0) {
        return MakeError(ErrorCode::InvalidFormat, "Negative cluster count ({}) in visibility lump", rawClusters);
    }
    if (rawClusters == 0) {
        return vis;
    }

    const uint32_t numClusters = static_cast<uint32_t>(rawClusters);
    const uint32_t rowBytes = (numClusters + 7u) / 8u;

    const uint64_t offsetTableBytes = 4ull + static_cast<uint64_t>(numClusters) * 8ull;
    if (offsetTableBytes > bytes.size()) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "Visibility offset table ({} bytes for {} clusters) exceeds lump size {}",
            offsetTableBytes,
            numClusters,
            bytes.size());
    }

    const uint64_t totalPvsBytes = static_cast<uint64_t>(numClusters) * static_cast<uint64_t>(rowBytes);
    if (totalPvsBytes > maxPvsTableBytes) {
        return MakeError(
            ErrorCode::OutOfBounds,
            "Expanded PVS table ({} bytes for {} clusters) exceeds safety cap ({} bytes)",
            totalPvsBytes,
            numClusters,
            maxPvsTableBytes);
    }

    vis.numClusters = numClusters;
    vis.rowBytes = rowBytes;
    vis.pvsBits.assign(static_cast<size_t>(totalPvsBytes), 0u);

    for (uint32_t c = 0; c < numClusters; ++c) {
        const int32_t pvsOfs = ReadLE<int32_t>(bytes, 4u + static_cast<size_t>(c) * 8u);
        if (pvsOfs < 0 || static_cast<size_t>(pvsOfs) >= bytes.size()) {
            return MakeError(
                ErrorCode::OutOfBounds,
                "Visibility PVS offset {} for cluster {} out of bounds (lump size {})",
                pvsOfs,
                c,
                bytes.size());
        }

        size_t inPos = static_cast<size_t>(pvsOfs);
        size_t outCol = 0;
        uint8_t* dstRow = vis.pvsBits.data() + static_cast<size_t>(c) * rowBytes;

        while (outCol < rowBytes) {
            if (inPos >= bytes.size()) {
                return MakeError(
                    ErrorCode::OutOfBounds,
                    "Truncated RLE PVS stream for cluster {}",
                    c);
            }

            const uint8_t v = std::to_integer<uint8_t>(bytes[inPos++]);
            if (v != 0u) {
                dstRow[outCol++] = v;
            } else {
                if (inPos >= bytes.size()) {
                    return MakeError(
                        ErrorCode::OutOfBounds,
                        "Truncated RLE zero-run count in PVS for cluster {}",
                        c);
                }
                const uint8_t runLen = std::to_integer<uint8_t>(bytes[inPos++]);
                // Output buffer is already zero-initialized; advance cursor safely.
                const size_t step = std::min<size_t>(runLen, rowBytes - outCol);
                outCol += step;
            }
        }
    }

    return vis;
}

} // namespace

bool BspVisibility::IsClusterVisible(int32_t viewerCluster, int32_t targetCluster) const noexcept {
    if (IsEmpty()) return true;
    if (viewerCluster < 0 || targetCluster < 0) return true;
    const auto vc = static_cast<uint32_t>(viewerCluster);
    const auto tc = static_cast<uint32_t>(targetCluster);
    if (vc >= numClusters || tc >= numClusters) return true;

    const size_t byteIdx = static_cast<size_t>(vc) * rowBytes + (tc >> 3u);
    const uint8_t mask = static_cast<uint8_t>(1u << (tc & 7u));
    return (pvsBits[byteIdx] & mask) != 0u;
}

int32_t BspFile::FindLeafForPoint(const glm::vec3& point) const noexcept {
    if (leafs.empty()) return -1;
    if (models.empty()) return 0;

    int32_t nodeIdx = models[0].headNode;
    const size_t maxSteps = nodes.size() + 1u;
    size_t steps = 0;

    while (nodeIdx >= 0) {
        if (steps++ >= maxSteps) {
            return -1; // Guard against cyclic malformed BSP trees
        }
        if (static_cast<size_t>(nodeIdx) >= nodes.size()) {
            return -1;
        }
        const BspNode& node = nodes[static_cast<size_t>(nodeIdx)];
        if (node.planeNum < 0 || static_cast<size_t>(node.planeNum) >= planes.size()) {
            return -1;
        }
        const BspPlane& plane = planes[static_cast<size_t>(node.planeNum)];
        const float dist = glm::dot(point, plane.normal) - plane.dist;
        nodeIdx = (dist >= 0.0f) ? node.children[0] : node.children[1];
    }

    const int32_t leafIdx = -(nodeIdx + 1);
    if (leafIdx < 0 || static_cast<size_t>(leafIdx) >= leafs.size()) {
        return -1;
    }
    return leafIdx;
}

std::string_view BspFile::GetFaceMaterialName(const BspFace& face) const noexcept {
    if (face.texInfo < 0 || static_cast<size_t>(face.texInfo) >= texInfo.size()) {
        return {};
    }
    const int32_t tdIdx = texInfo[static_cast<size_t>(face.texInfo)].texData;
    if (tdIdx < 0 || static_cast<size_t>(tdIdx) >= texData.size()) {
        return {};
    }
    const int32_t strIdx = texData[static_cast<size_t>(tdIdx)].nameStringTableId;
    if (strIdx < 0 || static_cast<size_t>(strIdx) >= texDataStrings.size()) {
        return {};
    }
    return texDataStrings[static_cast<size_t>(strIdx)];
}

Result<BspHeaderInfo> InspectBspHeader(std::span<const std::byte> data) {
    if (data.size() < kBspHeaderSize) {
        return MakeError(ErrorCode::OutOfBounds, "BSP buffer smaller than header ({} bytes)", data.size());
    }

    if (std::memcmp(data.data(), "VBSP", 4) != 0) {
        return MakeError(ErrorCode::InvalidFormat, "Invalid BSP magic (expected VBSP)");
    }

    BspHeaderInfo info{};
    info.version = ReadLE<int32_t>(data, 4);

    for (uint32_t i = 0; i < kBspLumpCount; ++i) {
        const size_t base = 8u + static_cast<size_t>(i) * 16u;
        info.lumps[i].fileOffset = ReadLE<int32_t>(data, base + 0);
        info.lumps[i].fileLength = ReadLE<int32_t>(data, base + 4);
        info.lumps[i].version    = ReadLE<int32_t>(data, base + 8);
        info.lumps[i].fourCC     = ReadLE<uint32_t>(data, base + 12);
    }

    info.mapRevision = ReadLE<int32_t>(data, 8u + kBspLumpCount * 16u);
    return info;
}

Result<std::vector<std::byte>> ExtractBspPakfile(std::span<const std::byte> bspBytes) {
    auto hdrRes = InspectBspHeader(bspBytes);
    if (!hdrRes) return std::unexpected(hdrRes.error());

    const BspLumpEntry& pak = hdrRes->lumps[static_cast<size_t>(BspLump::Pakfile)];
    if (pak.fileLength == 0) {
        return std::vector<std::byte>{};
    }
    if (pak.fileOffset < 0 || pak.fileLength < 0) {
        return MakeError(ErrorCode::OutOfBounds, "Invalid BSP pakfile lump offset/length");
    }

    const size_t ofs = static_cast<size_t>(pak.fileOffset);
    const size_t len = static_cast<size_t>(pak.fileLength);
    if (ofs > bspBytes.size() || len > bspBytes.size() - ofs) {
        return MakeError(ErrorCode::OutOfBounds, "BSP pakfile lump out of bounds");
    }

    return std::vector<std::byte>(bspBytes.data() + ofs, bspBytes.data() + ofs + len);
}

Result<BspFile> ParseBsp(std::span<const std::byte> bspBytes, const BspParseOptions& options) {
    auto hdrRes = InspectBspHeader(bspBytes);
    if (!hdrRes) return std::unexpected(hdrRes.error());
    const BspHeaderInfo& hdr = *hdrRes;

    if (hdr.version < kMinSupportedBspVersion || hdr.version > kMaxSupportedBspVersion) {
        return MakeError(
            ErrorCode::UnsupportedFeature,
            "Unsupported VBSP version {} (supported: {}-{})",
            hdr.version,
            kMinSupportedBspVersion,
            kMaxSupportedBspVersion);
    }

    BspFile bsp{};
    bsp.version = hdr.version;
    bsp.mapRevision = hdr.mapRevision;

    // Record pakfile slice metadata (validated against file bounds)
    {
        const BspLumpEntry& pak = hdr.lumps[static_cast<size_t>(BspLump::Pakfile)];
        if (pak.fileLength > 0) {
            if (pak.fileOffset < 0 ||
                static_cast<size_t>(pak.fileOffset) > bspBytes.size() ||
                static_cast<size_t>(pak.fileLength) > bspBytes.size() - static_cast<size_t>(pak.fileOffset)) {
                return MakeError(ErrorCode::OutOfBounds, "BSP pakfile lump exceeds file bounds");
            }
            bsp.pakfileOffset = static_cast<uint32_t>(pak.fileOffset);
            bsp.pakfileLength = static_cast<uint32_t>(pak.fileLength);
        }
    }

    // 1. Entities (Lump 0)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::Entities, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (!lump->bytes.empty()) {
            std::string_view txt(reinterpret_cast<const char*>(lump->bytes.data()), lump->bytes.size());
            auto ents = ParseEntityLump(txt);
            if (!ents) return std::unexpected(ents.error());
            bsp.entities = std::move(*ents);
        }
    }

    // 2. Planes (Lump 1)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::Planes, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskPlaneSize, "PLANES"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskPlaneSize;
        bsp.planes.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskPlaneSize;
            bsp.planes[i].normal = glm::vec3(
                ReadLE<float>(lump->bytes, base + 0),
                ReadLE<float>(lump->bytes, base + 4),
                ReadLE<float>(lump->bytes, base + 8));
            bsp.planes[i].dist = ReadLE<float>(lump->bytes, base + 12);
            bsp.planes[i].type = ReadLE<int32_t>(lump->bytes, base + 16);
        }
    }

    // 3. TexData (Lump 2) + String Table (44) + String Data (43)
    {
        auto tdLump = ExtractLumpData(bspBytes, hdr, BspLump::TexData, options.maxLumpBytes);
        if (!tdLump) return std::unexpected(tdLump.error());
        if (auto ok = CheckDivisible(tdLump->bytes, kDiskTexDataSize, "TEXDATA"); !ok) return std::unexpected(ok.error());
        const size_t count = tdLump->bytes.size() / kDiskTexDataSize;
        bsp.texData.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskTexDataSize;
            bsp.texData[i].reflectivity = glm::vec3(
                ReadLE<float>(tdLump->bytes, base + 0),
                ReadLE<float>(tdLump->bytes, base + 4),
                ReadLE<float>(tdLump->bytes, base + 8));
            bsp.texData[i].nameStringTableId = ReadLE<int32_t>(tdLump->bytes, base + 12);
            bsp.texData[i].width             = ReadLE<int32_t>(tdLump->bytes, base + 16);
            bsp.texData[i].height            = ReadLE<int32_t>(tdLump->bytes, base + 20);
            bsp.texData[i].viewWidth         = ReadLE<int32_t>(tdLump->bytes, base + 24);
            bsp.texData[i].viewHeight        = ReadLE<int32_t>(tdLump->bytes, base + 28);
        }

        auto strData = ExtractLumpData(bspBytes, hdr, BspLump::TexDataStringData, options.maxLumpBytes);
        if (!strData) return std::unexpected(strData.error());
        auto strTable = ExtractLumpData(bspBytes, hdr, BspLump::TexDataStringTable, options.maxLumpBytes);
        if (!strTable) return std::unexpected(strTable.error());
        if (auto ok = CheckDivisible(strTable->bytes, 4, "TEXDATA_STRING_TABLE"); !ok) return std::unexpected(ok.error());

        const size_t numStrings = strTable->bytes.size() / 4;
        bsp.texDataStrings.resize(numStrings);
        const auto* rawChars = reinterpret_cast<const char*>(strData->bytes.data());
        const size_t rawLen = strData->bytes.size();

        for (size_t i = 0; i < numStrings; ++i) {
            const int32_t strOfs = ReadLE<int32_t>(strTable->bytes, i * 4);
            if (strOfs < 0 || static_cast<size_t>(strOfs) >= rawLen) {
                return MakeError(
                    ErrorCode::OutOfBounds,
                    "TexData string offset {} out of bounds (string data size {})",
                    strOfs,
                    rawLen);
            }
            const size_t start = static_cast<size_t>(strOfs);
            size_t end = start;
            while (end < rawLen && rawChars[end] != '\0') {
                ++end;
            }
            bsp.texDataStrings[i].assign(rawChars + start, end - start);
        }
    }

    // 4. Vertexes (Lump 3)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::Vertexes, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskVertexSize, "VERTEXES"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskVertexSize;
        bsp.vertices.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskVertexSize;
            bsp.vertices[i] = glm::vec3(
                ReadLE<float>(lump->bytes, base + 0),
                ReadLE<float>(lump->bytes, base + 4),
                ReadLE<float>(lump->bytes, base + 8));
        }
    }

    // 5. Visibility (Lump 4)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::Visibility, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        auto visRes = ParseVisibilityLump(lump->bytes, options.maxPvsTableBytes);
        if (!visRes) return std::unexpected(visRes.error());
        bsp.visibility = std::move(*visRes);
    }

    // 6. Nodes (Lump 5)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::Nodes, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskNodeSize, "NODES"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskNodeSize;
        bsp.nodes.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskNodeSize;
            bsp.nodes[i].planeNum    = ReadLE<int32_t>(lump->bytes, base + 0);
            bsp.nodes[i].children[0] = ReadLE<int32_t>(lump->bytes, base + 4);
            bsp.nodes[i].children[1] = ReadLE<int32_t>(lump->bytes, base + 8);
            bsp.nodes[i].mins = glm::vec3(
                static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 12)),
                static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 14)),
                static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 16)));
            bsp.nodes[i].maxs = glm::vec3(
                static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 18)),
                static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 20)),
                static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 22)));
            bsp.nodes[i].firstFace = ReadLE<uint16_t>(lump->bytes, base + 24);
            bsp.nodes[i].numFaces  = ReadLE<uint16_t>(lump->bytes, base + 26);
            bsp.nodes[i].area      = ReadLE<int16_t>(lump->bytes, base + 28);
        }
    }

    // 7. TexInfo (Lump 6)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::TexInfo, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskTexInfoSize, "TEXINFO"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskTexInfoSize;
        bsp.texInfo.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskTexInfoSize;
            for (size_t row = 0; row < 2; ++row) {
                bsp.texInfo[i].textureVecs[row] = glm::vec4(
                    ReadLE<float>(lump->bytes, base + row * 16 + 0),
                    ReadLE<float>(lump->bytes, base + row * 16 + 4),
                    ReadLE<float>(lump->bytes, base + row * 16 + 8),
                    ReadLE<float>(lump->bytes, base + row * 16 + 12));
                bsp.texInfo[i].lightmapVecs[row] = glm::vec4(
                    ReadLE<float>(lump->bytes, base + 32 + row * 16 + 0),
                    ReadLE<float>(lump->bytes, base + 32 + row * 16 + 4),
                    ReadLE<float>(lump->bytes, base + 32 + row * 16 + 8),
                    ReadLE<float>(lump->bytes, base + 32 + row * 16 + 12));
            }
            bsp.texInfo[i].flags   = ReadLE<uint32_t>(lump->bytes, base + 64);
            bsp.texInfo[i].texData = ReadLE<int32_t>(lump->bytes, base + 68);
        }
    }

    // 8. Synchronized HDR / LDR Face + Lighting Pair (Spec v3.1 Section 6.3)
    // NEVER mix LUMP_FACES_HDR with LUMP_LIGHTING or LUMP_FACES with LUMP_LIGHTING_HDR!
    {
        const bool hasHdrPair =
            hdr.lumps[static_cast<size_t>(BspLump::FacesHdr)].fileLength > 0 &&
            hdr.lumps[static_cast<size_t>(BspLump::LightingHdr)].fileLength > 0;
        const bool hasLdrFaces =
            hdr.lumps[static_cast<size_t>(BspLump::Faces)].fileLength > 0;

        bsp.usingHdr = (options.preferHdr && hasHdrPair) || (!hasLdrFaces && hasHdrPair);
        const BspLump faceLumpId = bsp.usingHdr ? BspLump::FacesHdr : BspLump::Faces;
        const BspLump lightLumpId = bsp.usingHdr ? BspLump::LightingHdr : BspLump::Lighting;

        auto faceLump = ExtractLumpData(bspBytes, hdr, faceLumpId, options.maxLumpBytes);
        if (!faceLump) return std::unexpected(faceLump.error());
        if (auto ok = CheckDivisible(faceLump->bytes, kDiskFaceSize, bsp.usingHdr ? "FACES_HDR" : "FACES"); !ok) {
            return std::unexpected(ok.error());
        }

        const size_t faceCount = faceLump->bytes.size() / kDiskFaceSize;
        bsp.faces.resize(faceCount);
        for (size_t i = 0; i < faceCount; ++i) {
            const size_t base = i * kDiskFaceSize;
            BspFace& f = bsp.faces[i];
            f.planeNum           = ReadLE<uint16_t>(faceLump->bytes, base + 0);
            f.side               = std::to_integer<uint8_t>(faceLump->bytes[base + 2]);
            f.onNode             = std::to_integer<uint8_t>(faceLump->bytes[base + 3]);
            f.firstEdge          = ReadLE<int32_t>(faceLump->bytes, base + 4);
            f.numEdges           = ReadLE<int16_t>(faceLump->bytes, base + 8);
            f.texInfo            = ReadLE<int16_t>(faceLump->bytes, base + 10);
            f.dispInfo           = ReadLE<int16_t>(faceLump->bytes, base + 12);
            f.surfaceFogVolumeId = ReadLE<int16_t>(faceLump->bytes, base + 14);
            for (size_t s = 0; s < 4; ++s) {
                f.styles[s] = std::to_integer<uint8_t>(faceLump->bytes[base + 16 + s]);
            }
            f.lightOffset            = ReadLE<int32_t>(faceLump->bytes, base + 20);
            f.area                   = ReadLE<float>(faceLump->bytes, base + 24);
            f.lightmapMinsInLuxels.x = ReadLE<int32_t>(faceLump->bytes, base + 28);
            f.lightmapMinsInLuxels.y = ReadLE<int32_t>(faceLump->bytes, base + 32);
            f.lightmapSizeInLuxels.x = ReadLE<int32_t>(faceLump->bytes, base + 36);
            f.lightmapSizeInLuxels.y = ReadLE<int32_t>(faceLump->bytes, base + 40);
            f.origFace               = ReadLE<int32_t>(faceLump->bytes, base + 44);
            f.numPrims               = ReadLE<uint16_t>(faceLump->bytes, base + 48);
            f.firstPrimId            = ReadLE<uint16_t>(faceLump->bytes, base + 50);
            f.smoothingGroups        = ReadLE<uint32_t>(faceLump->bytes, base + 52);
        }

        auto lightLump = ExtractLumpData(bspBytes, hdr, lightLumpId, options.maxLumpBytes);
        if (!lightLump) return std::unexpected(lightLump.error());
        if (auto ok = CheckDivisible(lightLump->bytes, kDiskLightingSize, bsp.usingHdr ? "LIGHTING_HDR" : "LIGHTING"); !ok) {
            return std::unexpected(ok.error());
        }

        const size_t sampleCount = lightLump->bytes.size() / kDiskLightingSize;
        bsp.lighting.resize(sampleCount);
        for (size_t i = 0; i < sampleCount; ++i) {
            const size_t base = i * kDiskLightingSize;
            bsp.lighting[i].r        = std::to_integer<uint8_t>(lightLump->bytes[base + 0]);
            bsp.lighting[i].g        = std::to_integer<uint8_t>(lightLump->bytes[base + 1]);
            bsp.lighting[i].b        = std::to_integer<uint8_t>(lightLump->bytes[base + 2]);
            bsp.lighting[i].exponent = static_cast<int8_t>(std::to_integer<uint8_t>(lightLump->bytes[base + 3]));
        }
    }

    // 9. Leafs (Lump 10) - handles both v19 (lump version 0, 56 bytes with embedded ambient cube)
    //    and v20+ (lump version >= 1, 32 bytes).
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::Leafs, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (!lump->bytes.empty()) {
            const int32_t ambIdxLen = std::max(
                hdr.lumps[static_cast<size_t>(BspLump::LeafAmbientIndexHdr)].fileLength,
                hdr.lumps[static_cast<size_t>(BspLump::LeafAmbientIndex)].fileLength);
            const bool matchesV20AmbientIndex =
                (ambIdxLen > 0 && (static_cast<size_t>(ambIdxLen) / 4u) * kDiskLeafV20Size == lump->bytes.size());
            const bool isV19Leaf =
                (lump->version == 0) &&
                !matchesV20AmbientIndex &&
                (lump->bytes.size() % kDiskLeafV19Size == 0);
            const size_t stride = isV19Leaf ? kDiskLeafV19Size : kDiskLeafV20Size;
            if (auto ok = CheckDivisible(lump->bytes, stride, "LEAFS"); !ok) return std::unexpected(ok.error());

            const size_t count = lump->bytes.size() / stride;
            bsp.leafs.resize(count);
            for (size_t i = 0; i < count; ++i) {
                const size_t base = i * stride;
                BspLeaf& lf = bsp.leafs[i];
                lf.contents = ReadLE<int32_t>(lump->bytes, base + 0);
                lf.cluster  = ReadLE<int16_t>(lump->bytes, base + 4);
                const uint16_t areaFlags = ReadLE<uint16_t>(lump->bytes, base + 6);
                lf.area  = static_cast<uint16_t>(areaFlags & 0x01FFu);
                lf.flags = static_cast<uint16_t>((areaFlags >> 9u) & 0x007Fu);
                lf.mins = glm::vec3(
                    static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 8)),
                    static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 10)),
                    static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 12)));
                lf.maxs = glm::vec3(
                    static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 14)),
                    static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 16)),
                    static_cast<float>(ReadLE<int16_t>(lump->bytes, base + 18)));
                lf.firstLeafFace   = ReadLE<uint16_t>(lump->bytes, base + 20);
                lf.numLeafFaces    = ReadLE<uint16_t>(lump->bytes, base + 22);
                lf.firstLeafBrush  = ReadLE<uint16_t>(lump->bytes, base + 24);
                lf.numLeafBrushes  = ReadLE<uint16_t>(lump->bytes, base + 26);
                lf.leafWaterDataId = ReadLE<int16_t>(lump->bytes, base + 28);

                if (isV19Leaf) {
                    lf.hasEmbeddedAmbient = true;
                    for (size_t side = 0; side < 6; ++side) {
                        const size_t ofs = base + 30 + side * 4;
                        lf.embeddedAmbientCube[side].r = std::to_integer<uint8_t>(lump->bytes[ofs + 0]);
                        lf.embeddedAmbientCube[side].g = std::to_integer<uint8_t>(lump->bytes[ofs + 1]);
                        lf.embeddedAmbientCube[side].b = std::to_integer<uint8_t>(lump->bytes[ofs + 2]);
                        lf.embeddedAmbientCube[side].exponent =
                            static_cast<int8_t>(std::to_integer<uint8_t>(lump->bytes[ofs + 3]));
                    }
                }
            }
        }
    }

    // 10. Edges (Lump 12)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::Edges, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskEdgeSize, "EDGES"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskEdgeSize;
        bsp.edges.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskEdgeSize;
            bsp.edges[i].v0 = ReadLE<uint16_t>(lump->bytes, base + 0);
            bsp.edges[i].v1 = ReadLE<uint16_t>(lump->bytes, base + 2);
        }
    }

    // 11. SurfEdges (Lump 13)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::SurfEdges, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskSurfEdgeSize, "SURFEDGES"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskSurfEdgeSize;
        bsp.surfEdges.resize(count);
        for (size_t i = 0; i < count; ++i) {
            bsp.surfEdges[i] = ReadLE<int32_t>(lump->bytes, i * kDiskSurfEdgeSize);
        }
    }

    // 12. Models (Lump 14)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::Models, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskModelSize, "MODELS"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskModelSize;
        bsp.models.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskModelSize;
            bsp.models[i].mins = glm::vec3(
                ReadLE<float>(lump->bytes, base + 0),
                ReadLE<float>(lump->bytes, base + 4),
                ReadLE<float>(lump->bytes, base + 8));
            bsp.models[i].maxs = glm::vec3(
                ReadLE<float>(lump->bytes, base + 12),
                ReadLE<float>(lump->bytes, base + 16),
                ReadLE<float>(lump->bytes, base + 20));
            bsp.models[i].origin = glm::vec3(
                ReadLE<float>(lump->bytes, base + 24),
                ReadLE<float>(lump->bytes, base + 28),
                ReadLE<float>(lump->bytes, base + 32));
            bsp.models[i].headNode  = ReadLE<int32_t>(lump->bytes, base + 36);
            bsp.models[i].firstFace = ReadLE<int32_t>(lump->bytes, base + 40);
            bsp.models[i].numFaces  = ReadLE<int32_t>(lump->bytes, base + 44);
        }
    }

    // 13. LeafFaces (Lump 16)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::LeafFaces, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskLeafFaceSize, "LEAFFACES"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskLeafFaceSize;
        bsp.leafFaces.resize(count);
        for (size_t i = 0; i < count; ++i) {
            bsp.leafFaces[i] = ReadLE<uint16_t>(lump->bytes, i * kDiskLeafFaceSize);
        }
    }

    // 14. DispInfo (Lump 26)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::DispInfo, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskDispInfoSize, "DISPINFO"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskDispInfoSize;
        bsp.dispInfos.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskDispInfoSize;
            BspDispInfo& d = bsp.dispInfos[i];
            d.startPosition = glm::vec3(
                ReadLE<float>(lump->bytes, base + 0),
                ReadLE<float>(lump->bytes, base + 4),
                ReadLE<float>(lump->bytes, base + 8));
            d.dispVertStart               = ReadLE<int32_t>(lump->bytes, base + 12);
            d.dispTriStart                = ReadLE<int32_t>(lump->bytes, base + 16);
            d.power                       = ReadLE<int32_t>(lump->bytes, base + 20);
            d.minTess                     = ReadLE<int32_t>(lump->bytes, base + 24);
            d.smoothingAngle              = ReadLE<float>(lump->bytes, base + 28);
            d.contents                    = ReadLE<int32_t>(lump->bytes, base + 32);
            d.mapFace                     = ReadLE<uint16_t>(lump->bytes, base + 36);
            // 2 bytes alignment padding at base + 38
            d.lightmapAlphaStart          = ReadLE<int32_t>(lump->bytes, base + 40);
            d.lightmapSamplePositionStart = ReadLE<int32_t>(lump->bytes, base + 44);
        }
    }

    // 15. DispVerts (Lump 33)
    {
        auto lump = ExtractLumpData(bspBytes, hdr, BspLump::DispVerts, options.maxLumpBytes);
        if (!lump) return std::unexpected(lump.error());
        if (auto ok = CheckDivisible(lump->bytes, kDiskDispVertSize, "DISP_VERTS"); !ok) return std::unexpected(ok.error());
        const size_t count = lump->bytes.size() / kDiskDispVertSize;
        bsp.dispVerts.resize(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t base = i * kDiskDispVertSize;
            bsp.dispVerts[i].vec = glm::vec3(
                ReadLE<float>(lump->bytes, base + 0),
                ReadLE<float>(lump->bytes, base + 4),
                ReadLE<float>(lump->bytes, base + 8));
            bsp.dispVerts[i].dist  = ReadLE<float>(lump->bytes, base + 12);
            bsp.dispVerts[i].alpha = ReadLE<float>(lump->bytes, base + 16);
        }
    }

    // Structural cross-index sanity validation so downstream renderers never hit OOB indices.
    for (size_t i = 0; i < bsp.models.size(); ++i) {
        const BspModel& m = bsp.models[i];
        if (m.firstFace < 0 || m.numFaces < 0 ||
            static_cast<uint64_t>(m.firstFace) + static_cast<uint64_t>(m.numFaces) > bsp.faces.size()) {
            return MakeError(
                ErrorCode::OutOfBounds,
                "BSP model {} face range [{}, +{}) exceeds face count {}",
                i,
                m.firstFace,
                m.numFaces,
                bsp.faces.size());
        }
    }

    for (size_t i = 0; i < bsp.dispInfos.size(); ++i) {
        const BspDispInfo& d = bsp.dispInfos[i];
        if (d.power < 2 || d.power > 4) {
            return MakeError(ErrorCode::InvalidFormat, "BSP dispInfo {} has invalid power {}", i, d.power);
        }
        const uint32_t vCount = d.VertexCount();
        if (d.dispVertStart < 0 ||
            static_cast<uint64_t>(d.dispVertStart) + vCount > bsp.dispVerts.size()) {
            return MakeError(
                ErrorCode::OutOfBounds,
                "BSP dispInfo {} vert range [{}, +{}) exceeds dispVerts count {}",
                i,
                d.dispVertStart,
                vCount,
                bsp.dispVerts.size());
        }
    }

    return bsp;
}

} // namespace slw::formats
