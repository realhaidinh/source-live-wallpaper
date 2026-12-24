#include "slw/scene/scene_builder.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>

namespace slw::scene {

namespace {

constexpr uint32_t kSkippedSurfaceMask =
    formats::kSurfSky2D |
    formats::kSurfSky |
    formats::kSurfTrigger |
    formats::kSurfNoDraw |
    formats::kSurfHint |
    formats::kSurfSkip;

struct BatchKey {
    int32_t cluster = -1;
    uint32_t materialIndex = 0;
    RenderPassKind passKind = RenderPassKind::Opaque;
    bool is3DSkybox = false;
    bool isDisplacement = false;
    uint32_t uniqueGroup = 0; // Non-zero for translucent faces so each sorts independently

    bool operator<(const BatchKey& o) const noexcept {
        if (is3DSkybox != o.is3DSkybox) return is3DSkybox < o.is3DSkybox;
        if (passKind != o.passKind) return passKind < o.passKind;
        if (cluster != o.cluster) return cluster < o.cluster;
        if (materialIndex != o.materialIndex) return materialIndex < o.materialIndex;
        if (isDisplacement != o.isDisplacement) return isDisplacement < o.isDisplacement;
        return uniqueGroup < o.uniqueGroup;
    }
};

struct BatchAccumulator {
    std::vector<uint32_t> indices;
    glm::vec3 boundsMin{ std::numeric_limits<float>::max() };
    glm::vec3 boundsMax{ std::numeric_limits<float>::lowest() };
    glm::vec3 centroidAccum{ 0.0f };
    uint32_t vertexRefCount = 0;
};

struct BuilderContext {
    const formats::BspFile& bsp;
    const vfs::FileSystem& vfs;
    const SceneBuildOptions& options;
    WorldScene& scene;
    LightmapAtlasPacker lmPacker;

    std::unordered_map<std::string, uint32_t> textureCache;
    std::unordered_map<std::string, uint32_t> materialCache;
    std::map<BatchKey, BatchAccumulator> batchMap;
    uint32_t nextTranslucentGroup = 1;

    BuilderContext(
        const formats::BspFile& b,
        const vfs::FileSystem& v,
        const SceneBuildOptions& o,
        WorldScene& s)
        : bsp(b),
          vfs(v),
          options(o),
          scene(s),
          lmPacker(o.initialLightmapAtlasSize, o.maxLightmapAtlasSize) {}

    uint32_t GetOrLoadTexture(const std::string& vtfPath, bool wantSrgb) {
        if (vtfPath.empty()) return kInvalidIndex;

        const std::string cacheKey = (wantSrgb ? "S:" : "L:") + vtfPath;
        if (auto it = textureCache.find(cacheKey); it != textureCache.end()) {
            return it->second;
        }

        auto rawRes = vfs.ReadFile(vtfPath);
        if (!rawRes) {
            log::Warn("Missing VTF texture '{}'", vtfPath);
            textureCache.emplace(cacheKey, kInvalidIndex);
            return kInvalidIndex;
        }

        SceneTexture st{};
        st.vtfPath = vtfPath;
        st.sourceId = rawRes->sourceId;

        if (options.decodeTextures) {
            auto parsed = formats::ParseVtf(rawRes->data);
            if (!parsed) {
                log::Warn("Failed to decode VTF '{}': {}", vtfPath, parsed.error().message);
                textureCache.emplace(cacheKey, kInvalidIndex);
                return kInvalidIndex;
            }
            st.isSrgb = wantSrgb && !parsed->isHdrLinear &&
                        parsed->gpuFormat != formats::GpuTextureFormat::Rg8Snorm &&
                        parsed->gpuFormat != formats::GpuTextureFormat::Bc5;
            st.decoded = true;
            st.texture = std::move(*parsed);
        } else {
            auto hdr = formats::InspectVtfHeader(rawRes->data);
            if (!hdr) {
                textureCache.emplace(cacheKey, kInvalidIndex);
                return kInvalidIndex;
            }
            st.texture.header = *hdr;
            st.isSrgb = wantSrgb && (hdr->highResFormat != formats::VtfImageFormat::Rgba16161616F) &&
                        (hdr->highResFormat != formats::VtfImageFormat::Uv88) &&
                        (hdr->highResFormat != formats::VtfImageFormat::Ati2N);
            st.decoded = false;
        }

        const uint32_t idx = static_cast<uint32_t>(scene.textures.size());
        scene.textures.push_back(std::move(st));
        textureCache.emplace(cacheKey, idx);
        return idx;
    }

    uint32_t GetOrLoadMaterial(std::string_view rawMatName, uint32_t texInfoFlags, bool& outSkipFace) {
        outSkipFace = false;
        if (rawMatName.empty()) {
            outSkipFace = true;
            return kInvalidIndex;
        }

        auto normRes = formats::NormalizeMaterialVmtPath(rawMatName);
        if (!normRes) {
            outSkipFace = true;
            return kInvalidIndex;
        }
        const std::string& vmtPath = *normRes;

        if (auto it = materialCache.find(vmtPath); it != materialCache.end()) {
            const uint32_t idx = it->second;
            if (idx == kInvalidIndex) {
                outSkipFace = true;
            }
            return idx;
        }

        auto vmtRes = formats::LoadAndResolveVmt(vfs, vmtPath);
        if (!vmtRes) {
            log::Warn("Missing VMT '{}': {}", vmtPath, vmtRes.error().message);
            materialCache.emplace(vmtPath, kInvalidIndex);
            outSkipFace = true;
            return kInvalidIndex;
        }

        const formats::VmtMaterial& vmt = *vmtRes;
        if (vmt.noDraw) {
            materialCache.emplace(vmtPath, kInvalidIndex);
            outSkipFace = true;
            return kInvalidIndex;
        }
        if (options.hideWindowImposter && vmt.rawShaderName == "windowimposter") {
            materialCache.emplace(vmtPath, kInvalidIndex);
            outSkipFace = true;
            return kInvalidIndex;
        }

        SceneMaterial sm{};
        sm.vmtPath = vmt.materialPath;
        sm.shader = vmt.shader;
        sm.usedFallback = vmt.usedFallback;
        sm.alphaTest = vmt.alphaTest;
        sm.alphaTestReference = vmt.alphaTestReference;
        sm.translucent = vmt.translucent;
        sm.additive = vmt.additive;
        sm.noCull = vmt.noCull;
        sm.selfIllum = vmt.selfIllum;
        sm.alpha = vmt.alpha;
        sm.color = vmt.color;
        sm.sourceIds = vmt.sourceIds;

        const bool isTranslucent =
            vmt.translucent || vmt.additive || vmt.alpha < 0.999f ||
            vmt.shader == formats::ShaderKind::Water ||
            (texInfoFlags & formats::kSurfTrans) != 0u;

        if (isTranslucent) {
            sm.passKind = RenderPassKind::Translucent;
        } else if (vmt.alphaTest) {
            sm.passKind = RenderPassKind::AlphaTest;
        } else {
            sm.passKind = RenderPassKind::Opaque;
        }

        const std::string& primaryTex =
            (!vmt.baseTexture.empty()) ? vmt.baseTexture : vmt.hdrCompressedTexture;
        sm.baseTextureIdx = GetOrLoadTexture(primaryTex, true);
        sm.baseTexture2Idx = GetOrLoadTexture(vmt.baseTexture2, true);
        sm.bumpTextureIdx = GetOrLoadTexture(vmt.bumpMap, false);

        const uint32_t idx = static_cast<uint32_t>(scene.materials.size());
        scene.materials.push_back(std::move(sm));
        materialCache.emplace(vmtPath, idx);
        return idx;
    }

    // Packs the flat lightmap for a face and returns its packer entry index (plus w/h), or std::nullopt if unlit/invalid.
    struct PackedLmRef {
        uint32_t entryIndex = 0;
        uint32_t w = 0;
        uint32_t h = 0;
    };

    std::optional<PackedLmRef> PackFaceLightmap(const formats::BspFace& face, uint32_t texInfoFlags) {
        if (!face.HasLightmap() || (texInfoFlags & formats::kSurfNoLight) != 0u) {
            return std::nullopt;
        }

        const int32_t lmW = face.LightmapWidth();
        const int32_t lmH = face.LightmapHeight();
        if (lmW <= 0 || lmH <= 0 || lmW > 1024 || lmH > 1024) {
            return std::nullopt;
        }
        if (face.lightOffset < 0 || (face.lightOffset % 4) != 0) {
            return std::nullopt;
        }

        const size_t sampleStart = static_cast<size_t>(face.lightOffset) / 4u;
        const size_t texelCount = static_cast<size_t>(lmW) * static_cast<size_t>(lmH);
        const bool isBumped = (texInfoFlags & formats::kSurfBumpLight) != 0u;
        const size_t styleCount = std::max<size_t>(1u, face.LightStyleCount());
        const size_t totalRequired = texelCount * (isBumped ? 4u : 1u) * styleCount;

        if (sampleStart > bsp.lighting.size() || totalRequired > bsp.lighting.size() - sampleStart) {
            return std::nullopt;
        }

        // First block of lmW * lmH samples is always the flat (non-directional) lightmap for style 0.
        std::span<const formats::ColorRGBExp32> flatSpan(bsp.lighting.data() + sampleStart, texelCount);
        auto idxRes = lmPacker.AddLightmap(static_cast<uint32_t>(lmW), static_cast<uint32_t>(lmH), flatSpan);
        if (!idxRes) {
            log::Warn("Failed to pack lightmap ({}x{}): {}", lmW, lmH, idxRes.error().message);
            return std::nullopt;
        }
        return PackedLmRef{ *idxRes, static_cast<uint32_t>(lmW), static_cast<uint32_t>(lmH) };
    }

    void AppendTriangle(
        BatchAccumulator& acc,
        uint32_t i0,
        uint32_t i1,
        uint32_t i2,
        const glm::vec3& expectedNormal) {

        const glm::vec3& p0 = scene.vertices[i0].position;
        const glm::vec3& p1 = scene.vertices[i1].position;
        const glm::vec3& p2 = scene.vertices[i2].position;

        const glm::vec3 triCross = glm::cross(p1 - p0, p2 - p0);
        // Enforce outward CCW winding relative to expectedNormal.
        if (glm::dot(triCross, expectedNormal) < 0.0f) {
            std::swap(i1, i2);
        }

        acc.indices.push_back(i0);
        acc.indices.push_back(i1);
        acc.indices.push_back(i2);

        for (uint32_t idx : { i0, i1, i2 }) {
            const glm::vec3& p = scene.vertices[idx].position;
            acc.boundsMin = glm::min(acc.boundsMin, p);
            acc.boundsMax = glm::max(acc.boundsMax, p);
            acc.centroidAccum += p;
            acc.vertexRefCount += 1u;
        }
    }

    // Stores unnormalized (texel-space) lightmap coordinates into vertex.lightmapUv;
    // normalized after the atlas finishes packing (in case the atlas resized dynamically!).
    struct DeferredLmUvFixup {
        uint32_t firstVertex = 0;
        uint32_t vertexCount = 0;
        std::optional<uint32_t> lmEntryIndex; // empty -> default white texel
        std::vector<glm::vec2> localLuxelCoords; // [0..w-1, 0..h-1] per vertex
    };
    std::vector<DeferredLmUvFixup> lmFixups;

    void EmitFace(
        const formats::BspFace& face,
        int32_t cluster,
        bool is3DSkybox,
        const glm::vec3& brushOrigin,
        const glm::mat3& brushRot,
        bool hasBrushTransform) {

        if (face.numEdges < 3 || face.firstEdge < 0) return;
        if (face.texInfo < 0 || static_cast<size_t>(face.texInfo) >= bsp.texInfo.size()) return;

        const formats::BspTexInfo& ti = bsp.texInfo[static_cast<size_t>(face.texInfo)];
        if ((ti.flags & kSkippedSurfaceMask) != 0u) {
            scene.skippedToolFaceCount += 1u;
            return;
        }

        if (ti.texData < 0 || static_cast<size_t>(ti.texData) >= bsp.texData.size()) return;
        const formats::BspTexData& td = bsp.texData[static_cast<size_t>(ti.texData)];

        bool skipMat = false;
        const uint32_t matIdx = GetOrLoadMaterial(bsp.GetFaceMaterialName(face), ti.flags, skipMat);
        if (skipMat || matIdx == kInvalidIndex) {
            scene.skippedToolFaceCount += 1u;
            return;
        }

        const float texW = (td.width > 0) ? static_cast<float>(td.width) : 1.0f;
        const float texH = (td.height > 0) ? static_cast<float>(td.height) : 1.0f;

        // Collect face boundary vertices in BSP local space
        const size_t numEdges = static_cast<size_t>(face.numEdges);
        if (static_cast<uint64_t>(face.firstEdge) + numEdges > bsp.surfEdges.size()) return;

        std::vector<glm::vec3> polyPos;
        polyPos.reserve(numEdges);
        for (size_t e = 0; e < numEdges; ++e) {
            const int32_t se = bsp.surfEdges[static_cast<size_t>(face.firstEdge) + e];
            const size_t edgeIdx = static_cast<size_t>(se >= 0 ? se : -se);
            if (edgeIdx >= bsp.edges.size()) return;
            const uint16_t vIdx = (se >= 0) ? bsp.edges[edgeIdx].v0 : bsp.edges[edgeIdx].v1;
            if (vIdx >= bsp.vertices.size()) return;
            polyPos.push_back(bsp.vertices[vIdx]);
        }

        glm::vec3 faceNormal(0.0f, 0.0f, 1.0f);
        if (face.planeNum < bsp.planes.size()) {
            // In Source VBSP, face.planeNum already references the face-aligned outward plane
            // (both side==0 and side==1 have surfEdges wound CW relative to +plane.normal).
            // Flipping by face.side would double-invert ~31% of map faces and displacements.
            faceNormal = bsp.planes[face.planeNum].normal;
        }
        const glm::vec3 worldNormal = hasBrushTransform ? glm::normalize(brushRot * faceNormal) : faceNormal;

        const auto lmRect = PackFaceLightmap(face, ti.flags);
        const RenderPassKind passKind = scene.materials[matIdx].passKind;

        auto computeBaseUv = [&](const glm::vec3& localPos) -> glm::vec2 {
            const float u = (glm::dot(localPos, glm::vec3(ti.textureVecs[0])) + ti.textureVecs[0].w) / texW;
            const float v = (glm::dot(localPos, glm::vec3(ti.textureVecs[1])) + ti.textureVecs[1].w) / texH;
            return glm::vec2(u, v);
        };

        // -----------------------------------------------------------------
        // Path A: Displacement surface tessellation (DISPINFO + DISP_VERTS)
        // -----------------------------------------------------------------
        if (face.dispInfo >= 0 && static_cast<size_t>(face.dispInfo) < bsp.dispInfos.size() && polyPos.size() == 4) {
            const formats::BspDispInfo& disp = bsp.dispInfos[static_cast<size_t>(face.dispInfo)];
            const uint32_t dim = disp.GridDimension();
            const uint32_t vertCount = disp.VertexCount();
            if (dim >= 5 && disp.dispVertStart >= 0 &&
                static_cast<uint64_t>(disp.dispVertStart) + vertCount <= bsp.dispVerts.size()) {

                // Align corner 0 to disp.startPosition
                size_t startCorner = 0;
                float bestDistSq = std::numeric_limits<float>::max();
                for (size_t c = 0; c < 4; ++c) {
                    const glm::vec3 d = polyPos[c] - disp.startPosition;
                    const float dSq = glm::dot(d, d);
                    if (dSq < bestDistSq) {
                        bestDistSq = dSq;
                        startCorner = c;
                    }
                }

                const glm::vec3 c0 = polyPos[(startCorner + 0u) % 4u];
                const glm::vec3 c1 = polyPos[(startCorner + 1u) % 4u];
                const glm::vec3 c2 = polyPos[(startCorner + 2u) % 4u];
                const glm::vec3 c3 = polyPos[(startCorner + 3u) % 4u];

                const uint32_t firstVertex = static_cast<uint32_t>(scene.vertices.size());
                scene.vertices.resize(firstVertex + vertCount);

                DeferredLmUvFixup fixup{};
                fixup.firstVertex = firstVertex;
                fixup.vertexCount = vertCount;
                fixup.lmEntryIndex = lmRect ? std::optional<uint32_t>(lmRect->entryIndex) : std::nullopt;
                fixup.localLuxelCoords.resize(vertCount);

                const float invSteps = 1.0f / static_cast<float>(dim - 1u);
                const float lmSpanX = lmRect ? static_cast<float>(lmRect->w - 1u) : 0.0f;
                const float lmSpanY = lmRect ? static_cast<float>(lmRect->h - 1u) : 0.0f;

                for (uint32_t y = 0; y < dim; ++y) {
                    const float fy = static_cast<float>(y) * invSteps;
                    const glm::vec3 leftEdge = glm::mix(c0, c1, fy);
                    const glm::vec3 rightEdge = glm::mix(c3, c2, fy);

                    for (uint32_t x = 0; x < dim; ++x) {
                        const float fx = static_cast<float>(x) * invSteps;
                        const uint32_t localIdx = y * dim + x;
                        const formats::BspDispVert& dv =
                            bsp.dispVerts[static_cast<size_t>(disp.dispVertStart) + localIdx];

                        const glm::vec3 basePos = glm::mix(leftEdge, rightEdge, fx);
                        const glm::vec3 dispPos = basePos + dv.vec * dv.dist;

                        WorldVertex& v = scene.vertices[firstVertex + localIdx];
                        v.position = hasBrushTransform ? (brushRot * dispPos + brushOrigin) : dispPos;
                        v.normal = worldNormal;
                        v.baseUv = computeBaseUv(basePos);
                        v.blendAlpha = std::clamp(dv.alpha / 255.0f, 0.0f, 1.0f);

                        fixup.localLuxelCoords[localIdx] = glm::vec2(fx * lmSpanX, fy * lmSpanY);
                    }
                }

                // Compute smooth displaced vertex normals from grid neighbors
                for (uint32_t y = 0; y < dim; ++y) {
                    const uint32_t yPrev = (y > 0) ? (y - 1u) : 0u;
                    const uint32_t yNext = (y + 1u < dim) ? (y + 1u) : (dim - 1u);
                    for (uint32_t x = 0; x < dim; ++x) {
                        const uint32_t xPrev = (x > 0) ? (x - 1u) : 0u;
                        const uint32_t xNext = (x + 1u < dim) ? (x + 1u) : (dim - 1u);

                        const glm::vec3& pL = scene.vertices[firstVertex + y * dim + xPrev].position;
                        const glm::vec3& pR = scene.vertices[firstVertex + y * dim + xNext].position;
                        const glm::vec3& pD = scene.vertices[firstVertex + yPrev * dim + x].position;
                        const glm::vec3& pU = scene.vertices[firstVertex + yNext * dim + x].position;

                        glm::vec3 n = glm::cross(pR - pL, pU - pD);
                        const float len = glm::length(n);
                        if (len > 1e-6f) {
                            n /= len;
                            if (glm::dot(n, worldNormal) < 0.0f) n = -n;
                            scene.vertices[firstVertex + y * dim + x].normal = n;
                        }
                    }
                }

                lmFixups.push_back(std::move(fixup));

                BatchKey key{};
                key.cluster = cluster;
                key.materialIndex = matIdx;
                key.passKind = passKind;
                key.is3DSkybox = is3DSkybox;
                key.isDisplacement = true;
                key.uniqueGroup = (passKind == RenderPassKind::Translucent) ? nextTranslucentGroup++ : 0u;

                BatchAccumulator& acc = batchMap[key];
                for (uint32_t y = 0; y + 1u < dim; ++y) {
                    for (uint32_t x = 0; x + 1u < dim; ++x) {
                        const uint32_t i00 = firstVertex + y * dim + x;
                        const uint32_t i10 = firstVertex + y * dim + (x + 1u);
                        const uint32_t i01 = firstVertex + (y + 1u) * dim + x;
                        const uint32_t i11 = firstVertex + (y + 1u) * dim + (x + 1u);

                        if (((x + y) & 1u) == 0u) {
                            AppendTriangle(acc, i00, i01, i11, worldNormal);
                            AppendTriangle(acc, i00, i11, i10, worldNormal);
                        } else {
                            AppendTriangle(acc, i00, i01, i10, worldNormal);
                            AppendTriangle(acc, i10, i01, i11, worldNormal);
                        }
                    }
                }

                scene.displacementCount += 1u;
                return;
            }
        }

        // -----------------------------------------------------------------
        // Path B: Standard convex brush polygon (triangle fan)
        // -----------------------------------------------------------------
        const uint32_t firstVertex = static_cast<uint32_t>(scene.vertices.size());
        scene.vertices.resize(firstVertex + static_cast<uint32_t>(polyPos.size()));

        DeferredLmUvFixup fixup{};
        fixup.firstVertex = firstVertex;
        fixup.vertexCount = static_cast<uint32_t>(polyPos.size());
        fixup.lmEntryIndex = lmRect ? std::optional<uint32_t>(lmRect->entryIndex) : std::nullopt;
        fixup.localLuxelCoords.resize(polyPos.size());

        const float maxLu = lmRect ? static_cast<float>(lmRect->w - 1u) : 0.0f;
        const float maxLv = lmRect ? static_cast<float>(lmRect->h - 1u) : 0.0f;

        for (size_t i = 0; i < polyPos.size(); ++i) {
            const glm::vec3& localPos = polyPos[i];
            WorldVertex& v = scene.vertices[firstVertex + static_cast<uint32_t>(i)];
            v.position = hasBrushTransform ? (brushRot * localPos + brushOrigin) : localPos;
            v.normal = worldNormal;
            v.baseUv = computeBaseUv(localPos);
            v.blendAlpha = 0.0f;

            if (lmRect) {
                const float lu = glm::dot(localPos, glm::vec3(ti.lightmapVecs[0])) +
                                 ti.lightmapVecs[0].w - static_cast<float>(face.lightmapMinsInLuxels.x);
                const float lv = glm::dot(localPos, glm::vec3(ti.lightmapVecs[1])) +
                                 ti.lightmapVecs[1].w - static_cast<float>(face.lightmapMinsInLuxels.y);
                fixup.localLuxelCoords[i] = glm::vec2(
                    std::clamp(lu, 0.0f, maxLu),
                    std::clamp(lv, 0.0f, maxLv));
            }
        }

        lmFixups.push_back(std::move(fixup));

        BatchKey key{};
        key.cluster = cluster;
        key.materialIndex = matIdx;
        key.passKind = passKind;
        key.is3DSkybox = is3DSkybox;
        key.isDisplacement = false;
        key.uniqueGroup = (passKind == RenderPassKind::Translucent) ? nextTranslucentGroup++ : 0u;

        BatchAccumulator& acc = batchMap[key];
        for (uint32_t i = 1; i + 1u < static_cast<uint32_t>(polyPos.size()); ++i) {
            AppendTriangle(acc, firstVertex, firstVertex + i, firstVertex + i + 1u, worldNormal);
        }

        scene.worldFaceCount += 1u;
    }

    void Resolve2DSkybox() {
        const auto worldspawns = bsp.entities.FindByClassName("worldspawn");
        if (worldspawns.empty()) return;

        auto skyNameOpt = worldspawns[0]->FindString("skyname");
        if (!skyNameOpt || skyNameOpt->empty()) return;

        scene.skybox2D.skyName = std::string(*skyNameOpt);
        static constexpr std::array<std::string_view, 6> kSuffixes = {
            "bk", "dn", "ft", "lf", "rt", "up"
        };

        bool anyHdr = false;
        for (size_t i = 0; i < 6; ++i) {
            const std::string basePath = "materials/skybox/" + scene.skybox2D.skyName + std::string(kSuffixes[i]) + ".vmt";
            const std::string hdrPath  = "materials/skybox/" + scene.skybox2D.skyName + "_hdr" + std::string(kSuffixes[i]) + ".vmt";

            std::string chosenVmt = basePath;
            if (bsp.usingHdr && vfs.Exists(hdrPath)) {
                chosenVmt = hdrPath;
            }

            auto vmtRes = formats::LoadAndResolveVmt(vfs, chosenVmt);
            if (!vmtRes) {
                log::Warn("Missing 2D skybox face VMT '{}'", chosenVmt);
                continue;
            }

            std::string texPath;
            bool isHdrTex = false;
            if (bsp.usingHdr && !vmtRes->hdrCompressedTexture.empty() && vfs.Exists(vmtRes->hdrCompressedTexture)) {
                texPath = vmtRes->hdrCompressedTexture;
                isHdrTex = true;
            } else {
                texPath = vmtRes->baseTexture;
            }

            if (isHdrTex) anyHdr = true;
            // Skybox LDR textures are sRGB; HDR compressed/RGBA16F textures are linear.
            scene.skybox2D.faceTextureIndices[i] = GetOrLoadTexture(texPath, !isHdrTex);
        }
        scene.skybox2D.isHdr = anyHdr;
    }
};

} // namespace

Result<WorldScene> BuildWorldScene(
    const formats::BspFile& bsp,
    const vfs::FileSystem& vfs,
    std::string_view mapName,
    const SceneBuildOptions& options) {

    WorldScene scene{};
    scene.mapName = std::string(mapName);
    scene.usingHdr = bsp.usingHdr;
    scene.initialCamera = formats::ResolveInitialCamera(bsp.entities);
    scene.skybox3D = formats::ExtractSkyCamera(bsp.entities);

    // Copy BSP visibility tree data for runtime CPU PVS culling
    scene.bspPlanes = bsp.planes;
    scene.bspNodes = bsp.nodes;
    scene.leafClusters.resize(bsp.leafs.size());
    for (size_t i = 0; i < bsp.leafs.size(); ++i) {
        scene.leafClusters[i] = bsp.leafs[i].cluster;
    }
    scene.worldHeadNode = bsp.models.empty() ? 0 : bsp.models[0].headNode;
    scene.visibility = bsp.visibility;

    // Identify 3D skybox clusters (visible from sky_camera leaf)
    int32_t skyCluster = -1;
    if (scene.skybox3D.has_value()) {
        const int32_t skyLeaf = bsp.FindLeafForPoint(scene.skybox3D->origin);
        if (skyLeaf >= 0 && static_cast<size_t>(skyLeaf) < bsp.leafs.size()) {
            skyCluster = bsp.leafs[static_cast<size_t>(skyLeaf)].cluster;
        }
    }

    // Map each world face to its primary cluster (first leaf with valid cluster referencing it)
    std::vector<int32_t> faceCluster(bsp.faces.size(), -1);
    for (const auto& leaf : bsp.leafs) {
        if (leaf.cluster < 0) continue;
        const size_t start = leaf.firstLeafFace;
        const size_t end = std::min(bsp.leafFaces.size(), start + static_cast<size_t>(leaf.numLeafFaces));
        for (size_t lf = start; lf < end; ++lf) {
            const uint16_t faceIdx = bsp.leafFaces[lf];
            if (faceIdx < faceCluster.size() && faceCluster[faceIdx] < 0) {
                faceCluster[faceIdx] = leaf.cluster;
            }
        }
    }

    BuilderContext ctx(bsp, vfs, options, scene);
    ctx.Resolve2DSkybox();

    // 1. Emit worldspawn geometry (models[0])
    if (!bsp.models.empty()) {
        const formats::BspModel& worldModel = bsp.models[0];
        const size_t firstFace = static_cast<size_t>(worldModel.firstFace);
        const size_t endFace = firstFace + static_cast<size_t>(worldModel.numFaces);
        const glm::mat3 identityRot(1.0f);

        for (size_t fIdx = firstFace; fIdx < endFace && fIdx < bsp.faces.size(); ++fIdx) {
            const int32_t cluster = faceCluster[fIdx];
            const bool isSky3D = (skyCluster >= 0 && cluster >= 0 &&
                                  bsp.visibility.IsClusterVisible(skyCluster, cluster));
            ctx.EmitFace(bsp.faces[fIdx], cluster, isSky3D, glm::vec3(0.0f), identityRot, false);
        }
    }

    // 2. Emit static brush entities (models[1..N], skipping StartDisabled=1 per Phase 0 S3)
    const auto brushEntities = formats::CollectRenderableBrushEntities(bsp.entities);
    for (const auto& be : brushEntities) {
        if (be.startDisabled || be.renderMode == 10 || be.renderAmt <= 0) {
            scene.skippedDisabledBrushCount += 1u;
            continue;
        }
        if (be.modelIndex == 0 || be.modelIndex >= bsp.models.size()) {
            continue;
        }

        const formats::BspModel& model = bsp.models[be.modelIndex];
        const math::BasisVectors basis = math::QAngleToBasis(be.angles);
        // Column-major mat3 mapping Source local (+X, +Y, +Z) -> rotated basis (forward, left, up)
        const glm::mat3 rot(basis.forward, basis.left, basis.up);
        const glm::vec3 localCenter = 0.5f * (model.mins + model.maxs);
        const glm::vec3 worldCenter = rot * localCenter + be.origin;

        int32_t brushCluster = -1;
        const int32_t leaf = bsp.FindLeafForPoint(worldCenter);
        if (leaf >= 0 && static_cast<size_t>(leaf) < bsp.leafs.size()) {
            brushCluster = bsp.leafs[static_cast<size_t>(leaf)].cluster;
        }
        const bool isSky3D = (skyCluster >= 0 && brushCluster >= 0 &&
                              bsp.visibility.IsClusterVisible(skyCluster, brushCluster));

        const size_t firstFace = static_cast<size_t>(model.firstFace);
        const size_t endFace = firstFace + static_cast<size_t>(model.numFaces);
        for (size_t fIdx = firstFace; fIdx < endFace && fIdx < bsp.faces.size(); ++fIdx) {
            ctx.EmitFace(bsp.faces[fIdx], brushCluster, isSky3D, be.origin, rot, true);
        }
        scene.staticBrushEntityCount += 1u;
    }

    // 3. Finalize lightmap atlas and normalize all deferred lightmap UVs using final atlas dimensions
    scene.lightmapAtlas = ctx.lmPacker.Finalize();
    const float invAtlasW = 1.0f / static_cast<float>(scene.lightmapAtlas.width);
    const float invAtlasH = 1.0f / static_cast<float>(scene.lightmapAtlas.height);

    for (const auto& fix : ctx.lmFixups) {
        const std::optional<LightmapRect> finalRect =
            fix.lmEntryIndex.has_value()
                ? std::optional<LightmapRect>(ctx.lmPacker.FinalRect(*fix.lmEntryIndex))
                : std::nullopt;
        for (uint32_t i = 0; i < fix.vertexCount; ++i) {
            WorldVertex& v = scene.vertices[fix.firstVertex + i];
            if (finalRect.has_value()) {
                const glm::vec2& luxel = fix.localLuxelCoords[i];
                v.lightmapUv = glm::vec2(
                    (static_cast<float>(finalRect->x) + luxel.x + 0.5f) * invAtlasW,
                    (static_cast<float>(finalRect->y) + luxel.y + 0.5f) * invAtlasH);
            } else {
                v.lightmapUv = glm::vec2(scene.lightmapAtlas.defaultU, scene.lightmapAtlas.defaultV);
            }
        }
    }

    // 4. Flatten accumulated batches into contiguous index buffer + DrawBatch array
    scene.batches.reserve(ctx.batchMap.size());
    for (auto& [key, acc] : ctx.batchMap) {
        if (acc.indices.empty()) continue;

        DrawBatch batch{};
        batch.firstIndex = static_cast<uint32_t>(scene.indices.size());
        batch.indexCount = static_cast<uint32_t>(acc.indices.size());
        batch.materialIndex = key.materialIndex;
        batch.passKind = key.passKind;
        batch.cluster = key.cluster;
        batch.is3DSkybox = key.is3DSkybox;
        batch.isDisplacement = key.isDisplacement;
        batch.boundsMin = acc.boundsMin;
        batch.boundsMax = acc.boundsMax;
        batch.sortCenter = (acc.vertexRefCount > 0)
            ? (acc.centroidAccum / static_cast<float>(acc.vertexRefCount))
            : (0.5f * (acc.boundsMin + acc.boundsMax));

        scene.indices.insert(scene.indices.end(), acc.indices.begin(), acc.indices.end());
        scene.batches.push_back(batch);
    }

    log::Info("Built WorldScene '{}': verts={}, tris={}, batches={}, mats={}, textures={}, lightmap={}x{} ({} faces)",
              scene.mapName,
              scene.vertices.size(),
              scene.indices.size() / 3u,
              scene.batches.size(),
              scene.materials.size(),
              scene.textures.size(),
              scene.lightmapAtlas.width,
              scene.lightmapAtlas.height,
              scene.lightmapAtlas.packedFaceCount);

    return scene;
}

Result<WorldScene> LoadWorldSceneFromVfs(
    vfs::FileSystem& vfs,
    std::string_view mapNameOrPath,
    const SceneBuildOptions& options) {

    std::string mapPath(mapNameOrPath);
    std::replace(mapPath.begin(), mapPath.end(), '\\', '/');
    if (!mapPath.starts_with("maps/")) mapPath.insert(0, "maps/");
    if (!mapPath.ends_with(".bsp")) mapPath.append(".bsp");

    auto rawBsp = vfs.ReadFile(mapPath);
    if (!rawBsp) return std::unexpected(rawBsp.error());

    auto bspRes = formats::ParseBsp(rawBsp->data);
    if (!bspRes) return std::unexpected(bspRes.error());

    auto pakRes = formats::ExtractBspPakfile(rawBsp->data);
    if (pakRes && !pakRes->empty()) {
        if (auto m = vfs.MountPakfile(std::move(*pakRes)); !m) {
            return std::unexpected(m.error());
        }
    } else {
        vfs.UnmountPakfile();
    }

    return BuildWorldScene(*bspRes, vfs, mapNameOrPath, options);
}

} // namespace slw::scene
