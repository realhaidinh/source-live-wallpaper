#include "slw/scene/scene_builder.hpp"
#include "slw/core/log.hpp"
#include "slw/core/math.hpp"
#include "slw/formats/ain.hpp"
#include "slw/formats/mdl.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>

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
    uint32_t entityId = kInvalidIndex;
    uint32_t uniqueGroup = 0; // Non-zero for translucent faces so each sorts independently

    bool operator<(const BatchKey& o) const noexcept {
        if (entityId != o.entityId) return entityId < o.entityId;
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

    uint32_t GetOrLoadCubemap(std::string_view envMapName) {
        if (envMapName.empty()) return kInvalidIndex;
        std::string name(envMapName);
        std::replace(name.begin(), name.end(), '\\', '/');
        for (char& c : name) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        }
        if (name == "env_cubemap") {
            return kInvalidIndex; // Generic placeholder; caller may pick nearest entity cubemap
        }
        while (!name.empty() && name.front() == '/') name.erase(name.begin());
        if (!name.starts_with("materials/")) name.insert(0, "materials/");
        if (name.ends_with(".vtf")) name.resize(name.size() - 4);
        if (name.ends_with(".hdr")) name.resize(name.size() - 4);

        const std::string hdrPath = name + ".hdr.vtf";
        const std::string ldrPath = name + ".vtf";
        std::string chosenPath;
        if (bsp.usingHdr && vfs.Exists(hdrPath)) {
            chosenPath = hdrPath;
        } else if (vfs.Exists(ldrPath)) {
            chosenPath = ldrPath;
        } else if (vfs.Exists(hdrPath)) {
            chosenPath = hdrPath;
        } else {
            return kInvalidIndex;
        }

        const std::string cacheKey = "C:" + chosenPath;
        if (auto it = textureCache.find(cacheKey); it != textureCache.end()) {
            return it->second;
        }

        auto rawRes = vfs.ReadFile(chosenPath);
        if (!rawRes) {
            textureCache.emplace(cacheKey, kInvalidIndex);
            return kInvalidIndex;
        }

        SceneTexture st{};
        st.vtfPath = chosenPath;
        st.sourceId = rawRes->sourceId;
        st.isCubemap = true;

        if (options.decodeTextures) {
            auto parsed = formats::ParseVtf(rawRes->data);
            if (!parsed || !parsed->header.IsCubemap() || parsed->slices.empty() ||
                parsed->header.width == 0u || parsed->header.width != parsed->header.height ||
                parsed->header.depth != 1u) {
                textureCache.emplace(cacheKey, kInvalidIndex);
                return kInvalidIndex;
            }
            st.isSrgb = !parsed->isHdrLinear &&
                        parsed->gpuFormat != formats::GpuTextureFormat::Rg8Snorm &&
                        parsed->gpuFormat != formats::GpuTextureFormat::Bc5;
            st.decoded = true;
            st.texture = std::move(*parsed);
        } else {
            auto hdr = formats::InspectVtfHeader(rawRes->data);
            if (!hdr || !hdr->IsCubemap() || hdr->width == 0u || hdr->width != hdr->height || hdr->depth != 1u) {
                textureCache.emplace(cacheKey, kInvalidIndex);
                return kInvalidIndex;
            }
            st.texture.header = *hdr;
            st.isSrgb = (hdr->highResFormat != formats::VtfImageFormat::Rgba16161616F);
            st.decoded = false;
        }

        const uint32_t idx = static_cast<uint32_t>(scene.textures.size());
        scene.textures.push_back(std::move(st));
        textureCache.emplace(cacheKey, idx);
        scene.cubemapCount += 1u;
        return idx;
    }

    uint32_t FindNearestCubemap(const glm::vec3& pos) {
        if (scene.cubemapOrigins.empty()) return kInvalidIndex;
        std::string mapBase = scene.mapName;
        if (auto slash = mapBase.find_last_of("/\\"); slash != std::string::npos) {
            mapBase = mapBase.substr(slash + 1);
        }
        if (mapBase.ends_with(".bsp")) mapBase.resize(mapBase.size() - 4);
        for (char& c : mapBase) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
        }

        // Sort closest candidates first (check up to 4 nearest until an existing VTF is found).
        std::vector<std::pair<float, size_t>> cands;
        cands.reserve(scene.cubemapOrigins.size());
        for (size_t i = 0; i < scene.cubemapOrigins.size(); ++i) {
            const glm::vec3 d = scene.cubemapOrigins[i] - pos;
            cands.emplace_back(glm::dot(d, d), i);
        }
        const size_t checkN = std::min<size_t>(4u, cands.size());
        std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(checkN), cands.end());
        for (size_t k = 0; k < checkN; ++k) {
            const glm::vec3& o = scene.cubemapOrigins[cands[k].second];
            const int ix = static_cast<int>(std::lround(o.x));
            const int iy = static_cast<int>(std::lround(o.y));
            const int iz = static_cast<int>(std::lround(o.z));
            const std::string envName = "maps/" + mapBase + "/c" +
                                        std::to_string(ix) + "_" + std::to_string(iy) + "_" + std::to_string(iz);
            const uint32_t idx = GetOrLoadCubemap(envName);
            if (idx != kInvalidIndex) return idx;
        }
        return kInvalidIndex;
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
        sm.mod2x = vmt.mod2x;
        sm.noSrgb = vmt.noSrgb;
        sm.noFog = vmt.noFog;
        sm.baseAlphaEnvMapMask = vmt.baseAlphaEnvMapMask;
        sm.normalMapAlphaEnvMapMask = vmt.normalMapAlphaEnvMapMask;
        sm.alpha = vmt.alpha;
        sm.color = vmt.color;
        sm.envMapTint = vmt.envMapTint;
        sm.isWaterAbove = vmt.isWaterAbove;
        sm.waterFogEnable = vmt.waterFogEnable;
        sm.waterRefractAmount = vmt.waterRefractAmount;
        sm.waterReflectAmount = vmt.waterReflectAmount;
        sm.waterFogStart = vmt.waterFogStart;
        sm.waterFogEnd = vmt.waterFogEnd;
        sm.waterFogColor = vmt.waterFogColor;
        sm.waterRefractTint = vmt.waterRefractTint;
        sm.waterReflectTint = vmt.waterReflectTint;
        sm.waterScroll1 = vmt.waterScroll1;
        sm.waterScroll2 = vmt.waterScroll2;
        sm.baseTexScroll = vmt.baseTexScroll;
        sm.tex2Scroll = vmt.tex2Scroll;
        sm.bumpTexScroll = vmt.bumpTexScroll;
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

        const bool wantSrgbAlbedo = !vmt.noSrgb;
        const std::string& primaryTex =
            (!vmt.baseTexture.empty()) ? vmt.baseTexture : vmt.hdrCompressedTexture;
        sm.baseTextureIdx = GetOrLoadTexture(primaryTex, wantSrgbAlbedo);
        sm.baseTexture2Idx = GetOrLoadTexture(vmt.baseTexture2, wantSrgbAlbedo);
        sm.bumpTextureIdx = GetOrLoadTexture(vmt.bumpMap, false);
        sm.normalTextureIdx = GetOrLoadTexture(vmt.normalMap, false);
        sm.envMapMaskIdx = GetOrLoadTexture(vmt.envMapMask, false);
        if (!vmt.envMap.empty()) {
            std::string envLower = vmt.envMap;
            for (char& c : envLower) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
            }
            if (envLower == "env_cubemap") {
                sm.wantsNearestCubemap = true;
            } else {
                sm.envMapCubemapIdx = GetOrLoadCubemap(vmt.envMap);
            }
        }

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
        bool isBumped = false;
    };

    std::optional<PackedLmRef> PackFaceLightmap(const formats::BspFace& face, uint32_t texInfoFlags, bool wantBumped) {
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

        std::span<const formats::ColorRGBExp32> flatSpan(bsp.lighting.data() + sampleStart, texelCount);
        if (isBumped && wantBumped) {
            std::span<const formats::ColorRGBExp32> b1(bsp.lighting.data() + sampleStart + texelCount * 1u, texelCount);
            std::span<const formats::ColorRGBExp32> b2(bsp.lighting.data() + sampleStart + texelCount * 2u, texelCount);
            std::span<const formats::ColorRGBExp32> b3(bsp.lighting.data() + sampleStart + texelCount * 3u, texelCount);
            auto idxRes = lmPacker.AddBumpedLightmap(
                static_cast<uint32_t>(lmW), static_cast<uint32_t>(lmH), flatSpan, b1, b2, b3);
            if (idxRes) {
                scene.bumpedLightmapFaceCount += 1u;
                return PackedLmRef{ *idxRes, static_cast<uint32_t>(lmW), static_cast<uint32_t>(lmH), true };
            }
            // Fall back to flat block if 4x width didn't fit.
            log::Warn("Bumped lightmap ({}x{}) fallback to flat: {}", lmW, lmH, idxRes.error().message);
        }

        auto idxRes = lmPacker.AddLightmap(static_cast<uint32_t>(lmW), static_cast<uint32_t>(lmH), flatSpan);
        if (!idxRes) {
            log::Warn("Failed to pack lightmap ({}x{}): {}", lmW, lmH, idxRes.error().message);
            return std::nullopt;
        }
        return PackedLmRef{ *idxRes, static_cast<uint32_t>(lmW), static_cast<uint32_t>(lmH), false };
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
        bool isBumped = false;
        std::vector<glm::vec2> localLuxelCoords; // [0..w-1, 0..h-1] per vertex
    };
    std::vector<DeferredLmUvFixup> lmFixups;

    void EmitFace(
        const formats::BspFace& face,
        int32_t cluster,
        bool is3DSkybox,
        const glm::vec3& brushOrigin,
        const glm::mat3& brushRot,
        bool hasBrushTransform,
        uint32_t entityId = kInvalidIndex) {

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

        const bool hasBumpMat = scene.materials[matIdx].bumpTextureIdx != kInvalidIndex;
        const auto lmRect = PackFaceLightmap(face, ti.flags, hasBumpMat);
        const RenderPassKind passKind = scene.materials[matIdx].passKind;

        // Compute orthonormal world-space tangent basis along textureVecs[0] (S) and [1] (T).
        glm::vec3 rawS = hasBrushTransform
                             ? (brushRot * glm::vec3(ti.textureVecs[0]))
                             : glm::vec3(ti.textureVecs[0]);
        glm::vec3 rawT = hasBrushTransform
                             ? (brushRot * glm::vec3(ti.textureVecs[1]))
                             : glm::vec3(ti.textureVecs[1]);
        glm::vec3 tanVec = rawS - worldNormal * glm::dot(rawS, worldNormal);
        const float tanLen = glm::length(tanVec);
        if (tanLen > 1e-6f) {
            tanVec /= tanLen;
        } else {
            tanVec = (std::abs(worldNormal.z) < 0.9f)
                         ? glm::normalize(glm::cross(glm::vec3(0.0f, 0.0f, 1.0f), worldNormal))
                         : glm::vec3(1.0f, 0.0f, 0.0f);
        }
        const float bitanSign = (glm::dot(glm::cross(worldNormal, tanVec), rawT) < 0.0f) ? -1.0f : 1.0f;
        const glm::vec4 worldTangent(tanVec, bitanSign);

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
                fixup.isBumped = lmRect.has_value() && lmRect->isBumped;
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
                        v.tangent = worldTangent;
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
        fixup.isBumped = lmRect.has_value() && lmRect->isBumped;
        fixup.localLuxelCoords.resize(polyPos.size());

        const float maxLu = lmRect ? static_cast<float>(lmRect->w - 1u) : 0.0f;
        const float maxLv = lmRect ? static_cast<float>(lmRect->h - 1u) : 0.0f;

        for (size_t i = 0; i < polyPos.size(); ++i) {
            const glm::vec3& localPos = polyPos[i];
            WorldVertex& v = scene.vertices[firstVertex + static_cast<uint32_t>(i)];
            v.position = hasBrushTransform ? (brushRot * localPos + brushOrigin) : localPos;
            v.normal = worldNormal;
            v.tangent = worldTangent;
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
        key.entityId = entityId;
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
    scene.fogController = formats::ExtractFogController(bsp.entities);
    scene.cubemapOrigins = formats::ExtractEnvCubemaps(bsp.entities);
    scene.entities = bsp.entities;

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

    // 2. Emit brush entities in LOCAL entity space (M6: moved dynamically by SimWorld transforms)
    const auto brushEntities = formats::CollectRenderableBrushEntities(bsp.entities);
    for (const auto& be : brushEntities) {
        if (be.modelIndex == 0 || be.modelIndex >= bsp.models.size()) {
            continue;
        }
        const bool initiallyHidden = be.startDisabled || be.renderMode == 10 || be.renderAmt <= 0;
        if (initiallyHidden) {
            scene.skippedDisabledBrushCount += 1u;
        }

        const formats::BspModel& model = bsp.models[be.modelIndex];
        const math::BasisVectors basis = math::QAngleToBasis(be.angles);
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

        DynamicEntityMeta meta{};
        meta.entityId = be.entityIndex;
        meta.initialOrigin = be.origin;
        meta.initialAngles = be.angles;
        meta.localMins = model.mins;
        meta.localMaxs = model.maxs;
        meta.initialVisible = !initiallyHidden;
        meta.is3DSkybox = isSky3D;
        meta.cluster = brushCluster;
        scene.dynamicEntities.push_back(meta);

        // Emit in local space (hasBrushTransform=false) with entityId so runtime multiplies by model matrix.
        const glm::mat3 identityRot(1.0f);
        const size_t firstFace = static_cast<size_t>(model.firstFace);
        const size_t endFace = firstFace + static_cast<size_t>(model.numFaces);
        for (size_t fIdx = firstFace; fIdx < endFace && fIdx < bsp.faces.size(); ++fIdx) {
            ctx.EmitFace(bsp.faces[fIdx], brushCluster, isSky3D, glm::vec3(0.0f), identityRot, false, be.entityIndex);
        }
        if (!initiallyHidden) {
            scene.dynamicBrushEntityCount += 1u;
        }
    }

    // 3. Finalize lightmap atlas and normalize all deferred lightmap UVs using final atlas dimensions
    scene.lightmapAtlas = ctx.lmPacker.FinalizeAndReleasePixels();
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
                v.bumpLmStrideU = fix.isBumped
                                      ? (static_cast<float>(finalRect->w + 2u) * invAtlasW)
                                      : 0.0f;
            } else {
                v.lightmapUv = glm::vec2(scene.lightmapAtlas.defaultU, scene.lightmapAtlas.defaultV);
                v.bumpLmStrideU = 0.0f;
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
        batch.isWater = (key.materialIndex < scene.materials.size() &&
                         scene.materials[key.materialIndex].shader == formats::ShaderKind::Water);
        if (batch.isWater) {
            scene.hasWater = true;
            scene.waterBatchCount += 1u;
            const auto& wMat = scene.materials[key.materialIndex];
            if (wMat.isWaterAbove && acc.indices.size() >= 3u) {
                double sumArea = 0.0;
                double weightedZ = 0.0;
                double weightedNz = 0.0;
                float minZ = std::numeric_limits<float>::max();
                float maxZ = std::numeric_limits<float>::lowest();
                for (size_t t = 0; t + 2u < acc.indices.size(); t += 3u) {
                    const glm::vec3& p0 = scene.vertices[acc.indices[t + 0u]].position;
                    const glm::vec3& p1 = scene.vertices[acc.indices[t + 1u]].position;
                    const glm::vec3& p2 = scene.vertices[acc.indices[t + 2u]].position;
                    minZ = std::min({ minZ, p0.z, p1.z, p2.z });
                    maxZ = std::max({ maxZ, p0.z, p1.z, p2.z });
                    const glm::vec3 crossV = glm::cross(p1 - p0, p2 - p0);
                    const double area2 = static_cast<double>(glm::length(crossV));
                    if (area2 > 1e-4) {
                        const double area = 0.5 * area2;
                        sumArea += area;
                        weightedZ += area * ((p0.z + p1.z + p2.z) / 3.0);
                        weightedNz += area * (static_cast<double>(crossV.z) / area2);
                    }
                }
                // Reject merged multi-height water batches (maxZ - minZ >= 4.0) so averaged Z doesn't miss both pools.
                if (sumArea > 1.0 && (weightedNz / sumArea) > 0.9 && (maxZ - minZ) < 4.0f) {
                    batch.isHorizontalWater = true;
                    batch.waterPlaneZ = static_cast<float>(weightedZ / sumArea);
                    batch.waterApproxArea = static_cast<float>(sumArea);
                }
            }
        }
        if (key.materialIndex < scene.materials.size()) {
            const auto& mat = scene.materials[key.materialIndex];
            if (mat.envMapCubemapIdx != kInvalidIndex) {
                batch.envMapCubemapIdx = mat.envMapCubemapIdx;
            } else if (batch.isWater || mat.wantsNearestCubemap) {
                const glm::vec3 center = 0.5f * (acc.boundsMin + acc.boundsMax);
                batch.envMapCubemapIdx = ctx.FindNearestCubemap(center);
            }
        }
        batch.entityId = key.entityId;
        batch.boundsMin = acc.boundsMin;
        batch.boundsMax = acc.boundsMax;
        batch.sortCenter = (acc.vertexRefCount > 0)
            ? (acc.centroidAccum / static_cast<float>(acc.vertexRefCount))
            : (0.5f * (acc.boundsMin + acc.boundsMax));

        scene.indices.insert(scene.indices.end(), acc.indices.begin(), acc.indices.end());
        scene.batches.push_back(batch);
    }

    // Extract strongest directional skylight as optional sun specular lobe for water (Phase 3),
    // and populate WorldScene::staticLights (from BspWorldLight, baked) and dynamicLights (from entities).
    {
        float bestLum = 0.0f;
        for (const auto& wl : bsp.worldLights) {
            if (wl.type == formats::WorldLightType::SkyAmbient) continue;
            if (wl.style != 0) continue; // Switchable/animated lights come from ExtractMapLights -> dynamicLights
            const float lum = 0.2126f * wl.intensity.r + 0.7152f * wl.intensity.g + 0.0722f * wl.intensity.b;
            if (lum <= 1e-4f) continue;

            if (wl.type == formats::WorldLightType::Skylight) {
                const glm::vec3 toSun = -wl.normal;
                const float len = glm::length(toSun);
                if (len < 1e-4f) continue;
                const glm::vec3 dirToSun = toSun / len;
                if (lum > bestLum) {
                    bestLum = lum;
                    SunLightInfo sun{};
                    sun.dirToSun = dirToSun;
                    sun.linearColor = wl.intensity / lum;
                    sun.intensity = std::clamp(lum, 0.0f, 8.0f);
                    scene.sunLight = sun;
                }
                SceneLight sl{};
                sl.kind = ecs::LightKind::Directional;
                sl.dir = dirToSun;
                sl.linearColor = wl.intensity;
                sl.intensity = 1.0f;
                sl.radius = 0.0f;
                sl.styleIndex = wl.style;
                sl.flags = ecs::kLightFlagEnabled | ecs::kLightFlagBakedInLightmap;
                scene.staticLights.push_back(std::move(sl));
                continue;
            }

            // Point / Spotlight / Surface baked WorldLights for prop clustered forward evaluation.
            SceneLight sl{};
            sl.origin = wl.origin;
            sl.linearColor = wl.intensity;
            sl.intensity = 1.0f;
            sl.constantAttn = std::max(0.0f, wl.constantAttn);
            sl.linearAttn = std::max(0.0f, wl.linearAttn);
            sl.quadraticAttn = std::max(0.0f, wl.quadraticAttn);
            if (sl.constantAttn <= 1e-6f && sl.linearAttn <= 1e-6f && sl.quadraticAttn <= 1e-6f) {
                sl.quadraticAttn = 1.0f;
            }
            if (wl.radius > 1.0f && std::isfinite(wl.radius)) {
                sl.radius = std::clamp(wl.radius, 64.0f, 4096.0f);
            } else {
                const float targetDenom = std::max(lum / 0.01f, 1.0f);
                if (sl.quadraticAttn > 1e-6f) {
                    const float disc = sl.linearAttn * sl.linearAttn - 4.0f * sl.quadraticAttn * (sl.constantAttn - targetDenom);
                    sl.radius = (disc > 0.0f)
                                    ? std::clamp((-sl.linearAttn + std::sqrt(disc)) / (2.0f * sl.quadraticAttn), 64.0f, 4096.0f)
                                    : 512.0f;
                } else if (sl.linearAttn > 1e-6f) {
                    sl.radius = std::clamp((targetDenom - sl.constantAttn) / sl.linearAttn, 64.0f, 4096.0f);
                } else {
                    sl.radius = 512.0f;
                }
            }
            if (wl.type == formats::WorldLightType::Spotlight) {
                const float nLen = glm::length(wl.normal);
                if (nLen > 1e-4f) {
                    sl.kind = ecs::LightKind::Spot;
                    sl.dir = wl.normal / nLen;
                    sl.stopDot = wl.stopDot;
                    sl.stopDot2 = std::min(wl.stopDot2, wl.stopDot - 1e-4f);
                    sl.spotExponent = std::max(0.0f, wl.exponent);
                }
            }
            sl.styleIndex = wl.style;
            sl.flags = ecs::kLightFlagEnabled | ecs::kLightFlagBakedInLightmap;
            scene.staticLights.push_back(std::move(sl));
        }

        // Only emit non-baked HL2 light entities into dynamicLights so baked static lights
        // already in WorldLights are never double-counted on props or world geometry.
        for (const auto& ml : formats::ExtractMapLights(bsp.entities)) {
            if (ml.bakedInLightmap) continue;
            SceneLight dl{};
            dl.entityId = ml.entityIndex;
            dl.kind = static_cast<ecs::LightKind>(ml.kind);
            dl.origin = ml.origin;
            dl.dir = ml.dir;
            dl.linearColor = ml.linearColor;
            dl.intensity = ml.intensity;
            dl.radius = ml.radius;
            dl.constantAttn = ml.constantAttn;
            dl.linearAttn = ml.linearAttn;
            dl.quadraticAttn = ml.quadraticAttn;
            dl.stopDot = ml.stopDot;
            dl.stopDot2 = ml.stopDot2;
            dl.spotExponent = ml.spotExponent;
            dl.styleIndex = ml.styleIndex;
            dl.customPattern = ml.customPattern;
            dl.startsOn = ml.startsOn;
            dl.flags = (ml.startsOn ? ecs::kLightFlagEnabled : 0u) | ecs::kLightFlagDynamic;
            scene.dynamicLights.push_back(std::move(dl));
        }
    }

    // 5. Build M5 static props (sprp v6, .mdl/.vvd/.dx90.vtx, Ambient Cubes + .vhv; lights via clustered forward)
    if (!bsp.staticProps.empty() && !bsp.staticPropDict.empty()) {
        uint32_t totalMissingVhvProps = 0;
        uint32_t totalMissingVhvVerts = 0;
        std::vector<std::optional<formats::ParsedStaticModel>> modelCache(bsp.staticPropDict.size());
        std::vector<bool> modelTried(bsp.staticPropDict.size(), false);

        auto getModel = [&](uint16_t propType) -> const formats::ParsedStaticModel* {
            if (propType >= modelCache.size()) return nullptr;
            if (!modelTried[propType]) {
                modelTried[propType] = true;
                auto loaded = formats::LoadStaticModelFromVfs(vfs, bsp.staticPropDict[propType]);
                if (loaded) {
                    modelCache[propType] = std::move(*loaded);
                } else {
                    log::Warn("Failed to load static prop model '{}': {}",
                              bsp.staticPropDict[propType], loaded.error().message);
                }
            }
            return modelCache[propType].has_value() ? &(*modelCache[propType]) : nullptr;
        };

        for (size_t propIdx = 0; propIdx < bsp.staticProps.size(); ++propIdx) {
            const formats::BspStaticProp& sp = bsp.staticProps[propIdx];
            if ((sp.flags & formats::kStaticPropFlagNoDraw) != 0u) continue;

            const formats::ParsedStaticModel* model = getModel(sp.propType);
            if (!model || model->meshes.empty()) continue;

            // Optional per-vertex lighting (.vhv) for background06 / background07 (uses original 'sprp' index)
            std::optional<formats::VhvFile> vhv;
            if ((sp.flags & formats::kStaticPropFlagNoPerVertexLighting) == 0u) {
                const std::string vhvName = (bsp.usingHdr ? "sp_hdr_" : "sp_") + std::to_string(sp.sprpIndex) + ".vhv";
                if (auto vhvBytes = vfs.ReadFile(vhvName)) {
                    auto parsedVhv = formats::ParseVhv(vhvBytes->data);
                    if (parsedVhv && parsedVhv->checksum == model->checksum) {
                        vhv = std::move(*parsedVhv);
                        scene.staticPropVhvCount += 1u;
                    }
                }
            }

            const math::BasisVectors basis = math::QAngleToBasis(sp.angles);
            const glm::mat3 rot(basis.forward, basis.left, basis.up);

            const glm::vec3 lightingPos = sp.hasLightingOrigin ? sp.lightingOrigin : sp.origin;
            const int32_t propLeaf = bsp.FindLeafForPoint(lightingPos);
            int32_t propCluster = -1;
            if (propLeaf >= 0 && static_cast<size_t>(propLeaf) < bsp.leafs.size()) {
                propCluster = bsp.leafs[static_cast<size_t>(propLeaf)].cluster;
            }
            const bool isSky3D = (skyCluster >= 0 && propCluster >= 0 &&
                                  bsp.visibility.IsClusterVisible(skyCluster, propCluster));

            const std::array<glm::vec3, 6> ambientCube = bsp.SampleAmbientCube(lightingPos);

            uint32_t missingVhvVerts = 0;
            for (const auto& mesh : model->meshes) {
                if (mesh.subModelIndex != 0u) continue; // Static props always use sub-model 0
                if (mesh.vertices.empty() || mesh.indices.empty()) continue;

                const int32_t texIdx = model->ResolveTextureIndex(sp.skin, mesh.skinRefIndex);
                const std::string vmtPath = formats::ResolveModelMaterialVmtPath(vfs, *model, texIdx);
                bool skipMat = false;
                const uint32_t matIdx = ctx.GetOrLoadMaterial(vmtPath, 0u, skipMat);
                if (skipMat || matIdx == kInvalidIndex) continue;

                const uint32_t vBase = static_cast<uint32_t>(scene.propVertices.size());
                const uint32_t iBase = static_cast<uint32_t>(scene.propIndices.size());

                glm::vec3 bMin(std::numeric_limits<float>::max());
                glm::vec3 bMax(std::numeric_limits<float>::lowest());

                scene.propVertices.reserve(scene.propVertices.size() + mesh.vertices.size());
                for (const auto& mv : mesh.vertices) {
                    PropVertex pv{};
                    pv.position = rot * mv.position + sp.origin;
                    pv.normal = glm::normalize(rot * mv.normal);
                    if (!std::isfinite(pv.normal.x)) pv.normal = glm::vec3(0.0f, 0.0f, 1.0f);
                    pv.uv = mv.uv;
                    pv.vertexColor = glm::vec3(1.0f);

                    if (vhv.has_value()) {
                        if (mv.vhvMeshIndex < vhv->meshColors.size() &&
                            mv.vhvVertexIndex < vhv->meshColors[mv.vhvMeshIndex].size()) {
                            pv.vertexColor = vhv->meshColors[mv.vhvMeshIndex][mv.vhvVertexIndex];
                        } else {
                            missingVhvVerts += 1u;
                        }
                    }

                    bMin = glm::min(bMin, pv.position);
                    bMax = glm::max(bMax, pv.position);
                    scene.propVertices.push_back(pv);
                }

                scene.propIndices.reserve(scene.propIndices.size() + mesh.indices.size());
                for (uint32_t idx : mesh.indices) {
                    scene.propIndices.push_back(vBase + idx);
                }

                PropBatch pb{};
                pb.firstIndex = iBase;
                pb.indexCount = static_cast<uint32_t>(mesh.indices.size());
                pb.materialIndex = matIdx;
                pb.passKind = scene.materials[matIdx].passKind;
                pb.cluster = propCluster;
                pb.is3DSkybox = isSky3D;
                pb.useVhv = vhv.has_value();
                pb.boundsMin = bMin;
                pb.boundsMax = bMax;
                pb.sortCenter = 0.5f * (bMin + bMax);
                pb.ambientCube = ambientCube;
                scene.propBatches.push_back(pb);
            }
            if (missingVhvVerts > 0u) {
                totalMissingVhvProps += 1u;
                totalMissingVhvVerts += missingVhvVerts;
                log::Debug("Static prop {} ('{}') had {} vertices missing from .vhv; defaulted to white",
                           sp.sprpIndex, bsp.staticPropDict[sp.propType], missingVhvVerts);
            }
            scene.staticPropCount += 1u;
        }
        if (totalMissingVhvProps > 0u) {
            log::Warn("Static props: {} props ({} vertices) missing from .vhv; defaulted to white",
                      totalMissingVhvProps, totalMissingVhvVerts);
        }
    }

    // 6. Build M6/M9/M10 prop_dynamic / prop_dynamic_override & HL2 NPC entities
    // (skeletal animation + bodygroups + parenting + template NPCs)
    {
        std::unordered_map<std::string, std::optional<formats::ParsedStaticModel>> dynModelCache;
        std::unordered_map<std::string, uint32_t> dynSkeletonCache;

        auto toLowerStr = [](std::string_view sv) {
            std::string out(sv);
            for (char& c : out) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
            }
            return out;
        };

        auto eqCI = [](std::string_view a, std::string_view b) noexcept {
            if (a.size() != b.size()) return false;
            for (size_t k = 0; k < a.size(); ++k) {
                const unsigned char ca = static_cast<unsigned char>(a[k]);
                const unsigned char cb = static_cast<unsigned char>(b[k]);
                const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32) : ca;
                const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32) : cb;
                if (la != lb) return false;
            }
            return true;
        };

        // Collect all NPC template targetnames referenced by npc_template_maker entities.
        std::unordered_set<std::string> npcTemplateNames;
        for (const formats::Entity& ent : bsp.entities.entities) {
            if (eqCI(ent.ClassName(), "npc_template_maker")) {
                if (auto tn = ent.FindString("TemplateName"); tn && !tn->empty()) {
                    npcTemplateNames.insert(toLowerStr(*tn));
                }
            }
        }

        auto defaultNpcModel = [&](std::string_view cls) -> std::string_view {
            if (eqCI(cls, "npc_citizen")) return "models/humans/group01/male_01.mdl";
            if (eqCI(cls, "npc_metropolice")) return "models/police.mdl";
            if (eqCI(cls, "npc_combine_s")) return "models/combine_soldier.mdl";
            if (eqCI(cls, "npc_cscanner")) return "models/combine_scanner.mdl";
            if (eqCI(cls, "npc_crow")) return "models/crow.mdl";
            if (eqCI(cls, "npc_pigeon")) return "models/pigeon.mdl";
            if (eqCI(cls, "npc_seagull")) return "models/seagull.mdl";
            if (eqCI(cls, "npc_stalker")) return "models/stalker.mdl";
            if (eqCI(cls, "npc_combine_camera")) return "models/combine_camera/combine_camera.mdl";
            if (eqCI(cls, "npc_gman")) return "models/gman.mdl";
            if (eqCI(cls, "npc_alyx")) return "models/alyx.mdl";
            if (eqCI(cls, "npc_breen")) return "models/breen.mdl";
            if (eqCI(cls, "npc_barney")) return "models/barney.mdl";
            if (eqCI(cls, "npc_kleiner")) return "models/kleiner.mdl";
            if (eqCI(cls, "npc_eli")) return "models/eli.mdl";
            if (eqCI(cls, "npc_monk")) return "models/monk.mdl";
            if (eqCI(cls, "npc_mossman")) return "models/mossman.mdl";
            if (eqCI(cls, "npc_vortigaunt")) return "models/vortigaunt.mdl";
            if (eqCI(cls, "npc_manhack")) return "models/manhack.mdl";
            if (eqCI(cls, "npc_strider")) return "models/combine_strider.mdl";
            if (eqCI(cls, "npc_helicopter")) return "models/combine_helicopter.mdl";
            if (eqCI(cls, "npc_combinegunship")) return "models/gunship.mdl";
            if (eqCI(cls, "npc_turret_floor")) return "models/combine_turrets/floor_turret.mdl";
            return {};
        };

        auto getDynModel = [&](const std::string& path) -> const formats::ParsedStaticModel* {
            if (path.empty()) return nullptr;
            std::string key = toLowerStr(path);
            auto it = dynModelCache.find(key);
            if (it == dynModelCache.end()) {
                auto loaded = formats::LoadStaticModelFromVfs(vfs, key);
                if (loaded) {
                    it = dynModelCache.emplace(key, std::move(*loaded)).first;
                } else {
                    log::Warn("Failed to load dynamic/NPC model '{}': {}", key, loaded.error().message);
                    it = dynModelCache.emplace(key, std::nullopt).first;
                }
            }
            return it->second.has_value() ? &(*it->second) : nullptr;
        };

        auto getDynSkeletonIndex = [&](const std::string& path) -> uint32_t {
            if (path.empty()) return kInvalidIndex;
            std::string key = toLowerStr(path);
            auto it = dynSkeletonCache.find(key);
            if (it != dynSkeletonCache.end()) return it->second;

            uint32_t resultIdx = kInvalidIndex;
            auto skelRes = formats::LoadModelSkeletonFromVfs(vfs, key, true);
            if (skelRes && !skelRes->bones.empty()) {
                bool hasAnimData = skelRes->bones.size() > 1u || skelRes->sequences.size() > 1u;
                if (!hasAnimData) {
                    for (const auto& clip : skelRes->anims) {
                        if (clip.numFrames > 1u || !clip.tracks.empty()) {
                            hasAnimData = true;
                            break;
                        }
                    }
                }
                if (hasAnimData) {
                    resultIdx = static_cast<uint32_t>(scene.skeletons.size());
                    scene.skeletons.push_back(std::move(*skelRes));
                }
            }
            dynSkeletonCache.emplace(std::move(key), resultIdx);
            return resultIdx;
        };

        for (size_t entIdx = 0; entIdx < bsp.entities.entities.size(); ++entIdx) {
            const formats::Entity& ent = bsp.entities.entities[entIdx];
            const std::string_view cls = ent.ClassName();
            const bool isDynProp = eqCI(cls, "prop_dynamic") || eqCI(cls, "prop_dynamic_override");
            const std::string_view fallbackNpcMdl = defaultNpcModel(cls);
            const bool isNpc = !fallbackNpcMdl.empty();
            if (!isDynProp && !isNpc) continue;

            std::string mdlPath(ent.Model());
            if (mdlPath.empty() && isNpc) {
                mdlPath = std::string(fallbackNpcMdl);
            }
            if (mdlPath.empty()) continue;
            std::replace(mdlPath.begin(), mdlPath.end(), '\\', '/');
            const formats::ParsedStaticModel* model = getDynModel(mdlPath);
            if ((!model || model->meshes.empty()) && isNpc && !fallbackNpcMdl.empty()) {
                // Fallback for legacy HL2 map model paths (e.g. models/humans/male_01.mdl)
                mdlPath = std::string(fallbackNpcMdl);
                model = getDynModel(mdlPath);
            }
            if (!model || model->meshes.empty()) continue;

            const uint32_t skelIdx = getDynSkeletonIndex(mdlPath);
            const bool isSkinned = (skelIdx != kInvalidIndex);
            const uint32_t numSkelBones = isSkinned
                ? static_cast<uint32_t>(scene.skeletons[skelIdx].bones.size())
                : 0u;

            const glm::vec3 origin = ent.Origin();
            const glm::vec3 angles = ent.Angles();
            const int32_t skin = ent.FindInt("skin").value_or(0);
            const uint32_t bodyGroup = static_cast<uint32_t>(std::max<int32_t>(0,
                ent.FindInt("SetBodyGroup").value_or(ent.FindInt("body").value_or(0))));
            const int32_t spawnFlags = ent.FindInt("spawnflags").value_or(0);
            const bool startDisabled = ent.FindInt("StartDisabled").value_or(0) != 0;
            const int32_t renderMode = ent.FindInt("rendermode").value_or(0);
            const int32_t renderAmt = ent.FindInt("renderamt").value_or(255);
            const bool holdAnim = ent.FindInt("HoldAnimation").value_or(0) != 0;
            const bool randomAnim = ent.FindInt("RandomAnimation").value_or(0) != 0;

            bool isNpcTemplate = false;
            if (isNpc) {
                // SF_NPC_TEMPLATE = 2048 (0x800), or referenced by npc_template_maker::TemplateName
                if ((spawnFlags & 2048) != 0) {
                    isNpcTemplate = true;
                } else if (!ent.TargetName().empty() &&
                           npcTemplateNames.contains(toLowerStr(ent.TargetName()))) {
                    isNpcTemplate = true;
                }
            }

            int32_t initSeq = 0;
            if (isSkinned) {
                if (auto defAnim = ent.FindString("DefaultAnim"); defAnim && !defAnim->empty()) {
                    const int32_t found = scene.skeletons[skelIdx].FindSequence(*defAnim);
                    if (found >= 0) initSeq = found;
                } else if (isNpc) {
                    const bool isFlyer = eqCI(cls, "npc_cscanner") || eqCI(cls, "npc_crow") ||
                                         eqCI(cls, "npc_pigeon") || eqCI(cls, "npc_seagull") ||
                                         eqCI(cls, "npc_helicopter") || eqCI(cls, "npc_combinegunship");
                    const std::array<std::string_view, 8> candidates = isFlyer
                        ? std::array<std::string_view, 8>{ "idle", "Idle01", "Fly01", "fly", "hover", "idle01", "idle1", "" }
                        : std::array<std::string_view, 8>{ "idle_subtle", "Idle01", "idle01", "idle1", "Idle1", "batonidle1", "idle", "reference" };
                    for (std::string_view cand : candidates) {
                        if (cand.empty()) continue;
                        const int32_t found = scene.skeletons[skelIdx].FindSequence(cand);
                        if (found >= 0) {
                            initSeq = found;
                            break;
                        }
                    }
                }
            }

            const int32_t propLeaf = bsp.FindLeafForPoint(origin);
            int32_t propCluster = -1;
            if (propLeaf >= 0 && static_cast<size_t>(propLeaf) < bsp.leafs.size()) {
                propCluster = bsp.leafs[static_cast<size_t>(propLeaf)].cluster;
            }
            const bool isSky3D = (skyCluster >= 0 && propCluster >= 0 &&
                                  bsp.visibility.IsClusterVisible(skyCluster, propCluster));

            const std::array<glm::vec3, 6> ambientCube = bsp.SampleAmbientCube(origin);

            glm::vec3 localMins(std::numeric_limits<float>::max());
            glm::vec3 localMaxs(std::numeric_limits<float>::lowest());

            for (const auto& mesh : model->meshes) {
                if (mesh.vertices.empty() || mesh.indices.empty()) continue;

                const int32_t texIdx = model->ResolveTextureIndex(skin, mesh.skinRefIndex);
                const std::string vmtPath = formats::ResolveModelMaterialVmtPath(vfs, *model, texIdx);
                bool skipMat = false;
                const uint32_t matIdx = ctx.GetOrLoadMaterial(vmtPath, 0u, skipMat);
                if (skipMat || matIdx == kInvalidIndex) continue;

                glm::vec3 bMin(std::numeric_limits<float>::max());
                glm::vec3 bMax(std::numeric_limits<float>::lowest());

                uint32_t iBase = 0;
                if (isSkinned) {
                    const uint32_t vBase = static_cast<uint32_t>(scene.skinnedVertices.size());
                    iBase = static_cast<uint32_t>(scene.skinnedIndices.size());

                    scene.skinnedVertices.reserve(scene.skinnedVertices.size() + mesh.vertices.size());
                    for (const auto& mv : mesh.vertices) {
                        SkinnedVertex sv{};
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
                            bi[k] = (numSkelBones > 0u)
                                ? std::min<uint32_t>(mv.boneIndices[k], numSkelBones - 1u)
                                : 0u;
                        }
                        if (wSum > 1e-5f) {
                            w /= wSum;
                        } else {
                            w = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                            bi = { 0u, 0u, 0u, 0u };
                        }
                        sv.boneWeights = w;
                        sv.boneIndices = bi;

                        bMin = glm::min(bMin, sv.position);
                        bMax = glm::max(bMax, sv.position);
                        scene.skinnedVertices.push_back(sv);
                    }

                    scene.skinnedIndices.reserve(scene.skinnedIndices.size() + mesh.indices.size());
                    for (uint32_t idx : mesh.indices) {
                        scene.skinnedIndices.push_back(vBase + idx);
                    }
                } else {
                    const uint32_t vBase = static_cast<uint32_t>(scene.propVertices.size());
                    iBase = static_cast<uint32_t>(scene.propIndices.size());

                    scene.propVertices.reserve(scene.propVertices.size() + mesh.vertices.size());
                    for (const auto& mv : mesh.vertices) {
                        PropVertex pv{};
                        pv.position = mv.position; // Local space; transformed by SimWorld entity matrix
                        pv.normal = mv.normal;
                        pv.uv = mv.uv;
                        pv.vertexColor = glm::vec3(1.0f);
                        bMin = glm::min(bMin, pv.position);
                        bMax = glm::max(bMax, pv.position);
                        scene.propVertices.push_back(pv);
                    }

                    scene.propIndices.reserve(scene.propIndices.size() + mesh.indices.size());
                    for (uint32_t idx : mesh.indices) {
                        scene.propIndices.push_back(vBase + idx);
                    }
                }
                localMins = glm::min(localMins, bMin);
                localMaxs = glm::max(localMaxs, bMax);

                PropBatch pb{};
                pb.firstIndex = iBase;
                pb.indexCount = static_cast<uint32_t>(mesh.indices.size());
                pb.materialIndex = matIdx;
                pb.passKind = scene.materials[matIdx].passKind;
                pb.cluster = propCluster;
                pb.is3DSkybox = isSky3D;
                pb.useVhv = false;
                pb.isSkinned = isSkinned;
                pb.skeletonIndex = skelIdx;
                pb.entityId = static_cast<uint32_t>(entIdx);
                pb.bodyPartIndex = mesh.bodyPartIndex;
                pb.subModelIndex = mesh.subModelIndex;
                if (mesh.bodyPartIndex < model->bodyPartBaseValues.size() &&
                    mesh.bodyPartIndex < model->bodyPartModelCounts.size()) {
                    pb.bodyPartBase = model->bodyPartBaseValues[mesh.bodyPartIndex];
                    pb.bodyPartModelCount = model->bodyPartModelCounts[mesh.bodyPartIndex];
                }
                pb.boundsMin = bMin;
                pb.boundsMax = bMax;
                if (isSkinned && initSeq >= 0 &&
                    static_cast<size_t>(initSeq) < scene.skeletons[skelIdx].sequences.size()) {
                    const auto& seqBbMin = scene.skeletons[skelIdx].sequences[static_cast<size_t>(initSeq)].bbMin;
                    const auto& seqBbMax = scene.skeletons[skelIdx].sequences[static_cast<size_t>(initSeq)].bbMax;
                    if (seqBbMin.x < seqBbMax.x && seqBbMin.y < seqBbMax.y && seqBbMin.z < seqBbMax.z) {
                        pb.boundsMin = glm::min(pb.boundsMin, seqBbMin);
                        pb.boundsMax = glm::max(pb.boundsMax, seqBbMax);
                    }
                }
                pb.sortCenter = 0.5f * (pb.boundsMin + pb.boundsMax);
                pb.ambientCube = ambientCube;
                scene.propBatches.push_back(pb);
            }

            if (localMins.x <= localMaxs.x) {
                DynamicEntityMeta meta{};
                meta.entityId = static_cast<uint32_t>(entIdx);
                meta.initialOrigin = origin;
                meta.initialAngles = angles;
                meta.localMins = localMins;
                meta.localMaxs = localMaxs;
                meta.initialVisible = !startDisabled && !isNpcTemplate && renderMode != 10 && renderAmt > 0;
                meta.initialBodyGroup = bodyGroup;
                meta.is3DSkybox = isSky3D;
                meta.cluster = propCluster;
                meta.skeletonIndex = skelIdx;
                meta.initialSequence = initSeq;
                meta.holdAnimation = holdAnim;
                meta.randomAnimation = randomAnim;
                meta.playbackRate = 1.0f;
                scene.dynamicEntities.push_back(meta);
                if (isNpc) {
                    scene.npcCount += 1u;
                } else {
                    scene.dynamicPropCount += 1u;
                }
                if (isSkinned) scene.skinnedPropCount += 1u;
            }
        }
    }

    // 7. Build M7 env_sprite billboard instances
    {
        auto eqCI = [](std::string_view a, std::string_view b) noexcept {
            if (a.size() != b.size()) return false;
            for (size_t k = 0; k < a.size(); ++k) {
                const unsigned char ca = static_cast<unsigned char>(a[k]);
                const unsigned char cb = static_cast<unsigned char>(b[k]);
                const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32) : ca;
                const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32) : cb;
                if (la != lb) return false;
            }
            return true;
        };

        for (size_t entIdx = 0; entIdx < bsp.entities.entities.size(); ++entIdx) {
            const formats::Entity& ent = bsp.entities.entities[entIdx];
            if (!eqCI(ent.ClassName(), "env_sprite")) continue;

            std::string modelStr(ent.Model());
            if (modelStr.empty()) continue;
            std::replace(modelStr.begin(), modelStr.end(), '\\', '/');
            for (char& c : modelStr) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
            }
            if (modelStr.ends_with(".spr")) {
                modelStr.resize(modelStr.size() - 4);
                modelStr.append(".vmt");
            }
            if (!modelStr.starts_with("materials/")) {
                modelStr.insert(0, "materials/");
            }

            bool skipMat = false;
            const uint32_t matIdx = ctx.GetOrLoadMaterial(modelStr, 0u, skipMat);
            if (skipMat || matIdx == kInvalidIndex) continue;

            const auto& mat = scene.materials[matIdx];
            float texW = 64.0f;
            float texH = 64.0f;
            if (mat.baseTextureIdx != kInvalidIndex && mat.baseTextureIdx < scene.textures.size()) {
                const auto& hdr = scene.textures[mat.baseTextureIdx].texture.header;
                if (hdr.width > 0) texW = static_cast<float>(hdr.width);
                if (hdr.height > 0) texH = static_cast<float>(hdr.height);
            }

            const glm::vec3 origin = ent.Origin();
            const int32_t leaf = bsp.FindLeafForPoint(origin);
            int32_t cluster = -1;
            if (leaf >= 0 && static_cast<size_t>(leaf) < bsp.leafs.size()) {
                cluster = bsp.leafs[static_cast<size_t>(leaf)].cluster;
            }
            const bool isSky3D = (skyCluster >= 0 && cluster >= 0 &&
                                  bsp.visibility.IsClusterVisible(skyCluster, cluster));

            const std::string_view targetName = ent.TargetName();
            const int32_t spawnFlags = ent.FindInt("spawnflags").value_or(0);
            const int32_t renderMode = ent.FindInt("rendermode").value_or(5);
            const float alpha = std::clamp(static_cast<float>(ent.FindInt("renderamt").value_or(255)) / 255.0f, 0.0f, 1.0f);
            glm::vec3 col(1.0f);
            if (auto c = ent.FindVec3("rendercolor")) {
                col = glm::clamp((*c) / 255.0f, glm::vec3(0.0f), glm::vec3(1.0f));
            }
            const float scale = std::max(0.01f, ent.FindFloat("scale").value_or(1.0f));
            const float hdrColorScale = std::max(0.0f, ent.FindFloat("HDRColorScale").value_or(1.0f));
            const bool visible = (targetName.empty() || (spawnFlags & 1) != 0) && renderMode != 10 && alpha > 0.0f;

            SpriteInstanceMeta sm{};
            sm.entityId = static_cast<uint32_t>(entIdx);
            sm.materialIndex = matIdx;
            sm.origin = origin;
            sm.color = col;
            sm.alpha = alpha;
            sm.scale = scale;
            sm.hdrColorScale = hdrColorScale;
            sm.baseWidth = texW;
            sm.baseHeight = texH;
            sm.renderMode = renderMode;
            sm.initialVisible = visible;
            sm.is3DSkybox = isSky3D;
            sm.cluster = cluster;
            scene.sprites.push_back(sm);
            scene.spriteCount += 1u;
        }
    }

    // 8. Load M10 navigation nodegraph (.ain from VFS, or fallback from BSP info_node* entities)
    {
        auto ainRes = formats::LoadAinFromVfs(vfs, mapName);
        if (ainRes) {
            scene.navGraph = std::move(*ainRes);
            log::Info("Loaded AIN nodegraph for '{}': {} nodes, {} links (v{}, mapRev={})",
                      scene.mapName, scene.navGraph.nodes.size(), scene.navGraph.links.size(),
                      scene.navGraph.version, scene.navGraph.mapVersion);
        } else {
            scene.navGraph = formats::BuildFallbackAinFromEntities(bsp.entities);
            if (!scene.navGraph.Empty()) {
                log::Info("Built fallback entity nodegraph for '{}': {} nodes, {} links",
                          scene.mapName, scene.navGraph.nodes.size(), scene.navGraph.links.size());
            }
        }
    }

    log::Info("Built WorldScene '{}': verts={}, tris={}, batches={}, bumpedFaces={}, waterBatches={}, cubemaps={}, sprites={}, npcs={}, navNodes={}, props={} (vhv={}, batches={}), mats={}, textures={}, lightmap={}x{} ({} faces)",
              scene.mapName,
              scene.vertices.size(),
              scene.indices.size() / 3u,
              scene.batches.size(),
              scene.bumpedLightmapFaceCount,
              scene.waterBatchCount,
              scene.cubemapCount,
              scene.spriteCount,
              scene.npcCount,
              scene.navGraph.nodes.size(),
              scene.staticPropCount,
              scene.staticPropVhvCount,
              scene.propBatches.size(),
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

    // Release raw BSP bytes before building textures, lightmaps, and props.
    std::vector<std::byte>().swap(rawBsp->data);

    return BuildWorldScene(*bspRes, vfs, mapNameOrPath, options);
}

} // namespace slw::scene
