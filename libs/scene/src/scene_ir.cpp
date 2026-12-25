#include "slw/scene/scene_ir.hpp"

#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>

namespace slw::scene {

namespace {

glm::vec4 NormalizePlane(const glm::vec4& p) noexcept {
    const float len = glm::length(glm::vec3(p));
    if (len < 1e-8f) return glm::vec4(0.0f);
    return p / len;
}

} // namespace

FrustumPlanes FrustumPlanes::FromViewProjVulkanZO(const glm::mat4& vp) noexcept {
    // GLM matrices are column-major: row i is (vp[0][i], vp[1][i], vp[2][i], vp[3][i]).
    const glm::vec4 row0(vp[0][0], vp[1][0], vp[2][0], vp[3][0]);
    const glm::vec4 row1(vp[0][1], vp[1][1], vp[2][1], vp[3][1]);
    const glm::vec4 row2(vp[0][2], vp[1][2], vp[2][2], vp[3][2]);
    const glm::vec4 row3(vp[0][3], vp[1][3], vp[2][3], vp[3][3]);

    FrustumPlanes f{};
    f.planes[0] = NormalizePlane(row3 + row0); // Left:   x >= -w
    f.planes[1] = NormalizePlane(row3 - row0); // Right:  x <=  w
    f.planes[2] = NormalizePlane(row3 + row1); // Bottom: y >= -w
    f.planes[3] = NormalizePlane(row3 - row1); // Top:    y <=  w
    f.planes[4] = NormalizePlane(row2);        // Near:   z >=  0 (Vulkan ZO)
    f.planes[5] = NormalizePlane(row3 - row2); // Far:    z <=  w
    return f;
}

bool FrustumPlanes::IntersectsAabb(const glm::vec3& bMin, const glm::vec3& bMax) const noexcept {
    for (const glm::vec4& p : planes) {
        const glm::vec3 positiveVertex(
            (p.x >= 0.0f) ? bMax.x : bMin.x,
            (p.y >= 0.0f) ? bMax.y : bMin.y,
            (p.z >= 0.0f) ? bMax.z : bMin.z);
        if (glm::dot(glm::vec3(p), positiveVertex) + p.w < 0.0f) {
            return false;
        }
    }
    return true;
}

int32_t WorldScene::FindClusterForPoint(const glm::vec3& worldPoint) const noexcept {
    if (leafClusters.empty()) return -1;

    int32_t nodeIdx = worldHeadNode;
    const size_t maxSteps = bspNodes.size() + 1u;
    size_t steps = 0;

    while (nodeIdx >= 0) {
        if (steps++ >= maxSteps || static_cast<size_t>(nodeIdx) >= bspNodes.size()) {
            return -1;
        }
        const formats::BspNode& node = bspNodes[static_cast<size_t>(nodeIdx)];
        if (node.planeNum < 0 || static_cast<size_t>(node.planeNum) >= bspPlanes.size()) {
            return -1;
        }
        const formats::BspPlane& plane = bspPlanes[static_cast<size_t>(node.planeNum)];
        const float d = glm::dot(worldPoint, plane.normal) - plane.dist;
        nodeIdx = (d >= 0.0f) ? node.children[0] : node.children[1];
    }

    const int32_t leafIdx = -(nodeIdx + 1);
    if (leafIdx < 0 || static_cast<size_t>(leafIdx) >= leafClusters.size()) {
        return -1;
    }
    return leafClusters[static_cast<size_t>(leafIdx)];
}

VisibleBatchLists WorldScene::CollectVisibleBatches(
    const glm::vec3& cameraPos,
    const FrustumPlanes& worldFrustum,
    const FrustumPlanes* sky3DFrustum) const {

    VisibleBatchLists out{};
    const int32_t viewerCluster = FindClusterForPoint(cameraPos);

    for (uint32_t i = 0; i < static_cast<uint32_t>(batches.size()); ++i) {
        const DrawBatch& b = batches[i];
        if (b.indexCount == 0 || b.entityId != kInvalidIndex) continue;

        if (b.is3DSkybox) {
            if (!skybox3D.has_value()) continue;
            if (sky3DFrustum != nullptr && !sky3DFrustum->IntersectsAabb(b.boundsMin, b.boundsMax)) {
                continue;
            }
            switch (b.passKind) {
            case RenderPassKind::Opaque:      out.sky3DOpaque.push_back(i); break;
            case RenderPassKind::AlphaTest:   out.sky3DAlphaTest.push_back(i); break;
            case RenderPassKind::Translucent: out.sky3DTranslucent.push_back(i); break;
            }
            continue;
        }

        if (b.cluster >= 0 && viewerCluster >= 0 && !visibility.IsClusterVisible(viewerCluster, b.cluster)) {
            continue;
        }
        if (!worldFrustum.IntersectsAabb(b.boundsMin, b.boundsMax)) {
            continue;
        }

        switch (b.passKind) {
        case RenderPassKind::Opaque:      out.worldOpaque.push_back(i); break;
        case RenderPassKind::AlphaTest:   out.worldAlphaTest.push_back(i); break;
        case RenderPassKind::Translucent: out.worldTranslucent.push_back(i); break;
        }
    }

    auto sortBackToFront = [&](std::vector<uint32_t>& list, const glm::vec3& refPos) {
        std::sort(list.begin(), list.end(), [&](uint32_t ia, uint32_t ib) {
            const glm::vec3 da = batches[ia].sortCenter - refPos;
            const glm::vec3 db = batches[ib].sortCenter - refPos;
            return glm::dot(da, da) > glm::dot(db, db);
        });
    };

    sortBackToFront(out.worldTranslucent, cameraPos);
    if (skybox3D.has_value()) {
        const float safeScale = (skybox3D->scale > 1e-3f) ? skybox3D->scale : 16.0f;
        const glm::vec3 skyCamPos = skybox3D->origin + (cameraPos / safeScale);
        sortBackToFront(out.sky3DTranslucent, skyCamPos);
    }

    return out;
}

void ExtractSolidWorldTriangles(
    const WorldScene& scene,
    std::vector<glm::vec3>& outPositions,
    std::vector<uint32_t>& outIndices) {
    outPositions.clear();
    outIndices.clear();
    if (scene.vertices.empty() || scene.indices.empty()) return;

    outPositions.resize(scene.vertices.size());
    for (size_t i = 0; i < scene.vertices.size(); ++i) {
        outPositions[i] = scene.vertices[i].position;
    }

    size_t estIndices = 0;
    for (const DrawBatch& b : scene.batches) {
        if (b.entityId != kInvalidIndex || b.is3DSkybox || b.isWater ||
            b.passKind == RenderPassKind::Translucent) {
            continue;
        }
        estIndices += b.indexCount;
    }
    outIndices.reserve(estIndices);

    for (const DrawBatch& b : scene.batches) {
        if (b.entityId != kInvalidIndex || b.is3DSkybox || b.isWater ||
            b.passKind == RenderPassKind::Translucent) {
            continue;
        }
        const size_t start = b.firstIndex;
        const size_t end = std::min<size_t>(start + b.indexCount, scene.indices.size());
        for (size_t k = start; k < end; ++k) {
            outIndices.push_back(scene.indices[k]);
        }
    }
}

} // namespace slw::scene
