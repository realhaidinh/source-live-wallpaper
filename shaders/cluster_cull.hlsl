#define SLW_CLUSTER_WRITE
#include "common/types.hlsli"

[[vk::push_constant]]
ClusterCullPushConstants g_pc;

static const uint kBatchSize = 96u; // Match k_cluster_cull_group_size in world_renderer.cpp.
static const uint kHitMaskWords = (SLW_MAX_GPU_LIGHTS + 31u) / 32u;
groupshared float4 s_lightBounds[kBatchSize]; // xyz = view-space position, w = radius (< 0 if skipped)
groupshared float4 s_lightCones[kBatchSize];  // xyz = view-space spotDir, w = cos(outerHalfAngle) (<-1 = point sphere)
// Column-major [word][thread] keeps neighboring lanes contiguous. Total shared storage is 15,360 B.
groupshared uint s_hitMask[kHitMaskWords][kBatchSize];

bool SphereIntersectsAabb(float3 center, float radius, float3 bMin, float3 bMax)
{
    float3 closest = clamp(center, bMin, bMax);
    float3 d = closest - center;
    return dot(d, d) <= (radius * radius);
}

// Conservative cone-vs-bounding-sphere test for spotlights and env_projectedtexture frusta.
// Dramatically reduces false-positive clusters for long, narrow beams.
bool ConeIntersectsAabb(float3 apex, float range, float3 axis, float cosHalfAngle, float3 bMin, float3 bMax)
{
    float3 boxCenter = 0.5f * (bMin + bMax);
    float boxRadius = length(bMax - boxCenter);
    float3 v = boxCenter - apex;
    float vLenSq = dot(v, v);
    if (vLenSq > (range + boxRadius) * (range + boxRadius))
    {
        return false;
    }
    if (cosHalfAngle <= 0.0f)
    {
        return true; // Point light, hemisphere, or obtuse cone (avoid wrongly back-culling >90 deg half-angle)
    }
    float sinHalfAngle = sqrt(saturate(1.0f - cosHalfAngle * cosHalfAngle));
    float v1Len = dot(v, axis);
    float distClosest = cosHalfAngle * sqrt(max(vLenSq - v1Len * v1Len, 0.0f)) - v1Len * sinHalfAngle;
    bool angleCull = distClosest > boxRadius;
    bool frontCull = v1Len > (boxRadius + range);
    bool backCull = v1Len < -boxRadius;
    return !(angleCull || frontCull || backCull);
}

[numthreads(kBatchSize, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint gIndex : SV_GroupIndex)
{
    uint clusterIdx = dtid.x;
    bool validCluster = clusterIdx < g_pc.clusterCount;

    float3 bMin = float3(0.0f, 0.0f, 0.0f);
    float3 bMax = float3(0.0f, 0.0f, 0.0f);
    if (validCluster)
    {
        ClusterAabb aabb = g_clusterAabbs[clusterIdx];
        bMin = aabb.minBounds.xyz;
        bMax = aabb.maxBounds.xyz;
    }

    uint localCount = 0u;
    uint totalLights = min(g_pc.lightCount, SLW_MAX_GPU_LIGHTS);
    uint wordCount = (totalLights + 31u) >> 5u;
    for (uint w = 0u; w < wordCount; ++w)
    {
        s_hitMask[w][gIndex] = 0u;
    }

    for (uint batchStart = 0u; batchStart < totalLights; batchStart += kBatchSize)
    {
        uint loadIdx = batchStart + gIndex;
        if (loadIdx < totalLights)
        {
            GpuLightData light = g_lights[loadIdx];
            if ((light.flags & SLW_LIGHT_FLAG_ENABLED) != 0u &&
                light.type != SLW_LIGHT_DIRECTIONAL &&
                light.radius > 0.0f)
            {
                float3 viewPos = mul(g_pc.view, float4(light.position, 1.0f)).xyz;
                s_lightBounds[gIndex] = float4(viewPos, light.radius);
                if (light.type == SLW_LIGHT_SPOT)
                {
                    float3 viewDir = normalize(mul((float3x3)g_pc.view, light.spotDir));
                    float outerCos = f16tof32((light.packedSpotDots >> 16u) & 0xFFFFu);
                    // Slight safety margin so cone edge clusters never drop a spotlight prematurely.
                    s_lightCones[gIndex] = float4(viewDir, max(outerCos - 0.06f, -1.0f));
                }
                else
                {
                    s_lightCones[gIndex] = float4(0.0f, 0.0f, 0.0f, -2.0f);
                }
            }
            else
            {
                s_lightBounds[gIndex] = float4(0.0f, 0.0f, 0.0f, -1.0f);
                s_lightCones[gIndex] = float4(0.0f, 0.0f, 0.0f, -2.0f);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (validCluster && localCount < g_pc.maxLightsPerCluster)
        {
            uint batchCount = min(kBatchSize, totalLights - batchStart);
            for (uint i = 0u; i < batchCount; ++i)
            {
                float4 bound = s_lightBounds[i];
                if (bound.w <= 0.0f) continue;

                float4 cone = s_lightCones[i];
                bool hit = SphereIntersectsAabb(bound.xyz, bound.w, bMin, bMax);
                if (hit && cone.w > -1.0f)
                {
                    hit = ConeIntersectsAabb(bound.xyz, bound.w, cone.xyz, cone.w, bMin, bMax);
                }
                if (hit)
                {
                    uint lightIdx = batchStart + i;
                    s_hitMask[lightIdx >> 5u][gIndex] |= (1u << (lightIdx & 31u));
                    localCount += 1u;
                    if (localCount >= g_pc.maxLightsPerCluster) break;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Wave-aggregated atomic allocation into compacted index pool (slot 0 = atomic cursor initialized to 1).
    uint allocCount = validCluster ? min(localCount, g_pc.maxLightsPerCluster) : 0u;
    uint waveTotal = WaveActiveSum(allocCount);
    uint waveBase = 0u;
    if (WaveIsFirstLane() && waveTotal > 0u)
    {
        InterlockedAdd(g_clusterIndicesRW[0], waveTotal, waveBase);
    }
    waveBase = WaveReadLaneFirst(waveBase);
    uint myOffset = waveBase + WavePrefixSum(allocCount);

    uint writeCount = 0u;
    if (allocCount > 0u && myOffset < g_pc.maxTotalIndices)
    {
        writeCount = min(allocCount, g_pc.maxTotalIndices - myOffset);
    }

    if (validCluster)
    {
        uint outIdx = 0u;
        for (uint w = 0u; w < wordCount && outIdx < writeCount; ++w)
        {
            uint m = s_hitMask[w][gIndex];
            while (m != 0u && outIdx < writeCount)
            {
                uint bit = firstbitlow(m);
                m &= (m - 1u);
                g_clusterIndicesRW[myOffset + outIdx] = (w << 5u) | bit;
                outIdx += 1u;
            }
        }

        ClusterGridEntry entry;
        entry.offset = (writeCount > 0u) ? myOffset : 0u;
        entry.count = writeCount;
        g_clusterGridRW[clusterIdx] = entry;
    }
}
