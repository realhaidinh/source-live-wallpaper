#define SLW_CLUSTER_WRITE
#include "common/types.hlsli"

[[vk::push_constant]]
ClusterCullPushConstants g_pc;

static const uint kBatchSize = 144u; // 16 * 9 threads per workgroup
groupshared float4 s_lightBounds[kBatchSize]; // xyz = view-space position, w = radius (< 0 if skipped)

bool SphereIntersectsAabb(float3 center, float radius, float3 bMin, float3 bMax)
{
    float3 closest = clamp(center, bMin, bMax);
    float3 d = closest - center;
    return dot(d, d) <= (radius * radius);
}

[numthreads(16, 9, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID, uint gIndex : SV_GroupIndex)
{
    uint clusterIdx = dtid.x + dtid.y * SLW_CLUSTER_X + dtid.z * (SLW_CLUSTER_X * SLW_CLUSTER_Y);
    bool validCluster = (dtid.x < SLW_CLUSTER_X && dtid.y < SLW_CLUSTER_Y && dtid.z < SLW_CLUSTER_Z &&
                         clusterIdx < g_pc.clusterCount);

    float3 bMin = float3(0.0f, 0.0f, 0.0f);
    float3 bMax = float3(0.0f, 0.0f, 0.0f);
    if (validCluster)
    {
        ClusterAabb aabb = g_clusterAabbs[clusterIdx];
        bMin = aabb.minBounds.xyz;
        bMax = aabb.maxBounds.xyz;
    }

    uint localCount = 0u;
    uint baseOffset = clusterIdx * g_pc.maxLightsPerCluster;
    uint totalLights = g_pc.lightCount;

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
            }
            else
            {
                s_lightBounds[gIndex] = float4(0.0f, 0.0f, 0.0f, -1.0f);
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

                if (SphereIntersectsAabb(bound.xyz, bound.w, bMin, bMax))
                {
                    g_clusterIndicesRW[baseOffset + localCount] = batchStart + i;
                    localCount += 1u;
                    if (localCount >= g_pc.maxLightsPerCluster) break;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (validCluster)
    {
        ClusterGridEntry entry;
        entry.offset = baseOffset;
        entry.count = localCount;
        g_clusterGridRW[clusterIdx] = entry;
    }
}
