#define SLW_CLUSTER_WRITE
#include "common/types.hlsli"

[[vk::push_constant]]
ClusterCullPushConstants g_pc;

static const uint kBatchSize = 144u; // 16 * 9 threads per workgroup
groupshared GpuLightData s_lights[kBatchSize];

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
            s_lights[gIndex] = g_lights[loadIdx];
        }
        GroupMemoryBarrierWithGroupSync();

        if (validCluster && localCount < g_pc.maxLightsPerCluster)
        {
            uint batchCount = min(kBatchSize, totalLights - batchStart);
            for (uint i = 0u; i < batchCount; ++i)
            {
                GpuLightData light = s_lights[i];
                if ((light.flags & SLW_LIGHT_FLAG_ENABLED) == 0u) continue;
                if (light.type == SLW_LIGHT_DIRECTIONAL) continue;
                if (light.radius <= 0.0f) continue;

                float3 viewPos = mul(g_pc.view, float4(light.position, 1.0f)).xyz;
                if (SphereIntersectsAabb(viewPos, light.radius, bMin, bMax))
                {
                    if (localCount < g_pc.maxLightsPerCluster)
                    {
                        g_clusterIndicesRW[baseOffset + localCount] = batchStart + i;
                        localCount += 1u;
                    }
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
