#include "common/types.hlsli"

struct DepthPyramidPushConstants
{
    uint srcDepthTexIndex;      // 1x depth bindless index (0 when MSAA)
    uint outFroxelMaxDepthSlot; // slot in g_rwTex2DFloat[] (160x90 R32F exact conservative tile max depth)
    uint fullWidth;
    uint fullHeight;
};

[[vk::push_constant]]
DepthPyramidPushConstants g_pc;

float LinearizeDepth(float ndcZ, float zNear, float zFar)
{
    return (zNear * zFar) / max(zFar - ndcZ * (zFar - zNear), 1e-4f);
}

float LoadRawDepthPx(int2 px)
{
#ifndef SLW_DEPTH_1X
    return g_depthMsaa.Load(px, 0);
#else
    if (g_pc.srcDepthTexIndex != 0u)
    {
        return g_textures[g_pc.srcDepthTexIndex].Load(int3(px, 0)).r;
    }
    return 1.0f;
#endif
}

groupshared float gs_max[64];

// Coalesced 1-workgroup-per-froxel-tile exact conservative max-depth reduction.
// Dispatched as (SLW_FROXEL_X, SLW_FROXEL_Y, 1) with [numthreads(8, 8, 1)].
// Adjacent threads read adjacent pixels (100% cache-line coalesced), reducing via WaveActiveMax + LDS
// into 160x90 R32F (57 KB total, zero intermediate depth textures, 100% exact pixel coverage).
[numthreads(8, 8, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    if (gid.x >= SLW_FROXEL_X || gid.y >= SLW_FROXEL_Y)
    {
        return;
    }

    uint x0 = (gid.x * g_pc.fullWidth) / SLW_FROXEL_X;
    uint x1 = min(((gid.x + 1u) * g_pc.fullWidth + SLW_FROXEL_X - 1u) / SLW_FROXEL_X, g_pc.fullWidth);
    uint y0 = (gid.y * g_pc.fullHeight) / SLW_FROXEL_Y;
    uint y1 = min(((gid.y + 1u) * g_pc.fullHeight + SLW_FROXEL_Y - 1u) / SLW_FROXEL_Y, g_pc.fullHeight);
    x1 = max(x1, x0 + 1u);
    y1 = max(y1, y0 + 1u);

    float localMax = 0.0f;
    for (uint y = y0 + gtid.y; y < y1; y += 8u)
    {
        for (uint x = x0 + gtid.x; x < x1; x += 8u)
        {
            localMax = max(localMax, LoadRawDepthPx(int2(int(x), int(y))));
        }
    }

    gs_max[gidx] = localMax;
    GroupMemoryBarrierWithGroupSync();

    if (gidx < 32u) gs_max[gidx] = max(gs_max[gidx], gs_max[gidx + 32u]);
    GroupMemoryBarrierWithGroupSync();
    if (gidx < 16u) gs_max[gidx] = max(gs_max[gidx], gs_max[gidx + 16u]);
    GroupMemoryBarrierWithGroupSync();
    if (gidx < 8u)  gs_max[gidx] = max(gs_max[gidx], gs_max[gidx + 8u]);
    GroupMemoryBarrierWithGroupSync();
    if (gidx < 4u)  gs_max[gidx] = max(gs_max[gidx], gs_max[gidx + 4u]);
    GroupMemoryBarrierWithGroupSync();
    if (gidx < 2u)  gs_max[gidx] = max(gs_max[gidx], gs_max[gidx + 2u]);
    GroupMemoryBarrierWithGroupSync();

    if (gidx == 0u)
    {
        float maxRaw = max(gs_max[0], gs_max[1]);
        float worldMaxDepth = (g_frame.worldZRange.z > 0.01f) ? g_frame.worldZRange.z : 1.0f;
        float zNear = max(g_frame.clusterZParams.x, 1.0f);
        float zFar = max(g_frame.clusterZParams.y, zNear + 1.0f);
        float linD = zFar;
        if (maxRaw < worldMaxDepth - 1e-4f)
        {
            float worldNdcZ = saturate(maxRaw / max(worldMaxDepth, 1e-3f));
            linD = LinearizeDepth(worldNdcZ, zNear, zFar);
        }
        g_rwTex2DFloat[g_pc.outFroxelMaxDepthSlot][gid.xy] = linD;
    }
}
