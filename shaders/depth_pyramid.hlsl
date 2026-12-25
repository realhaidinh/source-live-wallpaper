#include "common/types.hlsli"

struct DepthPyramidPushConstants
{
    uint srcDepthTexIndex;      // 1x depth bindless index (0 when MSAA)
    uint outFroxelMaxDepthSlot; // slot in g_rwTex2DFloat[] (160x90 R32F exact conservative tile max depth)
    uint fullWidth;
    uint fullHeight;
    uint outLinearDepthSlot;    // slot in g_rwTex2DFloat[] (fullWidth x fullHeight R32F linear viewDepth)
    uint flags;                 // bit 0 = write froxel max-depth, bit 1 = write 1x linear depth
};

[[vk::push_constant]]
DepthPyramidPushConstants g_pc;

static const uint SLW_DEPTH_PYR_WRITE_FROXEL = 1u << 0u;
static const uint SLW_DEPTH_PYR_WRITE_LINEAR = 1u << 1u;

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

groupshared float gs_waveMax[8];

// Coalesced 1-workgroup-per-froxel-tile exact conservative max-depth reduction + fused 1x linear depth output.
// Dispatched as (SLW_FROXEL_X, SLW_FROXEL_Y, 1) with [numthreads(8, 8, 1)].
// Adjacent threads read adjacent pixels (100% cache-line coalesced), reducing via WaveActiveMax + 1 LDS barrier.
[numthreads(8, 8, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    if (gid.x >= SLW_FROXEL_X || gid.y >= SLW_FROXEL_Y)
    {
        return;
    }

    const uint x0 = (gid.x * g_pc.fullWidth) / SLW_FROXEL_X;
    const uint x1Strict = ((gid.x + 1u) * g_pc.fullWidth) / SLW_FROXEL_X;
    const uint x1 = max(min(((gid.x + 1u) * g_pc.fullWidth + SLW_FROXEL_X - 1u) / SLW_FROXEL_X, g_pc.fullWidth), x0 + 1u);

    const uint y0 = (gid.y * g_pc.fullHeight) / SLW_FROXEL_Y;
    const uint y1Strict = ((gid.y + 1u) * g_pc.fullHeight) / SLW_FROXEL_Y;
    const uint y1 = max(min(((gid.y + 1u) * g_pc.fullHeight + SLW_FROXEL_Y - 1u) / SLW_FROXEL_Y, g_pc.fullHeight), y0 + 1u);

    const bool writeFroxel = ((g_pc.flags & SLW_DEPTH_PYR_WRITE_FROXEL) != 0u);
    const bool writeLinear = ((g_pc.flags & SLW_DEPTH_PYR_WRITE_LINEAR) != 0u);

    const float worldMaxDepth = (g_frame.worldZRange.z > 0.01f) ? g_frame.worldZRange.z : 1.0f;
    const float invWorldMax = 1.0f / max(worldMaxDepth, 1e-3f);
    const float zNear = max(g_frame.clusterZParams.x, 1.0f);
    const float zFar = max(g_frame.clusterZParams.y, zNear + 1.0f);

    float localMax = 0.0f;
    for (uint y = y0 + gtid.y; y < y1; y += 8u)
    {
        for (uint x = x0 + gtid.x; x < x1; x += 8u)
        {
            float rawD = LoadRawDepthPx(int2(int(x), int(y)));
            localMax = max(localMax, rawD);

            if (writeLinear &&
                (x < x1Strict || gid.x == SLW_FROXEL_X - 1u) &&
                (y < y1Strict || gid.y == SLW_FROXEL_Y - 1u))
            {
                float linPx = (rawD >= worldMaxDepth - 1e-4f)
                    ? zFar
                    : LinearizeDepth(saturate(rawD * invWorldMax), zNear, zFar);
                g_rwTex2DFloat[g_pc.outLinearDepthSlot][uint2(x, y)] = linPx;
            }
        }
    }

    if (!writeFroxel)
    {
        return;
    }

    float waveMax = WaveActiveMax(localMax);
    uint laneCount = WaveGetLaneCount();
    uint waveIdx = gidx / laneCount;
    uint waveCount = (64u + laneCount - 1u) / laneCount;

    if (WaveIsFirstLane())
    {
        gs_waveMax[waveIdx] = waveMax;
    }
    GroupMemoryBarrierWithGroupSync();

    if (gidx == 0u)
    {
        float maxRaw = gs_waveMax[0];
        [unroll]
        for (uint w = 1u; w < 8u; ++w)
        {
            if (w < waveCount)
            {
                maxRaw = max(maxRaw, gs_waveMax[w]);
            }
        }

        float linD = (maxRaw >= worldMaxDepth - 1e-4f)
            ? zFar
            : LinearizeDepth(saturate(maxRaw * invWorldMax), zNear, zFar);
        g_rwTex2DFloat[g_pc.outFroxelMaxDepthSlot][gid.xy] = linD;
    }
}
