#include "common/ddgi.hlsli"

[[vk::push_constant]]
DdgiUpdatePushConstants g_pc;

groupshared float2 gs_vis[SLW_DDGI_VIS_INTERIOR][SLW_DDGI_VIS_INTERIOR];

uint2 DdgiOctBorderToInterior(uint tx, uint ty, uint n)
{
    bool left = (tx == 0u);
    bool right = (tx == n + 1u);
    bool top = (ty == 0u);
    bool bottom = (ty == n + 1u);

    if ((left || right) && (top || bottom))
    {
        return uint2(left ? (n - 1u) : 0u, top ? (n - 1u) : 0u);
    }
    if (top || bottom)
    {
        uint ix = tx - 1u;
        return uint2((n - 1u) - ix, top ? 0u : (n - 1u));
    }
    uint iy = ty - 1u;
    return uint2(left ? 0u : (n - 1u), (n - 1u) - iy);
}

[numthreads(9, 9, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    int3 dims = g_frame.ddgiDimsAndRays.xyz;
    uint atlasCols = uint(dims.x * dims.z);
    uint atlasRows = uint(dims.y);
    if (gid.x >= atlasCols || gid.y >= atlasRows)
    {
        return;
    }

    int3 storageCoord = int3(int(gid.x) % dims.x, int(gid.y), int(gid.x) / dims.x);
    int3 scrollOffset = g_frame.ddgiScrollAndFlags.xyz;
    int3 gridCoord = int3(
        DdgiEuclidMod(storageCoord.x - scrollOffset.x, dims.x),
        DdgiEuclidMod(storageCoord.y - scrollOffset.y, dims.y),
        DdgiEuclidMod(storageCoord.z - scrollOffset.z, dims.z));
    uint probeIdx = uint(gridCoord.x) + uint(gridCoord.z) * uint(dims.x) + uint(gridCoord.y) * atlasCols;

    uint2 tileOrigin = gid.xy * SLW_DDGI_VIS_TILE_SIZE;
    uint baseX = gtid.x * 2u;
    uint baseY = gtid.y * 2u;

    bool isInt[4];
    float3 texelDir[4];
    bool anyInterior = false;

    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        uint tx = baseX + (i & 1u);
        uint ty = baseY + (i >> 1u);
        bool inside = (tx >= 1u && tx <= SLW_DDGI_VIS_INTERIOR &&
                       ty >= 1u && ty <= SLW_DDGI_VIS_INTERIOR);
        isInt[i] = inside;
        if (inside)
        {
            anyInterior = true;
            float2 oct = ((float2(tx - 1u, ty - 1u) + 0.5f) / float(SLW_DDGI_VIS_INTERIOR)) * 2.0f - 1.0f;
            texelDir[i] = DdgiOctDecode(oct);
        }
        else
        {
            texelDir[i] = float3(0.0f, 0.0f, 1.0f);
        }
    }

    if (anyInterior)
    {
        float3x3 randomRot = float3x3(g_pc.rotRow0.xyz, g_pc.rotRow1.xyz, g_pc.rotRow2.xyz);
        uint raysPerProbe = uint(g_frame.ddgiDimsAndRays.w);
        uint rayHitASlot = g_pc.rwSlotsA.x;
        uint visSlot = g_pc.rwSlotsB.x;
        float maxVisDist = 1.5f * max(g_pc.rotRow2.w, 1.0f);

        float sumDist[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float sumDistSq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float sumWeight[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint r = 0u; r < raysPerProbe; ++r)
        {
            float hitT = g_rwTex2D[rayHitASlot][uint2(r, probeIdx)].w;
            if (hitT > 5e5f)
            {
                continue;
            }

            float3 rayDir = DdgiFibonacciSphereDir(r, raysPerProbe, randomRot);
            float d = min(abs(hitT), maxVisDist);
            float d2 = d * d;

            [unroll]
            for (uint i = 0u; i < 4u; ++i)
            {
                if (!isInt[i])
                {
                    continue;
                }
                float cosAngle = max(dot(texelDir[i], rayDir), 0.0f);
                float w = pow(cosAngle, 32.0f);
                if (w > 1e-6f)
                {
                    sumDist[i] += d * w;
                    sumDistSq[i] += d2 * w;
                    sumWeight[i] += w;
                }
            }
        }

        bool inReset = DdgiIsProbeInResetSlice(
            gridCoord, g_pc.resetDeltaAndFull.xyz, g_pc.resetDeltaAndFull.w, dims);
        float hysteresis = inReset ? 0.0f : saturate(g_pc.rotRow0.w);

        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            if (!isInt[i])
            {
                continue;
            }
            uint tx = baseX + (i & 1u);
            uint ty = baseY + (i >> 1u);
            float2 moments = (sumWeight[i] > 1e-6f)
                ? float2(sumDist[i] / sumWeight[i], sumDistSq[i] / sumWeight[i])
                : float2(maxVisDist, maxVisDist * maxVisDist);

            if (hysteresis > 0.0f)
            {
                float2 prevMoments = g_rwTex2D[visSlot][tileOrigin + uint2(tx, ty)].rg;
                moments = (sumWeight[i] > 1e-6f) ? lerp(moments, prevMoments, hysteresis) : prevMoments;
            }

            gs_vis[ty - 1u][tx - 1u] = moments;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint visSlotOut = g_pc.rwSlotsB.x;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        uint tx = baseX + (i & 1u);
        uint ty = baseY + (i >> 1u);
        uint2 srcIdx = isInt[i]
            ? uint2(tx - 1u, ty - 1u)
            : DdgiOctBorderToInterior(tx, ty, SLW_DDGI_VIS_INTERIOR);
        float2 moments = gs_vis[srcIdx.y][srcIdx.x];
        g_rwTex2D[visSlotOut][tileOrigin + uint2(tx, ty)] = float4(moments, 0.0f, 1.0f);
    }
}
