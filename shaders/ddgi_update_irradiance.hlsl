#include "common/ddgi.hlsli"

[[vk::push_constant]]
DdgiUpdatePushConstants g_pc;

groupshared float3 gs_full[SLW_DDGI_IRR_INTERIOR][SLW_DDGI_IRR_INTERIOR];
groupshared float3 gs_dyn[SLW_DDGI_IRR_INTERIOR][SLW_DDGI_IRR_INTERIOR];

// Stabilized temporal blend: suppresses single-ray Monte Carlo firefly spikes while allowing
// fast convergence during warmup (low hysteresis).
float3 DdgiTemporalBlendIrradiance(float3 prevIrr, float3 newIrr, float hysteresis)
{
    float3 diff = newIrr - prevIrr;
    float maxDiff = max(abs(diff.x), max(abs(diff.y), abs(diff.z)));
    float baseRef = max(max(prevIrr.x, max(prevIrr.y, prevIrr.z)), 0.15f);
    float relChange = maxDiff / baseRef;

    // During steady state (hysteresis >= 0.8), damp abrupt single-frame spikes from random ray rotation.
    float effHysteresis = (hysteresis >= 0.95f) ? 0.975f : hysteresis;
    if (effHysteresis >= 0.8f && relChange > 0.25f)
    {
        effHysteresis = max(effHysteresis, 0.99f);
    }
    return lerp(newIrr, prevIrr, effHysteresis);
}

[numthreads(10, 10, 1)]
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

    uint2 tileOrigin = gid.xy * SLW_DDGI_IRR_TILE_SIZE;
    uint2 dstPx = tileOrigin + gtid.xy;

    bool isInterior = (gtid.x >= 1u && gtid.x <= SLW_DDGI_IRR_INTERIOR &&
                       gtid.y >= 1u && gtid.y <= SLW_DDGI_IRR_INTERIOR);
    if (isInterior)
    {
        uint ix = gtid.x - 1u;
        uint iy = gtid.y - 1u;
        float2 oct = ((float2(ix, iy) + 0.5f) / float(SLW_DDGI_IRR_INTERIOR)) * 2.0f - 1.0f;
        float3 texelDir = DdgiOctDecode(oct);

        float3x3 randomRot = float3x3(g_pc.rotRow0.xyz, g_pc.rotRow1.xyz, g_pc.rotRow2.xyz);
        uint raysPerProbe = uint(g_frame.ddgiDimsAndRays.w);
        uint rayHitASlot = g_pc.rwSlotsA.x;
        uint rayHitBSlot = g_pc.rwSlotsA.y;

        float3 sumFull = float3(0.0f, 0.0f, 0.0f);
        float3 sumDyn = float3(0.0f, 0.0f, 0.0f);
        float sumWeight = 0.0f;

        for (uint r = 0u; r < raysPerProbe; ++r)
        {
            float4 hitA = g_rwTex2D[rayHitASlot][uint2(r, probeIdx)];
            float4 hitB = g_rwTex2D[rayHitBSlot][uint2(r, probeIdx)];
            float hitT = hitA.w;
            if (hitT < 0.0f || hitB.w < 0.0f || hitT > 5e5f)
            {
                continue;
            }

            float3 rayDir = DdgiFibonacciSphereDir(r, raysPerProbe, randomRot);
            float w = max(dot(texelDir, rayDir), 0.0f);
            if (w > 1e-4f)
            {
                sumFull += max(hitA.rgb, 0.0f) * w;
                sumDyn += max(hitB.rgb, 0.0f) * w;
                sumWeight += w;
            }
        }

        bool inReset = DdgiIsProbeInResetSlice(
            gridCoord, g_pc.resetDeltaAndFull.xyz, g_pc.resetDeltaAndFull.w, dims);
        float hysteresis = inReset ? 0.0f : saturate(g_pc.rotRow0.w);

        float3 newFull = (sumWeight > 1e-4f) ? (sumFull / sumWeight) : float3(0.0f, 0.0f, 0.0f);
        float3 newDyn = (sumWeight > 1e-4f) ? (sumDyn / sumWeight) : float3(0.0f, 0.0f, 0.0f);

        if (hysteresis > 0.0f)
        {
            float3 rawPrevFull = g_rwTex2D[g_pc.rwSlotsA.z][dstPx].rgb;
            float3 rawPrevDyn = g_rwTex2D[g_pc.rwSlotsA.w][dstPx].rgb;
            float3 prevFull = all(isfinite(rawPrevFull)) ? max(rawPrevFull, 0.0f) : float3(0.0f, 0.0f, 0.0f);
            float3 prevDyn = all(isfinite(rawPrevDyn)) ? max(rawPrevDyn, 0.0f) : float3(0.0f, 0.0f, 0.0f);
            if (sumWeight > 1e-4f)
            {
                newFull = DdgiTemporalBlendIrradiance(prevFull, newFull, hysteresis);
                newDyn = DdgiTemporalBlendIrradiance(prevDyn, newDyn, hysteresis);
            }
            else
            {
                newFull = prevFull;
                newDyn = prevDyn;
            }
        }

        gs_full[iy][ix] = newFull;
        gs_dyn[iy][ix] = newDyn;
    }

    GroupMemoryBarrierWithGroupSync();

    uint2 srcIdx = isInterior
        ? uint2(gtid.x - 1u, gtid.y - 1u)
        : DdgiOctBorderToInterior(gtid.x, gtid.y, SLW_DDGI_IRR_INTERIOR);

    g_rwTex2D[g_pc.rwSlotsA.z][dstPx] = float4(gs_full[srcIdx.y][srcIdx.x], 1.0f);
    g_rwTex2D[g_pc.rwSlotsA.w][dstPx] = float4(gs_dyn[srcIdx.y][srcIdx.x], 1.0f);
}
