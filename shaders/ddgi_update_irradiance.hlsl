#include "common/ddgi.hlsli"

[[vk::push_constant]]
DdgiUpdatePushConstants g_pc;

groupshared float3 gs_full[SLW_DDGI_IRR_INTERIOR][SLW_DDGI_IRR_INTERIOR];
groupshared float3 gs_dyn[SLW_DDGI_IRR_INTERIOR][SLW_DDGI_IRR_INTERIOR];

// Avoid pow(0, e) -> exp2(e * log2(0)) NaN lowering on strict SPIR-V drivers.
float3 DdgiSafePow(float3 v, float e)
{
    return float3(
        (v.x > 1e-6f) ? pow(max(v.x, 1e-6f), e) : 0.0f,
        (v.y > 1e-6f) ? pow(max(v.y, 1e-6f), e) : 0.0f,
        (v.z > 1e-6f) ? pow(max(v.z, 1e-6f), e) : 0.0f);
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
                const float kGamma = 5.0f;
                const float kInvGamma = 1.0f / 5.0f;
                float3 blendFull = lerp(DdgiSafePow(newFull, kInvGamma), DdgiSafePow(prevFull, kInvGamma), hysteresis);
                float3 blendDyn = lerp(DdgiSafePow(newDyn, kInvGamma), DdgiSafePow(prevDyn, kInvGamma), hysteresis);
                newFull = DdgiSafePow(max(blendFull, 0.0f), kGamma);
                newDyn = DdgiSafePow(max(blendDyn, 0.0f), kGamma);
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
