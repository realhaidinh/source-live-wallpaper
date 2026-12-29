#include "common/ddgi.hlsli"

[[vk::push_constant]]
DdgiUpdatePushConstants g_pc;

[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID)
{
    int3 dims = g_frame.ddgiDimsAndRays.xyz;
    uint totalProbes = uint(dims.x) * uint(dims.y) * uint(dims.z);
    uint probeIdx = tid.x;
    if (probeIdx >= totalProbes)
    {
        return;
    }

    int3 gridCoord = DdgiProbeIndexToGrid(probeIdx, dims);
    int3 scrollOffset = g_frame.ddgiScrollAndFlags.xyz;
    int3 storageCoord = DdgiProbeGridToStorage(gridCoord, scrollOffset, dims);
    int2 atlasXY = DdgiStorageToAtlasProbeXY(storageCoord, dims);

    uint probeDataSlot = g_pc.rwSlotsB.y;
    bool inReset = DdgiIsProbeInResetSlice(
        gridCoord, g_pc.resetDeltaAndFull.xyz, g_pc.resetDeltaAndFull.w, dims);
    if (inReset)
    {
        // -1.0f marks a freshly reset/scrolled probe as Active while requesting one classification pass.
        g_rwTex2D[probeDataSlot][atlasXY] = float4(0.0f, 0.0f, 0.0f, -1.0f);
        return;
    }

    float4 prevData = g_rwTex2D[probeDataSlot][atlasXY];
    bool inWarmup = (g_pc.rotRow0.w < 0.90f);
    bool needsInitialClassify = (prevData.w < -0.5f);
    if (!inWarmup && !needsInitialClassify)
    {
        // Lock probe offset and Active/Inactive classification once settled so probes
        // never jitter or flip state frame-to-frame in tight indoor tunnels.
        g_rwTex2D[probeDataSlot][atlasXY] = prevData;
        return;
    }

    float3 offset = prevData.xyz;

    float3x3 randomRot = float3x3(g_pc.rotRow0.xyz, g_pc.rotRow1.xyz, g_pc.rotRow2.xyz);
    uint raysPerProbe = uint(g_frame.ddgiDimsAndRays.w);
    uint rayHitASlot = g_pc.rwSlotsA.x;
    float spacing = max(g_pc.rotRow2.w, 1.0f);

    uint validRays = 0u;
    uint backfaceCount = 0u;
    float closestBackDist = 1e30f;
    float3 closestBackDir = float3(0.0f, 0.0f, 0.0f);
    float closestFrontDist = 1e30f;
    float3 closestFrontDir = float3(0.0f, 0.0f, 0.0f);
    float farthestFrontDist = 0.0f;
    float3 farthestFrontDir = float3(0.0f, 0.0f, 0.0f);

    for (uint r = 0u; r < raysPerProbe; ++r)
    {
        float hitT = g_rwTex2D[rayHitASlot][uint2(r, probeIdx)].w;
        if (hitT > 5e5f)
        {
            continue;
        }

        ++validRays;
        float3 rayDir = DdgiFibonacciSphereDir(r, raysPerProbe, randomRot);
        if (hitT < 0.0f)
        {
            ++backfaceCount;
            float d = -hitT;
            if (d < closestBackDist)
            {
                closestBackDist = d;
                closestBackDir = rayDir;
            }
        }
        else
        {
            if (hitT < closestFrontDist)
            {
                closestFrontDist = hitT;
                closestFrontDir = rayDir;
            }
            if (hitT > farthestFrontDist)
            {
                farthestFrontDist = hitT;
                farthestFrontDir = rayDir;
            }
        }
    }

    if (validRays == 0u)
    {
        g_rwTex2D[probeDataSlot][atlasXY] = prevData;
        return;
    }

    float backfaceRatio = float(backfaceCount) / float(validRays);
    float minFrontDist = 0.2f * spacing;
    float maxOffset = 0.45f * spacing;
    float3 deltaOffset = float3(0.0f, 0.0f, 0.0f);

    if (backfaceCount > 0u && backfaceRatio > 0.15f)
    {
        deltaOffset = closestBackDir * (closestBackDist + 0.1f * spacing);
    }
    else if (closestFrontDist < minFrontDist)
    {
        float pushDist = minFrontDist - closestFrontDist;
        if (farthestFrontDist > minFrontDist && dot(closestFrontDir, farthestFrontDir) <= 0.0f)
        {
            deltaOffset = farthestFrontDir * min(farthestFrontDist - minFrontDist, pushDist);
        }
        else
        {
            deltaOffset = -closestFrontDir * pushDist;
        }
    }

    float3 targetOffset = offset + deltaOffset * 0.25f;
    float offsetLen = length(targetOffset);
    if (offsetLen > maxOffset)
    {
        targetOffset *= (maxOffset / offsetLen);
    }

    // Deactivate probes trapped inside walls or outside watertight BSP hulls (seeing >15% back-faces)
    // so void probes cannot leak skybox radiance into dark indoor tunnels.
    bool inactive = (backfaceRatio > 0.15f);
    g_rwTex2D[probeDataSlot][atlasXY] = float4(targetOffset, inactive ? 1.0f : 0.0f);
}
