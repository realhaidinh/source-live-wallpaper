#include "common/types.hlsli"

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= SLW_FROXEL_X || id.y >= SLW_FROXEL_Y)
    {
        return;
    }

    float maxDist = max(g_frame.volumetricParams.z, 128.0f);
    float zNear = max(g_frame.clusterZParams.x, 1.0f);
    float zFar = min(max(g_frame.clusterZParams.y, zNear + 1.0f), maxDist);

    float2 uv = (float2(id.xy) + 0.5f) / float2(SLW_FROXEL_X, SLW_FROXEL_Y);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 farWorldH = mul(g_frame.invViewProj, float4(ndc, 1.0f, 1.0f));
    float3 farWorld = farWorldH.xyz / max(abs(farWorldH.w), 1e-5f);
    float3 camPos = g_frame.camPosAndTime.xyz;
    float3 rayDir = normalize(farWorld - camPos);
    float forwardDot = max(dot(rayDir, normalize(g_frame.camForwardAndDt.xyz)), 0.1f);

    float3 accumLight = float3(0.0f, 0.0f, 0.0f);
    float transmittance = 1.0f;
    float invZ = 1.0f / float(SLW_FROXEL_Z);
    uint curSlot = (g_frame.shadowAndVolMeta.w >> 3u) & 1u;

    // Exact [sliceStart, sliceEnd] Beer-Lambert optical integration over temporally filtered scatter volume.
    uint froxelMaxDepthIdx = asuint(g_frame.viewportAndSkyScale.w);
    float tileMaxDepth = (froxelMaxDepthIdx != 0u)
        ? (g_textures[froxelMaxDepthIdx].Load(int3(id.xy, 0)).r * 1.08f)
        : zFar;

    float zStart = zNear;
    float ratioLog2 = log2(max(zFar / max(zNear, 1e-3f), 1.001f)) * invZ;
    float depthMult = exp2(ratioLog2);
    for (uint z = 0u; z < SLW_FROXEL_Z; ++z)
    {
        float zEnd = zStart * depthMult;
        float stepLen = max((zEnd - zStart) / forwardDot, 0.0f);
        float sliceStart = zStart;
        zStart = zEnd;

        float4 s = g_froxelScatterSampled[curSlot].Load(int4(int(id.x), int(id.y), int(z), 0));
        float3 sliceScatter = max(s.rgb, 0.0f);
        float sigmaT = max(g_frame.volumetricParams.x, 0.0f);

        float sliceTrans = exp(-sigmaT * stepLen);
        float3 stepIntegral = (sigmaT > 1e-6f)
            ? (sliceScatter * ((1.0f - sliceTrans) / sigmaT))
            : (sliceScatter * stepLen);

        accumLight += transmittance * stepIntegral;
        transmittance *= sliceTrans;

        g_froxelIntegratedRW[uint3(id.x, id.y, z)] = float4(accumLight, transmittance);
        if (sliceStart > tileMaxDepth)
        {
            for (uint zFill = z + 1u; zFill < SLW_FROXEL_Z; ++zFill)
            {
                g_froxelIntegratedRW[uint3(id.x, id.y, zFill)] = float4(accumLight, transmittance);
            }
            break;
        }
    }
}
