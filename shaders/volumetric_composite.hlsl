#include "common/types.hlsli"

[[vk::push_constant]]
TonemapPushConstants g_pc;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

float LinearizeDepth(float ndcZ, float zNear, float zFar)
{
    return (zNear * zFar) / max(zFar - ndcZ * (zFar - zNear), 1e-4f);
}

// Depth-aware froxel volumetric additive composite over the resolved 1x HDR buffer.
float4 PSMain(VSOutput input) : SV_Target0
{
    float zNear = max(g_frame.clusterZParams.x, 1.0f);
    float zFarFull = max(g_frame.clusterZParams.y, zNear + 1.0f);
    float maxDist = max(g_frame.volumetricParams.z, 128.0f);
    float zFarVol = min(zFarFull, maxDist);

    float ndcZ = 1.0f;
#ifndef SLW_WATER_DEPTH_1X
    int2 px = int2(input.position.xy);
    ndcZ = g_depthMsaa.Load(px, 0);
#else
    if (g_pc.bloomTextureIndex != 0u)
    {
        ndcZ = g_textures[g_pc.bloomTextureIndex].SampleLevel(
            g_samplers[SLW_SAMPLER_POINT_CLAMP], input.uv, 0.0f).r;
    }
#endif

    float worldMaxDepth = (g_frame.worldZRange.z > 0.01f) ? g_frame.worldZRange.z : 1.0f;
    bool isSkyOrSky3D = (ndcZ >= worldMaxDepth - 1e-4f);
    // Remap main-world depth from [0, worldMaxDepth] back to [0, 1] before linearizing.
    float worldNdcZ = saturate(ndcZ / max(worldMaxDepth, 1e-3f));
    float viewDepth = LinearizeDepth(worldNdcZ, zNear, zFarFull);
    float zNorm = isSkyOrSky3D
        ? 1.0f
        : saturate(log(max(viewDepth, zNear) / zNear) / max(log(zFarVol / zNear), 1e-4f));

    float4 vol = g_froxelIntegratedSampled.SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_CLAMP], float3(input.uv, zNorm), 0.0f);
    // Attenuate volumetric haze on 2D skybox & 3D skybox (depth in [worldMaxDepth, 1.0]) so silhouettes stay crisp.
    float skyFade = isSkyOrSky3D ? 0.08f : 1.0f;
    float3 inScatter = max(vol.rgb, 0.0f) * skyFade;
    return float4(min(inScatter, float3(2.0f, 2.0f, 2.0f)), 1.0f);
}
