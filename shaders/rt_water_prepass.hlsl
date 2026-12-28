#define SLW_WATER_DEPTH_1X 1
#include "common/types.hlsli"
#include "common/rotor_wash.hlsli"
#include "common/chemical.hlsli"

[[vk::push_constant]]
WaterPushConstants g_pc;

struct VSOutput
{
    float4 position    : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float4 worldTan    : TEXCOORD2;
    float2 uv          : TEXCOORD3;
    float  viewDepth   : TEXCOORD4;
};

float3 DecodeNormalSamplePre(float4 raw, bool isSnorm)
{
    float3 n;
    if (isSnorm)
    {
        float2 xy = raw.xy;
        n = float3(xy, sqrt(saturate(1.0f - dot(xy, xy))));
    }
    else
    {
        n = raw.xyz * 2.0f - 1.0f;
    }
    float len = length(n);
    return (len > 1e-4f) ? (n / len) : float3(0.0f, 0.0f, 1.0f);
}

float3 BlendWhiteoutPre(float3 n1, float3 n2)
{
    return normalize(float3(n1.xy + n2.xy, max(n1.z * n2.z, 1e-3f)));
}

float3 SampleAnimatedNormalPre(uint texIdx, uint texIdxNext, float blend, float2 uv, bool isSnorm)
{
    float4 raw = g_textures[texIdx].Sample(g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv);
    float3 n = DecodeNormalSamplePre(raw, isSnorm);
    if (blend > 1e-3f && texIdxNext != 0u && texIdxNext != texIdx)
    {
        float4 rawNext = g_textures[texIdxNext].Sample(g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv);
        float3 nNext = DecodeNormalSamplePre(rawNext, isSnorm);
        float3 mixed = lerp(n, nNext, blend);
        float mixedLenSq = dot(mixed, mixed);
        n = (mixedLenSq > 1e-6f) ? (mixed * rsqrt(mixedLenSq)) : float3(0.0f, 0.0f, 1.0f);
    }
    return n;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    WaterMaterialData wm = g_waterMats[g_pc.waterMatIndex];
    bool aboveWater = (wm.flags & SLW_MAT_WATER_ABOVE) != 0u;
    bool isSky3D = (g_pc.drawFlags & SLW_MAT_SKY3D) != 0u;
    if (!aboveWater || isSky3D)
    {
        discard;
    }

    float2 uv0 = input.uv * 0.72f + wm.uvOffset0AndOffset1.xy;
    float2 uv1 = input.uv * 3.8f + wm.uvOffset0AndOffset1.zw;

    float3 tNormal = float3(0.0f, 0.0f, 1.0f);
    if ((wm.flags & SLW_MAT_HAS_NORMAL) != 0u)
    {
        bool isSnorm = (wm.flags & SLW_MAT_NORMAL_SNORM) != 0u;
        float3 n0 = SampleAnimatedNormalPre(wm.normalTexIndex, wm.normalTexIndexNext, wm.normalFrameBlend, uv0, isSnorm);
        float3 n1 = SampleAnimatedNormalPre(wm.normalTexIndex, wm.normalTexIndexNext, wm.normalFrameBlend, uv1, isSnorm);
        tNormal = BlendWhiteoutPre(n0, n1);
    }
    else if ((wm.flags & SLW_MAT_HAS_BUMP) != 0u)
    {
        bool isSnorm = (wm.flags & SLW_MAT_BUMP_SNORM) != 0u;
        float3 n0 = DecodeNormalSamplePre(g_textures[wm.bumpTexIndex].Sample(g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv0), isSnorm);
        float3 n1 = DecodeNormalSamplePre(g_textures[wm.bumpTexIndex].Sample(g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1), isSnorm);
        tNormal = BlendWhiteoutPre(n0, n1);
    }

    float3 geomN = normalize(input.worldNormal);
    float3 tanX = input.worldTan.xyz - geomN * dot(input.worldTan.xyz, geomN);
    float tanLen = length(tanX);
    if (tanLen > 1e-4f)
    {
        tanX /= tanLen;
    }
    else
    {
        float3 refAxis = (abs(geomN.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        tanX = normalize(cross(refAxis, geomN));
    }
    float tanSign = (input.worldTan.w < 0.0f) ? -1.0f : 1.0f;
    float3 tanY = cross(geomN, tanX) * tanSign;

    float2 waveXY = ((wm.flags & SLW_MAT_WATER_CHEMICAL) != 0u)
        ? EvalChemicalWaveField(input.worldPos, tNormal, g_frame.camPosAndTime.w).waveSlope
        : (tNormal.xy * 0.95f);
    waveXY += EvalRotorWash(input.worldPos, tanX, tanY, g_frame.rotorWashPosAndRadius,
                             g_frame.rotorWashParams, g_frame.camPosAndTime.w).waveSlope;

    float3 waveN = normalize(geomN + tanX * waveXY.x + tanY * waveXY.y);
    return float4(waveN, 1.0f);
}
