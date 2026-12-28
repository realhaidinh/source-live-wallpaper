#define SLW_WATER_DEPTH_1X 1
#include "common/types.hlsli"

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

float WaterHash21Pre(float2 p)
{
    p = frac(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return frac(p.x * p.y);
}

float WaterValueNoisePre(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = WaterHash21Pre(i);
    float b = WaterHash21Pre(i + float2(1.0f, 0.0f));
    float c = WaterHash21Pre(i + float2(0.0f, 1.0f));
    float d = WaterHash21Pre(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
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

    float2 waveXY = tNormal.xy * 0.95f;
    float washStrength = g_frame.rotorWashParams.x;
    if (washStrength > 1e-3f)
    {
        float2 heliVel = g_frame.rotorWashParams.zw;
        float velLen = length(heliVel);
        float2 velDir = (velLen > 10.0f) ? (heliVel / velLen) : float2(0.0f, 1.0f);
        float2 velSide = float2(-velDir.y, velDir.x);
        float wakeLag = saturate(velLen / 650.0f) * 85.0f;
        float2 washCenter = g_frame.rotorWashPosAndRadius.xy - velDir * wakeLag;
        float2 toWash = input.worldPos.xy - washCenter;
        float washR = max(g_frame.rotorWashPosAndRadius.w, 64.0f);
        float along = dot(toWash, velDir) / (1.0f + saturate(velLen / 750.0f) * 0.38f);
        float across = dot(toWash, velSide);
        float dWash = length(float2(along, across));
        if (dWash < washR * 1.65f && abs(input.worldPos.z - g_frame.rotorWashPosAndRadius.z) < 24.0f)
        {
            float simT = g_frame.camPosAndTime.w;
            float toWashLen = length(toWash);
            float2 dirWash = (toWashLen > 1e-3f) ? (toWash / toWashLen) : float2(1.0f, 0.0f);
            float2 tangentWash = float2(-dirWash.y, dirWash.x);
            float n0 = WaterValueNoisePre(input.worldPos.xy * 0.011f - dirWash * (simT * 1.8f));
            float n1 = WaterValueNoisePre(input.worldPos.xy * 0.026f - dirWash * (simT * 3.4f) + float2(17.3f, -9.1f));
            float n2 = WaterValueNoisePre(input.worldPos.xy * 0.062f - dirWash * (simT * 5.6f) + float2(-23.7f, 14.9f));
            float dWarped = dWash + (n0 - 0.5f) * 58.0f + (n1 - 0.5f) * 26.0f;
            float env = (1.0f - smoothstep(0.60f, 1.65f, dWash / washR)) * washStrength;
            float waveA = sin(dWarped * 0.058f - simT * 10.8f);
            float crestA = pow(max(saturate(waveA * 0.5f + 0.5f), 1e-4f), 2.2f) * 2.0f - 0.7f;
            float waveB = sin(dWarped * 0.112f - simT * 15.2f + n0 * 2.1f) * 0.45f;
            float chop = (n1 - 0.5f) * 1.6f + (n2 - 0.5f) * 1.1f;
            waveXY += dirWash * (env * (crestA * 1.15f + waveB * 0.85f + chop * 0.65f) * 1.65f)
                    + tangentWash * (env * (n1 - 0.5f) * 0.65f);
        }
    }

    float3 waveN = normalize(geomN + tanX * waveXY.x + tanY * waveXY.y);
    return float4(waveN, 1.0f);
}
