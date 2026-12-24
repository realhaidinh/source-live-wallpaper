#include "common/types.hlsli"

[[vk::push_constant]]
WorldPushConstants g_pc;

struct VSInput
{
    float3 position      : POSITION;
    float3 normal        : NORMAL;
    float2 baseUv        : TEXCOORD0;
    float2 lightmapUv    : TEXCOORD1;
    float  blendAlpha    : TEXCOORD2;
    float4 tangent       : TANGENT;
    float  bumpLmStrideU : TEXCOORD3;
};

struct VSOutput
{
    float4 position      : SV_Position;
    float2 baseUv        : TEXCOORD0;
    float2 lightmapUv    : TEXCOORD1;
    float  blendAlpha    : TEXCOORD2;
    float  bumpLmStrideU : TEXCOORD3;
};

// HL2 Radiosity Normal Mapping basis vectors in tangent space
static const float3 kBumpBasis0 = float3( 0.8164966f,  0.0f,        0.5773503f);
static const float3 kBumpBasis1 = float3(-0.4082483f,  0.7071068f,  0.5773503f);
static const float3 kBumpBasis2 = float3(-0.4082483f, -0.7071068f,  0.5773503f);

VSOutput VSMain(VSInput input)
{
    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(input.position, 1.0f));
    o.baseUv = input.baseUv;
    o.lightmapUv = input.lightmapUv;
    o.blendAlpha = input.blendAlpha;
    o.bumpLmStrideU = input.bumpLmStrideU;
    return o;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    float4 albedo = g_textures[NonUniformResourceIndex(g_pc.baseTexIndex)].Sample(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], input.baseUv);

    if ((g_pc.flags & SLW_MAT_DISPLACEMENT) != 0u && (g_pc.flags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 albedo2 = g_textures[NonUniformResourceIndex(g_pc.baseTex2Index)].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], input.baseUv);
        albedo = lerp(albedo, albedo2, saturate(input.blendAlpha));
    }

    float3 baseRgb = albedo.rgb * g_pc.tintAndAlpha.rgb;
    float outAlpha = albedo.a * g_pc.tintAndAlpha.a;

    if ((g_pc.flags & SLW_MAT_ALPHA_TEST) != 0u)
    {
        // Alpha-to-coverage with fwidth derivative sharpening (Spec v3.1 Section 7.3)
        float fw = max(fwidth(outAlpha), 1e-4f);
        outAlpha = saturate((outAlpha - g_pc.alphaTestRef) / fw + 0.5f);
    }

    float3 finalRgb;
    if ((g_pc.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 lm;
        if (input.bumpLmStrideU > 0.0f && (g_pc.flags & SLW_MAT_HAS_BUMP) != 0u)
        {
            float3 rawSample = g_textures[NonUniformResourceIndex(g_pc.bumpTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], input.baseUv).xyz;
            float3 nSample;
            if ((g_pc.flags & SLW_MAT_BUMP_SNORM) != 0u)
            {
                // Two-channel SNORM normal maps (BC5/ATI2N, UV88) already sample in [-1, 1] with z == 0.
                float2 xy = rawSample.xy;
                nSample = float3(xy, sqrt(saturate(1.0f - dot(xy, xy))));
            }
            else
            {
                nSample = rawSample * 2.0f - 1.0f;
            }
            float nLen = length(nSample);
            float3 tNormal = (nLen > 1e-4f) ? (nSample / nLen) : float3(0.0f, 0.0f, 1.0f);

            float3 dp = float3(
                saturate(dot(tNormal, kBumpBasis0)),
                saturate(dot(tNormal, kBumpBasis1)),
                saturate(dot(tNormal, kBumpBasis2)));
            dp *= dp;
            float dpSum = max(dp.x + dp.y + dp.z, 1e-4f);

            float3 lm1 = g_textures[NonUniformResourceIndex(g_pc.lightmapTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 1.0f, 0.0f)).rgb;
            float3 lm2 = g_textures[NonUniformResourceIndex(g_pc.lightmapTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 2.0f, 0.0f)).rgb;
            float3 lm3 = g_textures[NonUniformResourceIndex(g_pc.lightmapTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 3.0f, 0.0f)).rgb;
            lm = (lm1 * dp.x + lm2 * dp.y + lm3 * dp.z) / dpSum;
        }
        else
        {
            lm = g_textures[NonUniformResourceIndex(g_pc.lightmapTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv).rgb;
        }

        float3 litRgb = baseRgb * lm;
        if ((g_pc.flags & SLW_MAT_SELF_ILLUM) != 0u &&
            (g_pc.flags & SLW_MAT_ALPHA_TEST) == 0u &&
            (g_pc.flags & SLW_MAT_TRANSLUCENT) == 0u)
        {
            finalRgb = lerp(litRgb, baseRgb, albedo.a);
        }
        else
        {
            finalRgb = litRgb;
        }
    }

    return float4(finalRgb, outAlpha);
}
