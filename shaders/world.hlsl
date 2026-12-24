#include "common/types.hlsli"

[[vk::push_constant]]
WorldPushConstants g_pc;

struct VSInput
{
    float3 position   : POSITION;
    float3 normal     : NORMAL;
    float2 baseUv     : TEXCOORD0;
    float2 lightmapUv : TEXCOORD1;
    float  blendAlpha : TEXCOORD2;
};

struct VSOutput
{
    float4 position   : SV_Position;
    float2 baseUv     : TEXCOORD0;
    float2 lightmapUv : TEXCOORD1;
    float  blendAlpha : TEXCOORD2;
};

VSOutput VSMain(VSInput input)
{
    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(input.position, 1.0f));
    o.baseUv = input.baseUv;
    o.lightmapUv = input.lightmapUv;
    o.blendAlpha = input.blendAlpha;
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
        float coverage = saturate((outAlpha - g_pc.alphaTestRef) / fw + 0.5f);
        outAlpha = coverage;
    }

    float3 finalRgb;
    if ((g_pc.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 lm = g_textures[NonUniformResourceIndex(g_pc.lightmapTexIndex)].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv).rgb;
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
