#include "common/types.hlsli"
#include "common/clustered.hlsli"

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
    float3 worldPos      : TEXCOORD4;
    float3 worldNormal   : TEXCOORD5;
    float2 baseUv        : TEXCOORD0;
    float2 lightmapUv    : TEXCOORD1;
    float  blendAlpha    : TEXCOORD2;
    float  bumpLmStrideU : TEXCOORD3;
    float  viewDepth     : TEXCOORD6;
};

// HL2 Radiosity Normal Mapping basis vectors in tangent space
static const float3 kBumpBasis0 = float3( 0.8164966f,  0.0f,        0.5773503f);
static const float3 kBumpBasis1 = float3(-0.4082483f,  0.7071068f,  0.5773503f);
static const float3 kBumpBasis2 = float3(-0.4082483f, -0.7071068f,  0.5773503f);

VSOutput VSMain(VSInput input)
{
    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(input.position, 1.0f));
    o.worldPos = input.position;
    o.worldNormal = input.normal;
    o.baseUv = input.baseUv;
    o.lightmapUv = input.lightmapUv;
    o.blendAlpha = input.blendAlpha;
    o.bumpLmStrideU = input.bumpLmStrideU;
    o.viewDepth = o.position.w;
    return o;
}

float4 PSMain(VSOutput input) : SV_Target0
{
#ifdef SLW_PLANAR_CLIP
    {
        float4 activeClip = ((g_pc.flags & SLW_MAT_SKY3D) != 0u) ? g_frame.skyClipPlane : g_frame.clipPlane;
        if (dot(activeClip.xyz, input.worldPos) + activeClip.w < 0.0f)
        {
            discard;
        }
    }
#endif

    float t = g_frame.camPosAndTime.w;
    float2 baseScroll = UnpackHalf2(g_pc.packedBaseScroll);
    float2 tex2Scroll = UnpackHalf2(g_pc.packedTex2Scroll);
    float2 uv1 = input.baseUv + baseScroll * t;

    float4 albedo = g_textures[g_pc.baseTexIndex].Sample(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1);

    if ((g_pc.flags & SLW_MAT_DISPLACEMENT) != 0u && (g_pc.flags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 albedo2 = g_textures[g_pc.baseTex2Index].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], input.baseUv);
        albedo = lerp(albedo, albedo2, saturate(input.blendAlpha));
    }

    float3 baseRgb = albedo.rgb * g_pc.tintAndAlpha.rgb;
    float outAlpha = albedo.a * g_pc.tintAndAlpha.a;

    if ((g_pc.flags & SLW_MAT_ALPHA_TEST) != 0u)
    {
#if defined(SLW_PLANAR_CLIP) || defined(SLW_ALPHA_TEST_DISCARD)
        if (outAlpha < g_pc.alphaTestRef)
        {
            discard;
        }
#endif
        // Alpha-to-coverage with fwidth derivative sharpening (Spec v3.1 Section 7.3)
        float fw = max(fwidth(outAlpha), 1e-4f);
        outAlpha = saturate((outAlpha - g_pc.alphaTestRef) / fw + 0.5f);
    }

    float3 finalRgb;
    if ((g_pc.flags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (g_pc.flags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float2 uv2 = input.baseUv + tex2Scroll * t;
        float4 tex2 = g_textures[g_pc.baseTex2Index].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv2);
        float mult = ((g_pc.flags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        finalRgb = baseRgb * tex2.rgb * mult;
        outAlpha *= tex2.a;
    }
    else if ((g_pc.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 lm;
        float bumpAlpha = 1.0f;
        if (input.bumpLmStrideU > 0.0f && (g_pc.flags & SLW_MAT_HAS_BUMP) != 0u)
        {
            float4 rawSample = g_textures[g_pc.bumpTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1);
            bumpAlpha = rawSample.a;
            float3 nSample;
            if ((g_pc.flags & SLW_MAT_BUMP_SNORM) != 0u)
            {
                float2 xy = rawSample.xy;
                nSample = float3(xy, sqrt(saturate(1.0f - dot(xy, xy))));
            }
            else
            {
                nSample = rawSample.xyz * 2.0f - 1.0f;
            }
            float nLen = length(nSample);
            float3 tNormal = (nLen > 1e-4f) ? (nSample / nLen) : float3(0.0f, 0.0f, 1.0f);

            float3 dp = float3(
                saturate(dot(tNormal, kBumpBasis0)),
                saturate(dot(tNormal, kBumpBasis1)),
                saturate(dot(tNormal, kBumpBasis2)));
            dp *= dp;
            float dpSum = max(dp.x + dp.y + dp.z, 1e-4f);

            float3 lm1 = g_textures[g_pc.lightmapTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 1.0f, 0.0f)).rgb;
            float3 lm2 = g_textures[g_pc.lightmapTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 2.0f, 0.0f)).rgb;
            float3 lm3 = g_textures[g_pc.lightmapTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 3.0f, 0.0f)).rgb;
            lm = (lm1 * dp.x + lm2 * dp.y + lm3 * dp.z) / dpSum;
        }
        else
        {
            lm = g_textures[g_pc.lightmapTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv).rgb;
        }

#ifndef SLW_PLANAR_CLIP
        // Clustered forward: layer non-baked dynamic lights cleanly on top of baked BSP lightmaps.
        if ((g_pc.flags & SLW_MAT_SKY3D) == 0u)
        {
            lm += EvalClusteredWorldDiffuse(
                input.position.xy, input.viewDepth, input.worldPos, normalize(input.worldNormal));
        }
#endif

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

        // env_cubemap specular reflection (M7)
        if ((g_pc.flags & SLW_MAT_HAS_ENVMAP) != 0u)
        {
            uint cubeIdx = g_pc.packedEnvIndices & 0xFFFFu;
            uint maskIdx = (g_pc.packedEnvIndices >> 16u) & 0xFFFFu;
            float2 envRG = UnpackHalf2(g_pc.packedEnvTintRG);
            float envB = UnpackHalf2(g_pc.packedEnvTintB_Pad).x;
            float3 envTint = float3(envRG.x, envRG.y, envB);

            float mask = 1.0f;
            if ((g_pc.flags & SLW_MAT_ENVMAP_MASK) != 0u)
            {
                mask = g_textures[maskIdx].Sample(
                    g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1).r;
            }
            else if ((g_pc.flags & SLW_MAT_NORMAL_ALPHA_MASK) != 0u)
            {
                mask = bumpAlpha;
                if ((g_pc.flags & SLW_MAT_HAS_BUMP) != 0u && input.bumpLmStrideU <= 0.0f)
                {
                    mask = g_textures[g_pc.bumpTexIndex].Sample(
                        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1).a;
                }
            }
            else if ((g_pc.flags & SLW_MAT_BASE_ALPHA_MASK) != 0u)
            {
                mask = 1.0f - albedo.a;
            }

            float3 camPos = ((g_pc.flags & SLW_MAT_SKY3D) != 0u)
                ? g_frame.skyCamPosAndFlags.xyz
                : g_frame.camPosAndTime.xyz;
            float3 viewDir = normalize(input.worldPos - camPos);
            float3 reflDir = reflect(viewDir, normalize(input.worldNormal));
            float3 envRgb = g_cubemaps[NonUniformResourceIndex(cubeIdx)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], reflDir).rgb;
            finalRgb += envRgb * envTint * mask * saturate(dot(lm, float3(0.3f, 0.59f, 0.11f)) * 2.0f + 0.15f);
        }
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, g_pc.flags);
#ifndef SLW_PLANAR_CLIP
    if ((g_pc.flags & SLW_MAT_SKY3D) == 0u)
    {
        finalRgb = ApplyClusterDebugHeatmap(finalRgb, input.position.xy, input.viewDepth);
    }
#endif
    return float4(finalRgb, outAlpha);
}
