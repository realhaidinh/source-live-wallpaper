#include "common/types.hlsli"
#include "common/clustered.hlsli"

[[vk::push_constant]]
WorldPushConstants g_pc;

struct VSInput
{
    float3 position      : POSITION;
    float2 octNormal     : NORMAL;
    float2 baseUv        : TEXCOORD0;
    float2 lightmapUv    : TEXCOORD1;
    float  blendAlpha    : TEXCOORD2;
    float  bumpLmStrideU : TEXCOORD3;
    [[vk::builtin("BaseInstance")]] uint drawIndex : BASEINSTANCE;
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
    nointerpolation uint drawIndex : TEXCOORD7;
};

// HL2 Radiosity Normal Mapping basis vectors in tangent space
static const float3 kBumpBasis0 = float3( 0.8164966f,  0.0f,        0.5773503f);
static const float3 kBumpBasis1 = float3(-0.4082483f,  0.7071068f,  0.5773503f);
static const float3 kBumpBasis2 = float3(-0.4082483f, -0.7071068f,  0.5773503f);

float3 PerturbNormalCotangent(float3 worldNormal, float3 dp1, float3 dp2, float2 duv1, float2 duv2, float3 tNormal)
{
    float3 dp2perp = cross(dp2, worldNormal);
    float3 dp1perp = cross(worldNormal, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float maxLenSq = max(dot(T, T), dot(B, B));
    if (maxLenSq <= 1e-10f)
    {
        return worldNormal;
    }
    float invMax = rsqrt(maxLenSq);
    float3 perturbed = T * (tNormal.x * invMax) + B * (tNormal.y * invMax) + worldNormal * tNormal.z;
    float pLen = length(perturbed);
    return (pLen > 1e-4f) ? (perturbed / pLen) : worldNormal;
}

VSOutput VSMain(VSInput input)
{
    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(input.position, 1.0f));
    o.worldPos = input.position;
    o.worldNormal = DecodeOctSnorm(input.octNormal);
    o.baseUv = input.baseUv;
    o.lightmapUv = input.lightmapUv;
    o.blendAlpha = input.blendAlpha;
    o.bumpLmStrideU = input.bumpLmStrideU;
    o.viewDepth = o.position.w;
    o.drawIndex = input.drawIndex;
    return o;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    WorldDrawData wd = g_worldDraws[input.drawIndex];
#ifdef SLW_PLANAR_CLIP
    {
        float4 activeClip = ((wd.flags & SLW_MAT_SKY3D) != 0u) ? g_frame.skyClipPlane : g_frame.clipPlane;
        if (dot(activeClip.xyz, input.worldPos) + activeClip.w < 0.0f)
        {
            discard;
        }
    }
#endif

    float t = g_frame.camPosAndTime.w;
    float2 baseScroll = UnpackHalf2(wd.packedBaseScroll);
    float2 tex2Scroll = UnpackHalf2(wd.packedTex2Scroll);
    float2 uv1 = input.baseUv + baseScroll * t;

    float4 albedo = g_textures[NonUniformResourceIndex(wd.baseTexIndex)].Sample(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1);

    if ((wd.flags & SLW_MAT_DISPLACEMENT) != 0u && (wd.flags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 albedo2 = g_textures[NonUniformResourceIndex(wd.baseTex2Index)].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], input.baseUv);
        albedo = lerp(albedo, albedo2, saturate(input.blendAlpha));
    }

    float3 baseRgb = albedo.rgb * wd.tintAndAlpha.rgb;
    float outAlpha = albedo.a * wd.tintAndAlpha.a;

    if ((wd.flags & SLW_MAT_ALPHA_TEST) != 0u)
    {
#if defined(SLW_PLANAR_CLIP) || defined(SLW_ALPHA_TEST_DISCARD)
        if (outAlpha < wd.alphaTestRef)
        {
            discard;
        }
#endif
        // Alpha-to-coverage with fwidth derivative sharpening (Spec v3.1 Section 7.3)
        float fw = max(fwidth(outAlpha), 1e-4f);
        outAlpha = saturate((outAlpha - wd.alphaTestRef) / fw + 0.5f);
    }

    float3 finalRgb;
    if ((wd.flags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (wd.flags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float2 uv2 = input.baseUv + tex2Scroll * t;
        float4 tex2 = g_textures[NonUniformResourceIndex(wd.baseTex2Index)].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv2);
        float mult = ((wd.flags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        finalRgb = baseRgb * tex2.rgb * mult;
        outAlpha *= tex2.a;
    }
    else if ((wd.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 lm;
        float bumpAlpha = 1.0f;
        float3 bumpTangentNormal = float3(0.0f, 0.0f, 1.0f);
        bool hasBumpTangentNormal = false;
        if (input.bumpLmStrideU > 0.0f && (wd.flags & SLW_MAT_HAS_BUMP) != 0u)
        {
            float4 rawSample = g_textures[NonUniformResourceIndex(wd.bumpTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1);
            bumpAlpha = rawSample.a;

            float3 lm1 = g_textures[NonUniformResourceIndex(wd.lightmapTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 1.0f, 0.0f)).rgb;
            float3 lm2 = g_textures[NonUniformResourceIndex(wd.lightmapTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 2.0f, 0.0f)).rgb;
            float3 lm3 = g_textures[NonUniformResourceIndex(wd.lightmapTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 3.0f, 0.0f)).rgb;

            if ((wd.flags & SLW_MAT_SSBUMP) != 0u)
            {
                // Source Engine Self-Shadowed Bump Map ($ssbump 1): RGB directly stores directional
                // self-shadowed weights for the 3 radiosity normal basis lightmaps (no 2*n - 1 unpack).
                lm = rawSample.x * lm1 + rawSample.y * lm2 + rawSample.z * lm3;
                float3 ssN = rawSample.x * kBumpBasis0 + rawSample.y * kBumpBasis1 + rawSample.z * kBumpBasis2;
                float ssLen = length(ssN);
                bumpTangentNormal = (ssLen > 1e-4f) ? (ssN / ssLen) : float3(0.0f, 0.0f, 1.0f);
                hasBumpTangentNormal = true;
            }
            else
            {
                float3 nSample;
                if ((wd.flags & SLW_MAT_BUMP_SNORM) != 0u)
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
                bumpTangentNormal = tNormal;
                hasBumpTangentNormal = true;

                float3 dp = float3(
                    saturate(dot(tNormal, kBumpBasis0)),
                    saturate(dot(tNormal, kBumpBasis1)),
                    saturate(dot(tNormal, kBumpBasis2)));
                dp *= dp;
                float dpSum = max(dp.x + dp.y + dp.z, 1e-4f);
                lm = (lm1 * dp.x + lm2 * dp.y + lm3 * dp.z) / dpSum;
            }
        }
        else
        {
            lm = g_textures[NonUniformResourceIndex(wd.lightmapTexIndex)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv).rgb;
        }

#ifndef SLW_PLANAR_CLIP
        // Clustered forward: layer non-baked dynamic lights cleanly on top of baked BSP lightmaps.
        if ((wd.flags & SLW_MAT_SKY3D) == 0u)
        {
            lm += EvalClusteredWorldDiffuse(
                input.position.xy, input.viewDepth, input.worldPos, normalize(input.worldNormal));
        }
#endif

        float3 litRgb = baseRgb * lm;
        if ((wd.flags & SLW_MAT_SELF_ILLUM) != 0u &&
            (wd.flags & SLW_MAT_ALPHA_TEST) == 0u &&
            (wd.flags & SLW_MAT_TRANSLUCENT) == 0u)
        {
            finalRgb = lerp(litRgb, baseRgb, albedo.a);
        }
        else
        {
            finalRgb = litRgb;
        }

        // env_cubemap specular reflection (M7)
        if ((wd.flags & SLW_MAT_HAS_ENVMAP) != 0u)
        {
            uint cubeIdx = wd.packedEnvIndices & 0xFFFFu;
            uint maskIdx = (wd.packedEnvIndices >> 16u) & 0xFFFFu;
            float2 envRG = UnpackHalf2(wd.packedEnvTintRG);
            float envB = UnpackHalf2(wd.packedEnvTintB_Pad).x;
            float3 envTint = float3(envRG.x, envRG.y, envB);

            float mask = 1.0f;
            if ((wd.flags & SLW_MAT_ENVMAP_MASK) != 0u)
            {
                mask = g_textures[NonUniformResourceIndex(maskIdx)].Sample(
                    g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1).r;
            }
            else if ((wd.flags & SLW_MAT_NORMAL_ALPHA_MASK) != 0u)
            {
                mask = bumpAlpha;
                if ((wd.flags & SLW_MAT_HAS_BUMP) != 0u && input.bumpLmStrideU <= 0.0f)
                {
                    mask = g_textures[NonUniformResourceIndex(wd.bumpTexIndex)].Sample(
                        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1).a;
                }
            }
            else if ((wd.flags & SLW_MAT_BASE_ALPHA_MASK) != 0u)
            {
                mask = 1.0f - albedo.a;
            }

            float3 camPos = ((wd.flags & SLW_MAT_SKY3D) != 0u)
                ? g_frame.skyCamPosAndFlags.xyz
                : g_frame.camPosAndTime.xyz;
            float3 viewDir = normalize(input.worldPos - camPos);
            float3 reflNormal = normalize(input.worldNormal);
            // Compute screen-space derivatives in draw-uniform control flow before branching on per-vertex bumpLmStrideU.
            float3 dp1 = ddx(input.worldPos);
            float3 dp2 = ddy(input.worldPos);
            float2 duv1 = ddx(uv1);
            float2 duv2 = ddy(uv1);
            if (hasBumpTangentNormal)
            {
                reflNormal = PerturbNormalCotangent(reflNormal, dp1, dp2, duv1, duv2, bumpTangentNormal);
            }
            float3 reflDir = reflect(viewDir, reflNormal);
            float3 envRgb = g_cubemaps[NonUniformResourceIndex(cubeIdx)].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], reflDir).rgb;
            finalRgb += envRgb * envTint * mask * saturate(dot(lm, float3(0.3f, 0.59f, 0.11f)) * 2.0f + 0.15f);
        }
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, wd.flags);
#ifndef SLW_PLANAR_CLIP
    if ((wd.flags & SLW_MAT_SKY3D) == 0u)
    {
        finalRgb = ApplyClusterDebugHeatmap(finalRgb, input.position.xy, input.viewDepth);
    }
#endif
    return float4(finalRgb, outAlpha);
}
