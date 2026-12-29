#include "common/types.hlsli"
#include "common/chemical.hlsli"
#include "common/materials.hlsli"

#if defined(SLW_PREPASS_WORLD)
[[vk::push_constant]]
WorldPushConstants g_pc;
#else
[[vk::push_constant]]
PropPushConstants g_pc;
#endif

struct WorldVSInput
{
    float3 position      : POSITION;
    uint normalAndStride : NORMAL;
    float2 baseUv        : TEXCOORD0;
    float2 lightmapUv    : TEXCOORD1;
    uint packedBlend     : TEXCOORD2;
    [[vk::builtin("BaseInstance")]] uint drawIndex : BASEINSTANCE;
};

struct PropVSInput
{
    float3 position    : POSITION;
    float2 octNormal   : NORMAL;
    float2 uv          : TEXCOORD0;
#ifdef SLW_SKINNED
    float4 boneWeights : BLENDWEIGHT0;
    uint4  boneIndices : BLENDINDICES0;
#else
    uint   rgb9e5Color : COLOR0;
#endif
    [[vk::builtin("BaseInstance")]] uint drawIndex : BASEINSTANCE;
};

struct PrepassVSOutput
{
    float4 position    : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv          : TEXCOORD2;
    nointerpolation uint drawIndex : TEXCOORD3;
};

float3 RotateByQuatPrepass(float3 v, float4 q)
{
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 PerturbNormalPrepass(float3 worldNormal, float3 dp1, float3 dp2, float2 duv1, float2 duv2, float3 tNormal)
{
    float3 dp2perp = cross(dp2, worldNormal);
    float3 dp1perp = cross(worldNormal, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float maxLenSq = max(dot(T, T), dot(B, B));
    if (maxLenSq <= 1e-10f) return worldNormal;
    float invMax = rsqrt(maxLenSq);
    float3 perturbed = T * (tNormal.x * invMax) + B * (tNormal.y * invMax) + worldNormal * tNormal.z;
    float lenSq = dot(perturbed, perturbed);
    return (lenSq > 1e-8f) ? (perturbed * rsqrt(lenSq)) : worldNormal;
}

#if defined(SLW_PREPASS_WORLD)
PrepassVSOutput VSMain(WorldVSInput input)
{
    PrepassVSOutput o;
    o.position = mul(g_pc.viewProj, float4(input.position, 1.0f));
    o.worldPos = input.position;
    o.worldNormal = DecodeWorldNormal(input.normalAndStride, input.packedBlend);
    o.uv = input.baseUv;
    o.drawIndex = input.drawIndex;
    return o;
}

float4 PSMain(PrepassVSOutput input) : SV_Target0
{
    WorldDrawData wd = g_worldDraws[input.drawIndex];
    float2 baseUv = (wd.flags & SLW_MAT_4WAY_BLEND) != 0u ? input.uv * UnpackHalf2(wd.packedTex2Scroll) : input.uv;
    float2 uv1 = baseUv + UnpackHalf2(wd.packedBaseScroll) * g_frame.camPosAndTime.w;

    // Keep implicit derivatives in draw-uniform control flow, before alpha discard and mask tests.
    float roughness = saturate(wd.baseRoughness);
    if (wd.roughnessTexIndex != 0xFFFFFFFFu)
    {
        roughness = saturate(SampleBindless2D(wd.roughnessTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1).r);
    }

    float baseAlpha = 1.0f;
    if ((wd.flags & (SLW_MAT_ALPHA_TEST | SLW_MAT_BASE_ALPHA_MASK)) != 0u)
    {
        baseAlpha = SampleBindless2D(wd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1).a;
        if ((wd.flags & SLW_MAT_ALPHA_TEST) != 0u && (baseAlpha * wd.tintAndAlpha.a) < wd.alphaTestRef)
        {
            discard;
        }
    }

    float3 N = normalize(input.worldNormal);
    float reflectMask = 0.0f;

    if ((wd.flags & SLW_MAT_HAS_ENVMAP) != 0u)
    {
        float bumpAlpha = 1.0f;
        if ((wd.flags & SLW_MAT_HAS_BUMP) != 0u)
        {
            float4 rawBump = SampleBindless2D(wd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1);
            bumpAlpha = rawBump.a;
            float3 tN;
            if ((wd.flags & SLW_MAT_BUMP_SNORM) != 0u)
            {
                tN = float3(rawBump.xy, sqrt(saturate(1.0f - dot(rawBump.xy, rawBump.xy))));
            }
            else
            {
                float3 v = rawBump.xyz * 2.0f - 1.0f;
                float l = length(v);
                tN = (l > 1e-4f) ? (v / l) : float3(0.0f, 0.0f, 1.0f);
            }
            N = PerturbNormalPrepass(N, ddx(input.worldPos), ddy(input.worldPos), ddx(uv1), ddy(uv1), tN);
        }

        uint maskIdx = (wd.packedEnvIndices >> 16u) & 0xFFFFu;
        float2 envRG = UnpackHalf2(wd.packedEnvTintRG);
        float envB = UnpackHalf2(wd.packedEnvTintB_Mod).x;
        float maxTint = max(envRG.x, max(envRG.y, envB));

        float mask = 1.0f;
        if ((wd.flags & SLW_MAT_ENVMAP_MASK) != 0u)
        {
            mask = SampleBindless2D(maskIdx, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1).r;
        }
        else if ((wd.flags & SLW_MAT_NORMAL_ALPHA_MASK) != 0u)
        {
            mask = bumpAlpha;
        }
        else if ((wd.flags & SLW_MAT_BASE_ALPHA_MASK) != 0u)
        {
            mask = 1.0f - baseAlpha;
        }

        float minThreshold = ((wd.flags & SLW_MAT_LIGHTMAPPED_REFLECTIVE) != 0u) ? 0.02f : 0.15f;
        if (mask * maxTint >= minThreshold)
        {
            reflectMask = saturate(mask);
        }
    }

    return float4(EncodeOctSnorm(N), roughness, reflectMask);
}
#else
PrepassVSOutput VSMain(PropVSInput input)
{
    PropDrawData pd = g_propDraws[input.drawIndex];
    float3 localPos = input.position;
    float3 localN = DecodeOctSnorm(input.octNormal);

#ifdef SLW_SKINNED
    uint b0 = (pd.boneOffset + input.boneIndices.x) * 3u;
    uint b1 = (pd.boneOffset + input.boneIndices.y) * 3u;
    uint b2 = (pd.boneOffset + input.boneIndices.z) * 3u;
    uint b3 = (pd.boneOffset + input.boneIndices.w) * 3u;

    float4 r0 = g_boneMatrices[b0 + 0u] * input.boneWeights.x
              + g_boneMatrices[b1 + 0u] * input.boneWeights.y
              + g_boneMatrices[b2 + 0u] * input.boneWeights.z
              + g_boneMatrices[b3 + 0u] * input.boneWeights.w;
    float4 r1 = g_boneMatrices[b0 + 1u] * input.boneWeights.x
              + g_boneMatrices[b1 + 1u] * input.boneWeights.y
              + g_boneMatrices[b2 + 1u] * input.boneWeights.z
              + g_boneMatrices[b3 + 1u] * input.boneWeights.w;
    float4 r2 = g_boneMatrices[b0 + 2u] * input.boneWeights.x
              + g_boneMatrices[b1 + 2u] * input.boneWeights.y
              + g_boneMatrices[b2 + 2u] * input.boneWeights.z
              + g_boneMatrices[b3 + 2u] * input.boneWeights.w;

    float4 p4 = float4(input.position, 1.0f);
    localPos = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    float3 sn = float3(dot(r0.xyz, localN), dot(r1.xyz, localN), dot(r2.xyz, localN));
    float snLen = length(sn);
    if (snLen > 1e-4f) localN = sn / snLen;
#endif

    float3 wp = RotateByQuatPrepass(localPos, pd.modelQuat) + pd.modelPos;
    float3 wn = RotateByQuatPrepass(localN, pd.modelQuat);

    PrepassVSOutput o;
    o.position = mul(g_pc.viewProj, float4(wp, 1.0f));
    o.worldPos = wp;
    o.worldNormal = wn;
    o.uv = input.uv;
    o.drawIndex = input.drawIndex;
    return o;
}

float4 PSMain(PrepassVSOutput input) : SV_Target0
{
    PropDrawData pd = g_propDraws[input.drawIndex];
    float2 uv = input.uv + UnpackHalf2(pd.packedBaseScroll) * g_frame.camPosAndTime.w;
    float roughness = saturate(pd.baseRoughness);
    if (pd.roughnessTexIndex != 0xFFFFFFFFu)
    {
        roughness = saturate(SampleBindless2D(pd.roughnessTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv).r);
    }

    float baseAlpha = 1.0f;
    if ((pd.flags & (SLW_MAT_ALPHA_TEST | SLW_MAT_BASE_ALPHA_MASK)) != 0u)
    {
        baseAlpha = SampleBindless2D(pd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv).a;
        if ((pd.flags & SLW_MAT_ALPHA_TEST) != 0u && (baseAlpha * pd.tintAndAlpha.a) < pd.alphaTestRef)
        {
            discard;
        }
    }

    float3 N = normalize(input.worldNormal);
    float reflectMask = 0.0f;

    if ((pd.flags & SLW_MAT_HAS_ENVMAP) != 0u)
    {
        float bumpAlpha = 1.0f;
        if ((pd.extraFlags & SLW_PROP_CHEMICAL_SLIME) != 0u)
        {
            ChemicalWaveSample chem = EvalChemicalPropWaveField(input.worldPos, N, g_frame.camPosAndTime.w);
            N = PerturbChemicalNormal(N, chem.waveSlope * 1.15f);
        }
        else if ((pd.flags & SLW_MAT_HAS_BUMP) != 0u)
        {
            float4 rawBump = SampleBindless2D(pd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv);
            bumpAlpha = rawBump.a;
            float3 tN;
            if ((pd.flags & SLW_MAT_BUMP_SNORM) != 0u)
            {
                tN = float3(rawBump.xy, sqrt(saturate(1.0f - dot(rawBump.xy, rawBump.xy))));
            }
            else
            {
                float3 v = rawBump.xyz * 2.0f - 1.0f;
                float l = length(v);
                tN = (l > 1e-4f) ? (v / l) : float3(0.0f, 0.0f, 1.0f);
            }
            N = PerturbNormalPrepass(N, ddx(input.worldPos), ddy(input.worldPos), ddx(uv), ddy(uv), tN);
        }

        uint maskIdx = (pd.packedEnvIndices >> 16u) & 0xFFFFu;
        float maxTint = max(pd.envTintAndSiExp.r, max(pd.envTintAndSiExp.g, pd.envTintAndSiExp.b));

        float mask = 1.0f;
        if ((pd.flags & SLW_MAT_ENVMAP_MASK) != 0u)
        {
            mask = SampleBindless2D(maskIdx, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv).r;
        }
        else if ((pd.flags & SLW_MAT_NORMAL_ALPHA_MASK) != 0u)
        {
            mask = bumpAlpha;
        }
        else if ((pd.flags & SLW_MAT_BASE_ALPHA_MASK) != 0u)
        {
            mask = 1.0f - baseAlpha;
        }

        if (mask * maxTint >= 0.15f)
        {
            reflectMask = saturate(mask);
        }
    }

    return float4(EncodeOctSnorm(N), roughness, reflectMask);
}
#endif
