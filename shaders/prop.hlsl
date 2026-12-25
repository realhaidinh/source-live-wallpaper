#include "common/types.hlsli"
#include "common/clustered.hlsli"

[[vk::push_constant]]
PropPushConstants g_pc;

struct VSInput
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

struct VSOutput
{
    float4 position    : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv          : TEXCOORD2;
    float3 vertexColor : COLOR0;
    float  viewDepth   : TEXCOORD3;
    nointerpolation uint drawIndex : TEXCOORD4;
};

float3 RotateByQuat(float3 v, float4 q)
{
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

VSOutput VSMain(VSInput input)
{
    PropDrawData pd = g_propDraws[input.drawIndex];
    VSOutput o;
    float3 localPos = input.position;
    float3 localNrm = DecodeOctSnorm(input.octNormal);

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
    float3 origNrm = localNrm;
    localPos = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    localNrm = float3(dot(r0.xyz, origNrm), dot(r1.xyz, origNrm), dot(r2.xyz, origNrm));
    float nLen = length(localNrm);
    localNrm = (nLen > 1e-5f) ? (localNrm / nLen) : origNrm;
#endif

    float3 wp = RotateByQuat(localPos, pd.modelQuat) + pd.modelPos;
    float3 wn = RotateByQuat(localNrm, pd.modelQuat);
    o.position = mul(g_pc.viewProj, float4(wp, 1.0f));
    o.worldPos = wp;
    o.worldNormal = wn;
    o.uv = input.uv;
#ifdef SLW_SKINNED
    o.vertexColor = float3(1.0f, 1.0f, 1.0f);
#else
    o.vertexColor = UnpackRgb9e5(input.rgb9e5Color);
#endif
    o.viewDepth = o.position.w;
    o.drawIndex = input.drawIndex;
    return o;
}

float3 EvalAmbientCube(float3 n, PropLightingEntry entry)
{
    float3 nSq = n * n;
    float3 c =
        nSq.x * ((n.x >= 0.0f) ? entry.ambientCube[0].rgb : entry.ambientCube[1].rgb) +
        nSq.y * ((n.y >= 0.0f) ? entry.ambientCube[2].rgb : entry.ambientCube[3].rgb) +
        nSq.z * ((n.z >= 0.0f) ? entry.ambientCube[4].rgb : entry.ambientCube[5].rgb);
    return max(c, 0.0f);
}

float4 PSMain(VSOutput input) : SV_Target0
{
    PropDrawData pd = g_propDraws[input.drawIndex];
#ifdef SLW_PLANAR_CLIP
    {
        float4 activeClip = ((pd.flags & SLW_MAT_SKY3D) != 0u) ? g_frame.skyClipPlane : g_frame.clipPlane;
        if (dot(activeClip.xyz, input.worldPos) + activeClip.w < 0.0f)
        {
            discard;
        }
    }
#endif

    float4 albedo = g_textures[NonUniformResourceIndex(pd.baseTexIndex)].Sample(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], input.uv);

    float3 baseRgb = albedo.rgb * pd.tintAndAlpha.rgb;
    float outAlpha = albedo.a * pd.tintAndAlpha.a;

    if ((pd.flags & SLW_MAT_ALPHA_TEST) != 0u)
    {
#if defined(SLW_PLANAR_CLIP) || defined(SLW_ALPHA_TEST_DISCARD)
        if (outAlpha < pd.alphaTestRef)
        {
            discard;
        }
#endif
        float fw = max(fwidth(outAlpha), 1e-4f);
        outAlpha = saturate((outAlpha - pd.alphaTestRef) / fw + 0.5f);
    }

    float3 finalRgb;
    if ((pd.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 litRgb;
        if ((pd.flags & SLW_MAT_PROP_VHV) != 0u)
        {
            // Static prop pre-baked vertex lighting (.vhv) for background06 / background07
            litRgb = baseRgb * input.vertexColor;
        }
        else
        {
            float3 n = normalize(input.worldNormal);
            PropLightingEntry entry = g_propLights[pd.lightEntryIndex];
            float3 irradiance = EvalAmbientCube(n, entry);

#ifdef SLW_PLANAR_CLIP
            // Planar reflection pass skips clustered lookups; keep lightweight directional sun.
            if (g_frame.sunDirAndIntensity.w > 0.0f)
            {
                irradiance += g_frame.sunColorAndRoughness.rgb *
                    (g_frame.sunDirAndIntensity.w * saturate(dot(n, normalize(g_frame.sunDirAndIntensity.xyz))));
            }
#else
            if ((pd.flags & SLW_MAT_SKY3D) != 0u)
            {
                // 3D skybox uses lightweight directional sun + ambientCube (no second cluster grid).
                if (g_frame.sunDirAndIntensity.w > 0.0f)
                {
                    irradiance += g_frame.sunColorAndRoughness.rgb *
                        (g_frame.sunDirAndIntensity.w * saturate(dot(n, normalize(g_frame.sunDirAndIntensity.xyz))));
                }
            }
            else
            {
                irradiance += EvalClusteredPropIrradiance(
                    input.position.xy, input.viewDepth, input.worldPos, n);
            }
#endif

            litRgb = baseRgb * irradiance;
        }

        if ((pd.flags & SLW_MAT_SELF_ILLUM) != 0u &&
            (pd.flags & SLW_MAT_ALPHA_TEST) == 0u &&
            (pd.flags & SLW_MAT_TRANSLUCENT) == 0u)
        {
            finalRgb = lerp(litRgb, baseRgb, albedo.a);
        }
        else
        {
            finalRgb = litRgb;
        }
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, pd.flags);
#ifndef SLW_PLANAR_CLIP
    if ((pd.flags & SLW_MAT_SKY3D) == 0u)
    {
        finalRgb = ApplyClusterDebugHeatmap(finalRgb, input.position.xy, input.viewDepth);
    }
#endif
    return float4(finalRgb, outAlpha);
}
