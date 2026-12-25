#include "common/types.hlsli"
#if defined(SLW_SHADOW_ALPHATEST_WORLD) || defined(SLW_SHADOW_ALPHATEST_PROP)
#include "common/materials.hlsli"
#endif

[[vk::push_constant]]
ShadowPushConstants g_pc;

struct WorldVSInput
{
    float3 position      : POSITION;
    float2 octNormal     : NORMAL;
    float2 baseUv        : TEXCOORD0;
    float2 lightmapUv    : TEXCOORD1;
    float  blendAlpha    : TEXCOORD2;
    float  bumpLmStrideU : TEXCOORD3;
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

struct ShadowVSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    nointerpolation uint drawIndex : TEXCOORD1;
};

float3 RotateByQuat(float3 v, float4 q)
{
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

#if defined(SLW_SHADOW_WORLD)
ShadowVSOutput VSMain(WorldVSInput input)
{
    ShadowVSOutput o;
    o.position = mul(g_pc.lightViewProj, float4(input.position, 1.0f));
    o.uv = input.baseUv;
    o.drawIndex = input.drawIndex;
    return o;
}
#elif defined(SLW_SHADOW_PROP)
ShadowVSOutput VSMain(PropVSInput input)
{
    PropDrawData pd = g_propDraws[input.drawIndex];
    float3 localPos = input.position;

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
#endif

    float3 wp = RotateByQuat(localPos, pd.modelQuat) + pd.modelPos;
    ShadowVSOutput o;
    o.position = mul(g_pc.lightViewProj, float4(wp, 1.0f));
    o.uv = input.uv;
    o.drawIndex = input.drawIndex;
    return o;
}
#endif

#if defined(SLW_SHADOW_ALPHATEST_WORLD)
void PSMain(ShadowVSOutput input)
{
    WorldDrawData wd = g_worldDraws[input.drawIndex];
    float a = SampleBindless2D(wd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, input.uv).a;
    if (a < wd.alphaTestRef)
    {
        discard;
    }
}
#elif defined(SLW_SHADOW_ALPHATEST_PROP)
void PSMain(ShadowVSOutput input)
{
    PropDrawData pd = g_propDraws[input.drawIndex];
    float a = SampleBindless2D(pd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, input.uv).a;
    if (a < pd.alphaTestRef)
    {
        discard;
    }
}
#endif
