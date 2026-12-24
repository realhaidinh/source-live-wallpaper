#include "common/types.hlsli"

[[vk::push_constant]]
SpritePushConstants g_pc;

struct VSOutput
{
    float4 position  : SV_Position;
    float2 uv        : TEXCOORD0;
    float3 worldPos  : TEXCOORD1;
    float  viewDepth : TEXCOORD2;
};

VSOutput VSMain(uint vertexId : SV_VertexID)
{
    static const float2 kCorners[6] = {
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f,  1.0f),
    };
    static const float2 kUvs[6] = {
        float2(0.0f, 1.0f),
        float2(1.0f, 1.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 0.0f),
    };

    float2 c = kCorners[vertexId];
    float3 right = g_pc.camRightAndHeight.xyz * g_pc.centerAndScale.w;
    float3 up    = g_pc.camUpAndTexFlags.xyz * g_pc.camRightAndHeight.w;
    float3 wp    = g_pc.centerAndScale.xyz + right * c.x + up * c.y;

    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(wp, 1.0f));
    o.uv = kUvs[vertexId];
    o.worldPos = wp;
    o.viewDepth = o.position.w;
    return o;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    uint packed = asuint(g_pc.camUpAndTexFlags.w);
    uint texIdx = packed & 0xFFFFu;
    uint packedFlags = (packed >> 16u) & 0xFFFFu;
    uint fogFlags = 0u;
    if ((packedFlags & 1u) != 0u) fogFlags |= SLW_MAT_ADDITIVE;
    if ((packedFlags & 2u) != 0u) fogFlags |= SLW_MAT_SKY3D;

    float4 tex = g_textures[texIdx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv);
    float3 rgb = tex.rgb * g_pc.tintAndAlpha.rgb;
    float alpha = tex.a * g_pc.tintAndAlpha.a;
    rgb = EvalFog(input.worldPos, input.viewDepth, rgb, fogFlags);
    return float4(rgb, alpha);
}
