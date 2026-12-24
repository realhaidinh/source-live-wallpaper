#include "common/types.hlsli"

[[vk::push_constant]]
TonemapPushConstants g_pc;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

VSOutput VSMain(uint vertexId : SV_VertexID)
{
    VSOutput o;
    // Fullscreen triangle covering NDC [-1, 1] x [-1, 1].
    // With negative-height Vulkan viewport (top = +1 in clip space),
    // v=0 maps to top of screen matching resolved HDR color attachment layout.
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);
    o.uv = uv;
    o.position = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    return o;
}

float3 AcesFilm(float3 x)
{
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float4 PSMain(VSOutput input) : SV_Target0
{
    float3 hdr;
    float expMult = g_pc.exposure;
    if (g_pc.mode == 0u || g_pc.mode == 2u)
    {
        hdr = g_textures[g_pc.hdrTextureIndex].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv).rgb;
        if (g_pc.mode == 2u)
        {
            expMult *= clamp(g_exposure[0], 0.05f, 16.0f);
        }
    }
    else
    {
        hdr = float3(input.uv.x, input.uv.y, 0.25f);
    }

    // Swapchain format is B8G8R8A8_SRGB so hardware applies linear->sRGB encoding on write.
    float3 mapped = AcesFilm(max(hdr, 0.0f) * expMult);
    return float4(mapped, 1.0f);
}
