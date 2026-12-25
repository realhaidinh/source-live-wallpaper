#include "common/types.hlsli"

[[vk::push_constant]]
TonemapPushConstants g_pc;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

// Lightweight screen-space radial sun-shaft pass (VolumetricQuality::ScreenSpace).
// Uses Additive blend over the resolved 1x HDR buffer.
float4 PSMain(VSOutput input) : SV_Target0
{
    float inFront = g_frame.screenGodrayParams.z;
    float intensity = g_frame.screenGodrayParams.w;
    if (inFront < 0.5f || intensity <= 1e-4f)
    {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    float2 sunUv = g_frame.screenGodrayParams.xy;
    float2 delta = (input.uv - sunUv) * (0.85f / 24.0f);
    float2 uv = input.uv;
    float illumDecay = 1.0f;
    float3 accum = float3(0.0f, 0.0f, 0.0f);

    [unroll]
    for (int i = 0; i < 24; ++i)
    {
        uv -= delta;
        if (all(uv >= 0.0f) && all(uv <= 1.0f))
        {
            float3 s = g_textures[g_pc.hdrTextureIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv).rgb;
            float luma = dot(s, float3(0.2126f, 0.7152f, 0.0722f));
            float bright = smoothstep(0.45f, 1.5f, luma);
            accum += s * (bright * illumDecay * 0.055f);
        }
        illumDecay *= 0.94f;
    }

    float distFade = saturate(1.25f - length(input.uv - sunUv));
    float3 outRgb = accum * g_frame.sunColorAndRoughness.rgb * (intensity * distFade * 0.45f);
    return float4(min(outRgb, float3(4.0f, 4.0f, 4.0f)), 1.0f);
}
