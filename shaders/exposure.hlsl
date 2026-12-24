#define SLW_EXPOSURE_WRITE
#include "common/types.hlsli"

[[vk::push_constant]]
ExposurePushConstants g_pc;

groupshared float gs_logLum[144];

[numthreads(16, 9, 1)]
void CSMain(uint3 tid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    // 144 threads x 4 taps = 576 samples evenly covering the resolved HDR screen.
    float2 baseUv = (float2(tid.xy) + 0.5f) / float2(16.0f, 9.0f);
    float2 subOffset = float2(0.25f / 16.0f, 0.25f / 9.0f);

    float sumLog = 0.0f;
    [unroll]
    for (int sy = -1; sy <= 1; sy += 2)
    {
        [unroll]
        for (int sx = -1; sx <= 1; sx += 2)
        {
            float2 uv = clamp(baseUv + float2(sx, sy) * subOffset, float2(0.001f, 0.001f), float2(0.999f, 0.999f));
            float3 hdr = g_textures[g_pc.hdrTextureIndex].SampleLevel(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv, 0.0f).rgb;
            float lum = dot(max(hdr, 0.0f), float3(0.2126f, 0.7152f, 0.0722f));
            sumLog += log(clamp(lum, 1e-4f, 64.0f));
        }
    }
    gs_logLum[gidx] = sumLog * 0.25f;

    GroupMemoryBarrierWithGroupSync();

    if (gidx == 0u)
    {
        float total = 0.0f;
        for (uint i = 0u; i < 144u; ++i)
        {
            total += gs_logLum[i];
        }
        float avgLum = exp(total / 144.0f);
        float minExp = max(g_frame.tonemapParams.x, 0.05f);
        float maxExp = max(g_frame.tonemapParams.y, minExp);
        float rate   = max(g_frame.tonemapParams.z, 0.0f);
        float dt     = clamp(g_frame.camForwardAndDt.w, 0.0f, 0.25f);

        float target = clamp(g_pc.keyValue / max(avgLum, 1e-3f), minExp, maxExp);
        float current = g_exposureRW[0];
        if (g_pc.reset != 0u || current <= 0.0f || !isfinite(current))
        {
            g_exposureRW[0] = target;
        }
        else
        {
            float adapt = 1.0f - exp(-rate * dt * 4.0f);
            g_exposureRW[0] = clamp(lerp(current, target, saturate(adapt)), minExp, maxExp);
        }
    }
}
