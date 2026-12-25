#include "common/types.hlsli"

[[vk::push_constant]]
BloomPushConstants g_pc;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

float3 KarisSample(uint texIdx, float2 uv, float expMult)
{
    float3 c = max(g_textures[texIdx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv).rgb, 0.0f) * expMult;
    // Clamp extreme fireflies to keep bloom clean and stable
    return min(c, float3(32.0f, 32.0f, 32.0f));
}

float KarisWeight(float3 c)
{
    float luma = dot(c, float3(0.2126f, 0.7152f, 0.0722f));
    return 1.0f / (1.0f + luma);
}

float3 SoftThreshold(float3 color, float threshold, float knee)
{
    float br = max(color.r, max(color.g, color.b));
    float soft = br - threshold + knee;
    soft = clamp(soft, 0.0f, 2.0f * knee);
    soft = (soft * soft) / max(4.0f * knee, 1e-4f);
    float contrib = max(soft, br - threshold);
    return color * (contrib / max(br, 1e-5f));
}

#if defined(SLW_BLOOM_PREFILTER)
float4 PSMain(VSOutput input) : SV_Target0
{
    float expMult = g_pc.exposure;
    if (g_pc.mode == 2u)
    {
        expMult *= clamp(g_exposure[0], 0.05f, 16.0f);
    }

    float2 d = g_pc.invSrcSize;
    float3 c0 = KarisSample(g_pc.srcTextureIndex, input.uv, expMult);
    float3 c1 = KarisSample(g_pc.srcTextureIndex, input.uv + float2(-d.x, -d.y), expMult);
    float3 c2 = KarisSample(g_pc.srcTextureIndex, input.uv + float2( d.x, -d.y), expMult);
    float3 c3 = KarisSample(g_pc.srcTextureIndex, input.uv + float2(-d.x,  d.y), expMult);
    float3 c4 = KarisSample(g_pc.srcTextureIndex, input.uv + float2( d.x,  d.y), expMult);

    float w0 = KarisWeight(c0) * 0.5f;
    float w1 = KarisWeight(c1) * 0.125f;
    float w2 = KarisWeight(c2) * 0.125f;
    float w3 = KarisWeight(c3) * 0.125f;
    float w4 = KarisWeight(c4) * 0.125f;
    float3 avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5f);

    float3 bright = SoftThreshold(avg, g_pc.threshold, g_pc.knee);
    return float4(bright, 1.0f);
}
#elif defined(SLW_BLOOM_DOWNSAMPLE)
float4 PSMain(VSOutput input) : SV_Target0
{
    // Call of Duty / Jimenez 13-tap energy-preserving downsample
    float2 texel = g_pc.invSrcSize;
    float2 uv = input.uv;
    uint idx = g_pc.srcTextureIndex;

    float3 a = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-2.0f,  2.0f)).rgb;
    float3 b = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 0.0f,  2.0f)).rgb;
    float3 c = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 2.0f,  2.0f)).rgb;

    float3 d = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-2.0f,  0.0f)).rgb;
    float3 e = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv).rgb;
    float3 f = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 2.0f,  0.0f)).rgb;

    float3 g = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-2.0f, -2.0f)).rgb;
    float3 h = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 0.0f, -2.0f)).rgb;
    float3 i = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 2.0f, -2.0f)).rgb;

    float3 j = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-1.0f,  1.0f)).rgb;
    float3 k = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 1.0f,  1.0f)).rgb;
    float3 l = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-1.0f, -1.0f)).rgb;
    float3 m = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 1.0f, -1.0f)).rgb;

    float3 color = e * 0.125f;
    color += (a + c + g + i) * 0.03125f;
    color += (b + d + f + h) * 0.0625f;
    color += (j + k + l + m) * 0.125f;
    return float4(max(color, 0.0f), 1.0f);
}
#else
float4 PSMain(VSOutput input) : SV_Target0
{
    // 9-tap tent filter (additive blended onto higher-resolution bloom mip via BlendMode::Additive)
    float2 d = g_pc.invSrcSize * g_pc.filterRadius;
    float2 uv = input.uv;
    uint idx = g_pc.srcTextureIndex;

    float3 a = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2(-d.x,  d.y)).rgb;
    float3 b = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( 0.0f, d.y)).rgb;
    float3 c = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( d.x,  d.y)).rgb;

    float3 d1 = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2(-d.x,  0.0f)).rgb;
    float3 e  = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv).rgb;
    float3 f  = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( d.x,  0.0f)).rgb;

    float3 g = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2(-d.x, -d.y)).rgb;
    float3 h = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( 0.0f,-d.y)).rgb;
    float3 i = g_textures[idx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( d.x, -d.y)).rgb;

    float3 upsampled = (e * 4.0f + (b + d1 + f + h) * 2.0f + (a + c + g + i)) * (1.0f / 16.0f);
    // Alpha controls additive blend weight (BlendMode::Additive uses SRC_ALPHA * src + ONE * dst)
    return float4(max(upsampled, 0.0f), g_pc.knee);
}
#endif

// ---------------------------------------------------------------------------
// Compute Bloom Kernels (eliminates 9 graphics render passes & ROP flushes)
// ---------------------------------------------------------------------------
float3 KarisSampleLevel0(uint texIdx, float2 uv, float expMult)
{
    float3 c = max(g_textures[texIdx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv, 0.0f).rgb, 0.0f) * expMult;
    return min(c, float3(32.0f, 32.0f, 32.0f));
}

#if defined(SLW_BLOOM_PREFILTER)
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g_pc.dstWidth || id.y >= g_pc.dstHeight) return;

    float2 uv = (float2(id.xy) + 0.5f) / float2(g_pc.dstWidth, g_pc.dstHeight);
    float expMult = g_pc.exposure;
    if (g_pc.mode == 2u)
    {
        expMult *= clamp(g_exposure[0], 0.05f, 16.0f);
    }

    float2 d = g_pc.invSrcSize;
    float3 c0 = KarisSampleLevel0(g_pc.srcTextureIndex, uv, expMult);
    float3 c1 = KarisSampleLevel0(g_pc.srcTextureIndex, uv + float2(-d.x, -d.y), expMult);
    float3 c2 = KarisSampleLevel0(g_pc.srcTextureIndex, uv + float2( d.x, -d.y), expMult);
    float3 c3 = KarisSampleLevel0(g_pc.srcTextureIndex, uv + float2(-d.x,  d.y), expMult);
    float3 c4 = KarisSampleLevel0(g_pc.srcTextureIndex, uv + float2( d.x,  d.y), expMult);

    float w0 = KarisWeight(c0) * 0.5f;
    float w1 = KarisWeight(c1) * 0.125f;
    float w2 = KarisWeight(c2) * 0.125f;
    float w3 = KarisWeight(c3) * 0.125f;
    float w4 = KarisWeight(c4) * 0.125f;
    float3 avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-5f);

    float3 bright = SoftThreshold(avg, g_pc.threshold, g_pc.knee);
    g_rwTex2D[g_pc.dstRwSlot][id.xy] = float4(bright, 1.0f);
}
#elif defined(SLW_BLOOM_DOWNSAMPLE)
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g_pc.dstWidth || id.y >= g_pc.dstHeight) return;

    float2 uv = (float2(id.xy) + 0.5f) / float2(g_pc.dstWidth, g_pc.dstHeight);
    float2 texel = g_pc.invSrcSize;
    uint idx = g_pc.srcTextureIndex;

    float3 a = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-2.0f,  2.0f), 0.0f).rgb;
    float3 b = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 0.0f,  2.0f), 0.0f).rgb;
    float3 c = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 2.0f,  2.0f), 0.0f).rgb;

    float3 d = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-2.0f,  0.0f), 0.0f).rgb;
    float3 e = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv, 0.0f).rgb;
    float3 f = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 2.0f,  0.0f), 0.0f).rgb;

    float3 g = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-2.0f, -2.0f), 0.0f).rgb;
    float3 h = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 0.0f, -2.0f), 0.0f).rgb;
    float3 i = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 2.0f, -2.0f), 0.0f).rgb;

    float3 j = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-1.0f,  1.0f), 0.0f).rgb;
    float3 k = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 1.0f,  1.0f), 0.0f).rgb;
    float3 l = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2(-1.0f, -1.0f), 0.0f).rgb;
    float3 m = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + texel * float2( 1.0f, -1.0f), 0.0f).rgb;

    float3 color = e * 0.125f;
    color += (a + c + g + i) * 0.03125f;
    color += (b + d + f + h) * 0.0625f;
    color += (j + k + l + m) * 0.125f;
    g_rwTex2D[g_pc.dstRwSlot][id.xy] = float4(max(color, 0.0f), 1.0f);
}
#else
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= g_pc.dstWidth || id.y >= g_pc.dstHeight) return;

    float2 uv = (float2(id.xy) + 0.5f) / float2(g_pc.dstWidth, g_pc.dstHeight);
    float2 d = g_pc.invSrcSize * g_pc.filterRadius;
    uint idx = g_pc.srcTextureIndex;

    float3 a  = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2(-d.x,  d.y), 0.0f).rgb;
    float3 b  = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( 0.0f, d.y), 0.0f).rgb;
    float3 c  = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( d.x,  d.y), 0.0f).rgb;

    float3 d1 = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2(-d.x,  0.0f), 0.0f).rgb;
    float3 e  = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv, 0.0f).rgb;
    float3 f  = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( d.x,  0.0f), 0.0f).rgb;

    float3 g  = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2(-d.x, -d.y), 0.0f).rgb;
    float3 h  = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( 0.0f,-d.y), 0.0f).rgb;
    float3 i  = g_textures[idx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv + float2( d.x, -d.y), 0.0f).rgb;

    float3 upsampled = (e * 4.0f + (b + d1 + f + h) * 2.0f + (a + c + g + i)) * (1.0f / 16.0f);
    float3 prev = g_rwTex2D[g_pc.dstRwSlot][id.xy].rgb;
    g_rwTex2D[g_pc.dstRwSlot][id.xy] = float4(prev + max(upsampled, 0.0f) * g_pc.knee, 1.0f);
}
#endif
