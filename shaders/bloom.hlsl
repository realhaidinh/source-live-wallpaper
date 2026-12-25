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

#if defined(SLW_BLOOM_SPD)
// Single-pass 16x16 LDS prefilter + downsample producing bloom mips 0..4 in one dispatch
// with zero global atomic counter (requires bloom mip 0 dimensions aligned up to 16).
// Uses non-overlapping 2x2 box reductions for mips 1..4 (minor shimmer trade-off vs 13-tap Jimenez
// on sub-pixel specular highlights; verify under slow camera motion if bloom is tuned higher).
// Planar 2x2 corner layout + compact SV_GroupIndex reads eliminate LDS bank conflicts and keep waves full.
groupshared float g_spdR[340]; // [0..255]=mip0(4x64), [256..319]=mip1(4x16), [320..335]=mip2(4x4), [336..339]=mip3(4)
groupshared float g_spdG[340];
groupshared float g_spdB[340];

[numthreads(16, 16, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 lid : SV_GroupThreadID, uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    uint dstW = g_pc.dstWidth;
    uint dstH = g_pc.dstHeight;
    bool inBounds = (id.x < dstW && id.y < dstH);

    float3 bright = float3(0.0f, 0.0f, 0.0f);
    if (inBounds)
    {
        float2 uv = (float2(id.xy) + 0.5f) / float2(dstW, dstH);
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

        bright = SoftThreshold(avg, g_pc.threshold, g_pc.knee);
        g_rwTex2D[0][id.xy] = float4(bright, 1.0f);
    }

    uint b0 = (lid.y >> 1u) * 8u + (lid.x >> 1u);
    uint c0Idx = ((lid.y & 1u) << 1u) | (lid.x & 1u);
    uint l0 = c0Idx * 64u + b0;
    g_spdR[l0] = bright.r;
    g_spdG[l0] = bright.g;
    g_spdB[l0] = bright.b;
    GroupMemoryBarrierWithGroupSync();

    // Mip 1 (8x8 per group, 64 contiguous threads = 2 full wave32s, 0 bank conflicts)
    if (gi < 64u)
    {
        uint lx1 = gi & 7u;
        uint ly1 = gi >> 3u;
        float3 m1 = float3(
            g_spdR[gi] + g_spdR[gi + 64u] + g_spdR[gi + 128u] + g_spdR[gi + 192u],
            g_spdG[gi] + g_spdG[gi + 64u] + g_spdG[gi + 128u] + g_spdG[gi + 192u],
            g_spdB[gi] + g_spdB[gi + 64u] + g_spdB[gi + 128u] + g_spdB[gi + 192u]) * 0.25f;
        uint2 p1 = gid.xy * 8u + uint2(lx1, ly1);
        if (p1.x < (dstW >> 1u) && p1.y < (dstH >> 1u))
        {
            g_rwTex2D[1][p1] = float4(m1, 1.0f);
        }
        uint b1 = (ly1 >> 1u) * 4u + (lx1 >> 1u);
        uint c1Idx = ((ly1 & 1u) << 1u) | (lx1 & 1u);
        uint l1 = 256u + c1Idx * 16u + b1;
        g_spdR[l1] = m1.r;
        g_spdG[l1] = m1.g;
        g_spdB[l1] = m1.b;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 2 (4x4 per group, 16 contiguous threads)
    if (gi < 16u)
    {
        uint lx2 = gi & 3u;
        uint ly2 = gi >> 2u;
        uint o2 = 256u + gi;
        float3 m2 = float3(
            g_spdR[o2] + g_spdR[o2 + 16u] + g_spdR[o2 + 32u] + g_spdR[o2 + 48u],
            g_spdG[o2] + g_spdG[o2 + 16u] + g_spdG[o2 + 32u] + g_spdG[o2 + 48u],
            g_spdB[o2] + g_spdB[o2 + 16u] + g_spdB[o2 + 32u] + g_spdB[o2 + 48u]) * 0.25f;
        uint2 p2 = gid.xy * 4u + uint2(lx2, ly2);
        if (p2.x < (dstW >> 2u) && p2.y < (dstH >> 2u))
        {
            g_rwTex2D[2][p2] = float4(m2, 1.0f);
        }
        uint b2 = (ly2 >> 1u) * 2u + (lx2 >> 1u);
        uint c2Idx = ((ly2 & 1u) << 1u) | (lx2 & 1u);
        uint l2 = 320u + c2Idx * 4u + b2;
        g_spdR[l2] = m2.r;
        g_spdG[l2] = m2.g;
        g_spdB[l2] = m2.b;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 3 (2x2 per group, 4 contiguous threads)
    if (gi < 4u)
    {
        uint lx3 = gi & 1u;
        uint ly3 = gi >> 1u;
        uint o3 = 320u + gi;
        float3 m3 = float3(
            g_spdR[o3] + g_spdR[o3 + 4u] + g_spdR[o3 + 8u] + g_spdR[o3 + 12u],
            g_spdG[o3] + g_spdG[o3 + 4u] + g_spdG[o3 + 8u] + g_spdG[o3 + 12u],
            g_spdB[o3] + g_spdB[o3 + 4u] + g_spdB[o3 + 8u] + g_spdB[o3 + 12u]) * 0.25f;
        uint2 p3 = gid.xy * 2u + uint2(lx3, ly3);
        if (p3.x < (dstW >> 3u) && p3.y < (dstH >> 3u))
        {
            g_rwTex2D[3][p3] = float4(m3, 1.0f);
        }
        uint l3 = 336u + gi;
        g_spdR[l3] = m3.r;
        g_spdG[l3] = m3.g;
        g_spdB[l3] = m3.b;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip 4 (1x1 per group)
    if (gi == 0u)
    {
        float3 m4 = float3(
            g_spdR[336] + g_spdR[337] + g_spdR[338] + g_spdR[339],
            g_spdG[336] + g_spdG[337] + g_spdG[338] + g_spdG[339],
            g_spdB[336] + g_spdB[337] + g_spdB[338] + g_spdB[339]) * 0.25f;
        if (gid.x < (dstW >> 4u) && gid.y < (dstH >> 4u))
        {
            g_rwTex2D[4][gid.xy] = float4(m4, 1.0f);
        }
    }
}
#elif defined(SLW_BLOOM_PREFILTER)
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
