#include "common/types.hlsli"

[[vk::push_constant]]
TonemapPushConstants g_pc;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

static const float k_edge_threshold = 0.166f;
static const float k_edge_threshold_min = 0.0833f;
static const float k_subpix_quality = 0.50f;
static const int   k_search_steps = 6;

float SampleLuma(float2 uv)
{
    return g_textures[g_pc.hdrTextureIndex].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv, 0.0f).a;
}

float3 ApplyRcas(float3 aaLinear, float2 finalUv, float2 invSz, float rcasStrength)
{
    if (rcasStrength <= 1e-3f)
    {
        return aaLinear;
    }
    // post_aa_tex is B8G8R8A8_SRGB, so hardware reads return linear; evaluate RCAS in perceptual gamma space.
    float3 c = sqrt(saturate(aaLinear));
    float3 n = sqrt(saturate(g_textures[g_pc.hdrTextureIndex].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], finalUv + float2(0.0f, -invSz.y), 0.0f).rgb));
    float3 s = sqrt(saturate(g_textures[g_pc.hdrTextureIndex].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], finalUv + float2(0.0f,  invSz.y), 0.0f).rgb));
    float3 w = sqrt(saturate(g_textures[g_pc.hdrTextureIndex].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], finalUv + float2(-invSz.x, 0.0f), 0.0f).rgb));
    float3 e = sqrt(saturate(g_textures[g_pc.hdrTextureIndex].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], finalUv + float2( invSz.x, 0.0f), 0.0f).rgb));
    float3 mn = min(c, min(min(n, s), min(w, e)));
    float3 mx = max(c, max(max(n, s), max(w, e)));
    float3 amp = saturate(min(mn, 1.0f - mx) / max(mx, 1e-4f));
    float3 weight = -sqrt(amp) * (rcasStrength * 0.18f);
    float3 sharpened = saturate((c + (n + s + w + e) * weight) / max(1.0f + 4.0f * weight, 0.25f));
    return sharpened * sharpened;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    float2 invSz = g_pc.invSrcSize;
    float2 uv = input.uv;
    float rcasStrength = saturate(g_frame.colorGradeParams.z);

    float4 center = g_textures[g_pc.hdrTextureIndex].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv, 0.0f);
    float lumaC = center.a;
    float lumaD = SampleLuma(uv + float2(0.0f,  invSz.y));
    float lumaU = SampleLuma(uv + float2(0.0f, -invSz.y));
    float lumaL = SampleLuma(uv + float2(-invSz.x, 0.0f));
    float lumaR = SampleLuma(uv + float2( invSz.x, 0.0f));

    float lumaMin = min(lumaC, min(min(lumaD, lumaU), min(lumaL, lumaR)));
    float lumaMax = max(lumaC, max(max(lumaD, lumaU), max(lumaL, lumaR)));
    float lumaRange = lumaMax - lumaMin;

    // Leave low-contrast interior texels untouched by FXAA, while still allowing optional RCAS sharpening.
    if (lumaRange < max(k_edge_threshold_min, lumaMax * k_edge_threshold))
    {
        return float4(ApplyRcas(center.rgb, uv, invSz, rcasStrength), 1.0f);
    }

    float lumaDL = SampleLuma(uv + float2(-invSz.x,  invSz.y));
    float lumaUR = SampleLuma(uv + float2( invSz.x, -invSz.y));
    float lumaUL = SampleLuma(uv + float2(-invSz.x, -invSz.y));
    float lumaDR = SampleLuma(uv + float2( invSz.x,  invSz.y));

    float lumaDU = lumaD + lumaU;
    float lumaLR = lumaL + lumaR;
    float lumaLeftCorners = lumaDL + lumaUL;
    float lumaDownCorners = lumaDL + lumaDR;
    float lumaRightCorners = lumaDR + lumaUR;
    float lumaUpCorners = lumaUL + lumaUR;

    float edgeH = abs(-2.0f * lumaL + lumaLeftCorners) +
                  abs(-2.0f * lumaC + lumaDU) * 2.0f +
                  abs(-2.0f * lumaR + lumaRightCorners);
    float edgeV = abs(-2.0f * lumaU + lumaUpCorners) +
                  abs(-2.0f * lumaC + lumaLR) * 2.0f +
                  abs(-2.0f * lumaD + lumaDownCorners);

    bool isHorizontal = (edgeH >= edgeV);

    float luma1 = isHorizontal ? lumaU : lumaL;
    float luma2 = isHorizontal ? lumaD : lumaR;
    float grad1 = abs(luma1 - lumaC);
    float grad2 = abs(luma2 - lumaC);
    bool is1Steepest = (grad1 >= grad2);
    float gradScaled = 0.25f * max(grad1, grad2);

    float stepLen = isHorizontal ? invSz.y : invSz.x;
    float lumaLocalAvg;
    if (is1Steepest)
    {
        stepLen = -stepLen;
        lumaLocalAvg = 0.5f * (luma1 + lumaC);
    }
    else
    {
        lumaLocalAvg = 0.5f * (luma2 + lumaC);
    }

    float2 curUv = uv;
    if (isHorizontal)
    {
        curUv.y += stepLen * 0.5f;
    }
    else
    {
        curUv.x += stepLen * 0.5f;
    }

    float2 offset = isHorizontal ? float2(invSz.x, 0.0f) : float2(0.0f, invSz.y);
    float2 uv1 = curUv - offset;
    float2 uv2 = curUv + offset;

    float lumaEnd1 = SampleLuma(uv1) - lumaLocalAvg;
    float lumaEnd2 = SampleLuma(uv2) - lumaLocalAvg;
    bool reached1 = abs(lumaEnd1) >= gradScaled;
    bool reached2 = abs(lumaEnd2) >= gradScaled;
    bool reachedBoth = reached1 && reached2;

    if (!reached1) uv1 -= offset;
    if (!reached2) uv2 += offset;

    static const float k_step_scales[k_search_steps] = {
        1.0f, 1.5f, 2.0f, 2.0f, 4.0f, 8.0f
    };

    if (!reachedBoth)
    {
        for (int i = 0; i < k_search_steps; ++i)
        {
            if (!reached1) lumaEnd1 = SampleLuma(uv1) - lumaLocalAvg;
            if (!reached2) lumaEnd2 = SampleLuma(uv2) - lumaLocalAvg;
            reached1 = abs(lumaEnd1) >= gradScaled;
            reached2 = abs(lumaEnd2) >= gradScaled;
            reachedBoth = reached1 && reached2;
            if (!reached1) uv1 -= offset * k_step_scales[i];
            if (!reached2) uv2 += offset * k_step_scales[i];
            if (reachedBoth) break;
        }
    }

    float dist1 = isHorizontal ? (uv.x - uv1.x) : (uv.y - uv1.y);
    float dist2 = isHorizontal ? (uv2.x - uv.x) : (uv2.y - uv.y);
    bool isDir1 = (dist1 < dist2);
    float distFinal = min(dist1, dist2);
    float edgeThickness = max(dist1 + dist2, 1e-6f);
    float pixelOffset = -distFinal / edgeThickness + 0.5f;

    bool isCenterSmaller = lumaC < lumaLocalAvg;
    bool correctVar = ((isDir1 ? lumaEnd1 : lumaEnd2) < 0.0f) != isCenterSmaller;
    float finalOffset = correctVar ? pixelOffset : 0.0f;

    // Gentle subpixel aliasing suppression (preserves thin HL2 railings/wires)
    float lumaAvg = (1.0f / 12.0f) * (2.0f * (lumaDU + lumaLR) + lumaLeftCorners + lumaRightCorners);
    float subpix1 = clamp(abs(lumaAvg - lumaC) / max(lumaRange, 1e-6f), 0.0f, 1.0f);
    float subpix2 = (-2.0f * subpix1 + 3.0f) * subpix1 * subpix1;
    float subpixOffset = subpix2 * subpix2 * k_subpix_quality;
    finalOffset = max(finalOffset, subpixOffset);

    float2 finalUv = uv;
    if (isHorizontal)
    {
        finalUv.y += finalOffset * stepLen;
    }
    else
    {
        finalUv.x += finalOffset * stepLen;
    }

    float3 aaRgb = g_textures[g_pc.hdrTextureIndex].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_CLAMP], finalUv, 0.0f).rgb;
    return float4(ApplyRcas(aaRgb, finalUv, invSz, rcasStrength), 1.0f);
}
