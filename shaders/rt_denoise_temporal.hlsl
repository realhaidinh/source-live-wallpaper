#define SLW_WATER_DEPTH_1X 1
#include "common/types.hlsli"

[[vk::push_constant]]
RtDenoisePushConstants g_pc;

float LinearizeDepthDenoise(float ndcDepth, float zNear, float zFar)
{
    return (zNear * zFar) / max(zFar - ndcDepth * (zFar - zNear), 1e-4f);
}

float3 ReconstructWorldPosDenoise(float2 uv, float rawDepth)
{
    // Vulkan negative-height viewport: +Y clip maps to v=0 (top), -Y clip maps to v=1 (bottom).
    float4 clip = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, rawDepth, 1.0f);
    float4 wp = mul(g_frame.invViewProj, clip);
    return wp.xyz / max(wp.w, 1e-5f);
}

bool ProjectToPrevPixel(float4 clip, bool halfRes, out int2 prevPx)
{
    prevPx = int2(0, 0);
    if (clip.w <= 1e-4f)
    {
        return false;
    }
    float2 ndc = clip.xy / clip.w;
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (!all(uv >= 0.0f) || !all(uv < 1.0f))
    {
        return false;
    }

    // Half-res rays originate at full-resolution pixels 0, 2, 4, ... . Account for the
    // offset of their pixel centers, including when the full extent is odd.
    float2 fullPx = uv * float2(g_pc.fullExtent);
    float2 tracePx = halfRes ? fullPx * 0.5f + 0.25f : fullPx;
    prevPx = min(int2(tracePx), int2(g_pc.traceExtent) - 1);
    return true;
}

float3 RgbToYCoCg(float3 c)
{
    float co = c.r - c.b;
    float tmp = c.b + co * 0.5f;
    float cg = c.g - tmp;
    float y = tmp + cg * 0.5f;
    return float3(y, co, cg);
}

float3 YCoCgToRgb(float3 ycc)
{
    float tmp = ycc.x - ycc.z * 0.5f;
    float g = ycc.z + tmp;
    float b = tmp - ycc.y * 0.5f;
    float r = b + ycc.y;
    return max(float3(r, g, b), 0.0f);
}

bool LoadHistory(int2 prevPx, float expectedDepth, float3 n, float roughness, out float4 history, out float4 moments)
{
    history = 0.0f;
    moments = 0.0f;
    float linPrev = g_textures[g_pc.prevDepthTexIdx].Load(int3(prevPx, 0)).r;
    if (linPrev <= 0.0f || abs(linPrev - expectedDepth) >= max(expectedDepth, 1.0f) * 0.06f)
    {
        return false;
    }

    // prevNormalRoughTexIdx is RGBA8Unorm with oct-normal remapped to [0, 1].
    float4 prevNMask = g_textures[g_pc.prevNormalRoughTexIdx].Load(int3(prevPx, 0));
    if (abs(prevNMask.b - roughness) >= 0.15f || dot(DecodeOctSnorm(prevNMask.xy * 2.0f - 1.0f), n) <= 0.90f)
    {
        return false;
    }

    // Load the exact sample whose geometry was validated to avoid blending across a disocclusion.
    history = g_textures[g_pc.prevHistoryTexIdx].Load(int3(prevPx, 0));
    moments = g_textures[g_pc.prevMomentsTexIdx].Load(int3(prevPx, 0));
    return all(isfinite(history)) && all(isfinite(moments)) && history.a > 1e-3f;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint2 px = id.xy;
    if (px.x >= g_pc.traceExtent.x || px.y >= g_pc.traceExtent.y)
    {
        return;
    }

    bool halfRes = (g_pc.flags & 2u) != 0u;
    uint2 srcPx = halfRes ? min(px * 2u, g_pc.fullExtent - 1u) : px;

    float4 nMask = g_textures[g_pc.normalMaskTexIdx].Load(int3(srcPx, 0));
    float roughness = saturate(nMask.b);
    if (nMask.w <= 1e-3f || roughness > 0.75f)
    {
        // Write only 2-byte R16F sentinel on skipped pixels.
        g_rwTex2DFloat[g_pc.outPrevDepthRwSlot][px] = 0.0f;
        return;
    }

    float rawD = g_textures[g_pc.depthTexIdx].Load(int3(srcPx, 0)).r;
    if (rawD >= 0.99999f)
    {
        g_rwTex2DFloat[g_pc.outPrevDepthRwSlot][px] = 0.0f;
        return;
    }

    // A zero linear depth marks pixels that have no normal, radiance or moments written in this frame.
    float linCurr = min(LinearizeDepthDenoise(rawD, g_pc.zNear, g_pc.zFar), 65000.0f);
    g_rwTex2DFloat[g_pc.outPrevDepthRwSlot][px] = linCurr;
    g_rwTex2D[g_pc.outPrevNormalRoughRwSlot][px] = float4(saturate(nMask.xy * 0.5f + 0.5f), roughness, 0.0f);

    float4 rawRefl = g_textures[g_pc.rawReflTexIdx].Load(int3(px, 0));
    float hitT = g_textures[g_pc.hitDistTexIdx].Load(int3(px, 0)).r;
    float3 rawRgb = all(isfinite(rawRefl.rgb)) ? max(rawRefl.rgb, 0.0f) : 0.0f;
    float rawConfidence = isfinite(rawRefl.a) ? saturate(rawRefl.a) : 0.0f;
    hitT = isfinite(hitT) ? max(hitT, 0.0f) : 0.0f;
    // RayGen compresses radiance peaks below 4.5. Keep the squared moment representable in FP16.
    float luma = min(dot(rawRgb, float3(0.2126f, 0.7152f, 0.0722f)), 255.0f);
    float lumaSquared = luma * luma;

    float4 prevHist;
    float4 prevMoments;
    bool historyValid = false;
    // A rejected geometric footprint has zero hit distance. Keep its cubemap
    // fallback instead of reviving radiance from a previously valid surface.
    if ((g_pc.flags & 1u) == 0u && roughness >= 0.04f && hitT > 0.0f)
    {
        float3 n = DecodeOctSnorm(nMask.xy);
        if ((g_frame.shadowAndVolMeta.w & SLW_FRAME_META_STATIC_CAM) != 0u)
        {
            historyValid = LoadHistory(int2(px), linCurr, n, roughness, prevHist, prevMoments);
        }
        else
        {
            float2 uv = (float2(srcPx) + 0.5f) / float2(g_pc.fullExtent);
            float3 worldPos = ReconstructWorldPosDenoise(uv, rawD);
            float4 prevSurface = mul(g_frame.prevViewProj, float4(worldPos, 1.0f));
            int2 prevPx;
            if (roughness < 0.35f)
            {
                // Mirror the estimated hit point across the local reflector plane. This virtual image lies
                // along the current camera ray, so it projects back to the source pixel with a fixed camera.
                float3 v = normalize(worldPos - g_frame.camPosAndTime.xyz);
                float3 virtualPos = worldPos + v * max(hitT, 1.0f);
                float4 prevVirtual = mul(g_frame.prevViewProj, float4(virtualPos, 1.0f));
                if (ProjectToPrevPixel(prevVirtual, halfRes, prevPx))
                {
                    historyValid = LoadHistory(prevPx, prevSurface.w, n, roughness, prevHist, prevMoments);
                }
            }
            if (!historyValid && ProjectToPrevPixel(prevSurface, halfRes, prevPx))
            {
                // Perspective clip w is the surface depth in the previous camera's coordinate system.
                historyValid = LoadHistory(prevPx, prevSurface.w, n, roughness, prevHist, prevMoments);
            }
        }
    }

    if (!historyValid)
    {
        g_rwTex2D[g_pc.outHistoryRwSlot][px] = float4(rawRgb, rawConfidence);
        g_rwTex2D[g_pc.outMomentsRwSlot][px] = float4(luma, lumaSquared, 1.0f, hitT);
        return;
    }

    // 3x3 neighborhood mean & standard deviation in YCoCg space (valid reflective neighbors only).
    int2 traceMax = int2(g_pc.traceExtent) - 1;
    float3 center = RgbToYCoCg(rawRgb);
    float3 m1 = center;
    float3 m2 = center * center;
    float weightSum = 1.0f;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0) continue;

            int2 nbPx = clamp(int2(px) + int2(dx, dy), int2(0, 0), traceMax);
            float4 nbRefl = g_textures[g_pc.rawReflTexIdx].Load(int3(nbPx, 0));
            // The ray dispatch sets confidence to zero for sky and non-reflective surfaces.
            if (!(nbRefl.a > 1e-3f) || !all(isfinite(nbRefl.rgb))) continue;

            float3 ycc = RgbToYCoCg(max(nbRefl.rgb, 0.0f));
            m1 += ycc;
            m2 += ycc * ycc;
            weightSum += 1.0f;
        }
    }

    float invW = rcp(weightSum);
    float3 mean = m1 * invW;
    float3 variance = max(m2 * invW - mean * mean, float3(0.0f, 0.0f, 0.0f));
    float3 sigma = sqrt(variance);

    bool isStaticCam = (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_STATIC_CAM) != 0u;
    float maxHistory = isStaticCam ? 32.0f : 20.0f;
    float historyLen = min(clamp(prevMoments.z, 0.0f, maxHistory) + 1.0f, maxHistory);
    float baseAlpha = max(rcp(historyLen), rcp(maxHistory));

    // Combine temporal variance from accumulated moments with the 3x3 spatial spread so
    // high-variance 1-spp GGX lobes are not violently clamped by a small noisy neighborhood,
    // while low-variance surfaces still reject ghosting on genuine lighting/object changes.
    float prevVar = max(prevMoments.y - prevMoments.x * prevMoments.x, 0.0f);
    float prevSigma = sqrt(prevVar);
    float3 prevRgb = max(prevHist.rgb, 0.0f);
    float3 clampedHistRgb = prevRgb;
    float alpha = baseAlpha;
    if (weightSum >= 4.0f)
    {
        float3 histYcc = RgbToYCoCg(prevRgb);
        float3 effectiveSigma = max(sigma, float3(prevSigma, prevSigma * 0.5f, prevSigma * 0.5f));
        float kClamp = lerp(2.5f, 4.5f, saturate(roughness * 2.0f));
        float3 minYcc = mean - kClamp * effectiveSigma;
        float3 maxYcc = mean + kClamp * effectiveSigma;
        float3 clampedYcc = clamp(histYcc, minYcc, maxYcc);
        float clampWeight = saturate((weightSum - 3.0f) / 3.0f);
        clampedHistRgb = lerp(prevRgb, YCoCgToRgb(clampedYcc), clampWeight);

        float clampMag = length(clampedYcc - histYcc) / max(length(effectiveSigma) + 0.1f, 1e-3f);
        alpha = lerp(baseAlpha, max(baseAlpha, 0.20f), saturate((clampMag - 0.5f) * 0.25f) * clampWeight);
    }

    float3 outRgb = lerp(clampedHistRgb, rawRgb, alpha);
    float outConf = lerp(saturate(prevHist.a), rawConfidence, alpha);
    float outM1 = lerp(max(prevMoments.x, 0.0f), luma, alpha);
    float outM2 = lerp(max(prevMoments.y, 0.0f), lumaSquared, alpha);
    float outHitT = lerp(max(prevMoments.w, 0.0f), hitT, alpha);

    g_rwTex2D[g_pc.outHistoryRwSlot][px] = float4(outRgb, outConf);
    g_rwTex2D[g_pc.outMomentsRwSlot][px] = float4(outM1, outM2, historyLen, outHitT);
}
