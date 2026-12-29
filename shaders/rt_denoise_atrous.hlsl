#define SLW_WATER_DEPTH_1X 1
#include "common/types.hlsli"

[[vk::push_constant]]
RtDenoisePushConstants g_pc;

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint2 px = id.xy;
    if (px.x >= g_pc.traceExtent.x || px.y >= g_pc.traceExtent.y)
    {
        return;
    }

    // A zero depth marks pixels the ray dispatch skipped. Their radiance and normals are unwritten.
    float linCurr = g_textures[g_pc.depthTexIdx].Load(int3(px, 0)).r;
    if (linCurr <= 0.0f) return;

    float4 nMask = g_textures[g_pc.normalMaskTexIdx].Load(int3(px, 0));
    float4 c = g_textures[g_pc.rawReflTexIdx].Load(int3(px, 0));
    float roughness = nMask.b;
    if (roughness < 0.04f)
    {
        g_rwTex2D[g_pc.outHistoryRwSlot][px] = c;
        return;
    }

    float4 moments = g_textures[g_pc.prevMomentsTexIdx].Load(int3(px, 0));
    float hitT = max(moments.w, 0.0f);

    // Contact hardening: keep near-contact reflections crisp while distant/rough reflections soften smoothly.
    float contactFactor = saturate(roughness * 1.5f) * saturate(hitT / max(linCurr * 0.25f, 16.0f));
    if (contactFactor <= 1e-3f)
    {
        g_rwTex2D[g_pc.outHistoryRwSlot][px] = c;
        return;
    }

    float3 n0 = DecodeOctSnorm(nMask.xy);
    float l0 = dot(max(c.rgb, 0.0f), float3(0.2126f, 0.7152f, 0.0722f));

    // Luminance variance from temporal moments, boosted slightly during early convergence (historyLen < 4).
    float var = max(moments.y - moments.x * moments.x, 0.0f);
    float histLen = max(moments.z, 1.0f);
    // One sample has zero measured variance. Widen the luminance gate while the moments settle.
    float earlySigma = saturate((4.0f - histLen) / 3.0f) * (0.5f * max(l0, 0.25f));
    float phiL = sqrt(var) * 2.5f + 0.05f + earlySigma;
    float invDepthSigma = rcp(max(linCurr * 0.05f, 4.0f));

    // 3x3 A-Trous kernel: outer product of {1/4, 1/2, 1/4} yields weights {1/4, 1/8, 1/16}.
    static const float kKernel1D[3] = { 0.25f, 0.5f, 0.25f };
    int step = int(max(g_pc.stepSize, 1u));
    int2 traceExtentI = int2(g_pc.traceExtent);

    float3 sumCol = float3(0.0f, 0.0f, 0.0f);
    float sumA = 0.0f;
    float sumW = 0.0f;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        float wy = kKernel1D[dy + 1];
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            float kw = kKernel1D[dx + 1] * wy;
            if (dx == 0 && dy == 0)
            {
                sumCol += c.rgb * (c.a * kw);
                sumA += c.a * kw;
                sumW += kw;
                continue;
            }

            int2 q = int2(px) + int2(dx, dy) * step;
            if (q.x < 0 || q.y < 0 || q.x >= traceExtentI.x || q.y >= traceExtentI.y)
            {
                continue;
            }

            float lin1 = g_textures[g_pc.depthTexIdx].Load(int3(q, 0)).r;
            if (lin1 <= 0.0f) continue;

            float4 nMask1 = g_textures[g_pc.normalMaskTexIdx].Load(int3(q, 0));
            if (nMask1.b < 0.04f) continue;

            float4 s = g_textures[g_pc.rawReflTexIdx].Load(int3(q, 0));
            float l1 = dot(s.rgb, float3(0.2126f, 0.7152f, 0.0722f));

            float nDot = saturate(dot(n0, DecodeOctSnorm(nMask1.xy)));
            float n2 = nDot * nDot;
            float n4 = n2 * n2;
            float n8 = n4 * n4;
            float n16 = n8 * n8;
            float n32 = n16 * n16;
            float exponent = abs(lin1 - linCurr) * invDepthSigma + abs(roughness - nMask1.b) * 16.0f
                           + abs(l0 - l1) / phiL;
            float w = kw * n32 * exp(-exponent);
            sumCol += s.rgb * (s.a * w);
            sumA += s.a * w;
            sumW += w;
        }
    }

    float invWeight = rcp(max(sumW, 1e-5f));
    float confidence = lerp(c.a, sumA * invWeight, contactFactor);
    float3 weightedRgb = lerp(c.rgb * c.a, sumCol * invWeight, contactFactor);
    g_rwTex2D[g_pc.outHistoryRwSlot][px] = confidence > 1e-5f
        ? float4(weightedRgb / confidence, confidence) : c;
}
