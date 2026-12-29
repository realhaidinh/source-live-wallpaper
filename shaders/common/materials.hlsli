#ifndef SLW_COMMON_MATERIALS_HLSLI
#define SLW_COMMON_MATERIALS_HLSLI

#include "common/types.hlsli"

// The fixed blend equation is 2 * src * dst. Halve the input for single modulation.
float4 ModulateOutput(float3 baseRgb, float alpha, uint flags)
{
    float scale = (flags & SLW_MAT_MOD2X) != 0u ? 1.0f : 0.5f;
    return float4(lerp(float3(0.5f, 0.5f, 0.5f), baseRgb * scale, saturate(alpha)), 1.0f);
}

// Wave-scalarized bindless 2D texture sample: skips RDNA3 waterfall loop when all lanes share one texture.
// WaveActiveAllEqual(texIdx) is wave-uniform, preserving exact quad ddx/ddy derivatives.
float4 SampleBindless2D(uint texIdx, uint samplerIdx, float2 uv)
{
    if (WaveActiveAllEqual(texIdx))
    {
        return g_textures[WaveReadLaneFirst(texIdx)].Sample(g_samplers[samplerIdx], uv);
    }
    return g_textures[NonUniformResourceIndex(texIdx)].Sample(g_samplers[samplerIdx], uv);
}

// Wave-scalarized bindless cubemap sample: skips RDNA3 waterfall loop when all lanes share one cubemap.
float4 SampleBindlessCube(uint cubeIdx, uint samplerIdx, float3 dir)
{
    if (WaveActiveAllEqual(cubeIdx))
    {
        return g_cubemaps[WaveReadLaneFirst(cubeIdx)].Sample(g_samplers[samplerIdx], dir);
    }
    return g_cubemaps[NonUniformResourceIndex(cubeIdx)].Sample(g_samplers[samplerIdx], dir);
}

// Source Engine $detail blend modes (0=Mod2x, 1=Additive, 2=AlphaAdditive, 3=BlendFactorFade, 5=SelfIllumAdd)
void ApplyDetailTexture(
    inout float3 baseRgb,
    uint detailTexIdx,
    float2 baseUv,
    float detailScale,
    float blendFactor,
    uint blendMode)
{
    if (detailScale <= 0.0f || blendFactor <= 0.0f)
    {
        return;
    }
    float4 detail = SampleBindless2D(detailTexIdx, SLW_SAMPLER_LINEAR_WRAP_ANISO, baseUv * detailScale);
    float f = saturate(blendFactor);
    if (blendMode == 0u)
    {
        // Mod2x: linear 0.5 is neutral (1.0 multiplier).
        baseRgb *= lerp(float3(1.0f, 1.0f, 1.0f), detail.rgb * 2.0f, f);
    }
    else if (blendMode == 1u)
    {
        baseRgb += detail.rgb * f;
    }
    else if (blendMode == 2u)
    {
        baseRgb += detail.rgb * (detail.a * f);
    }
    else if (blendMode == 3u)
    {
        baseRgb = lerp(baseRgb, detail.rgb, f * detail.a);
    }
    else if (blendMode == 5u)
    {
        baseRgb += detail.rgb * (f * 0.5f);
    }
    else
    {
        baseRgb *= lerp(float3(1.0f, 1.0f, 1.0f), detail.rgb * 2.0f, f);
    }
}

float EvalEnvFresnel(float ndotv, uint packedMinMax, float expVal)
{
    float2 minMax = UnpackHalf2(packedMinMax);
    float f0 = saturate(minMax.x);
    float f1 = saturate(minMax.y);
    float e = clamp(expVal, 0.5f, 12.0f);
    float fres = pow(saturate(1.0f - ndotv), e);
    return lerp(f0, f1, fres);
}

// O(1) box-projected (parallax-corrected) reflection lookup indexed directly by cubemap bindless slot.
// g_frame.postMeta.z is one past the highest populated slot in this scene.
float3 ParallaxCorrectDir(float3 reflDir, float3 worldPos, uint cubeIdx)
{
    if (cubeIdx >= g_frame.postMeta.z)
    {
        return reflDir;
    }
    CubemapProbeData probe = g_cubemapProbes[cubeIdx];
    if (asuint(probe.originAndTexIdx.w) != cubeIdx)
    {
        return reflDir;
    }
    float3 bMin = probe.boxMin.xyz;
    float3 bMax = probe.boxMax.xyz;
    // Continue from the nearest point on the proxy outside the room, fading
    // across a bounded margin instead of snapping at a wall or doorway.
    float3 start = clamp(worldPos, bMin, bMax);
    float3 margin = clamp((bMax - bMin) * 0.125f, 16.0f, 192.0f);
    float3 outside = (worldPos - start) / margin;
    float distanceSq = dot(outside, outside);
    if (distanceSq >= 1.0f) return reflDir;
    float3 safeDir = float3(
        abs(reflDir.x) > 1e-4f ? reflDir.x : (reflDir.x >= 0.0f ? 1e-4f : -1e-4f),
        abs(reflDir.y) > 1e-4f ? reflDir.y : (reflDir.y >= 0.0f ? 1e-4f : -1e-4f),
        abs(reflDir.z) > 1e-4f ? reflDir.z : (reflDir.z >= 0.0f ? 1e-4f : -1e-4f));
    float3 tMax = (bMax - start) / safeDir;
    float3 tMin = (bMin - start) / safeDir;
    float3 tLargest = select(abs(reflDir) < 1e-6f, 1e20f.xxx, max(tMax, tMin));
    float tHit = min(min(tLargest.x, tLargest.y), tLargest.z);
    float3 corr = start + reflDir * max(tHit, 0.0f) - probe.originAndTexIdx.xyz;
    float lenSq = dot(corr, corr);
    if (lenSq < 1e-8f) return reflDir;
    corr *= rsqrt(lenSq);
    if (distanceSq == 0.0f) return corr;
    float3 blended = lerp(corr, reflDir, smoothstep(0.0f, 1.0f, sqrt(distanceSq)));
    float normSq = dot(blended, blended);
    return normSq > 1e-8f ? blended * rsqrt(normSq) : reflDir;
}

float3 SampleCubemapBlended(float3 worldPos, float3 reflDir, uint cubeIdx1, uint packedCube2AndBlend)
{
    float3 d1 = ParallaxCorrectDir(reflDir, worldPos, cubeIdx1);
    float3 c1 = SampleBindlessCube(cubeIdx1, SLW_SAMPLER_LINEAR_CLAMP, d1).rgb;

    uint cubeIdx2 = packedCube2AndBlend & 0xFFFFu;
    float blend = f16tof32((packedCube2AndBlend >> 16u) & 0xFFFFu);
    if (cubeIdx2 != 0xFFFFu && blend > 1e-3f)
    {
        float3 d2 = ParallaxCorrectDir(reflDir, worldPos, cubeIdx2);
        float3 c2 = SampleBindlessCube(cubeIdx2, SLW_SAMPLER_LINEAR_CLAMP, d2).rgb;
        return lerp(c1, c2, saturate(blend));
    }
    return c1;
}

float3 SampleScreenRefract(float2 fragPosXY, float3 viewDir, float3 worldNormal, float3 tint, float amount)
{
    uint refractIdx = g_frame.postMeta.x;
    if (refractIdx == 0xFFFFFFFFu)
    {
        return tint * 0.1f;
    }
    float3 N = (dot(viewDir, worldNormal) > 0.0f) ? -worldNormal : worldNormal;
    float3 refractVec = refract(viewDir, N, 0.85f);
    float rLenSq = dot(refractVec, refractVec);
    float2 offset = (rLenSq > 1e-4f)
        ? ((refractVec.xy - viewDir.xy) * clamp(amount, 0.0f, 1.0f) * 0.12f)
        : float2(0.0f, 0.0f);
    float2 screenSz = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
    float2 screenUv = fragPosXY / screenSz;
    float2 uv = clamp(screenUv + offset, float2(0.002f, 0.002f), float2(0.998f, 0.998f));
    return g_textures[refractIdx].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], uv).rgb * tint;
}

float4 LoadRtReflectionMask(float2 fragPosXY, uint normTexIdx)
{
    if (normTexIdx == 0xFFFFFFFFu) return 0.0f;
    int2 fullMax = max(int2(g_frame.viewportAndSkyScale.xy) - 1, int2(0, 0));
    int2 px = clamp(int2(fragPosXY), int2(0, 0), fullMax);
    return g_textures[normTexIdx].Load(int3(px, 0));
}

// Samples traced RT reflections directly or uses depth, normal, and roughness to upsample opaque reflections.
float4 SampleRtReflection(float2 fragPosXY, float fragRawDepth, float3 shadingNormal,
                          uint rtTexIdx, uint depthTexIdx, uint normTexIdx, bool halfRes,
                          float4 centerMask = float4(0.0f, 0.0f, 0.0f, 0.0f))
{
    if (rtTexIdx == 0xFFFFFFFFu)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    int2 rtMax = max(int2(g_frame.rtExtraMeta.zw) - int2(1, 1), int2(0, 0));
    if (!halfRes)
    {
        int2 px = clamp(int2(fragPosXY), int2(0, 0), rtMax);
        // Opaque denoised radiance is written only where the ray dispatch can trace.
        if (normTexIdx != 0xFFFFFFFFu &&
            (centerMask.w <= 1e-3f || centerMask.b > 0.75f ||
             g_textures[depthTexIdx].Load(int3(px, 0)).r >= 0.99999f))
        {
            return 0.0f;
        }
        return g_textures[rtTexIdx].Load(int3(px, 0));
    }

    // Half-res bilateral 4-tap upsample rejecting depth/normal discontinuities (prevents silhouette/shoreline halos).
    float2 fullSize = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
    float2 halfScale = float2(g_frame.rtExtraMeta.zw) / fullSize;
    // The opaque prepass traces at even full-resolution pixels, including when an extent is odd.
    float2 halfCoord = (normTexIdx != 0xFFFFFFFFu) ? (fragPosXY - 0.5f) * 0.5f : fragPosXY * halfScale - 0.5f;
    int2 basePx = int2(floor(halfCoord));
    float2 f = saturate(halfCoord - float2(basePx));
    int2 fullMax = max(int2(fullSize) - int2(1, 1), int2(0, 0));

    float zNear = g_frame.worldZRange.x;
    float zFar = g_frame.worldZRange.y;
    float worldMaxDepth = max(g_frame.worldZRange.z, 1e-3f);
    float fragNdcZ = saturate(fragRawDepth / worldMaxDepth);
    float linFrag = (zNear * zFar) / max(zFar - fragNdcZ * (zFar - zNear), 1e-4f);
    float invDepthSigma = rcp(max(linFrag * 0.05f, 4.0f));

    float3 sumCol = float3(0.0f, 0.0f, 0.0f);
    float sumA = 0.0f;
    float sumW = 0.0f;
    [unroll]
    for (int dy = 0; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx)
        {
            int2 p = clamp(basePx + int2(dx, dy), int2(0, 0), rtMax);
            float bw = ((dx == 0) ? (1.0f - f.x) : f.x) * ((dy == 0) ? (1.0f - f.y) : f.y);
            float w = max(bw, 1e-3f);
            if (depthTexIdx != 0xFFFFFFFFu)
            {
                int2 dp = (normTexIdx != 0xFFFFFFFFu) ? clamp(p * 2, int2(0, 0), fullMax) : p;
                float tapD = g_textures[depthTexIdx].Load(int3(dp, 0)).r;
                if (tapD >= 0.99999f) continue;
                float linTap = (zNear * zFar) / max(zFar - tapD * (zFar - zNear), 1e-4f);
                w *= exp(-abs(linTap - linFrag) * invDepthSigma);
            }
            if (normTexIdx != 0xFFFFFFFFu)
            {
                int2 np = clamp(p * 2, int2(0, 0), fullMax);
                float4 tapN = g_textures[normTexIdx].Load(int3(np, 0));
                if (tapN.w <= 1e-3f || tapN.b > 0.75f) continue;
                float3 tapNormal = DecodeOctSnorm(tapN.xy);
                float nd = saturate(dot(shadingNormal, tapNormal));
                w *= nd * nd;
                w *= exp(-abs(tapN.b - centerMask.b) * 12.0f);
            }
            float4 s = g_textures[rtTexIdx].Load(int3(p, 0));
            // Water has binary validity. Opaque rays can be valid with zero confidence.
            if (normTexIdx == 0xFFFFFFFFu && s.a <= 1e-3f) continue;
            // Filter premultiplied radiance so rejected rays cannot tint their neighbors.
            sumCol += s.rgb * (s.a * w);
            sumA += s.a * w;
            sumW += w;
        }
    }
    if (sumW <= 1e-4f || sumA <= 1e-3f * sumW)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return float4(sumCol / sumA, saturate(sumA / sumW));
}

#endif
