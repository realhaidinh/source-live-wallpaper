#include "common/types.hlsli"

[[vk::push_constant]]
ContactShadowPushConstants g_pc;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

float InterleavedGradientNoise(float2 p)
{
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

float LinearizeDepth(float ndcZ, float zNear, float zFar)
{
    return (zNear * zFar) / max(zFar - ndcZ * (zFar - zNear), 1e-4f);
}

float LoadSceneDepthRaw(int2 px, float2 uv, uint depthTexIdx)
{
#ifndef SLW_WATER_DEPTH_1X
    return g_depthMsaa.Load(px, 0);
#else
    if (depthTexIdx != 0u)
    {
        return g_textures[depthTexIdx].SampleLevel(g_samplers[SLW_SAMPLER_POINT_CLAMP], uv, 0.0f).r;
    }
    return 1.0f;
#endif
}

// Screen-space short-range sun contact shadow raymarch.
// Outputs (0, 0, 0, darkenAlpha) using BlendMode::AlphaBlend onto the resolved 1x HDR buffer:
//   dst = dst * (1 - darkenAlpha)
float4 PSMain(VSOutput input) : SV_Target0
{
    float sunIntensity = g_frame.sunDirAndIntensity.w;
    if (sunIntensity <= 1e-4f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float maxDist = max(g_pc.params.x, 8.0f);
    float thickness = max(g_pc.params.y, 1.0f);
    float strength = saturate(g_pc.params.z);
    uint depthTexIdx = asuint(g_pc.params.w);

    float2 vpSize = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
    int2 maxPx = int2(vpSize) - int2(1, 1);
    int2 px = clamp(int2(input.position.xy), int2(0, 0), maxPx);

    float worldMaxDepth = (g_frame.worldZRange.z > 0.01f) ? g_frame.worldZRange.z : 1.0f;
    float rawDepth = LoadSceneDepthRaw(px, input.uv, depthTexIdx);
    if (rawDepth >= worldMaxDepth - 1e-4f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float zNear = max(g_frame.clusterZParams.x, 1.0f);
    float zFar = max(g_frame.clusterZParams.y, zNear + 1.0f);
    float worldNdcZ = saturate(rawDepth / max(worldMaxDepth, 1e-3f));
    float viewDepth = LinearizeDepth(worldNdcZ, zNear, zFar);

    // Distance fade so distant geometry keeps crisp atmospheric contrast.
    float distFade = 1.0f - smoothstep(1024.0f, 2560.0f, viewDepth);
    if (distFade <= 1e-3f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float2 ndc = float2(input.uv.x * 2.0f - 1.0f, 1.0f - input.uv.y * 2.0f);
    float4 wpH = mul(g_frame.invViewProj, float4(ndc, worldNdcZ, 1.0f));
    if (abs(wpH.w) <= 1e-5f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float3 worldPos = wpH.xyz / wpH.w;
    float3 sunDir = normalize(g_frame.sunDirAndIntensity.xyz);

    static const int kSteps = 12;
    float invSteps = 1.0f / float(kSteps);
    float jitter = InterleavedGradientNoise(float2(px));
    float startFrac = (6.0f + jitter * (maxDist * invSteps) * 0.5f) / maxDist;
    float bias = max(2.0f, viewDepth * 0.005f);

    // Project start and end of ray ONCE into clip space, then step linearly in clip space
    // (eliminates 12 float4x4 matrix multiplies per pixel).
    float4 clipStart = mul(g_pc.viewProj, float4(worldPos, 1.0f));
    float4 clipEnd   = mul(g_pc.viewProj, float4(worldPos + sunDir * maxDist, 1.0f));
    float4 clipDelta = clipEnd - clipStart;
    float invWorldMax = 1.0f / max(worldMaxDepth, 1e-3f);

    float occlusion = 0.0f;
    [unroll]
    for (int i = 0; i < kSteps; ++i)
    {
        float fracStep = startFrac + float(i) * invSteps;
        if (fracStep > 1.0f) break;

        float4 clip = clipStart + clipDelta * fracStep;
        if (clip.w <= 1e-3f) continue;

        float invW = 1.0f / clip.w;
        float3 rNdc = clip.xyz * invW;
        if (rNdc.x < -1.0f || rNdc.x > 1.0f || rNdc.y < -1.0f || rNdc.y > 1.0f || rNdc.z < 0.0f || rNdc.z > 1.0f)
        {
            continue;
        }

        float2 rUv = float2(rNdc.x * 0.5f + 0.5f, 0.5f - rNdc.y * 0.5f);
        int2 rPx = clamp(int2(rUv * vpSize), int2(0, 0), maxPx);
        float sampleRaw = LoadSceneDepthRaw(rPx, rUv, depthTexIdx);
        if (sampleRaw >= worldMaxDepth - 1e-4f) continue;

        float sceneLinear = LinearizeDepth(saturate(sampleRaw * invWorldMax), zNear, zFar);
        float rayLinear = LinearizeDepth(saturate(rNdc.z), zNear, zFar);
        float depthDiff = rayLinear - sceneLinear;

        if (depthDiff > bias && depthDiff < thickness)
        {
            float hitFade = 1.0f - fracStep;
            occlusion = max(occlusion, hitFade * hitFade);
            break;
        }
    }

    float darken = saturate(occlusion * strength * distFade);
    return float4(0.0f, 0.0f, 0.0f, darken);
}

// Full-resolution compute contact shadow pass reading 1x R32F linear depth (g_textures[fullDepthIdx]).
// 100% native 1-pixel precision (no half-res downsampling), accelerated by 1x depth cache locality,
// wave-level sky/distance early-out, and linear clip-space endpoint stepping.
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    float2 fullVp = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
    uint fullW = uint(fullVp.x);
    uint fullH = uint(fullVp.y);
    if (id.x >= fullW || id.y >= fullH)
    {
        return;
    }

    float sunIntensity = g_frame.sunDirAndIntensity.w;
    if (sunIntensity <= 1e-4f)
    {
        g_rwTex2DFloat[3][id.xy] = 0.0f;
        return;
    }

    float maxDist = max(g_pc.params.x, 8.0f);
    float thickness = max(g_pc.params.y, 1.0f);
    float strength = saturate(g_pc.params.z);
    uint fullDepthIdx = asuint(g_pc.params.w);

    float zNear = max(g_frame.clusterZParams.x, 1.0f);
    float zFar = max(g_frame.clusterZParams.y, zNear + 1.0f);

    float viewDepth = g_textures[fullDepthIdx].Load(int3(id.xy, 0)).r;
    bool skipPixel = (viewDepth >= 2560.0f) || (viewDepth >= zFar * 0.99f);
    if (WaveActiveAllTrue(skipPixel))
    {
        g_rwTex2DFloat[3][id.xy] = 0.0f;
        return;
    }
    if (skipPixel)
    {
        g_rwTex2DFloat[3][id.xy] = 0.0f;
        return;
    }

    float distFade = 1.0f - smoothstep(1024.0f, 2560.0f, viewDepth);
    float2 uv = (float2(id.xy) + 0.5f) / fullVp;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 farWorldH = mul(g_frame.invViewProj, float4(ndc, 1.0f, 1.0f));
    float3 farWorld = farWorldH.xyz / max(abs(farWorldH.w), 1e-5f);
    float3 camPos = g_frame.camPosAndTime.xyz;
    float3 rayDir = normalize(farWorld - camPos);
    float forwardDot = max(dot(rayDir, normalize(g_frame.camForwardAndDt.xyz)), 0.1f);
    float3 worldPos = camPos + rayDir * (viewDepth / forwardDot);
    float3 sunDir = normalize(g_frame.sunDirAndIntensity.xyz);

    static const int kSteps = 12;
    float invSteps = 1.0f / float(kSteps);
    float jitter = InterleavedGradientNoise(float2(id.xy));
    float startFrac = (6.0f + jitter * (maxDist * invSteps) * 0.5f) / maxDist;
    float bias = max(2.0f, viewDepth * 0.005f);

    float4 clipStart = mul(g_pc.viewProj, float4(worldPos, 1.0f));
    float4 clipEnd   = mul(g_pc.viewProj, float4(worldPos + sunDir * maxDist, 1.0f));
    float4 clipDelta = clipEnd - clipStart;
    int2 maxPx = int2(int(fullW) - 1, int(fullH) - 1);

    float occlusion = 0.0f;
    [unroll]
    for (int i = 0; i < kSteps; ++i)
    {
        float fracStep = startFrac + float(i) * invSteps;
        if (fracStep > 1.0f) break;

        float4 clip = clipStart + clipDelta * fracStep;
        if (clip.w <= 1e-3f) continue;

        float invW = 1.0f / clip.w;
        float3 rNdc = clip.xyz * invW;
        if (rNdc.x < -1.0f || rNdc.x > 1.0f || rNdc.y < -1.0f || rNdc.y > 1.0f || rNdc.z < 0.0f || rNdc.z > 1.0f)
        {
            continue;
        }

        float2 rUv = float2(rNdc.x * 0.5f + 0.5f, 0.5f - rNdc.y * 0.5f);
        int2 rPx = clamp(int2(rUv * fullVp), int2(0, 0), maxPx);
        float sceneLinear = g_textures[fullDepthIdx].Load(int3(rPx, 0)).r;
        if (sceneLinear >= zFar * 0.99f) continue;

        float rayLinear = clip.w;
        float depthDiff = rayLinear - sceneLinear;
        if (depthDiff > bias && depthDiff < thickness)
        {
            float hitFade = 1.0f - fracStep;
            occlusion = max(occlusion, hitFade * hitFade);
            break;
        }
    }

    g_rwTex2DFloat[3][id.xy] = saturate(occlusion * strength * distFade);
}
