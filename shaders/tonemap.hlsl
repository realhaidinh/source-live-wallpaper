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

// Source-faithful neutral-toe HDR highlight rolloff:
// Preserves exact 1:1 linear values below kShoulderStart (so authored Source fog colors,
// dark cave shadows, and lightmap hues match HL2/EP2 without ACES shadow toe crushing),
// then smoothly compresses HDR highlights asymptotically toward 1.0 with natural core desaturation.
float3 SourceNeutralTonemap(float3 x)
{
    x = max(x, 0.0f);
    const float start = 0.65f;
    const float peak = max(x.r, max(x.g, x.b));
    if (peak <= start)
    {
        return x;
    }
    const float d = 1.0f - start;
    const float newPeak = start + d * (peak - start) / ((peak - start) + d);
    float3 compressed = x * (newPeak / peak);
    float desat = saturate((peak - 1.0f) / (peak + 2.5f));
    return lerp(compressed, float3(newPeak, newPeak, newPeak), desat * 0.65f);
}

// Trilinear lookup in a 2D-unwrapped 3D LUT strip of size (lutSize * lutSize) x lutSize.
float3 SampleColorLut(float3 srgbCol, uint texIdx, float lutSize)
{
    float3 c = saturate(srgbCol);
    float maxSlice = lutSize - 1.0f;
    float blue = c.b * maxSlice;
    float b0 = floor(blue);
    float b1 = min(b0 + 1.0f, maxSlice);
    float bf = blue - b0;

    float invW = 1.0f / (lutSize * lutSize);
    float invH = 1.0f / lutSize;
    float u0 = (b0 * lutSize + c.r * maxSlice + 0.5f) * invW;
    float u1 = (b1 * lutSize + c.r * maxSlice + 0.5f) * invW;
    float v = (c.g * maxSlice + 0.5f) * invH;

    float3 s0 = g_textures[texIdx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], float2(u0, v), 0.0f).rgb;
    float3 s1 = g_textures[texIdx].SampleLevel(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], float2(u1, v), 0.0f).rgb;
    return lerp(s0, s1, bf);
}

float3 LinearToSrgbExact(float3 c)
{
    c = saturate(c);
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, 0.0f), 1.0f / 2.4f) - 0.055f;
    return select(c <= 0.0031308f, lo, hi);
}

float3 SrgbToLinearExact(float3 c)
{
    c = saturate(c);
    float3 lo = c / 12.92f;
    float3 hi = pow(max((c + 0.055f) / 1.055f, 0.0f), 2.4f);
    return select(c <= 0.04045f, lo, hi);
}

static const uint SLW_TONEMAP_FLAG_CONTACT_SHADOW = 1u << 3u;
static const uint SLW_TONEMAP_FLAG_FROXEL_VOL     = 1u << 4u;
static const uint SLW_TONEMAP_FLAG_LINEAR_DEPTH   = 1u << 5u;

float ToneIgn(float2 p)
{
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

float ToneLinearizeDepth(float ndcZ, float zNear, float zFar)
{
    return (zNear * zFar) / max(zFar - ndcZ * (zFar - zNear), 1e-4f);
}

float ToneLoadLinearDepth(int2 px, bool isLinearTex, float worldMaxDepth, float invWorldMax, float zNear, float zFar)
{
    if (isLinearTex)
    {
        return g_textures[g_pc.depthTexIndex].Load(int3(px, 0)).r;
    }
#ifndef SLW_WATER_DEPTH_1X
    float rawD = g_depthMsaa.Load(px, 0);
#else
    float rawD = (g_pc.depthTexIndex != 0u)
        ? g_textures[g_pc.depthTexIndex].Load(int3(px, 0)).r
        : 1.0f;
#endif
    return (rawD >= worldMaxDepth - 1e-4f)
        ? zFar
        : ToneLinearizeDepth(saturate(rawD * invWorldMax), zNear, zFar);
}

float EvalFusedContactShadow(int2 px, float2 uv, float2 vpSize, int2 maxPx, float viewDepth,
                             bool isLinearTex, float worldMaxDepth, float invWorldMax, float zNear, float zFar)
{
    bool skip = (g_frame.sunDirAndIntensity.w <= 1e-4f) || (viewDepth >= 2560.0f);
    if (WaveActiveAllTrue(skip)) return 0.0f;
    if (skip) return 0.0f;

    float distFade = 1.0f - smoothstep(1024.0f, 2560.0f, viewDepth);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);

    // Direct clipStart reconstruction from (ndc, viewDepth) under perspectiveRH_ZO (eliminates 3 mat4 multiplies/px):
    // clip.z = worldNdcZ * viewDepth = (viewDepth - zNear) * (zFar / (zFar - zNear))
    float clipZ = (viewDepth - zNear) * (zFar / max(zFar - zNear, 1e-4f));
    float4 clipStart = float4(ndc.x * viewDepth, ndc.y * viewDepth, clipZ, viewDepth);
    float4 clipDelta = g_pc.sunClipDelta;

    static const int kSteps = 12;
    const float maxDist = 56.0f;
    const float thickness = 14.0f;
    const float strength = 0.45f;
    const float invSteps = 1.0f / float(kSteps);
    float startFrac = (6.0f + ToneIgn(float2(px)) * (maxDist * invSteps) * 0.5f) / maxDist;
    float bias = max(2.0f, viewDepth * 0.005f);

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
        float sceneLinear = ToneLoadLinearDepth(rPx, isLinearTex, worldMaxDepth, invWorldMax, zNear, zFar);
        if (sceneLinear >= zFar - 0.5f) continue;

        float depthDiff = clip.w - sceneLinear;
        if (depthDiff > bias && depthDiff < thickness)
        {
            float hitFade = 1.0f - fracStep;
            occlusion = max(occlusion, hitFade * hitFade);
            break;
        }
    }
    return saturate(occlusion * strength * distFade);
}

float4 PSMain(VSOutput input) : SV_Target0
{
    float3 hdr;
    float expMult = g_pc.exposure;
    if (g_pc.mode == 0u || g_pc.mode == 2u)
    {
        if ((g_pc.flags & SLW_TONEMAP_FLAG_SUPERSAMPLE) != 0u)
        {
            float2 d = g_pc.invSrcSize * 0.5f;
            float3 s0 = g_textures[g_pc.hdrTextureIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv + float2(-d.x, -d.y)).rgb;
            float3 s1 = g_textures[g_pc.hdrTextureIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv + float2( d.x, -d.y)).rgb;
            float3 s2 = g_textures[g_pc.hdrTextureIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv + float2(-d.x,  d.y)).rgb;
            float3 s3 = g_textures[g_pc.hdrTextureIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv + float2( d.x,  d.y)).rgb;
            hdr = (s0 + s1 + s2 + s3) * 0.25f;
        }
        else
        {
            hdr = g_textures[g_pc.hdrTextureIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv).rgb;
        }
        if (g_pc.mode == 2u)
        {
            expMult *= clamp(g_exposure[0], 0.05f, 16.0f);
        }
    }
    else
    {
        hdr = float3(input.uv.x, input.uv.y, 0.25f);
    }

    // Fused full-resolution contact shadows + froxel volumetric composite directly from scene depth
    // (100% native resolution, 32-bit depth precision, zero intermediate depth/shadow textures or extra HDR passes).
    bool wantContact = ((g_pc.flags & SLW_TONEMAP_FLAG_CONTACT_SHADOW) != 0u);
    bool wantFroxel = ((g_pc.flags & SLW_TONEMAP_FLAG_FROXEL_VOL) != 0u);
    if (wantContact || wantFroxel)
    {
        float2 vpSize = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
        int2 maxPx = int2(vpSize) - int2(1, 1);
        int2 px = clamp(int2(input.uv * vpSize), int2(0, 0), maxPx);

        float worldMaxDepth = (g_frame.worldZRange.z > 0.01f) ? g_frame.worldZRange.z : 1.0f;
        float invWorldMax = 1.0f / max(worldMaxDepth, 1e-3f);
        float zNear = max(g_frame.clusterZParams.x, 1.0f);
        float zFarFull = max(g_frame.clusterZParams.y, zNear + 1.0f);
        bool isLinearTex = ((g_pc.flags & SLW_TONEMAP_FLAG_LINEAR_DEPTH) != 0u) && (g_pc.depthTexIndex != 0u);

        float viewDepth = ToneLoadLinearDepth(px, isLinearTex, worldMaxDepth, invWorldMax, zNear, zFarFull);
        bool isSkyOrSky3D = (viewDepth >= zFarFull - 0.5f);

        if (wantContact && !isSkyOrSky3D)
        {
            float csDarken = EvalFusedContactShadow(px, input.uv, vpSize, maxPx, viewDepth,
                                                    isLinearTex, worldMaxDepth, invWorldMax, zNear, zFarFull);
            hdr *= (1.0f - csDarken);
        }

        if (wantFroxel)
        {
            float maxDist = max(g_frame.volumetricParams.z, 128.0f);
            float zFarVol = min(zFarFull, maxDist);
            float zNorm = isSkyOrSky3D ? 1.0f : SlwFroxelDepthToSlice(viewDepth, zNear, zFarVol);

            float4 vol = g_froxelIntegratedSampled.SampleLevel(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], float3(input.uv, zNorm), 0.0f);
            float skyScale = isSkyOrSky3D ? 0.25f : 1.0f;
            float3 inScatter = min(max(vol.rgb, 0.0f) * skyScale, float3(2.0f, 2.0f, 2.0f));
            float transmittance = lerp(1.0f, saturate(vol.a), skyScale);
            hdr = max(hdr, 0.0f) * transmittance + inScatter;
        }
    }

    float3 exposed = max(hdr, 0.0f) * expMult;
    if ((g_pc.flags & SLW_TONEMAP_FLAG_BLOOM) != 0u && g_pc.bloomStrength > 0.0f)
    {
        float3 bloom = max(g_textures[g_pc.bloomTextureIndex].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv).rgb, 0.0f);
        exposed += bloom * g_pc.bloomStrength;
    }

    // Swapchain format is B8G8R8A8_SRGB so hardware applies linear->sRGB encoding on write.
    float3 mapped = SourceNeutralTonemap(exposed);

    // Optional 3D LUT color grading (applied in sRGB domain to match .cube and Source color_correction LUTs).
    if (g_pc.lutSize >= 2.0f && g_pc.lutStrength > 1e-4f)
    {
        float3 srgb = LinearToSrgbExact(mapped);
        float3 graded = SampleColorLut(srgb, g_pc.lutTextureIndex, g_pc.lutSize);
        mapped = lerp(mapped, SrgbToLinearExact(graded), saturate(g_pc.lutStrength));
    }

    // Subtle optional radial vignette.
    if (g_pc.vignetteStrength > 1e-4f)
    {
        float2 d = input.uv - float2(0.5f, 0.5f);
        float vig = saturate(1.0f - dot(d, d) * g_pc.vignetteStrength * 2.2f);
        mapped *= vig;
    }

    float outAlpha = 1.0f;
    if ((g_pc.flags & SLW_TONEMAP_FLAG_WRITE_LUMA) != 0u)
    {
        float3 approxSrgb = sqrt(saturate(mapped));
        outAlpha = dot(approxSrgb, float3(0.299f, 0.587f, 0.114f));
    }
    return float4(mapped, outAlpha);
}
