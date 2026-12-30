#define SLW_RT_PIPELINE 1
#define SLW_WATER_DEPTH_1X 1
#include "common/types.hlsli"
#include "common/ddgi.hlsli"

// 96-byte unified push constant block shared across all raygen/hit/miss entry points.
// Contact shadow / reflection RayGens interpret bytes 0..63 as RtTracePushConstants;
// RayGenDdgi and ClosestHitDdgi* interpret bytes 0..95 as DdgiTracePushConstants.
struct RtUnifiedPushConstants
{
    uint4 d0;
    uint4 d1;
    uint4 d2;
    uint4 d3;
    uint4 d4;
    int4  d5;
};

[[vk::push_constant]]
RtUnifiedPushConstants g_pcRaw;

RtTracePushConstants GetTracePc()
{
    RtTracePushConstants pc;
    pc.traceExtent = g_pcRaw.d0.xy;
    pc.fullExtent = g_pcRaw.d0.zw;
    pc.depthTexIdx = g_pcRaw.d1.x;
    pc.normalMaskTexIdx = g_pcRaw.d1.y;
    pc.outRwSlot = g_pcRaw.d1.z;
    pc.tlasSlot = g_pcRaw.d1.w;
    pc.flags = g_pcRaw.d2.x;
    pc.maxReflectDist = asfloat(g_pcRaw.d2.y);
    pc.zNear = asfloat(g_pcRaw.d2.z);
    pc.zFar = asfloat(g_pcRaw.d2.w);
    pc.frameIndex = g_pcRaw.d3.x;
    pc.hitDistRwSlot = g_pcRaw.d3.y;
    pc._pad0 = g_pcRaw.d3.z;
    pc._pad1 = g_pcRaw.d3.w;
    return pc;
}

DdgiTracePushConstants GetDdgiPc()
{
    DdgiTracePushConstants pc;
    pc.rotRow0 = asfloat(g_pcRaw.d0);
    pc.rotRow1 = asfloat(g_pcRaw.d1);
    pc.rotRow2 = asfloat(g_pcRaw.d2);
    pc.rwSlotsAndFlags = g_pcRaw.d3;
    pc.tlasAndFrame = g_pcRaw.d4;
    pc.resetDeltaAndPad = g_pcRaw.d5;
    return pc;
}

struct ReflectPayload
{
    float3 color;
    uint   hit; // 0 = miss, 1 = hit
    float  hitT;
};

struct ShadowPayload
{
    float hitT; // < 0 = miss, >= 0 = hit distance
};

struct DdgiPayload
{
    float3 fullRadiance;
    float  hitT; // positive = front-face hitT, negative = back-face -hitT, maxRayDist = miss
    float3 dynamicRadiance;
    uint   hit;  // 0 = miss, 1 = front-face hit, 2 = back-face hit
};

// -----------------------------------------------------------------------------
// Helpers: vertex/index fetch, skybox sampling, lighting, fog
// -----------------------------------------------------------------------------
uint FetchIndex(uint bufSlot, uint indexPos, bool isU16)
{
    if (isU16)
    {
        uint byteOff = indexPos * 2u;
        uint word = g_rtGeoBuffers[bufSlot].Load(byteOff & ~3u);
        return ((byteOff & 2u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
    }
    return g_rtGeoBuffers[bufSlot].Load(indexPos * 4u);
}

uint3 FetchTriangleIndices(uint bufSlot, RtGeometryMeta geom, uint primIdx)
{
    bool isU16 = (geom.flags & SLW_RT_GEOM_FLAG_INDEX_U16) != 0u;
    uint base = geom.firstIndex + primIdx * 3u;
    uint i0 = FetchIndex(bufSlot, base + 0u, isU16) + geom.vertexOffset;
    uint i1 = FetchIndex(bufSlot, base + 1u, isU16) + geom.vertexOffset;
    uint i2 = FetchIndex(bufSlot, base + 2u, isU16) + geom.vertexOffset;
    return uint3(i0, i1, i2);
}

float2 DecodeUnorm16x2(uint packed)
{
    return float2(float(packed & 0xFFFFu), float(packed >> 16u)) / 65535.0f;
}

float3 DecodeRgb9E5Rt(uint packed)
{
    float r = float(packed & 0x1FFu);
    float g = float((packed >> 9u) & 0x1FFu);
    float b = float((packed >> 18u) & 0x1FFu);
    int e = int((packed >> 27u) & 0x1Fu) - 24;
    return float3(r, g, b) * exp2(float(e));
}

float3 EvalAmbientCubeRt(float3 n, PropLightingEntry entry)
{
    float3 n2 = n * n;
    float3 x = (n.x >= 0.0f) ? entry.ambientCube[0].rgb : entry.ambientCube[1].rgb;
    float3 y = (n.y >= 0.0f) ? entry.ambientCube[2].rgb : entry.ambientCube[3].rgb;
    float3 z = (n.z >= 0.0f) ? entry.ambientCube[4].rgb : entry.ambientCube[5].rgb;
    return n2.x * x + n2.y * y + n2.z * z;
}

float3 EvalLightsRt(float3 worldPos, float3 N, bool includeBaked, bool halfLambert)
{
    float3 accum = float3(0.0f, 0.0f, 0.0f);
    // Directional lights
    uint dirCount = g_frame.lightCountsAndFlags.y;
    uint dirOffset = g_frame.lightCountsAndFlags.z;
    for (uint d = 0u; d < dirCount; ++d)
    {
        GpuLightData L = g_lights[dirOffset + d];
        if ((L.flags & SLW_LIGHT_FLAG_ENABLED) == 0u) continue;
        if (!includeBaked && (L.flags & SLW_LIGHT_FLAG_BAKED_LM) != 0u) continue;
        float ndlRaw = dot(N, L.position);
        float ndl = halfLambert ? pow(saturate(ndlRaw * 0.5f + 0.5f), 2.0f) : saturate(ndlRaw);
        accum += L.color * ndl;
    }

    // Point/spot lights (non-baked are sorted first in [0..w), baked follow in [w..dirOffset))
    uint limit = includeBaked ? min(dirOffset, 128u) : min(g_frame.lightCountsAndFlags.w, 128u);
    for (uint i = 0u; i < limit; ++i)
    {
        GpuLightData L = g_lights[i];
        if ((L.flags & SLW_LIGHT_FLAG_ENABLED) == 0u) continue;
        if (!includeBaked && (L.flags & SLW_LIGHT_FLAG_BAKED_LM) != 0u) continue;
        if (L.type == SLW_LIGHT_DIRECTIONAL) continue;

        float3 toLight = L.position - worldPos;
        float distSq = dot(toLight, toLight);
        float maxR = max(L.radius, 1.0f);
        if (distSq >= maxR * maxR || distSq < 1e-6f) continue;

        float invDist = rsqrt(distSq);
        float dist = distSq * invDist;
        float3 dir = toLight * invDist;
        float ndlRaw = dot(N, dir);
        float ndl = halfLambert ? pow(saturate(ndlRaw * 0.5f + 0.5f), 2.0f) : saturate(ndlRaw);
        if (ndl <= 0.0f) continue;

        float denom = L.constantAttn + L.linearAttn * dist + L.quadraticAttn * distSq;
        float atten = (denom > 1e-4f) ? rcp(denom) : 0.0f;
        float r2 = saturate(distSq / (maxR * maxR));
        float win = saturate(1.0f - r2 * r2);
        atten *= (win * win);

        if (L.type == SLW_LIGHT_SPOT)
        {
            float2 dots = UnpackHalf2(L.packedSpotDots);
            float cosAng = dot(-dir, L.spotDir);
            atten *= SpotConeFactor(L.flags, dots.y, dots.x, cosAng);
        }
        accum += L.color * (ndl * atten);
    }
    return accum;
}

float3 EvalDynamicLightsRt(float3 worldPos, float3 N, bool halfLambert)
{
    return EvalLightsRt(worldPos, N, false, halfLambert);
}

float3 Sample2DSkyboxRt(float3 dir)
{
    float3 d = normalize(dir);
    float3 ad = abs(d);
    uint faceTex = g_frame.skyFaceTex03.x;
    float2 st = float2(0.0f, 0.0f);

    // Matches skybox.hlsl Source Z-up face orientation:
    // 0: bk (+Y) right=+X, up=+Z
    // 1: dn (-Z) right=-Y, up=+X
    // 2: ft (-Y) right=-X, up=+Z
    // 3: lf (-X) right=+Y, up=+Z
    // 4: rt (+X) right=-Y, up=+Z
    // 5: up (+Z) right=-Y, up=-X
    if (ad.y >= ad.x && ad.y >= ad.z)
    {
        if (d.y >= 0.0f)
        {
            faceTex = g_frame.skyFaceTex03.x; // bk
            st = float2(d.x, d.z) / max(ad.y, 1e-5f);
        }
        else
        {
            faceTex = g_frame.skyFaceTex03.z; // ft
            st = float2(-d.x, d.z) / max(ad.y, 1e-5f);
        }
    }
    else if (ad.x >= ad.y && ad.x >= ad.z)
    {
        if (d.x >= 0.0f)
        {
            faceTex = g_frame.skyFaceTex45AndHdr.x; // rt
            st = float2(-d.y, d.z) / max(ad.x, 1e-5f);
        }
        else
        {
            faceTex = g_frame.skyFaceTex03.w; // lf
            st = float2(d.y, d.z) / max(ad.x, 1e-5f);
        }
    }
    else
    {
        if (d.z >= 0.0f)
        {
            faceTex = g_frame.skyFaceTex45AndHdr.y; // up
            st = float2(-d.y, -d.x) / max(ad.z, 1e-5f);
        }
        else
        {
            faceTex = g_frame.skyFaceTex03.y; // dn
            st = float2(-d.y, d.x) / max(ad.z, 1e-5f);
        }
    }

    float2 uv = float2(st.x * 0.5f + 0.5f, 0.5f - st.y * 0.5f);
    float vScale = asfloat(g_frame.skyFaceTex45AndHdr.w);
    // Side faces (bk, ft, lf, rt) use vScale; up/dn stay 1.0
    bool isSide = !(ad.z > ad.x && ad.z > ad.y);
    float2 sampleUv = float2(saturate(uv.x), saturate(uv.y * (isSide ? vScale : 1.0f)));
    float4 tex = g_textures[NonUniformResourceIndex(faceTex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_CLAMP], sampleUv, 0.0f);
    float3 sky = tex.rgb;
    if (g_frame.skyFaceTex45AndHdr.z == 2u)
    {
        sky = pow(max(tex.rgb, 0.0f), 2.2f) * (tex.a * 16.0f);
    }
    return sky;
}

float3 ReconstructWorldPos(float2 uv, float rawDepth)
{
    // Vulkan negative-height viewport: +Y clip maps to v=0 (top), -Y clip maps to v=1 (bottom).
    float4 clip = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, rawDepth, 1.0f);
    float4 wp = mul(g_frame.invViewProj, clip);
    return wp.xyz / max(wp.w, 1e-5f);
}

float LinearizeDepthRt(float ndcDepth, float zNear, float zFar)
{
    return (zNear * zFar) / max(zFar - ndcDepth * (zFar - zNear), 1e-4f);
}

float3 TraceReflectionRayWithDist(float3 origin, float3 reflDir, float viewDepth, float roughness, out float outHitT)
{
    RtTracePushConstants g_pc = GetTracePc();
    // Pass roughness to ClosestHit via payload.hitT (overwritten on hit) to drive texture MIP bias
    // without growing the 20-byte ReflectPayload.
    ReflectPayload payload;
    payload.color = float3(0.0f, 0.0f, 0.0f);
    payload.hit = 0u;
    payload.hitT = roughness;

    // Rough surfaces have wide GGX lobes where distant hits blur into the environment; shorten TMax
    // to reduce incoherent BVH traversal depth on rough rays.
    float maxDist = lerp(g_pc.maxReflectDist, min(g_pc.maxReflectDist, 1024.0f),
                         saturate((roughness - 0.15f) / 0.60f));

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = reflDir;
    ray.TMin = max(0.5f, viewDepth * 0.001f);
    ray.TMax = maxDist;

    TraceRay(
        g_tlas[g_pc.tlasSlot],
        RAY_FLAG_NONE,
        0xFFu,
        0u, // RayContributionToHitGroupIndex = 0 (reflection hit groups 0..2)
        0u, // MultiplierForGeometryContributionToHitGroupIndex = 0
        0u, // MissShaderIndex = 0 (MissReflect)
        ray,
        payload);

    if (payload.hit != 0u)
    {
        outHitT = payload.hitT;
        return payload.color;
    }

    outHitT = g_pc.maxReflectDist;

    // Main-world miss -> optional 3D skybox TLAS (slot 3) on sharper reflections, then 6-face 2D skybox fallback
    if ((g_pc.flags & 1u) != 0u && roughness < 0.35f)
    {
        float skyScale = max(g_frame.viewportAndSkyScale.z, 1e-3f);
        RayDesc skyRay;
        skyRay.Origin = g_frame.skyCamPosAndFlags.xyz + (origin - g_frame.camPosAndTime.xyz) / skyScale;
        skyRay.Direction = reflDir;
        skyRay.TMin = 0.05f;
        skyRay.TMax = g_pc.maxReflectDist;

        payload.hitT = roughness;
        TraceRay(
            g_tlas[3],
            RAY_FLAG_NONE,
            0xFFu,
            0u,
            0u,
            0u,
            skyRay,
            payload);
        if (payload.hit != 0u)
        {
            return payload.color;
        }
    }

    return Sample2DSkyboxRt(reflDir);
}

float3 TraceReflectionRay(float3 origin, float3 reflDir, float viewDepth)
{
    float ignoredHitT = 0.0f;
    return TraceReflectionRayWithDist(origin, reflDir, viewDepth, 0.0f, ignoredHitT);
}

// -----------------------------------------------------------------------------
// RayGen Shaders (SBT RayGen indices 0, 1, 2, 3)
// -----------------------------------------------------------------------------
[shader("raygeneration")]
void RayGenContactShadow()
{
    RtTracePushConstants g_pc = GetTracePc();
    uint2 px = DispatchRaysIndex().xy;
    if (px.x >= g_pc.traceExtent.x || px.y >= g_pc.traceExtent.y) return;

    float rawD = g_textures[g_pc.depthTexIdx].Load(int3(px, 0)).r;
    if (rawD >= 0.99999f)
    {
        g_rwTex2DFloat[g_pc.outRwSlot][px] = 1.0f;
        return;
    }

    float3 N = DecodeOctSnorm(g_textures[g_pc.normalMaskTexIdx].Load(int3(px, 0)).xy);

    float3 sunDir = g_frame.sunDirAndIntensity.xyz;
    float facing = dot(N, sunDir);
    float viewDepth = LinearizeDepthRt(rawD, g_pc.zNear, g_pc.zFar);
    if (facing <= 0.0f || viewDepth >= 3072.0f)
    {
        g_rwTex2DFloat[g_pc.outRwSlot][px] = 1.0f;
        return;
    }

    float2 uv = (float2(px) + 0.5f) / float2(g_pc.traceExtent);
    float3 worldPos = ReconstructWorldPos(uv, rawD);
    float3 rayOrigin = worldPos + N * max(0.35f, viewDepth * 0.0008f);
    float rayTMin = max(0.25f, viewDepth * 0.0005f);

    float vis = 1.0f;

    // 1. Dynamic / NPC shadows (not baked into BSP lightmaps): trace full shadow length at full strength.
    {
        ShadowPayload dynSp;
        dynSp.hitT = -1.0f;

        RayDesc dynRay;
        dynRay.Origin = rayOrigin;
        dynRay.Direction = sunDir;
        dynRay.TMin = rayTMin;
        dynRay.TMax = 1024.0f;

        TraceRay(
            g_tlas[g_pc.tlasSlot],
            RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
            SLW_RT_MASK_DYNAMIC,
            3u, // RayContributionToHitGroupIndex = 3 (shadow hit groups 3..5)
            0u,
            1u, // MissShaderIndex = 1 (MissShadow)
            dynRay,
            dynSp);

        if (dynSp.hitT >= 0.0f)
        {
            float distFade = 1.0f - smoothstep(1536.0f, 3072.0f, viewDepth);
            float faceFade = smoothstep(0.0f, 0.15f, facing);
            float rayFade = 1.0f - smoothstep(768.0f, 1024.0f, dynSp.hitT);
            vis = 1.0f - distFade * faceFade * rayFade;
        }
    }

    // 2. Short-range static contact occlusion (subtle crease grounding without double-darkening baked lightmaps).
    if (vis > 0.01f && viewDepth < 2560.0f)
    {
        ShadowPayload sp;
        sp.hitT = -1.0f;

        RayDesc ray;
        ray.Origin = rayOrigin;
        ray.Direction = sunDir;
        ray.TMin = rayTMin;
        ray.TMax = 56.0f;

        TraceRay(
            g_tlas[g_pc.tlasSlot],
            RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH,
            SLW_RT_MASK_STATIC,
            3u, // RayContributionToHitGroupIndex = 3 (shadow hit groups 3..5)
            0u,
            1u, // MissShaderIndex = 1 (MissShadow)
            ray,
            sp);

        if (sp.hitT >= 0.0f)
        {
            float tNorm = saturate(sp.hitT / 56.0f);
            float fade = (1.0f - smoothstep(1024.0f, 2560.0f, viewDepth)) * smoothstep(0.0f, 0.25f, facing);
            float staticVis = 1.0f - 0.45f * fade * (1.0f - tNorm) * (1.0f - tNorm);
            vis = min(vis, staticVis);
        }
    }

    g_rwTex2DFloat[g_pc.outRwSlot][px] = vis;
}

float InterleavedGradientNoiseRt(float2 pos)
{
    return frac(52.9829189f * frac(dot(pos, float2(0.06711056f, 0.00583715f))));
}

// Duff et al. 2017 branchless orthonormal basis from unit normal N.
void BuildOrthonormalBasisRt(float3 N, out float3 T, out float3 B)
{
    float s = (N.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + N.z);
    float b = N.x * N.y * a;
    T = float3(1.0f + s * N.x * N.x * a, s * b, -s * N.x);
    B = float3(b, s + N.y * N.y * a, -N.y);
}

// Heitz 2018: Sampling the GGX Distribution of Visible Normals (isotropic alpha).
// Ve is view direction toward eye in local tangent space (Ve.z > 0).
// u1 controls azimuth [0, 1); u2 controls projected disk radius^2 [0, 1) (trimmed for grazing tails).
float3 SampleGgxVndfRt(float3 Ve, float alpha, float u1, float u2)
{
    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = (lensq > 1e-7f) ? (float3(-Vh.y, Vh.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
    float3 T2 = cross(Vh, T1);

    float r = sqrt(saturate(u2));
    float phi = 6.28318530718f * u1;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5f * (1.0f + Vh.z);
    t2 = (1.0f - s) * sqrt(max(0.0f, 1.0f - t1 * t1)) + s * t2;

    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0f, 1.0f - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(0.0f, Nh.z)));
}

// Hardware depth is affine over a rasterized triangle. Require matching slopes
// on both sides of each axis so silhouettes fall back to the cubemap.
bool OpaqueGeometricNormalRt(uint2 px, float depth, float3 worldPos, float3 toEye, out float3 geomN)
{
    RtTracePushConstants pc = GetTracePc();
    geomN = 0.0f;
    if (any(px == 0u) || any(px + 1u >= pc.fullExtent)) return false;

    int2 p = int2(px);
    float2 before = float2(g_textures[pc.depthTexIdx].Load(int3(p - int2(1, 0), 0)).r,
                           g_textures[pc.depthTexIdx].Load(int3(p - int2(0, 1), 0)).r);
    float2 after = float2(g_textures[pc.depthTexIdx].Load(int3(p + int2(1, 0), 0)).r,
                          g_textures[pc.depthTexIdx].Load(int3(p + int2(0, 1), 0)).r);
    float2 slope = (after - before) * 0.5f;
    float2 error = abs((after - depth) - (depth - before));
    if (any(max(before, after) >= 0.99999f) || any(error > 3.6e-7f + abs(slope) * 0.1f)) return false;

    // Differentiate the homogeneous divide. Both tangents share the same
    // positive scale, which cancels when normalizing the cross product.
    float2 stepNdc = float2(2.0f, -2.0f) / float2(pc.fullExtent);
    float4 dx = mul(g_frame.invViewProj, float4(stepNdc.x, 0.0f, slope.x, 0.0f));
    float4 dy = mul(g_frame.invViewProj, float4(0.0f, stepNdc.y, slope.y, 0.0f));
    float3 n = cross(dx.xyz - worldPos * dx.w, dy.xyz - worldPos * dy.w);
    float lenSq = dot(n, n);
    if (!(lenSq > 1e-24f)) return false;
    geomN = n * rsqrt(lenSq);
    if (dot(geomN, toEye) < 0.0f) geomN = -geomN;
    return dot(geomN, toEye) > 1e-3f;
}

[shader("raygeneration")]
void RayGenOpaqueReflect()
{
    RtTracePushConstants g_pc = GetTracePc();
    uint2 px = DispatchRaysIndex().xy;
    if (px.x >= g_pc.traceExtent.x || px.y >= g_pc.traceExtent.y) return;

    bool halfRes = (g_pc.flags & 2u) != 0u;
    uint2 srcPx = halfRes ? min(px * 2u, g_pc.fullExtent - 1u) : px;

    float4 nMask = g_textures[g_pc.normalMaskTexIdx].Load(int3(srcPx, 0));
    float roughness = saturate(nMask.b);
    if (nMask.w <= 1e-3f || roughness > 0.75f)
    {
        g_rwTex2D[g_pc.outRwSlot][px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_rwTex2DFloat[g_pc.hitDistRwSlot][px] = 0.0f;
        return;
    }

    float rawD = g_textures[g_pc.depthTexIdx].Load(int3(srcPx, 0)).r;
    if (rawD >= 0.99999f)
    {
        g_rwTex2D[g_pc.outRwSlot][px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_rwTex2DFloat[g_pc.hitDistRwSlot][px] = 0.0f;
        return;
    }

    float2 uv = (float2(srcPx) + 0.5f) / float2(g_pc.fullExtent);
    float3 worldPos = ReconstructWorldPos(uv, rawD);
    float3 N = DecodeOctSnorm(nMask.xy);
    float3 viewVec = worldPos - g_frame.camPosAndTime.xyz;
    float viewDist = max(length(viewVec), 1e-4f);
    float3 V = viewVec / viewDist;
    float3 V_toEye = -V;
    float3 geomN;
    if (!OpaqueGeometricNormalRt(srcPx, rawD, worldPos, V_toEye, geomN) || dot(N, geomN) <= 0.0f)
    {
        g_rwTex2D[g_pc.outRwSlot][px] = 0.0f;
        g_rwTex2DFloat[g_pc.hitDistRwSlot][px] = 0.0f;
        return;
    }

    float3 R;
    if (roughness < 0.04f)
    {
        R = reflect(V, N);
    }
    else
    {
        uint frameIdx = g_pc.frameIndex & 1023u;
        float2 r2 = frac(float2(0.7548776662f, 0.5698402910f) * float(frameIdx));
        float u1 = frac(InterleavedGradientNoiseRt(float2(px)) + r2.x);
        float u2 = frac(InterleavedGradientNoiseRt(float2(px) + float2(17.0f, 31.0f)) + r2.y) * 0.90f;

        float3 T, B;
        BuildOrthonormalBasisRt(N, T, B);
        float3 Ve = float3(dot(V_toEye, T), dot(V_toEye, B), dot(V_toEye, N));
        if (Ve.z <= 1e-4f)
        {
            Ve = normalize(float3(Ve.xy, max(Ve.z, 0.05f)));
        }

        float alpha = roughness * roughness;
        float3 H_local = SampleGgxVndfRt(Ve, alpha, u1, u2);
        float3 H = normalize(H_local.x * T + H_local.y * B + H_local.z * N);
        R = reflect(V, H);
    }

    // A steep bump can point a valid shading-space ray back through the triangle.
    // The two normals share a hemisphere, so each correction preserves the other.
    R += max(0.0f, 0.02f - dot(R, N)) * N;
    R += max(0.0f, 0.02f - dot(R, geomN)) * geomN;
    if (dot(R, R) < 1e-3f)
    {
        g_rwTex2D[g_pc.outRwSlot][px] = 0.0f;
        g_rwTex2DFloat[g_pc.hitDistRwSlot][px] = 0.0f;
        return;
    }
    R = normalize(R);

    float3 origin = worldPos + geomN * max(0.5f, viewDist * 0.001f);
    float hitT = g_pc.maxReflectDist;
    float3 col = TraceReflectionRayWithDist(origin, R, viewDist, roughness, hitT);

    // Suppress concave-mirror focal caustics (when a smooth concave wall focuses reflected rays
    // near hitT == R/2, horizontal magnification explodes). Attenuate smoothly as roughness increases.
    float causticConf = 1.0f;
    if (roughness < 0.2f && hitT < g_pc.maxReflectDist * 0.95f && srcPx.x >= 2u && srcPx.x + 2u < g_pc.fullExtent.x)
    {
        uint2 pxL = uint2(srcPx.x - 2u, srcPx.y);
        uint2 pxR = uint2(srcPx.x + 2u, srcPx.y);
        float4 nL = g_textures[g_pc.normalMaskTexIdx].Load(int3(pxL, 0));
        float4 nR = g_textures[g_pc.normalMaskTexIdx].Load(int3(pxR, 0));
        if (nL.w > 1e-3f && nR.w > 1e-3f)
        {
            float dL = g_textures[g_pc.depthTexIdx].Load(int3(pxL, 0)).r;
            float dR = g_textures[g_pc.depthTexIdx].Load(int3(pxR, 0)).r;
            if (dL < 0.99999f && dR < 0.99999f)
            {
                float3 nLu = DecodeOctSnorm(nL.xy);
                float3 nRu = DecodeOctSnorm(nR.xy);
                if (dot(nLu, N) > 0.97f && dot(nRu, N) > 0.97f)
                {
                    float3 pL = ReconstructWorldPos((float2(pxL) + 0.5f) / float2(g_pc.fullExtent), dL);
                    float3 pR = ReconstructWorldPos((float2(pxR) + 0.5f) / float2(g_pc.fullExtent), dR);
                    float3 dP = pR - pL;
                    float dpSq = dot(dP, dP);
                    if (dpSq > 1e-4f && dpSq < 1024.0f)
                    {
                        float concaveKappa = max(0.0f, -dot(nRu - nLu, dP) / dpSq);
                        if (concaveKappa > 1e-4f)
                        {
                            float conv = abs(1.0f - 2.0f * concaveKappa * hitT);
                            causticConf = smoothstep(0.15f, 0.55f, conv);
                        }
                    }
                }
            }
        }
    }
    float confidence = lerp(1.0f, causticConf, saturate(1.0f - roughness * 5.0f));

    // Soft-compress extreme HDR sky fireflies on high-frequency bumped surfaces.
    float peak = max(col.r, max(col.g, col.b));
    if (peak > 2.5f)
    {
        col *= (2.5f + (peak - 2.5f) / (1.0f + (peak - 2.5f) * 0.5f)) / peak;
    }
    g_rwTex2D[g_pc.outRwSlot][px] = float4(col, confidence);
    g_rwTex2DFloat[g_pc.hitDistRwSlot][px] = hitT;
}

[shader("raygeneration")]
void RayGenWaterReflect()
{
    RtTracePushConstants g_pc = GetTracePc();
    uint2 px = DispatchRaysIndex().xy;
    if (px.x >= g_pc.traceExtent.x || px.y >= g_pc.traceExtent.y) return;

    float4 nMask = g_textures[g_pc.normalMaskTexIdx].Load(int3(px, 0));
    if (nMask.w <= 1e-3f)
    {
        g_rwTex2D[g_pc.outRwSlot][px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float rawD = g_textures[g_pc.depthTexIdx].Load(int3(px, 0)).r;
    if (rawD >= 0.99999f)
    {
        g_rwTex2D[g_pc.outRwSlot][px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float2 uv = (float2(px) + 0.5f) / float2(g_pc.traceExtent);
    float3 worldPos = ReconstructWorldPos(uv, rawD);
    float3 waveN = normalize(nMask.xyz);
    float3 viewVec = worldPos - g_frame.camPosAndTime.xyz;
    float viewDist = max(length(viewVec), 1e-4f);
    float3 V = viewVec / viewDist;
    float3 R = reflect(V, waveN);
    // Keep reflected ray above horizontal water plane to avoid grazing self-hits into submerged geometry.
    if (R.z < 0.01f)
    {
        R = normalize(float3(R.xy, 0.01f));
    }

    float3 origin = worldPos + float3(0.0f, 0.0f, max(0.75f, viewDist * 0.0015f));
    float3 col = TraceReflectionRay(origin, R, viewDist);
    g_rwTex2D[g_pc.outRwSlot][px] = float4(col, 1.0f);
}

[shader("raygeneration")]
void RayGenDdgi()
{
    DdgiTracePushConstants dpc = GetDdgiPc();
    uint rayIdx = DispatchRaysIndex().x;
    uint probeIdx = DispatchRaysIndex().y;
    uint raysPerProbe = dpc.tlasAndFrame.z;
    uint totalProbes = dpc.tlasAndFrame.w;
    if (rayIdx >= raysPerProbe || probeIdx >= totalProbes) return;

    int3 dims = g_frame.ddgiDimsAndRays.xyz;
    int3 scrollOffset = g_frame.ddgiScrollAndFlags.xyz;
    float3 origin = g_frame.ddgiOriginAndSpacing.xyz;
    float spacing = g_frame.ddgiOriginAndSpacing.w;

    int3 gridCoord = DdgiProbeIndexToGrid(probeIdx, dims);
    int3 storageCoord = DdgiProbeGridToStorage(gridCoord, scrollOffset, dims);
    int2 atlasXY = DdgiStorageToAtlasProbeXY(storageCoord, dims);

    bool inResetSlice = DdgiIsProbeInResetSlice(
        gridCoord, dpc.resetDeltaAndPad.xyz, int((dpc.rwSlotsAndFlags.w >> 2u) & 1u), dims);
    float3 probeOffset = float3(0.0f, 0.0f, 0.0f);
    uint probeDataTexIdx = dpc.rwSlotsAndFlags.z;
    if (!inResetSlice && probeDataTexIdx != 0u)
    {
        float4 pData = g_textures[NonUniformResourceIndex(probeDataTexIdx)].Load(int3(atlasXY, 0));
        // Skip probes classified inactive once warmup has completed; reset slices re-enable them automatically.
        if (pData.w > 0.5f && (g_frame.ddgiParams.w >= 0.90f))
        {
            uint2 outPx = uint2(rayIdx, probeIdx);
            g_rwTex2D[dpc.rwSlotsAndFlags.x][outPx] = float4(0.0f, 0.0f, 0.0f, 1e6f);
            g_rwTex2D[dpc.rwSlotsAndFlags.y][outPx] = float4(0.0f, 0.0f, 0.0f, 1.0f);
            return;
        }
        probeOffset = pData.xyz;
    }

    float3 probePos = origin + float3(gridCoord) * spacing + probeOffset;
    float3x3 randomRot = float3x3(dpc.rotRow0.xyz, dpc.rotRow1.xyz, dpc.rotRow2.xyz);
    float3 rayDir = DdgiFibonacciSphereDir(rayIdx, raysPerProbe, randomRot);
    float maxRayDist = max(dpc.rotRow0.w, 1.0f);

    DdgiPayload payload;
    payload.fullRadiance = float3(0.0f, 0.0f, 0.0f);
    payload.hitT = maxRayDist;
    payload.dynamicRadiance = float3(0.0f, 0.0f, 0.0f);
    payload.hit = 0u;

    RayDesc ray;
    ray.Origin = probePos;
    ray.Direction = rayDir;
    ray.TMin = 0.05f;
    ray.TMax = maxRayDist;

    TraceRay(
        g_tlas[dpc.tlasAndFrame.x],
        RAY_FLAG_NONE,
        0xFFu,
        6u, // RayContributionToHitGroupIndex = 6 (DDGI hit groups 6..8)
        0u,
        2u, // MissShaderIndex = 2 (MissDdgi)
        ray,
        payload);

    if (payload.hit == 0u)
    {
        if ((dpc.rwSlotsAndFlags.w & 1u) != 0u)
        {
            float skyScale = max(g_frame.viewportAndSkyScale.z, 1e-3f);
            RayDesc skyRay;
            skyRay.Origin = g_frame.skyCamPosAndFlags.xyz + (probePos - g_frame.camPosAndTime.xyz) / skyScale;
            skyRay.Direction = rayDir;
            skyRay.TMin = 0.05f;
            skyRay.TMax = maxRayDist;

            TraceRay(
                g_tlas[3],
                RAY_FLAG_NONE,
                0xFFu,
                6u,
                0u,
                2u,
                skyRay,
                payload);
        }

        if (payload.hit != 1u)
        {
            payload.fullRadiance = Sample2DSkyboxRt(rayDir);
            payload.hit = 0u;
        }
        // 3D skybox / 2D skybox is treated as distant environment lighting, not a local dynamic emitter or occluder.
        payload.dynamicRadiance = float3(0.0f, 0.0f, 0.0f);
        payload.hitT = maxRayDist;
    }

    float3 safeFull = clamp(payload.fullRadiance, 0.0f, 16.0f);
    float3 safeDyn = clamp(payload.dynamicRadiance, 0.0f, 12.0f);
    float safeHitT = clamp(payload.hitT, -maxRayDist, maxRayDist);

    uint2 outPx = uint2(rayIdx, probeIdx);
    g_rwTex2D[dpc.rwSlotsAndFlags.x][outPx] = float4(safeFull, safeHitT);
    g_rwTex2D[dpc.rwSlotsAndFlags.y][outPx] = float4(safeDyn, (payload.hit == 2u) ? -1.0f : 1.0f);
}

// -----------------------------------------------------------------------------
// Miss Shaders (SBT Miss indices 0, 1, 2)
// -----------------------------------------------------------------------------
[shader("miss")]
void MissReflect(inout ReflectPayload payload)
{
    payload.hit = 0u;
}

[shader("miss")]
void MissShadow(inout ShadowPayload payload)
{
    payload.hitT = -1.0f;
}

[shader("miss")]
void MissDdgi(inout DdgiPayload payload)
{
    payload.hit = 0u;
}

// -----------------------------------------------------------------------------
// AnyHit Shaders (Alpha-tested grates, fences, foliage — Reflect & Shadow payloads)
// -----------------------------------------------------------------------------
bool ShouldIgnoreWorldAlpha(BuiltInTriangleIntersectionAttributes attr)
{
    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    if ((geom.flags & SLW_RT_GEOM_FLAG_ALPHA_TEST) == 0u) return false;

    uint3 idx = FetchTriangleIndices(1u, geom, PrimitiveIndex());
    float2 uv0 = asfloat(g_rtGeoBuffers[0].Load2(idx.x * 32u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[0].Load2(idx.y * 32u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[0].Load2(idx.z * 32u + 16u));
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float2 uv = uv0 * w0 + uv1 * attr.barycentrics.x + uv2 * attr.barycentrics.y;

    float alpha = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, 0.0f).a * geom.tintAndAlpha.a;
    return alpha < geom.alphaTestRef;
}

bool ShouldIgnoreRigidPropAlpha(BuiltInTriangleIntersectionAttributes attr)
{
    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    if ((geom.flags & SLW_RT_GEOM_FLAG_ALPHA_TEST) == 0u) return false;

    uint3 idx = FetchTriangleIndices(3u, geom, PrimitiveIndex());
    float2 uv0 = asfloat(g_rtGeoBuffers[2].Load2(idx.x * 28u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[2].Load2(idx.y * 28u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[2].Load2(idx.z * 28u + 16u));
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float2 uv = uv0 * w0 + uv1 * attr.barycentrics.x + uv2 * attr.barycentrics.y;

    float alpha = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, 0.0f).a * geom.tintAndAlpha.a;
    return alpha < geom.alphaTestRef;
}

bool ShouldIgnoreSkinnedPropAlpha(BuiltInTriangleIntersectionAttributes attr)
{
    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    if ((geom.flags & SLW_RT_GEOM_FLAG_ALPHA_TEST) == 0u) return false;

    uint3 idx = FetchTriangleIndices(5u, geom, PrimitiveIndex());
    float2 uv0 = asfloat(g_rtGeoBuffers[4].Load2(idx.x * 32u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[4].Load2(idx.y * 32u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[4].Load2(idx.z * 32u + 16u));
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float2 uv = uv0 * w0 + uv1 * attr.barycentrics.x + uv2 * attr.barycentrics.y;

    float alpha = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, 0.0f).a * geom.tintAndAlpha.a;
    return alpha < geom.alphaTestRef;
}

[shader("anyhit")]
void AnyHitWorld(inout ReflectPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreWorldAlpha(attr)) IgnoreHit();
}

[shader("anyhit")]
void AnyHitRigidProp(inout ReflectPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreRigidPropAlpha(attr)) IgnoreHit();
}

[shader("anyhit")]
void AnyHitSkinnedProp(inout ReflectPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreSkinnedPropAlpha(attr)) IgnoreHit();
}

[shader("anyhit")]
void AnyHitShadowWorld(inout ShadowPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreWorldAlpha(attr)) IgnoreHit();
}

[shader("anyhit")]
void AnyHitShadowRigidProp(inout ShadowPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreRigidPropAlpha(attr)) IgnoreHit();
}

[shader("anyhit")]
void AnyHitShadowSkinnedProp(inout ShadowPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreSkinnedPropAlpha(attr)) IgnoreHit();
}

[shader("anyhit")]
void AnyHitDdgiWorld(inout DdgiPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreWorldAlpha(attr)) IgnoreHit();
}

[shader("anyhit")]
void AnyHitDdgiRigidProp(inout DdgiPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreRigidPropAlpha(attr)) IgnoreHit();
}

[shader("anyhit")]
void AnyHitDdgiSkinnedProp(inout DdgiPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (ShouldIgnoreSkinnedPropAlpha(attr)) IgnoreHit();
}

// -----------------------------------------------------------------------------
// ClosestHit Shaders (World, RigidProp, SkinnedProp, Shadow)
// -----------------------------------------------------------------------------
[shader("closesthit")]
void ClosestHitShadow(inout ShadowPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    payload.hitT = RayTCurrent();
}

[shader("closesthit")]
void ClosestHitWorld(inout ReflectPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    uint3 idx = FetchTriangleIndices(1u, geom, PrimitiveIndex());
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float w1 = attr.barycentrics.x;
    float w2 = attr.barycentrics.y;

    float2 uv0 = asfloat(g_rtGeoBuffers[0].Load2(idx.x * 32u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[0].Load2(idx.y * 32u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[0].Load2(idx.z * 32u + 16u));
    float2 baseUv = uv0 * w0 + uv1 * w1 + uv2 * w2;

    float rayRoughness = saturate(payload.hitT);
    float mip = clamp(log2(max(RayTCurrent() * (0.0025f + rayRoughness * 0.025f), 1.0f)), 0.0f, 6.0f);

    float4 albedo = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], baseUv, mip);

    bool needBlend = (geom.matFlags & (SLW_MAT_DISPLACEMENT | SLW_MAT_4WAY_BLEND)) != 0u &&
                     (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u;
    bool isSky3D = (inst.geomClass == SLW_RT_CLASS_SKY3D_WORLD) || ((geom.matFlags & SLW_MAT_SKY3D) != 0u);
    bool isUnlit = (geom.matFlags & SLW_MAT_UNLIT) != 0u;
    bool needDynLights = !isUnlit && !isSky3D &&
        ((g_frame.lightCountsAndFlags.w > 0u) ||
         ((g_frame.shadowAndVolMeta.w & SLW_FRAME_META_HAS_NONBAKED_DIR) != 0u));

    uint ns0 = 0u, blend0 = 0u, ns1 = 0u, blend1 = 0u, ns2 = 0u, blend2 = 0u;
    if (needBlend || needDynLights)
    {
        ns0 = g_rtGeoBuffers[0].Load(idx.x * 32u + 12u);
        blend0 = g_rtGeoBuffers[0].Load(idx.x * 32u + 28u);
        ns1 = g_rtGeoBuffers[0].Load(idx.y * 32u + 12u);
        blend1 = g_rtGeoBuffers[0].Load(idx.y * 32u + 28u);
        ns2 = g_rtGeoBuffers[0].Load(idx.z * 32u + 12u);
        blend2 = g_rtGeoBuffers[0].Load(idx.z * 32u + 28u);
    }

    if (needBlend)
    {
        float b0 = DecodeWorldWeights(ns0, blend0).y;
        float b1 = DecodeWorldWeights(ns1, blend1).y;
        float b2 = DecodeWorldWeights(ns2, blend2).y;
        float blend = saturate(b0 * w0 + b1 * w1 + b2 * w2);
        float4 albedo2 = g_textures[NonUniformResourceIndex(geom.baseTex2Index)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], baseUv, mip);
        albedo = lerp(albedo, albedo2, blend);
    }

    float3 baseRgb = albedo.rgb * geom.tintAndAlpha.rgb;
    if ((geom.matFlags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 tex2 = g_textures[NonUniformResourceIndex(geom.baseTex2Index)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], baseUv, mip);
        float mult = ((geom.matFlags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        baseRgb *= tex2.rgb * mult;
    }
    float3 hitPos = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();

    float3 rgb;
    if (isUnlit)
    {
        rgb = baseRgb;
    }
    else
    {
        float2 lm0 = DecodeUnorm16x2(g_rtGeoBuffers[0].Load(idx.x * 32u + 24u));
        float2 lm1 = DecodeUnorm16x2(g_rtGeoBuffers[0].Load(idx.y * 32u + 24u));
        float2 lm2 = DecodeUnorm16x2(g_rtGeoBuffers[0].Load(idx.z * 32u + 24u));
        float2 lmUv = lm0 * w0 + lm1 * w1 + lm2 * w2;
        float3 lm = g_textures[NonUniformResourceIndex(geom.lightmapOrLightEntry)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], lmUv, 0.0f).rgb;
        if (needDynLights)
        {
            float3 n0 = DecodeWorldNormal(ns0, blend0);
            float3 n1 = DecodeWorldNormal(ns1, blend1);
            float3 n2 = DecodeWorldNormal(ns2, blend2);
            float3 objN = normalize(n0 * w0 + n1 * w1 + n2 * w2);
            float3 worldN = normalize(mul((float3x3)ObjectToWorld3x4(), objN));
            lm += EvalLightsRt(hitPos, worldN, false, false);
        }
        rgb = baseRgb * lm;
        if ((geom.matFlags & SLW_MAT_SELF_ILLUM) != 0u &&
            (geom.matFlags & (SLW_MAT_ALPHA_TEST | SLW_MAT_TRANSLUCENT)) == 0u)
        {
            rgb = lerp(rgb, baseRgb, albedo.a);
        }
    }

    uint fogFlags = geom.matFlags | (isSky3D ? SLW_MAT_SKY3D : 0u);
    payload.color = EvalFog(hitPos, RayTCurrent(), rgb, fogFlags);
    payload.hit = 1u;
    payload.hitT = RayTCurrent();
}

[shader("closesthit")]
void ClosestHitRigidProp(inout ReflectPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    uint3 idx = FetchTriangleIndices(3u, geom, PrimitiveIndex());
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float w1 = attr.barycentrics.x;
    float w2 = attr.barycentrics.y;

    float2 uv0 = asfloat(g_rtGeoBuffers[2].Load2(idx.x * 28u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[2].Load2(idx.y * 28u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[2].Load2(idx.z * 28u + 16u));
    float2 uv = uv0 * w0 + uv1 * w1 + uv2 * w2;

    float rayRoughness = saturate(payload.hitT);
    float mip = clamp(log2(max(RayTCurrent() * (0.0025f + rayRoughness * 0.025f), 1.0f)), 0.0f, 6.0f);

    float4 albedo = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, mip);
    float3 baseRgb = albedo.rgb * geom.tintAndAlpha.rgb;
    if ((geom.matFlags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 tex2 = g_textures[NonUniformResourceIndex(geom.baseTex2Index)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, mip);
        float mult = ((geom.matFlags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        baseRgb *= tex2.rgb * mult;
    }
    float3 hitPos = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    bool isSky3D = (inst.geomClass == SLW_RT_CLASS_SKY3D_PROP) || ((geom.matFlags & SLW_MAT_SKY3D) != 0u);

    float3 rgb;
    if ((geom.matFlags & SLW_MAT_UNLIT) != 0u)
    {
        rgb = baseRgb;
    }
    else
    {
        float3 n0 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[2].Load(idx.x * 28u + 12u)));
        float3 n1 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[2].Load(idx.y * 28u + 12u)));
        float3 n2 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[2].Load(idx.z * 28u + 12u)));
        float3 objN = normalize(n0 * w0 + n1 * w1 + n2 * w2);
        float3 worldN = normalize(mul((float3x3)ObjectToWorld3x4(), objN));

        float3 irr;
        if ((geom.matFlags & SLW_MAT_PROP_VHV) != 0u)
        {
            float3 c0 = DecodeRgb9E5Rt(g_rtGeoBuffers[2].Load(idx.x * 28u + 24u));
            float3 c1 = DecodeRgb9E5Rt(g_rtGeoBuffers[2].Load(idx.y * 28u + 24u));
            float3 c2 = DecodeRgb9E5Rt(g_rtGeoBuffers[2].Load(idx.z * 28u + 24u));
            irr = c0 * w0 + c1 * w1 + c2 * w2;
        }
        else
        {
            PropLightingEntry entry = g_propLights[geom.lightmapOrLightEntry];
            irr = EvalAmbientCubeRt(worldN, entry);
        }
        if (isSky3D)
        {
            if (g_frame.sunDirAndIntensity.w > 0.0f)
            {
                irr += g_frame.sunColorAndRoughness.rgb *
                    (g_frame.sunDirAndIntensity.w * saturate(dot(worldN, normalize(g_frame.sunDirAndIntensity.xyz))));
            }
        }
        else
        {
            bool includeBaked = (geom.matFlags & SLW_MAT_PROP_VHV) == 0u;
            bool halfLambert = (geom.matFlags & SLW_MAT_HALF_LAMBERT) != 0u;
            irr += EvalLightsRt(hitPos, worldN, includeBaked, halfLambert);
        }
        rgb = baseRgb * irr;
        if ((geom.matFlags & SLW_MAT_SELF_ILLUM) != 0u &&
            (geom.matFlags & (SLW_MAT_ALPHA_TEST | SLW_MAT_TRANSLUCENT)) == 0u)
        {
            rgb = lerp(rgb, baseRgb * geom.selfIllumTint.rgb, albedo.a);
        }
    }

    uint fogFlags = geom.matFlags | (isSky3D ? SLW_MAT_SKY3D : 0u);
    payload.color = EvalFog(hitPos, RayTCurrent(), rgb, fogFlags);
    payload.hit = 1u;
    payload.hitT = RayTCurrent();
}

[shader("closesthit")]
void ClosestHitSkinnedProp(inout ReflectPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    uint3 idx = FetchTriangleIndices(5u, geom, PrimitiveIndex());
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float w1 = attr.barycentrics.x;
    float w2 = attr.barycentrics.y;

    float2 uv0 = asfloat(g_rtGeoBuffers[4].Load2(idx.x * 32u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[4].Load2(idx.y * 32u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[4].Load2(idx.z * 32u + 16u));
    float2 uv = uv0 * w0 + uv1 * w1 + uv2 * w2;

    float3 n0 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[4].Load(idx.x * 32u + 12u)));
    float3 n1 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[4].Load(idx.y * 32u + 12u)));
    float3 n2 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[4].Load(idx.z * 32u + 12u)));
    float3 worldN = normalize(mul((float3x3)ObjectToWorld3x4(), normalize(n0 * w0 + n1 * w1 + n2 * w2)));

    float rayRoughness = saturate(payload.hitT);
    float mip = clamp(log2(max(RayTCurrent() * (0.0025f + rayRoughness * 0.025f), 1.0f)), 0.0f, 6.0f);

    float4 albedo = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, mip);
    float3 baseRgb = albedo.rgb * geom.tintAndAlpha.rgb;
    if ((geom.matFlags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 tex2 = g_textures[NonUniformResourceIndex(geom.baseTex2Index)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, mip);
        float mult = ((geom.matFlags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        baseRgb *= tex2.rgb * mult;
    }
    float3 hitPos = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();

    float3 rgb;
    if ((geom.matFlags & SLW_MAT_UNLIT) != 0u)
    {
        rgb = baseRgb;
    }
    else
    {
        PropLightingEntry entry = g_propLights[geom.lightmapOrLightEntry];
        bool halfLambert = (geom.matFlags & SLW_MAT_HALF_LAMBERT) != 0u;
        float3 irr = EvalAmbientCubeRt(worldN, entry) + EvalLightsRt(hitPos, worldN, true, halfLambert);
        rgb = baseRgb * irr;
        if ((geom.matFlags & SLW_MAT_SELF_ILLUM) != 0u &&
            (geom.matFlags & (SLW_MAT_ALPHA_TEST | SLW_MAT_TRANSLUCENT)) == 0u)
        {
            rgb = lerp(rgb, baseRgb * geom.selfIllumTint.rgb, albedo.a);
        }
    }

    payload.color = EvalFog(hitPos, RayTCurrent(), rgb, geom.matFlags);
    payload.hit = 1u;
    payload.hitT = RayTCurrent();
}

// -----------------------------------------------------------------------------
// DDGI ClosestHit Shaders (Hit groups 6..8: World, RigidProp, SkinnedProp)
// -----------------------------------------------------------------------------
[shader("closesthit")]
void ClosestHitDdgiWorld(inout DdgiPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (HitKind() == HIT_KIND_TRIANGLE_BACK_FACE)
    {
        payload.fullRadiance = float3(0.0f, 0.0f, 0.0f);
        payload.dynamicRadiance = float3(0.0f, 0.0f, 0.0f);
        payload.hitT = -RayTCurrent();
        payload.hit = 2u;
        return;
    }

    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    uint3 idx = FetchTriangleIndices(1u, geom, PrimitiveIndex());
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float w1 = attr.barycentrics.x;
    float w2 = attr.barycentrics.y;

    uint ns0 = g_rtGeoBuffers[0].Load(idx.x * 32u + 12u);
    uint blend0 = g_rtGeoBuffers[0].Load(idx.x * 32u + 28u);
    float3 n0 = DecodeWorldNormal(ns0, blend0);
    uint ns1 = g_rtGeoBuffers[0].Load(idx.y * 32u + 12u);
    uint blend1 = g_rtGeoBuffers[0].Load(idx.y * 32u + 28u);
    float3 n1 = DecodeWorldNormal(ns1, blend1);
    uint ns2 = g_rtGeoBuffers[0].Load(idx.z * 32u + 12u);
    uint blend2 = g_rtGeoBuffers[0].Load(idx.z * 32u + 28u);
    float3 n2 = DecodeWorldNormal(ns2, blend2);
    float3 objN = normalize(n0 * w0 + n1 * w1 + n2 * w2);
    float3 worldN = normalize(mul((float3x3)ObjectToWorld3x4(), objN));

    float2 uv0 = asfloat(g_rtGeoBuffers[0].Load2(idx.x * 32u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[0].Load2(idx.y * 32u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[0].Load2(idx.z * 32u + 16u));
    float2 baseUv = uv0 * w0 + uv1 * w1 + uv2 * w2;

    float2 lm0 = DecodeUnorm16x2(g_rtGeoBuffers[0].Load(idx.x * 32u + 24u));
    float2 lm1 = DecodeUnorm16x2(g_rtGeoBuffers[0].Load(idx.y * 32u + 24u));
    float2 lm2 = DecodeUnorm16x2(g_rtGeoBuffers[0].Load(idx.z * 32u + 24u));
    float2 lmUv = lm0 * w0 + lm1 * w1 + lm2 * w2;

    float4 albedo = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], baseUv, 0.0f);

    if ((geom.matFlags & (SLW_MAT_DISPLACEMENT | SLW_MAT_4WAY_BLEND)) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float b0 = DecodeWorldWeights(ns0, blend0).y;
        float b1 = DecodeWorldWeights(ns1, blend1).y;
        float b2 = DecodeWorldWeights(ns2, blend2).y;
        float blend = saturate(b0 * w0 + b1 * w1 + b2 * w2);
        float4 albedo2 = g_textures[NonUniformResourceIndex(geom.baseTex2Index)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], baseUv, 0.0f);
        albedo = lerp(albedo, albedo2, blend);
    }

    float3 baseRgb = albedo.rgb * geom.tintAndAlpha.rgb;
    if ((geom.matFlags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 tex2 = g_textures[NonUniformResourceIndex(geom.baseTex2Index)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], baseUv, 0.0f);
        float mult = ((geom.matFlags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        baseRgb *= tex2.rgb * mult;
    }

    float3 hitPos = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    bool isSky3D = (inst.geomClass == SLW_RT_CLASS_SKY3D_WORLD) || ((geom.matFlags & SLW_MAT_SKY3D) != 0u);
    bool isDynamicInst = (inst.flags & SLW_RT_INST_FLAG_DYNAMIC) != 0u;

    float3 fullRgb;
    float3 dynRgb;
    if ((geom.matFlags & SLW_MAT_UNLIT) != 0u)
    {
        fullRgb = baseRgb;
        dynRgb = isDynamicInst ? baseRgb : float3(0.0f, 0.0f, 0.0f);
    }
    else
    {
        float3 lm = g_textures[NonUniformResourceIndex(geom.lightmapOrLightEntry)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], lmUv, 0.0f).rgb;
        float3 dynLight = isSky3D ? float3(0.0f, 0.0f, 0.0f) : EvalDynamicLightsRt(hitPos, worldN, false);
        fullRgb = baseRgb * (lm + dynLight);
        dynRgb = baseRgb * dynLight;

        if ((geom.matFlags & SLW_MAT_SELF_ILLUM) != 0u &&
            (geom.matFlags & (SLW_MAT_ALPHA_TEST | SLW_MAT_TRANSLUCENT)) == 0u)
        {
            fullRgb = lerp(fullRgb, baseRgb, albedo.a);
            if (isDynamicInst)
            {
                dynRgb = lerp(dynRgb, baseRgb, albedo.a);
            }
        }

        DdgiTracePushConstants dpc = GetDdgiPc();
        if (!isSky3D && (dpc.rwSlotsAndFlags.w & 2u) != 0u)
        {
            float4 prevDyn = SampleDdgiIrradiance(
                hitPos, worldN, worldN, -WorldRayDirection(),
                g_frame.ddgiTexMeta.y, g_frame.ddgiTexMeta.z, g_frame.ddgiTexMeta.w);
            float3 bounce = baseRgb * min(prevDyn.rgb * prevDyn.a, 4.0f) * 0.75f;
            fullRgb += bounce;
            dynRgb += bounce;
        }
    }

    payload.fullRadiance = fullRgb;
    payload.dynamicRadiance = dynRgb;
    payload.hitT = RayTCurrent();
    payload.hit = 1u;
}

[shader("closesthit")]
void ClosestHitDdgiRigidProp(inout DdgiPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (HitKind() == HIT_KIND_TRIANGLE_BACK_FACE)
    {
        payload.fullRadiance = float3(0.0f, 0.0f, 0.0f);
        payload.dynamicRadiance = float3(0.0f, 0.0f, 0.0f);
        payload.hitT = -RayTCurrent();
        payload.hit = 2u;
        return;
    }

    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    uint3 idx = FetchTriangleIndices(3u, geom, PrimitiveIndex());
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float w1 = attr.barycentrics.x;
    float w2 = attr.barycentrics.y;

    float3 n0 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[2].Load(idx.x * 28u + 12u)));
    float3 n1 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[2].Load(idx.y * 28u + 12u)));
    float3 n2 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[2].Load(idx.z * 28u + 12u)));
    float3 objN = normalize(n0 * w0 + n1 * w1 + n2 * w2);
    float3 worldN = normalize(mul((float3x3)ObjectToWorld3x4(), objN));

    float2 uv0 = asfloat(g_rtGeoBuffers[2].Load2(idx.x * 28u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[2].Load2(idx.y * 28u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[2].Load2(idx.z * 28u + 16u));
    float2 uv = uv0 * w0 + uv1 * w1 + uv2 * w2;

    float4 albedo = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, 0.0f);
    float3 baseRgb = albedo.rgb * geom.tintAndAlpha.rgb;
    if ((geom.matFlags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 tex2 = g_textures[NonUniformResourceIndex(geom.baseTex2Index)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, 0.0f);
        float mult = ((geom.matFlags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        baseRgb *= tex2.rgb * mult;
    }

    float3 hitPos = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    bool isSky3D = (inst.geomClass == SLW_RT_CLASS_SKY3D_PROP) || ((geom.matFlags & SLW_MAT_SKY3D) != 0u);
    bool isDynamicInst = (inst.flags & SLW_RT_INST_FLAG_DYNAMIC) != 0u;

    float3 fullRgb;
    float3 dynRgb;
    if ((geom.matFlags & SLW_MAT_UNLIT) != 0u)
    {
        fullRgb = baseRgb;
        dynRgb = isDynamicInst ? baseRgb : float3(0.0f, 0.0f, 0.0f);
    }
    else
    {
        float3 bakedIrr;
        if ((geom.matFlags & SLW_MAT_PROP_VHV) != 0u)
        {
            float3 c0 = DecodeRgb9E5Rt(g_rtGeoBuffers[2].Load(idx.x * 28u + 24u));
            float3 c1 = DecodeRgb9E5Rt(g_rtGeoBuffers[2].Load(idx.y * 28u + 24u));
            float3 c2 = DecodeRgb9E5Rt(g_rtGeoBuffers[2].Load(idx.z * 28u + 24u));
            bakedIrr = c0 * w0 + c1 * w1 + c2 * w2;
        }
        else
        {
            PropLightingEntry entry = g_propLights[geom.lightmapOrLightEntry];
            bakedIrr = EvalAmbientCubeRt(worldN, entry);
        }

        float3 fullIrr = bakedIrr;
        float3 dynLight = float3(0.0f, 0.0f, 0.0f);
        if (isSky3D)
        {
            if (g_frame.sunDirAndIntensity.w > 0.0f)
            {
                fullIrr += g_frame.sunColorAndRoughness.rgb *
                    (g_frame.sunDirAndIntensity.w * saturate(dot(worldN, normalize(g_frame.sunDirAndIntensity.xyz))));
            }
        }
        else
        {
            bool includeBaked = (geom.matFlags & SLW_MAT_PROP_VHV) == 0u;
            bool halfLambert = (geom.matFlags & SLW_MAT_HALF_LAMBERT) != 0u;
            dynLight = EvalDynamicLightsRt(hitPos, worldN, halfLambert);
            fullIrr += includeBaked ? EvalLightsRt(hitPos, worldN, true, halfLambert) : dynLight;
        }

        fullRgb = baseRgb * fullIrr;
        dynRgb = baseRgb * dynLight;

        if ((geom.matFlags & SLW_MAT_SELF_ILLUM) != 0u &&
            (geom.matFlags & (SLW_MAT_ALPHA_TEST | SLW_MAT_TRANSLUCENT)) == 0u)
        {
            float3 siColor = baseRgb * geom.selfIllumTint.rgb;
            fullRgb = lerp(fullRgb, siColor, albedo.a);
            if (isDynamicInst)
            {
                dynRgb = lerp(dynRgb, siColor, albedo.a);
            }
        }

        DdgiTracePushConstants dpc = GetDdgiPc();
        if (!isSky3D && (dpc.rwSlotsAndFlags.w & 2u) != 0u)
        {
            float4 prevDyn = SampleDdgiIrradiance(
                hitPos, worldN, worldN, -WorldRayDirection(),
                g_frame.ddgiTexMeta.y, g_frame.ddgiTexMeta.z, g_frame.ddgiTexMeta.w);
            float3 bounce = baseRgb * min(prevDyn.rgb * prevDyn.a, 4.0f) * 0.75f;
            fullRgb += bounce;
            dynRgb += bounce;
        }
    }

    payload.fullRadiance = fullRgb;
    payload.dynamicRadiance = dynRgb;
    payload.hitT = RayTCurrent();
    payload.hit = 1u;
}

[shader("closesthit")]
void ClosestHitDdgiSkinnedProp(inout DdgiPayload payload, in BuiltInTriangleIntersectionAttributes attr)
{
    if (HitKind() == HIT_KIND_TRIANGLE_BACK_FACE)
    {
        payload.fullRadiance = float3(0.0f, 0.0f, 0.0f);
        payload.dynamicRadiance = float3(0.0f, 0.0f, 0.0f);
        payload.hitT = -RayTCurrent();
        payload.hit = 2u;
        return;
    }

    RtInstanceMeta inst = g_rtInstances[InstanceID()];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + GeometryIndex()];
    uint3 idx = FetchTriangleIndices(5u, geom, PrimitiveIndex());
    float w0 = 1.0f - attr.barycentrics.x - attr.barycentrics.y;
    float w1 = attr.barycentrics.x;
    float w2 = attr.barycentrics.y;

    float2 uv0 = asfloat(g_rtGeoBuffers[4].Load2(idx.x * 32u + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[4].Load2(idx.y * 32u + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[4].Load2(idx.z * 32u + 16u));
    float2 uv = uv0 * w0 + uv1 * w1 + uv2 * w2;

    float3 n0 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[4].Load(idx.x * 32u + 12u)));
    float3 n1 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[4].Load(idx.y * 32u + 12u)));
    float3 n2 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[4].Load(idx.z * 32u + 12u)));
    float3 worldN = normalize(mul((float3x3)ObjectToWorld3x4(), normalize(n0 * w0 + n1 * w1 + n2 * w2)));

    float rayRoughness = saturate(payload.hitT);
    float mip = clamp(log2(max(RayTCurrent() * (0.0025f + rayRoughness * 0.025f), 1.0f)), 0.0f, 6.0f);

    float4 albedo = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, mip);
    float3 baseRgb = albedo.rgb * geom.tintAndAlpha.rgb;
    if ((geom.matFlags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 tex2 = g_textures[NonUniformResourceIndex(geom.baseTex2Index)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, mip);
        float mult = ((geom.matFlags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        baseRgb *= tex2.rgb * mult;
    }

    float3 hitPos = WorldRayOrigin() + WorldRayDirection() * RayTCurrent();
    bool isDynamicInst = (inst.flags & SLW_RT_INST_FLAG_DYNAMIC) != 0u;

    float3 fullRgb;
    float3 dynRgb;
    if ((geom.matFlags & SLW_MAT_UNLIT) != 0u)
    {
        fullRgb = baseRgb;
        dynRgb = isDynamicInst ? baseRgb : float3(0.0f, 0.0f, 0.0f);
    }
    else
    {
        PropLightingEntry entry = g_propLights[geom.lightmapOrLightEntry];
        bool halfLambert = (geom.matFlags & SLW_MAT_HALF_LAMBERT) != 0u;
        float3 fullIrr = EvalAmbientCubeRt(worldN, entry) + EvalLightsRt(hitPos, worldN, true, halfLambert);
        float3 dynLight = EvalDynamicLightsRt(hitPos, worldN, halfLambert);
        fullRgb = baseRgb * fullIrr;
        dynRgb = baseRgb * dynLight;

        if ((geom.matFlags & SLW_MAT_SELF_ILLUM) != 0u &&
            (geom.matFlags & (SLW_MAT_ALPHA_TEST | SLW_MAT_TRANSLUCENT)) == 0u)
        {
            float3 siColor = baseRgb * geom.selfIllumTint.rgb;
            fullRgb = lerp(fullRgb, siColor, albedo.a);
            if (isDynamicInst)
            {
                dynRgb = lerp(dynRgb, siColor, albedo.a);
            }
        }

        DdgiTracePushConstants dpc = GetDdgiPc();
        if ((dpc.rwSlotsAndFlags.w & 2u) != 0u)
        {
            float4 prevDyn = SampleDdgiIrradiance(
                hitPos, worldN, worldN, -WorldRayDirection(),
                g_frame.ddgiTexMeta.y, g_frame.ddgiTexMeta.z, g_frame.ddgiTexMeta.w);
            float3 bounce = baseRgb * min(prevDyn.rgb * prevDyn.a, 4.0f) * 0.75f;
            fullRgb += bounce;
            dynRgb += bounce;
        }
    }

    payload.fullRadiance = fullRgb;
    payload.dynamicRadiance = dynRgb;
    payload.hitT = RayTCurrent();
    payload.hit = 1u;
}
