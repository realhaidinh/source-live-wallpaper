#define SLW_RT_PIPELINE 1
#define SLW_WATER_DEPTH_1X 1
#include "common/types.hlsli"

[[vk::push_constant]]
RtTracePushConstants g_pc;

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

float3 Sample2DSkyboxRt(float3 dir)
{
    float3 d = normalize(dir);
    float3 ad = abs(d);
    uint faceTex = g_frame.skyFaceTex03.x;
    float2 st = float2(0.0f, 0.0f);

    if (ad.y >= ad.x && ad.y >= ad.z)
    {
        if (d.y >= 0.0f)
        {
            faceTex = g_frame.skyFaceTex03.x;
            st = float2(d.x, d.z) / max(ad.y, 1e-5f);
        }
        else
        {
            faceTex = g_frame.skyFaceTex03.z;
            st = float2(-d.x, d.z) / max(ad.y, 1e-5f);
        }
    }
    else if (ad.x >= ad.y && ad.x >= ad.z)
    {
        if (d.x >= 0.0f)
        {
            faceTex = g_frame.skyFaceTex45AndHdr.x;
            st = float2(-d.y, d.z) / max(ad.x, 1e-5f);
        }
        else
        {
            faceTex = g_frame.skyFaceTex03.w;
            st = float2(d.y, d.z) / max(ad.x, 1e-5f);
        }
    }
    else
    {
        if (d.z >= 0.0f)
        {
            faceTex = g_frame.skyFaceTex45AndHdr.y;
            st = float2(-d.y, -d.x) / max(ad.z, 1e-5f);
        }
        else
        {
            faceTex = g_frame.skyFaceTex03.y;
            st = float2(-d.y, d.x) / max(ad.z, 1e-5f);
        }
    }

    float2 uv = float2(st.x * 0.5f + 0.5f, 0.5f - st.y * 0.5f);
    float vScale = asfloat(g_frame.skyFaceTex45AndHdr.w);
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
    float4 clip = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, rawDepth, 1.0f);
    float4 wp = mul(g_frame.invViewProj, clip);
    return wp.xyz / max(wp.w, 1e-5f);
}

float InterleavedGradientNoiseRt(float2 pos)
{
    return frac(52.9829189f * frac(dot(pos, float2(0.06711056f, 0.00583715f))));
}

void BuildOrthonormalBasisRt(float3 N, out float3 T, out float3 B)
{
    float s = (N.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + N.z);
    float b = N.x * N.y * a;
    T = float3(1.0f + s * N.x * N.x * a, s * b, -s * N.x);
    B = float3(b, s + N.y * N.y * a, -N.y);
}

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

bool OpaqueGeometricNormalRt(uint2 px, float depth, float3 worldPos, float3 toEye, out float3 geomN)
{
    geomN = 0.0f;
    if (any(px == 0u) || any(px + 1u >= g_pc.fullExtent)) return false;

    int2 p = int2(px);
    float2 before = float2(g_textures[g_pc.depthTexIdx].Load(int3(p - int2(1, 0), 0)).r,
                           g_textures[g_pc.depthTexIdx].Load(int3(p - int2(0, 1), 0)).r);
    float2 after = float2(g_textures[g_pc.depthTexIdx].Load(int3(p + int2(1, 0), 0)).r,
                          g_textures[g_pc.depthTexIdx].Load(int3(p + int2(0, 1), 0)).r);
    float2 slope = (after - before) * 0.5f;
    float2 error = abs((after - depth) - (depth - before));
    if (any(max(before, after) >= 0.99999f) || any(error > 3.6e-7f + abs(slope) * 0.1f)) return false;

    float2 stepNdc = float2(2.0f, -2.0f) / float2(g_pc.fullExtent);
    float4 dx = mul(g_frame.invViewProj, float4(stepNdc.x, 0.0f, slope.x, 0.0f));
    float4 dy = mul(g_frame.invViewProj, float4(0.0f, stepNdc.y, slope.y, 0.0f));
    float3 n = cross(dx.xyz - worldPos * dx.w, dy.xyz - worldPos * dy.w);
    float lenSq = dot(n, n);
    if (!(lenSq > 1e-24f)) return false;
    geomN = n * rsqrt(lenSq);
    if (dot(geomN, toEye) < 0.0f) geomN = -geomN;
    return dot(geomN, toEye) > 1e-3f;
}

bool PassesCandidateAlphaTest(uint instId, uint geomIdx, uint primIdx, float2 bary)
{
    RtInstanceMeta inst = g_rtInstances[instId];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + geomIdx];
    if ((geom.flags & SLW_RT_GEOM_FLAG_ALPHA_TEST) == 0u) return true;

    uint vbSlot = 0u;
    uint ibSlot = 1u;
    uint stride = 32u;
    if (inst.geomClass == SLW_RT_CLASS_RIGID_PROP || inst.geomClass == SLW_RT_CLASS_SKY3D_PROP)
    {
        vbSlot = 2u;
        ibSlot = 3u;
        stride = 28u;
    }
    else if (inst.geomClass == SLW_RT_CLASS_SKINNED_PROP)
    {
        vbSlot = 4u;
        ibSlot = 5u;
        stride = 32u;
    }

    uint3 idx = FetchTriangleIndices(ibSlot, geom, primIdx);
    float2 uv0 = asfloat(g_rtGeoBuffers[vbSlot].Load2(idx.x * stride + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[vbSlot].Load2(idx.y * stride + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[vbSlot].Load2(idx.z * stride + 16u));
    float w0 = 1.0f - bary.x - bary.y;
    float2 uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;

    float alpha = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv, 1.0f).a * geom.tintAndAlpha.a;
    return alpha >= geom.alphaTestRef;
}

float3 ShadeCommittedHit(uint instId, uint geomIdx, uint primIdx, float2 bary, float3x4 objToWorld,
                         float3 rayOrigin, float3 rayDir, float hitT, float roughness)
{
    RtInstanceMeta inst = g_rtInstances[instId];
    RtGeometryMeta geom = g_rtGeometries[inst.geomBase + geomIdx];
    float w0 = 1.0f - bary.x - bary.y;
    float w1 = bary.x;
    float w2 = bary.y;
    float mip = clamp(log2(max(hitT * (0.0025f + roughness * 0.025f), 1.0f)), 0.0f, 6.0f);
    float3 hitPos = rayOrigin + rayDir * hitT;
    bool isUnlit = (geom.matFlags & SLW_MAT_UNLIT) != 0u;

    if (inst.geomClass == SLW_RT_CLASS_WORLD || inst.geomClass == SLW_RT_CLASS_SKY3D_WORLD)
    {
        uint3 idx = FetchTriangleIndices(1u, geom, primIdx);
        float2 uv0 = asfloat(g_rtGeoBuffers[0].Load2(idx.x * 32u + 16u));
        float2 uv1 = asfloat(g_rtGeoBuffers[0].Load2(idx.y * 32u + 16u));
        float2 uv2 = asfloat(g_rtGeoBuffers[0].Load2(idx.z * 32u + 16u));
        float2 baseUv = uv0 * w0 + uv1 * w1 + uv2 * w2;

        float4 albedo = g_textures[NonUniformResourceIndex(geom.baseTexIndex)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], baseUv, mip);

        bool needBlend = (geom.matFlags & (SLW_MAT_DISPLACEMENT | SLW_MAT_4WAY_BLEND)) != 0u &&
                         (geom.matFlags & SLW_MAT_HAS_BASE2) != 0u;
        bool isSky3D = (inst.geomClass == SLW_RT_CLASS_SKY3D_WORLD) || ((geom.matFlags & SLW_MAT_SKY3D) != 0u);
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

        float3 rgb = baseRgb;
        if (!isUnlit)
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
                float3 worldN = normalize(mul((float3x3)objToWorld, objN));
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
        return EvalFog(hitPos, hitT, rgb, fogFlags);
    }

    bool isSkinned = (inst.geomClass == SLW_RT_CLASS_SKINNED_PROP);
    uint vbSlot = isSkinned ? 4u : 2u;
    uint ibSlot = isSkinned ? 5u : 3u;
    uint stride = isSkinned ? 32u : 28u;
    uint3 idx = FetchTriangleIndices(ibSlot, geom, primIdx);

    float2 uv0 = asfloat(g_rtGeoBuffers[vbSlot].Load2(idx.x * stride + 16u));
    float2 uv1 = asfloat(g_rtGeoBuffers[vbSlot].Load2(idx.y * stride + 16u));
    float2 uv2 = asfloat(g_rtGeoBuffers[vbSlot].Load2(idx.z * stride + 16u));
    float2 uv = uv0 * w0 + uv1 * w1 + uv2 * w2;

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

    bool isSky3D = !isSkinned && ((inst.geomClass == SLW_RT_CLASS_SKY3D_PROP) || ((geom.matFlags & SLW_MAT_SKY3D) != 0u));
    float3 rgb = baseRgb;
    if (!isUnlit)
    {
        float3 n0 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[vbSlot].Load(idx.x * stride + 12u)));
        float3 n1 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[vbSlot].Load(idx.y * stride + 12u)));
        float3 n2 = DecodeOctSnorm(DecodeSnorm16x2(g_rtGeoBuffers[vbSlot].Load(idx.z * stride + 12u)));
        float3 worldN = normalize(mul((float3x3)objToWorld, normalize(n0 * w0 + n1 * w1 + n2 * w2)));

        float3 irr;
        if (!isSkinned && (geom.matFlags & SLW_MAT_PROP_VHV) != 0u)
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
            bool includeBaked = isSkinned || ((geom.matFlags & SLW_MAT_PROP_VHV) == 0u);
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
    return EvalFog(hitPos, hitT, rgb, fogFlags);
}

bool TraceRayQueryTlas(uint tlasSlot, RayDesc ray, out uint instId, out uint geomIdx, out uint primIdx,
                       out float2 bary, out float3x4 objToWorld, out float hitT)
{
    RayQuery<RAY_FLAG_NONE> rq;
    rq.TraceRayInline(g_tlas[tlasSlot], RAY_FLAG_NONE, 0xFFu, ray);
    while (rq.Proceed())
    {
        if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            if (PassesCandidateAlphaTest(rq.CandidateInstanceID(), rq.CandidateGeometryIndex(),
                                         rq.CandidatePrimitiveIndex(), rq.CandidateTriangleBarycentrics()))
            {
                rq.CommitNonOpaqueTriangleHit();
            }
        }
    }
    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        instId = rq.CommittedInstanceID();
        geomIdx = rq.CommittedGeometryIndex();
        primIdx = rq.CommittedPrimitiveIndex();
        bary = rq.CommittedTriangleBarycentrics();
        objToWorld = rq.CommittedObjectToWorld3x4();
        hitT = rq.CommittedRayT();
        return true;
    }
    instId = 0u;
    geomIdx = 0u;
    primIdx = 0u;
    bary = 0.0f;
    objToWorld = (float3x4)0;
    hitT = g_pc.maxReflectDist;
    return false;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    uint2 px = id.xy;
    if (px.x >= g_pc.traceExtent.x || px.y >= g_pc.traceExtent.y) return;

    bool halfRes = (g_pc.flags & 2u) != 0u;
    uint2 srcPx = halfRes ? min(px * 2u, g_pc.fullExtent - 1u) : px;

    float4 nMask = g_textures[g_pc.normalMaskTexIdx].Load(int3(srcPx, 0));
    float roughness = saturate(nMask.b);
    if (nMask.w <= 1e-3f || roughness > 0.75f)
    {
        g_rwTex2D[g_pc.outRwSlot][px] = 0.0f;
        g_rwTex2DFloat[g_pc.hitDistRwSlot][px] = 0.0f;
        return;
    }

    float rawD = g_textures[g_pc.depthTexIdx].Load(int3(srcPx, 0)).r;
    if (rawD >= 0.99999f)
    {
        g_rwTex2D[g_pc.outRwSlot][px] = 0.0f;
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
    float maxDist = lerp(g_pc.maxReflectDist, min(g_pc.maxReflectDist, 1024.0f),
                         saturate((roughness - 0.15f) / 0.60f));

    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = R;
    ray.TMin = max(0.5f, viewDist * 0.001f);
    ray.TMax = maxDist;

    uint instId, geomIdx, primIdx;
    float2 bary;
    float3x4 objToWorld;
    float hitT = g_pc.maxReflectDist;
    float3 col;

    if (TraceRayQueryTlas(g_pc.tlasSlot, ray, instId, geomIdx, primIdx, bary, objToWorld, hitT))
    {
        col = ShadeCommittedHit(instId, geomIdx, primIdx, bary, objToWorld, origin, R, hitT, roughness);
    }
    else
    {
        hitT = g_pc.maxReflectDist;
        bool hitSky3D = false;
        if ((g_pc.flags & 1u) != 0u && roughness < 0.35f)
        {
            float skyScale = max(g_frame.viewportAndSkyScale.z, 1e-3f);
            RayDesc skyRay;
            skyRay.Origin = g_frame.skyCamPosAndFlags.xyz + (origin - g_frame.camPosAndTime.xyz) / skyScale;
            skyRay.Direction = R;
            skyRay.TMin = 0.05f;
            skyRay.TMax = g_pc.maxReflectDist;

            float skyHitT;
            if (TraceRayQueryTlas(3u, skyRay, instId, geomIdx, primIdx, bary, objToWorld, skyHitT))
            {
                col = ShadeCommittedHit(instId, geomIdx, primIdx, bary, objToWorld, skyRay.Origin, R, skyHitT, roughness);
                hitSky3D = true;
            }
        }
        if (!hitSky3D)
        {
            col = Sample2DSkyboxRt(R);
        }
    }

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

    float peak = max(col.r, max(col.g, col.b));
    if (peak > 2.5f)
    {
        col *= (2.5f + (peak - 2.5f) / (1.0f + (peak - 2.5f) * 0.5f)) / peak;
    }
    g_rwTex2D[g_pc.outRwSlot][px] = float4(col, confidence);
    g_rwTex2DFloat[g_pc.hitDistRwSlot][px] = hitT;
}
