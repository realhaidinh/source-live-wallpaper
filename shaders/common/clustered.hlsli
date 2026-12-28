#ifndef SLW_COMMON_CLUSTERED_HLSLI
#define SLW_COMMON_CLUSTERED_HLSLI

#include "common/types.hlsli"

uint GetClusterIndex(float2 fragCoordXY, float viewDepth)
{
    float2 vp = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
    uint dimsX = max(g_frame.clusterDimsAndCounts.x, 1u);
    uint dimsY = max(g_frame.clusterDimsAndCounts.y, 1u);
    uint dimsZ = max(g_frame.clusterDimsAndCounts.z, 1u);

    uint tileX = min(uint(max(fragCoordXY.x, 0.0f) / vp.x * float(dimsX)), dimsX - 1u);
    uint tileY = min(uint(max(fragCoordXY.y, 0.0f) / vp.y * float(dimsY)), dimsY - 1u);

    float zNear = max(g_frame.clusterZParams.x, 1e-3f);
    float zSliceF = log(max(viewDepth, zNear)) * g_frame.clusterZParams.z + g_frame.clusterZParams.w;
    uint tileZ = min(uint(max(zSliceF, 0.0f)), dimsZ - 1u);

    return tileX + tileY * dimsX + tileZ * (dimsX * dimsY);
}

float ComputeLightAttenuation(float dist, float distSq, GpuLightData light)
{
    float denom = light.constantAttn + light.linearAttn * dist + light.quadraticAttn * distSq;
    float atten = (denom > 1e-4f) ? rcp(denom) : 0.0f;
    if (light.radius > 0.0f)
    {
        float r2 = saturate(distSq / (light.radius * light.radius));
        float win = saturate(1.0f - r2 * r2);
        atten *= (win * win);
    }
    return atten;
}

float ComputeLightAttenuationSimpleR2(float distSq, float r2, float invDist, GpuLightData light)
{
    float denom = light.constantAttn + light.quadraticAttn * distSq;
    if (light.linearAttn != 0.0f)
    {
        denom += light.linearAttn * (distSq * invDist);
    }
    float atten = (denom > 1e-4f) ? rcp(denom) : 0.0f;
    float win = 1.0f - r2 * r2;
    return atten * (win * win);
}

float ComputeLightAttenuationSimple(float distSq, float invDist, GpuLightData light)
{
    float r2 = distSq / (light.radius * light.radius);
    if (r2 >= 1.0f) return 0.0f;
    return ComputeLightAttenuationSimpleR2(distSq, r2, invDist, light);
}

uint UnpackLightShadowSlot(uint flags)
{
    return (flags >> SLW_LIGHT_SHADOW_SLOT_SHIFT) & 0xFFu;
}

float ShadowIgn(float2 p)
{
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

// 8-tap Poisson disk PCF with subtle stable world-anchored rotation and slightly wider soft penumbra.
float SampleShadowSlotPcf(uint slotIdx, float3 worldPos, float3 N)
{
    if (slotIdx >= SLW_MAX_SHADOW_SLOTS || slotIdx == SLW_INVALID_SHADOW_SLOT)
    {
        return 1.0f;
    }
    ShadowSlotData slot = g_shadowSlots[slotIdx];
    float normalOffset = slot.params.y;
    float bias = slot.params.x;
    float texelSize = slot.params.z;

    float3 biasedPos = worldPos + N * normalOffset;
    float4 lp = mul(slot.lightViewProj, float4(biasedPos, 1.0f));
    if (lp.w <= 1e-5f)
    {
        return 1.0f;
    }
    float3 ndc = lp.xyz / lp.w;
    if (ndc.x < -1.0f || ndc.x > 1.0f || ndc.y < -1.0f || ndc.y > 1.0f || ndc.z < 0.0f || ndc.z > 1.0f)
    {
        return 1.0f;
    }

    // Vulkan clip Y maps to [0,1] via negative-height viewport:
    float2 localUv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    float2 atlasUv = slot.uvRect.xy + localUv * slot.uvRect.zw;
    float2 uvMin = slot.uvRect.xy + float2(texelSize, texelSize);
    float2 uvMax = slot.uvRect.xy + slot.uvRect.zw - float2(texelSize, texelSize);
    float cmpZ = saturate(ndc.z - bias);

    // Per-texel rotation anchored in shadow-UV space avoids swimming/shimmer without TAA.
    float angle = ShadowIgn(floor(atlasUv / max(texelSize, 1e-6f))) * 6.2831853f;
    float ca = cos(angle);
    float sa = sin(angle);
    float2x2 rot = float2x2(ca, -sa, sa, ca);
    float filterRadius = texelSize * 1.65f;

    static const float2 kPoisson8[8] = {
        float2(-0.326212f, -0.405810f),
        float2(-0.840144f, -0.073580f),
        float2(-0.695914f,  0.457137f),
        float2(-0.203345f,  0.620716f),
        float2( 0.962340f, -0.194983f),
        float2( 0.473434f, -0.480026f),
        float2( 0.519456f,  0.767022f),
        float2( 0.185461f, -0.893124f)
    };
    float sum = 0.0f;
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
    {
        float2 offs = mul(rot, kPoisson8[i]) * filterRadius;
        float2 sampleUv = clamp(atlasUv + offs, uvMin, uvMax);
        sum += g_shadowAtlas.SampleCmpLevelZero(g_shadowSamplers[SLW_SAMPLER_SHADOW_COMPARE], sampleUv, cmpZ);
    }
    return sum * 0.125f;
}

// Contact mode stores camera depth in the shadow binding. Test visibility while shading
// the receiver, before adding local lights, emission, reflections or atmospheric scattering.
float ContactVisibility(float3 worldPos, float3 N, float viewDepth)
{
    float facing = dot(N, g_frame.sunDirAndIntensity.xyz);
    if (facing <= 0.0f || viewDepth >= 2560.0f) return 1.0f;
    ShadowSlotData camera = g_shadowSlots[0];
    float4 start = mul(camera.lightViewProj, float4(worldPos, 1.0f));
    float2 size = g_frame.viewportAndSkyScale.xy;
    float2 pixel = (start.xy / max(start.w, 1e-4f) * float2(0.5f, -0.5f) + 0.5f) * size;
    float jitter = ShadowIgn(floor(pixel));
    float bias = max(1.0f, viewDepth * 0.002f);
    float2 planes = g_frame.clusterZParams.xy;
    [loop]
    for (int i = 0; i < 12; ++i)
    {
        float t = (float(i) + 0.5f + jitter * 0.5f) / 12.0f;
        float4 clip = start + camera.params * t;
        if (clip.w <= planes.x || any(abs(clip.xy) >= clip.w)) break;
        int2 px = min(int2((clip.xy / clip.w * float2(0.5f, -0.5f) + 0.5f) * size), int2(size) - 1);
        float raw = g_shadowAtlas.Load(int3(px, 0));
        float sceneZ = planes.x * planes.y / max(planes.y - raw * (planes.y - planes.x), 1e-4f);
        float gap = clip.w - sceneZ;
        if (gap > bias && gap < 14.0f)
        {
            float fade = (1.0f - smoothstep(1024.0f, 2560.0f, viewDepth)) * smoothstep(0.0f, 0.25f, facing);
            return 1.0f - 0.45f * fade * (1.0f - t) * (1.0f - t);
        }
    }
    return 1.0f;
}

#if defined(SLW_RT_CONTACT) && !defined(SLW_MONITOR_CAMERA) && !defined(SLW_PLANAR_CLIP)
float RtContactVisibility(float3 worldPos, float3 N, float viewDepth)
{
    float3 sunDir = g_frame.sunDirAndIntensity.xyz;
    float facing = dot(N, sunDir);
    if (facing <= 0.0f || viewDepth >= 2560.0f) return 1.0f;

    uint tlasSlot = (g_frame.shadowAndVolMeta.w >> SLW_FRAME_META_TLAS_SLOT_SHIFT) & 3u;
    RayDesc ray;
    ray.Origin = worldPos + N * max(0.35f, viewDepth * 0.0008f);
    ray.Direction = sunDir;
    ray.TMin = max(0.25f, viewDepth * 0.0005f);
    ray.TMax = 56.0f;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(g_tlas[tlasSlot], 0u, 0xFFu, ray);
    q.Proceed();

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        float tNorm = saturate(q.CommittedRayT() / 56.0f);
        float fade = (1.0f - smoothstep(1024.0f, 2560.0f, viewDepth)) * smoothstep(0.0f, 0.25f, facing);
        return 1.0f - 0.45f * fade * (1.0f - tNorm) * (1.0f - tNorm);
    }
    return 1.0f;
}
#endif

float SampleSunVisibility(float3 worldPos, float3 N, float viewDepth, bool baked = false)
{
#if defined(SLW_RT_CONTACT) && !defined(SLW_MONITOR_CAMERA) && !defined(SLW_PLANAR_CLIP)
    if ((g_frame.shadowAndVolMeta.w & SLW_FRAME_META_RT_CONTACT) != 0u)
        return RtContactVisibility(worldPos, N, viewDepth);
#endif
#if !defined(SLW_MONITOR_CAMERA) && !defined(SLW_PLANAR_CLIP)
    if ((g_frame.shadowAndVolMeta.w & SLW_FRAME_META_CONTACT) != 0u)
        return ContactVisibility(worldPos, N, viewDepth);
#endif
#ifdef SLW_PROP_SIMPLE
    const uint cascadeCount = 0u;
#else
    uint cascadeCount = g_frame.shadowAndVolMeta.x;
#endif
    if (cascadeCount == 0u || viewDepth > g_frame.csmSplits.w)
    {
        return 1.0f;
    }
    uint slotOffset = g_frame.shadowAndVolMeta.y + (baked ? cascadeCount : 0u);
    uint c = 0u;
    if (cascadeCount > 1u && viewDepth > g_frame.csmSplits.x) c = 1u;
    if (cascadeCount > 2u && viewDepth > g_frame.csmSplits.y) c = 2u;

    float s0 = SampleShadowSlotPcf(slotOffset + c, worldPos, N);

    // Smooth cross-fade across the final 10% of each cascade to eliminate hard transition seams.
    if (c + 1u < cascadeCount)
    {
        float splitDist = (c == 0u) ? g_frame.csmSplits.x : g_frame.csmSplits.y;
        float blendWidth = max(splitDist * 0.10f, 16.0f);
        if (viewDepth > splitDist - blendWidth)
        {
            float t = saturate((viewDepth - (splitDist - blendWidth)) / blendWidth);
            float s1 = SampleShadowSlotPcf(slotOffset + c + 1u, worldPos, N);
            return lerp(s0, s1, t);
        }
    }
    else
    {
        float maxDist = g_frame.csmSplits.w;
        float fadeStart = maxDist * 0.88f;
        if (viewDepth > fadeStart)
        {
            return lerp(s0, 1.0f, saturate((viewDepth - fadeStart) / max(maxDist - fadeStart, 1.0f)));
        }
    }
    return s0;
}

float3 ShadowBakedDiffuse(float3 baked, float3 worldPos, float3 N, float viewDepth, uint flags)
{
#if !defined(SLW_PLANAR_CLIP) && !defined(SLW_MONITOR_CAMERA)
    if ((flags & SLW_MAT_SKY3D) != 0u || (g_frame.shadowAndVolMeta.x == 0u &&
        (g_frame.shadowAndVolMeta.w & (SLW_FRAME_META_CONTACT | SLW_FRAME_META_RT_CONTACT)) == 0u)) return baked;
    float facing = saturate(dot(N, g_frame.sunDirAndIntensity.xyz));
    if (facing <= 0.0f) return baked;
    // BSP/VHV do not separate sunlight from ambient. Limit the estimated direct term
    // by incident sunlight and reserve at least half of the baked indirect illumination.
    float3 direct = min(baked * 0.5f, g_frame.sunColorAndRoughness.rgb * (g_frame.sunDirAndIntensity.w * facing));
    return baked - direct * (1.0f - SampleSunVisibility(worldPos, N, viewDepth, true));
#else
    return baked;
#endif
}

// Fast 1-tap shadow lookup with zero surface normal offset (for air/froxel volumetric scattering).
float SampleShadowSlot1TapAir(uint slotIdx, float3 worldPos)
{
    if (slotIdx >= SLW_MAX_SHADOW_SLOTS || slotIdx == SLW_INVALID_SHADOW_SLOT)
    {
        return 1.0f;
    }
    ShadowSlotData slot = g_shadowSlots[slotIdx];
    float4 lp = mul(slot.lightViewProj, float4(worldPos, 1.0f));
    if (lp.w <= 1e-5f)
    {
        return 1.0f;
    }
    float3 ndc = lp.xyz / lp.w;
    if (ndc.x < -1.0f || ndc.x > 1.0f || ndc.y < -1.0f || ndc.y > 1.0f || ndc.z < 0.0f || ndc.z > 1.0f)
    {
        return 1.0f;
    }
    float2 localUv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    float2 atlasUv = slot.uvRect.xy + localUv * slot.uvRect.zw;
    float texelSize = slot.params.z;
    float2 uvMin = slot.uvRect.xy + float2(texelSize, texelSize);
    float2 uvMax = slot.uvRect.xy + slot.uvRect.zw - float2(texelSize, texelSize);
    float cmpZ = saturate(ndc.z - slot.params.x);
    return g_shadowAtlas.SampleCmpLevelZero(g_shadowSamplers[SLW_SAMPLER_SHADOW_COMPARE], clamp(atlasUv, uvMin, uvMax), cmpZ);
}

float SampleSunCsmShadow1TapAir(float3 worldPos, float viewDepth)
{
    uint cascadeCount = g_frame.shadowAndVolMeta.x;
    if (cascadeCount == 0u || viewDepth > g_frame.csmSplits.w)
    {
        return 1.0f;
    }
    uint slotOffset = g_frame.shadowAndVolMeta.y;
    uint c = 0u;
    if (cascadeCount > 1u && viewDepth > g_frame.csmSplits.x) c = 1u;
    if (cascadeCount > 2u && viewDepth > g_frame.csmSplits.y) c = 2u;
    return SampleShadowSlot1TapAir(slotOffset + c, worldPos);
}

// Lean diffuse evaluation for clustered point/spot lights with NO shadow/cookie flags.
// Assumes cluster_cull_cs already filtered ENABLED, type != DIRECTIONAL, and radius > 0.
float3 EvalClusterLightDiffuseSimple(GpuLightData light, float3 worldPos, float3 N)
{
    float3 toLight = light.position - worldPos;
    float distSq = max(dot(toLight, toLight), 1.0f);
    float radSq = light.radius * light.radius;
    if (distSq >= radSq) return float3(0.0f, 0.0f, 0.0f);
    float ndotlRaw = dot(N, toLight);
    if (ndotlRaw <= 0.0f) return float3(0.0f, 0.0f, 0.0f);

    float invDist = rsqrt(distSq);
    float ndotl = min(ndotlRaw * invDist, 1.0f);
    if (ndotl <= 1e-4f) return float3(0.0f, 0.0f, 0.0f);

    float cone = 1.0f;
    if (light.type == SLW_LIGHT_SPOT)
    {
        float stopDot = f16tof32(light.packedSpotDots & 0xFFFFu);
        float stopDot2 = f16tof32((light.packedSpotDots >> 16u) & 0xFFFFu);
        float coneCos = dot(-toLight * invDist, light.spotDir);
        cone = smoothstep(stopDot2, max(stopDot, stopDot2 + 1e-4f), coneCos);
        if (cone <= 0.0f) return float3(0.0f, 0.0f, 0.0f);
    }

    float r2 = distSq / radSq;
    float atten = ComputeLightAttenuationSimpleR2(distSq, r2, invDist, light) * cone;
    return light.color * (ndotl * atten);
}

// Lean diffuse + Phong specular evaluation for clustered point/spot lights with NO shadow/cookie flags.
void EvalClusterLightDiffSpecSimple(
    GpuLightData light,
    float3 worldPos,
    float3 N,
    float3 V,
    float phongExp,
    inout float3 outDiff,
    inout float3 outSpec)
{
    float3 toLight = light.position - worldPos;
    float distSq = max(dot(toLight, toLight), 1.0f);
    float radSq = light.radius * light.radius;
    if (distSq >= radSq) return;
    float ndotlRaw = dot(N, toLight);
    if (ndotlRaw <= 0.0f) return;

    float invDist = rsqrt(distSq);
    float ndotl = min(ndotlRaw * invDist, 1.0f);
    if (ndotl <= 1e-4f) return;
    float3 L = toLight * invDist;

    float cone = 1.0f;
    if (light.type == SLW_LIGHT_SPOT)
    {
        float stopDot = f16tof32(light.packedSpotDots & 0xFFFFu);
        float stopDot2 = f16tof32((light.packedSpotDots >> 16u) & 0xFFFFu);
        float coneCos = dot(-L, light.spotDir);
        cone = smoothstep(stopDot2, max(stopDot, stopDot2 + 1e-4f), coneCos);
        if (cone <= 0.0f) return;
    }

    float r2 = distSq / radSq;
    float atten = ComputeLightAttenuationSimpleR2(distSq, r2, invDist, light) * cone;
    float3 rad = light.color * (ndotl * atten);
    outDiff += rad;

    float3 hSum = L + V;
    float hLenSq = dot(hSum, hSum);
    float3 H = (hLenSq > 1e-8f) ? (hSum * rsqrt(hLenSq)) : N;
    float spec = pow(saturate(dot(N, H)), phongExp);
    outSpec += rad * spec;
}

float3 SampleProjectedCookie(uint flags, float3 worldPos)
{
    uint slotIdx = UnpackLightShadowSlot(flags);
    if (slotIdx >= SLW_MAX_SHADOW_SLOTS || slotIdx == SLW_INVALID_SHADOW_SLOT)
        return float3(1.0f, 1.0f, 1.0f);

    ShadowSlotData slot = g_shadowSlots[slotIdx];
    float4 lp = mul(slot.lightViewProj, float4(worldPos, 1.0f));
    if (lp.w <= 1e-4f) return float3(0.0f, 0.0f, 0.0f);
    float3 ndc = lp.xyz / lp.w;
    if (any(abs(ndc.xy) > 1.0f) || ndc.z < 0.0f || ndc.z > 1.0f)
        return float3(0.0f, 0.0f, 0.0f);

    float2 projUv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    uint cookieIdx = (asuint(slot.params.w) >> 16u) & 0xFFFFu;
    if (cookieIdx != 0xFFFFu)
    {
        return g_textures[NonUniformResourceIndex(cookieIdx)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], projUv, 0.0f).rgb;
    }
    // Soft radial flashlight fallback when no VTF was provided.
    return saturate(1.0f - dot(ndc.xy, ndc.xy)).xxx;
}

float3 EvalClusterLightDiffuse(GpuLightData light, float3 worldPos, float3 N)
{
    if ((light.flags & SLW_LIGHT_FLAG_ENABLED) == 0u) return float3(0.0f, 0.0f, 0.0f);

    if (light.type == SLW_LIGHT_DIRECTIONAL)
    {
        float ndotl = saturate(dot(N, light.position));
        return light.color * ndotl;
    }

    float3 toLight = light.position - worldPos;
    float distSq = max(dot(toLight, toLight), 1.0f);
    if (light.radius > 0.0f && distSq >= light.radius * light.radius) return float3(0.0f, 0.0f, 0.0f);

    float invDist = rsqrt(distSq);
    float3 L = toLight * invDist;
    float ndotl = saturate(dot(N, L));
    if (ndotl <= 1e-4f) return float3(0.0f, 0.0f, 0.0f);

    float cone = 1.0f;
    if (light.type == SLW_LIGHT_SPOT)
    {
        float stopDot = f16tof32(light.packedSpotDots & 0xFFFFu);
        float stopDot2 = f16tof32((light.packedSpotDots >> 16u) & 0xFFFFu);
        float coneCos = dot(-L, light.spotDir);
        cone = smoothstep(stopDot2, max(stopDot, stopDot2 + 1e-4f), coneCos);
        if (cone <= 0.0f) return float3(0.0f, 0.0f, 0.0f);
    }

    float dist = distSq * invDist;
    float atten = ComputeLightAttenuation(dist, distSq, light) * cone;
    float3 cookieTint = float3(1.0f, 1.0f, 1.0f);
    if ((light.flags & SLW_LIGHT_FLAG_PROJECTED_TEX) != 0u)
    {
        cookieTint = SampleProjectedCookie(light.flags, worldPos);
    }
    float shadow = 1.0f;
    if ((light.flags & SLW_LIGHT_FLAG_CASTS_SHADOW) != 0u)
    {
        uint slotIdx = UnpackLightShadowSlot(light.flags);
        if (slotIdx != SLW_INVALID_SHADOW_SLOT)
        {
            shadow = SampleShadowSlotPcf(slotIdx, worldPos, N);
        }
    }
    return light.color * cookieTint * (ndotl * atten * shadow);
}

bool HasLocalShadowOrCookie()
{
#if defined(SLW_PROP_SIMPLE) || defined(SLW_WORLD_LOCAL)
    return false;
#else
    return (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_LOCAL_SHADOW_OR_COOKIE) != 0u;
#endif
}

// Broadcast light indices only when the active lanes use the same cluster.
// Mixed clusters each walk their own list without subgroup operations inside the loop.
float3 EvalClusteredWorldDiffuse(float2 fragCoordXY, float viewDepth, float3 worldPos, float3 N)
{
#ifdef SLW_MONITOR_CAMERA
    {
    float3 direct = float3(0.0f, 0.0f, 0.0f);
    uint count = min(g_frame.shadowAndVolMeta.y, SLW_MAX_GPU_LIGHTS);
    for (uint i = 0u; i < count; ++i)
    {
        GpuLightData light = g_lights[g_clusterIndices[SLW_MONITOR_LIGHT_INDEX_BASE + i]];
        if ((light.flags & SLW_LIGHT_FLAG_BAKED_LM) == 0u)
            direct += EvalClusterLightDiffuse(light, worldPos, N);
    }
    return direct;
    }
#endif
    // lightCountsAndFlags.w holds nonBakedPointSpotCount (sorted first in g_lights & g_clusterIndices).
    uint nonBakedCount = g_frame.lightCountsAndFlags.w;
    float3 accum = float3(0.0f, 0.0f, 0.0f);
    if (nonBakedCount > 0u)
    {
        bool hasSpecial = HasLocalShadowOrCookie();
        uint clusterIdx = GetClusterIndex(fragCoordXY, viewDepth);
        if (WaveActiveAllEqual(clusterIdx))
        {
            uint uCluster = WaveReadLaneFirst(clusterIdx);
            ClusterGridEntry entry = g_clusterGrid[uCluster];
            uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
            if (!hasSpecial)
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
                    if (lightIdx >= nonBakedCount) break;
                    accum += EvalClusterLightDiffuseSimple(g_lights[lightIdx], worldPos, N);
                }
            }
            else
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
                    if (lightIdx >= nonBakedCount) break;
                    accum += EvalClusterLightDiffuse(g_lights[lightIdx], worldPos, N);
                }
            }
        }
        else
        {
            ClusterGridEntry entry = g_clusterGrid[clusterIdx];
            uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
            if (!hasSpecial)
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = g_clusterIndices[entry.offset + i];
                    if (lightIdx >= nonBakedCount) break;
                    accum += EvalClusterLightDiffuseSimple(g_lights[lightIdx], worldPos, N);
                }
            }
            else
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = g_clusterIndices[entry.offset + i];
                    if (lightIdx >= nonBakedCount) break;
                    accum += EvalClusterLightDiffuse(g_lights[lightIdx], worldPos, N);
                }
            }
        }
    }

    // Non-baked directional lights (if any)
    if ((g_frame.shadowAndVolMeta.w & SLW_FRAME_META_HAS_NONBAKED_DIR) != 0u)
    {
        uint dirOffset = g_frame.lightCountsAndFlags.z;
        uint dirCount = min(g_frame.lightCountsAndFlags.y, SLW_MAX_DIRECTIONAL_LIGHTS);
        for (uint d = 0u; d < dirCount; ++d)
        {
            GpuLightData light = g_lights[dirOffset + d];
            if ((light.flags & SLW_LIGHT_FLAG_BAKED_LM) != 0u) continue;
#ifdef SLW_WORLD_LOCAL
            // The renderer packs only directional lights after dirOffset. Avoid inlining the spot shadow path.
            if ((light.flags & SLW_LIGHT_FLAG_ENABLED) != 0u)
                accum += light.color * saturate(dot(N, light.position));
#else
            accum += EvalClusterLightDiffuse(light, worldPos, N);
#endif
        }
    }
    return accum;
}

float3 EvalClusteredPropIrradiance(float2 fragCoordXY, float viewDepth, float3 worldPos, float3 N)
{
#ifdef SLW_MONITOR_CAMERA
    {
    float3 direct = float3(0.0f, 0.0f, 0.0f);
    uint count = min(g_frame.shadowAndVolMeta.y, SLW_MAX_GPU_LIGHTS);
    for (uint i = 0u; i < count; ++i)
        direct += EvalClusterLightDiffuse(g_lights[g_clusterIndices[SLW_MONITOR_LIGHT_INDEX_BASE + i]], worldPos, N);
    return direct;
    }
#endif
    if (g_frame.lightCountsAndFlags.x == 0u) return float3(0.0f, 0.0f, 0.0f);

    float3 accum = float3(0.0f, 0.0f, 0.0f);

    // Directional lights evaluated globally so props always receive sun/skylight.
    // Skip 8-tap sun CSM PCF when surface faces away from the sun (bit-identical output).
    uint dirOffset = g_frame.lightCountsAndFlags.z;
    uint dirCount = min(g_frame.lightCountsAndFlags.y, SLW_MAX_DIRECTIONAL_LIGHTS);
    for (uint d = 0u; d < dirCount; ++d)
    {
        GpuLightData dLight = g_lights[dirOffset + d];
        if ((dLight.flags & SLW_LIGHT_FLAG_ENABLED) == 0u) continue;
        float ndotl = saturate(dot(N, dLight.position));
        if (ndotl <= 1e-4f) continue;
        float s = (d == 0u) ? SampleSunVisibility(worldPos, N, viewDepth) : 1.0f;
        accum += dLight.color * (ndotl * s);
    }

    // Clustered point & spot lights (both baked BspWorldLights and dynamic/stress lights).
    if (dirOffset > 0u)
    {
        bool hasSpecial = HasLocalShadowOrCookie();
        uint clusterIdx = GetClusterIndex(fragCoordXY, viewDepth);
        if (WaveActiveAllEqual(clusterIdx))
        {
            uint uCluster = WaveReadLaneFirst(clusterIdx);
            ClusterGridEntry entry = g_clusterGrid[uCluster];
            uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
            if (!hasSpecial)
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
                    accum += EvalClusterLightDiffuseSimple(g_lights[lightIdx], worldPos, N);
                }
            }
            else
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
                    accum += EvalClusterLightDiffuse(g_lights[lightIdx], worldPos, N);
                }
            }
        }
        else
        {
            ClusterGridEntry entry = g_clusterGrid[clusterIdx];
            uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
            if (!hasSpecial)
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = g_clusterIndices[entry.offset + i];
                    accum += EvalClusterLightDiffuseSimple(g_lights[lightIdx], worldPos, N);
                }
            }
            else
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = g_clusterIndices[entry.offset + i];
                    accum += EvalClusterLightDiffuse(g_lights[lightIdx], worldPos, N);
                }
            }
        }
    }
    return accum;
}

// Reuse incident radiance including the projected cookie and visibility for both Phong paths.
float3 PhongFromDiffuse(float3 diffuse, GpuLightData light, float3 worldPos, float3 N, float3 V, float phongExp)
{
    float3 toLight = light.position - worldPos;
    float3 L = light.type == SLW_LIGHT_DIRECTIONAL ? light.position : toLight * rsqrt(max(dot(toLight, toLight), 1.0f));
    float3 hSum = L + V;
    float hLenSq = dot(hSum, hSum);
    float3 H = (hLenSq > 1e-8f) ? (hSum * rsqrt(hLenSq)) : N;
    return diffuse * pow(saturate(dot(N, H)), max(phongExp, 1.0f));
}

float3 EvalClusterLightSpecular(GpuLightData light, float3 worldPos, float3 N, float3 V, float phongExp)
{
    return PhongFromDiffuse(EvalClusterLightDiffuse(light, worldPos, N), light, worldPos, N, V, phongExp);
}

// Single-pass clustered diffuse + Phong specular for VertexLitGeneric props with $phong.
// Cuts cluster/light loads, rsqrt, attenuation, and spot-cone math in half vs separate loops.
void EvalClusteredPropDiffuseAndSpecular(
    float2 fragCoordXY,
    float viewDepth,
    float3 worldPos,
    float3 N,
    float3 V,
    float phongExp,
    out float3 outDiffuse,
    out float3 outSpec)
{
#ifdef SLW_MONITOR_CAMERA
    {
    outDiffuse = float3(0.0f, 0.0f, 0.0f);
    outSpec = float3(0.0f, 0.0f, 0.0f);
    uint count = min(g_frame.shadowAndVolMeta.y, SLW_MAX_GPU_LIGHTS);
    for (uint i = 0u; i < count; ++i)
    {
        GpuLightData light = g_lights[g_clusterIndices[SLW_MONITOR_LIGHT_INDEX_BASE + i]];
        outDiffuse += EvalClusterLightDiffuse(light, worldPos, N);
        outSpec += EvalClusterLightSpecular(light, worldPos, N, V, max(phongExp, 1.0f));
    }
    return;
    }
#endif
    outDiffuse = float3(0.0f, 0.0f, 0.0f);
    outSpec = float3(0.0f, 0.0f, 0.0f);
    if (g_frame.lightCountsAndFlags.x == 0u) return;

    float safePhongExp = max(phongExp, 1.0f);
    uint dirOffset = g_frame.lightCountsAndFlags.z;
    uint dirCount = min(g_frame.lightCountsAndFlags.y, SLW_MAX_DIRECTIONAL_LIGHTS);
    for (uint d = 0u; d < dirCount; ++d)
    {
        GpuLightData dLight = g_lights[dirOffset + d];
        if ((dLight.flags & SLW_LIGHT_FLAG_ENABLED) == 0u) continue;
        float ndotl = saturate(dot(N, dLight.position));
        if (ndotl <= 1e-4f) continue;
        float s = (d == 0u) ? SampleSunVisibility(worldPos, N, viewDepth) : 1.0f;
        outDiffuse += dLight.color * (ndotl * s);

        float3 hSum = dLight.position + V;
        float hLenSq = dot(hSum, hSum);
        float3 H = (hLenSq > 1e-8f) ? (hSum * rsqrt(hLenSq)) : N;
        outSpec += dLight.color * (pow(saturate(dot(N, H)), safePhongExp) * ndotl * s);
    }

    if (dirOffset > 0u)
    {
        bool hasSpecial = HasLocalShadowOrCookie();
        uint clusterIdx = GetClusterIndex(fragCoordXY, viewDepth);
        if (WaveActiveAllEqual(clusterIdx))
        {
            uint uCluster = WaveReadLaneFirst(clusterIdx);
            ClusterGridEntry entry = g_clusterGrid[uCluster];
            uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
            if (!hasSpecial)
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
                    EvalClusterLightDiffSpecSimple(
                        g_lights[lightIdx], worldPos, N, V, safePhongExp, outDiffuse, outSpec);
                }
            }
            else
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
                    GpuLightData light = g_lights[lightIdx];
                    float3 diffuse = EvalClusterLightDiffuse(light, worldPos, N);
                    outDiffuse += diffuse;
                    outSpec += PhongFromDiffuse(diffuse, light, worldPos, N, V, safePhongExp);
                }
            }
        }
        else
        {
            ClusterGridEntry entry = g_clusterGrid[clusterIdx];
            uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
            if (!hasSpecial)
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = g_clusterIndices[entry.offset + i];
                    EvalClusterLightDiffSpecSimple(
                        g_lights[lightIdx], worldPos, N, V, safePhongExp, outDiffuse, outSpec);
                }
            }
            else
            {
                for (uint i = 0u; i < maxCount; ++i)
                {
                    uint lightIdx = g_clusterIndices[entry.offset + i];
                    GpuLightData light = g_lights[lightIdx];
                    float3 diffuse = EvalClusterLightDiffuse(light, worldPos, N);
                    outDiffuse += diffuse;
                    outSpec += PhongFromDiffuse(diffuse, light, worldPos, N, V, safePhongExp);
                }
            }
        }
    }
}

float3 EvalClusteredPropSpecular(float2 fragCoordXY, float viewDepth, float3 worldPos, float3 N, float3 V, float phongExp)
{
#ifdef SLW_MONITOR_CAMERA
    {
    float3 direct = float3(0.0f, 0.0f, 0.0f);
    uint count = min(g_frame.shadowAndVolMeta.y, SLW_MAX_GPU_LIGHTS);
    for (uint i = 0u; i < count; ++i)
        direct += EvalClusterLightSpecular(g_lights[g_clusterIndices[SLW_MONITOR_LIGHT_INDEX_BASE + i]], worldPos, N, V, phongExp);
    return direct;
    }
#endif
    if (g_frame.lightCountsAndFlags.x == 0u) return float3(0.0f, 0.0f, 0.0f);

    float3 accum = float3(0.0f, 0.0f, 0.0f);

    uint dirOffset = g_frame.lightCountsAndFlags.z;
    uint dirCount = min(g_frame.lightCountsAndFlags.y, SLW_MAX_DIRECTIONAL_LIGHTS);
    for (uint d = 0u; d < dirCount; ++d)
    {
        float visibility = d == 0u ? SampleSunVisibility(worldPos, N, viewDepth) : 1.0f;
        accum += EvalClusterLightSpecular(g_lights[dirOffset + d], worldPos, N, V, phongExp) * visibility;
    }

    if (dirOffset > 0u)
    {
        uint clusterIdx = GetClusterIndex(fragCoordXY, viewDepth);
        if (WaveActiveAllEqual(clusterIdx))
        {
            uint uCluster = WaveReadLaneFirst(clusterIdx);
            ClusterGridEntry entry = g_clusterGrid[uCluster];
            uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
            for (uint i = 0u; i < maxCount; ++i)
            {
                uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
                accum += EvalClusterLightSpecular(g_lights[lightIdx], worldPos, N, V, phongExp);
            }
        }
        else
        {
            ClusterGridEntry entry = g_clusterGrid[clusterIdx];
            uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
            for (uint i = 0u; i < maxCount; ++i)
            {
                uint lightIdx = g_clusterIndices[entry.offset + i];
                accum += EvalClusterLightSpecular(g_lights[lightIdx], worldPos, N, V, phongExp);
            }
        }
    }
    return accum;
}

float3 EvalClusterWaterLightSpecular(
    GpuLightData light,
    float3 worldPos,
    float3 N,
    float3 V,
    float ndotv,
    float a2,
    float k,
    float gv,
    float fresnel)
{
    if ((light.flags & SLW_LIGHT_FLAG_DYNAMIC) == 0u) return float3(0.0f, 0.0f, 0.0f);
    if ((light.flags & SLW_LIGHT_FLAG_BAKED_LM) != 0u) return float3(0.0f, 0.0f, 0.0f);

    float3 toLight = light.position - worldPos;
    float distSq = max(dot(toLight, toLight), 1.0f);
    if (distSq >= light.radius * light.radius) return float3(0.0f, 0.0f, 0.0f);

    float invDist = rsqrt(distSq);
    float3 L = toLight * invDist;
    float ndotl = saturate(dot(N, L));
    if (ndotl <= 1e-4f) return float3(0.0f, 0.0f, 0.0f);

    float cone = 1.0f;
    if (light.type == SLW_LIGHT_SPOT)
    {
        float stopDot = f16tof32(light.packedSpotDots & 0xFFFFu);
        float stopDot2 = f16tof32((light.packedSpotDots >> 16u) & 0xFFFFu);
        float coneCos = dot(-L, light.spotDir);
        cone = smoothstep(stopDot2, max(stopDot, stopDot2 + 1e-4f), coneCos);
        if (cone <= 0.0f) return float3(0.0f, 0.0f, 0.0f);
    }

    float atten = ComputeLightAttenuationSimple(distSq, invDist, light) * cone;

    float3 hSum = V + L;
    float hLenSq = dot(hSum, hSum);
    float3 H = (hLenSq > 1e-8f) ? (hSum * rsqrt(hLenSq)) : N;
    float ndoth = saturate(dot(N, H));
    float denom = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(3.14159265f * denom * denom, 1e-5f);
    float gl = ndotl / (ndotl * (1.0f - k) + k);
    float spec = (D * gv * gl) / max(4.0f * ndotv, 1e-4f);
    return light.color * (atten * spec * fresnel);
}

float3 EvalClusteredWaterSpecular(
    float2 fragCoordXY,
    float viewDepth,
    float3 worldPos,
    float3 N,
    float3 V,
    float roughness,
    float fresnel)
{
    uint nonBakedCount = g_frame.lightCountsAndFlags.w;
    if (nonBakedCount == 0u) return float3(0.0f, 0.0f, 0.0f);

    float ndotv = saturate(dot(N, V));
    if (ndotv <= 1e-4f) return float3(0.0f, 0.0f, 0.0f);

    float3 accum = float3(0.0f, 0.0f, 0.0f);
    uint clusterIdx = GetClusterIndex(fragCoordXY, viewDepth);
    float a = max(roughness * roughness, 1e-3f);
    float a2 = a * a;
    float k = ((roughness + 1.0f) * (roughness + 1.0f)) * 0.125f;
    float gv = ndotv / (ndotv * (1.0f - k) + k);

    if (WaveActiveAllEqual(clusterIdx))
    {
        uint uCluster = WaveReadLaneFirst(clusterIdx);
        ClusterGridEntry entry = g_clusterGrid[uCluster];
        uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
        for (uint i = 0u; i < maxCount; ++i)
        {
            uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
            if (lightIdx >= nonBakedCount) break;
            accum += EvalClusterWaterLightSpecular(g_lights[lightIdx], worldPos, N, V, ndotv, a2, k, gv, fresnel);
        }
    }
    else
    {
        ClusterGridEntry entry = g_clusterGrid[clusterIdx];
        uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
        for (uint i = 0u; i < maxCount; ++i)
        {
            uint lightIdx = g_clusterIndices[entry.offset + i];
            if (lightIdx >= nonBakedCount) break;
            accum += EvalClusterWaterLightSpecular(g_lights[lightIdx], worldPos, N, V, ndotv, a2, k, gv, fresnel);
        }
    }
    return accum;
}

float3 ApplyClusterDebugHeatmap(float3 color, float2 fragCoordXY, float viewDepth)
{
    if (g_frame.clusterDimsAndCounts.w == 0u) return color;

    uint clusterIdx = GetClusterIndex(fragCoordXY, viewDepth);
    uint count = g_clusterGrid[clusterIdx].count;
    if (count == 0u)
    {
        return lerp(color, float3(0.02f, 0.04f, 0.12f), 0.25f);
    }

    float t = saturate(float(count) / 32.0f);
    float3 heat;
    if (t < 0.33f)
    {
        heat = lerp(float3(0.0f, 0.15f, 1.0f), float3(0.0f, 0.9f, 0.9f), t / 0.33f);
    }
    else if (t < 0.66f)
    {
        heat = lerp(float3(0.0f, 0.9f, 0.2f), float3(1.0f, 0.9f, 0.0f), (t - 0.33f) / 0.33f);
    }
    else
    {
        heat = lerp(float3(1.0f, 0.9f, 0.0f), float3(1.0f, 0.05f, 0.05f), (t - 0.66f) / 0.34f);
    }
    return lerp(color, heat, 0.55f);
}

#endif
