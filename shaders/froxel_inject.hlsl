#include "common/types.hlsli"
#include "common/clustered.hlsli"

static const float PI = 3.14159265f;

float InterleavedGradientNoise(float2 p)
{
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

float HenyeyGreenstein(float cosTheta, float g)
{
    float g2 = g * g;
    float denom = max(1.0f + g2 - 2.0f * g * cosTheta, 1e-3f);
    return (1.0f - g2) / (4.0f * PI * denom * sqrt(denom));
}

[numthreads(8, 8, 4)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= SLW_FROXEL_X || id.y >= SLW_FROXEL_Y || id.z >= SLW_FROXEL_Z)
    {
        return;
    }

    float density = max(g_frame.volumetricParams.x, 0.0f);
    float aniso = clamp(g_frame.volumetricParams.y, -0.95f, 0.95f);
    float maxDist = max(g_frame.volumetricParams.z, 128.0f);
    float godrayStrength = max(g_frame.volumetricParams.w, 0.0f);
    bool resetHistory = ((g_frame.shadowAndVolMeta.w & 1u) != 0u);
    bool enableStaticLights = ((g_frame.shadowAndVolMeta.w & 4u) != 0u);
    bool hasSunCsm = (g_frame.shadowAndVolMeta.x > 0u);

    float zNear = max(g_frame.clusterZParams.x, 1.0f);
    float zFar = min(max(g_frame.clusterZParams.y, zNear + 1.0f), maxDist);

    float jitter = InterleavedGradientNoise(float2(id.xy) + float2(g_frame.camPosAndTime.w * 7.13f, id.z * 3.7f)) - 0.5f;
    float zNorm = saturate((float(id.z) + 0.5f + jitter * 0.5f) / float(SLW_FROXEL_Z));
    float viewDepth = SlwFroxelSliceToDepth(zNorm, zNear, zFar);

    float2 uv = (float2(id.xy) + 0.5f) / float2(SLW_FROXEL_X, SLW_FROXEL_Y);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);

    float4 farWorldH = mul(g_frame.invViewProj, float4(ndc, 1.0f, 1.0f));
    float3 farWorld = farWorldH.xyz / max(abs(farWorldH.w), 1e-5f);
    float3 camPos = g_frame.camPosAndTime.xyz;
    float3 rayDir = normalize(farWorld - camPos);
    float forwardDot = max(dot(rayDir, normalize(g_frame.camForwardAndDt.xyz)), 0.1f);
    float3 worldPos = camPos + rayDir * (viewDepth / forwardDot);

    float3 scatter = float3(0.0f, 0.0f, 0.0f);

    // Sun directional scattering with zero-normal-offset 1-tap CSM shadow occlusion.
    // Gently attenuate when shadows are disabled (no CSM) so unoccluded sunlight doesn't flood indoors.
    float sunInt = g_frame.sunDirAndIntensity.w;
    if (sunInt > 1e-4f && godrayStrength > 1e-4f)
    {
        float3 sunDir = normalize(g_frame.sunDirAndIntensity.xyz);
        float phase = HenyeyGreenstein(dot(rayDir, sunDir), aniso);
        float sunVis = hasSunCsm ? SampleSunCsmShadow1TapAir(worldPos, viewDepth) : 0.25f;
        scatter += g_frame.sunColorAndRoughness.rgb * (sunInt * godrayStrength * phase * sunVis * 0.18f);
    }

    // Local point / spot lights via clustered grid (zero-normal-offset 1-tap shadow lookup).
    uint dirOffset = g_frame.lightCountsAndFlags.z;
    if (dirOffset > 0u)
    {
        float2 fragXY = uv * max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
        uint clusterIdx = GetClusterIndex(fragXY, viewDepth);
        ClusterGridEntry entry = g_clusterGrid[clusterIdx];
        uint maxCount = min(entry.count, 64u);
        for (uint i = 0u; i < maxCount; ++i)
        {
            uint lightIdx = g_clusterIndices[entry.offset + i];
            GpuLightData light = g_lights[lightIdx];
            if ((light.flags & SLW_LIGHT_FLAG_ENABLED) == 0u) continue;
            if (!enableStaticLights && (light.flags & SLW_LIGHT_FLAG_BAKED_LM) != 0u) continue;
            if (light.type == SLW_LIGHT_DIRECTIONAL) continue;

            float3 toLight = light.position - worldPos;
            float distSq = max(dot(toLight, toLight), 16.0f);
            float dist = sqrt(distSq);
            if (light.radius > 0.0f && dist >= light.radius) continue;

            float3 L = toLight / dist;
            float atten = ComputeLightAttenuation(dist, distSq, light);
            if (light.type == SLW_LIGHT_SPOT)
            {
                float stopDot = f16tof32(light.packedSpotDots & 0xFFFFu);
                float stopDot2 = f16tof32((light.packedSpotDots >> 16u) & 0xFFFFu);
                float coneCos = dot(-L, light.spotDir);
                atten *= smoothstep(stopDot2, max(stopDot, stopDot2 + 1e-4f), coneCos);
            }
            if (atten <= 1e-4f) continue;

            float shadow = 1.0f;
            if ((light.flags & SLW_LIGHT_FLAG_CASTS_SHADOW) != 0u)
            {
                uint slotIdx = UnpackLightShadowSlot(light.flags);
                if (slotIdx != SLW_INVALID_SHADOW_SLOT)
                {
                    shadow = SampleShadowSlot1TapAir(slotIdx, worldPos);
                }
            }
            float phase = HenyeyGreenstein(dot(rayDir, L), aniso);
            scatter += light.color * (atten * phase * shadow * 0.65f);
        }
    }

    // No uniform ambient fog lift here: HL2's EvalFog already provides authored scene fog.
    float3 curScatter = min(max(scatter * density, 0.0f), float3(16.0f, 16.0f, 16.0f));
    float4 result = float4(curScatter, density);

    // Temporal reprojection of per-froxel (scatter, sigma_t) using previous view-space depth (prevClip.w).
    if (!resetHistory)
    {
        float unjitZNorm = (float(id.z) + 0.5f) / float(SLW_FROXEL_Z);
        float unjitDepth = SlwFroxelSliceToDepth(unjitZNorm, zNear, zFar);
        float3 reprojWorldPos = camPos + rayDir * (unjitDepth / forwardDot);
        float4 prevClip = mul(g_frame.prevViewProj, float4(reprojWorldPos, 1.0f));
        if (prevClip.w > zNear && prevClip.w < zFar)
        {
            float2 prevNdc = prevClip.xy / prevClip.w;
            float2 prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
            float prevZNorm = SlwFroxelDepthToSlice(prevClip.w, zNear, zFar);
            if (all(prevUv >= 0.0f) && all(prevUv <= 1.0f) && prevZNorm >= 0.0f && prevZNorm <= 1.0f)
            {
                float4 hist = g_froxelHistorySampled.SampleLevel(
                    g_samplers[SLW_SAMPLER_LINEAR_CLAMP], float3(prevUv, prevZNorm), 0.0f);
                // Soft upper clamp reduces ghosting on fast dynamic light/NPC motion.
                float3 maxHist = max(curScatter * 4.0f, float3(0.05f, 0.05f, 0.05f));
                hist.rgb = clamp(hist.rgb, 0.0f, maxHist);
                hist.a = max(hist.a, 0.0f);
                result = lerp(result, hist, 0.72f);
            }
        }
    }

    g_froxelScatterRW[id] = result;
}
