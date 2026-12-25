#include "common/types.hlsli"
#include "common/clustered.hlsli"

static const uint FROXEL_X = 160u;
static const uint FROXEL_Y = 90u;
static const uint FROXEL_Z = 64u;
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

float SliceToDepth(float zNorm, float zNear, float zFar)
{
    return zNear * pow(max(zFar / max(zNear, 1e-3f), 1.001f), saturate(zNorm));
}

[numthreads(8, 8, 4)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= FROXEL_X || id.y >= FROXEL_Y || id.z >= FROXEL_Z)
    {
        return;
    }

    float density = max(g_frame.volumetricParams.x, 0.0f);
    float aniso = clamp(g_frame.volumetricParams.y, -0.95f, 0.95f);
    float maxDist = max(g_frame.volumetricParams.z, 128.0f);
    float godrayStrength = max(g_frame.volumetricParams.w, 0.0f);
    bool enableStaticLights = ((g_frame.shadowAndVolMeta.w & 4u) != 0u);

    float zNear = max(g_frame.clusterZParams.x, 1.0f);
    float zFar = min(max(g_frame.clusterZParams.y, zNear + 1.0f), maxDist);

    float jitter = InterleavedGradientNoise(float2(id.xy) + float2(g_frame.camPosAndTime.w * 7.13f, id.z * 3.7f)) - 0.5f;
    float zNorm = saturate((float(id.z) + 0.5f + jitter * 0.5f) / float(FROXEL_Z));
    float viewDepth = SliceToDepth(zNorm, zNear, zFar);

    float2 uv = (float2(id.xy) + 0.5f) / float2(FROXEL_X, FROXEL_Y);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);

    float4 farWorldH = mul(g_frame.invViewProj, float4(ndc, 1.0f, 1.0f));
    float3 farWorld = farWorldH.xyz / max(abs(farWorldH.w), 1e-5f);
    float3 camPos = g_frame.camPosAndTime.xyz;
    float3 rayDir = normalize(farWorld - camPos);
    float forwardDot = max(dot(rayDir, normalize(g_frame.camForwardAndDt.xyz)), 0.1f);
    float3 worldPos = camPos + rayDir * (viewDepth / forwardDot);

    float3 scatter = float3(0.0f, 0.0f, 0.0f);

    // Sun directional scattering with CSM shadow occlusion
    float sunInt = g_frame.sunDirAndIntensity.w;
    if (sunInt > 1e-4f && godrayStrength > 1e-4f)
    {
        float3 sunDir = normalize(g_frame.sunDirAndIntensity.xyz);
        float phase = HenyeyGreenstein(dot(rayDir, sunDir), aniso);
        float sunVis = SampleSunCsmShadow(worldPos, -rayDir, viewDepth);
        // Keep sun scattering gentle & directional so HL2 blue skies & Citadel stay crisp while sunlit shafts pop.
        scatter += g_frame.sunColorAndRoughness.rgb * (sunInt * godrayStrength * phase * sunVis * 0.16f);
    }

    // Local point / spot lights via clustered grid
    uint dirOffset = g_frame.lightCountsAndFlags.z;
    if (dirOffset > 0u)
    {
        float2 fragXY = uv * max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
        uint clusterIdx = GetClusterIndex(fragXY, viewDepth);
        ClusterGridEntry entry = g_clusterGrid[clusterIdx];
        uint maxCount = min(entry.count, 32u); // Cap per-froxel loops for steady iGPU frame times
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
            if (atten <= 1e-5f) continue;

            float shadow = 1.0f;
            if ((light.flags & SLW_LIGHT_FLAG_CASTS_SHADOW) != 0u)
            {
                uint slotIdx = UnpackLightShadowSlot(light.flags);
                if (slotIdx != SLW_INVALID_SHADOW_SLOT)
                {
                    shadow = SampleShadowSlotPcf(slotIdx, worldPos, -L);
                }
            }
            float phase = HenyeyGreenstein(dot(rayDir, L), aniso);
            scatter += light.color * (atten * phase * shadow * 0.65f);
        }
    }

    float3 fogAmbient = g_frame.fogColorAndStart.rgb * (g_frame.fogFlags.x > 0.5f ? 0.08f : 0.0f);
    float3 finalScatter = max((scatter + fogAmbient) * density, 0.0f);
    g_froxelScatterRW[id] = float4(min(finalScatter, float3(16.0f, 16.0f, 16.0f)), density);
}
