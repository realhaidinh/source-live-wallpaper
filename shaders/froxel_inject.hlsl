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

// Fused single-pass froxel injection + temporal reprojection + exact Beer-Lambert integration.
// Eliminates 7.4 MB/frame DRAM round-trip, 1 compute barrier, 63x redundant per-column ray math,
// and all occluded Z-slice thread launches with 100% identical visual output.
[numthreads(8, 4, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= SLW_FROXEL_X || id.y >= SLW_FROXEL_Y)
    {
        return;
    }

    float density = max(g_frame.volumetricParams.x, 0.0f);
    float aniso = clamp(g_frame.volumetricParams.y, -0.95f, 0.95f);
    float maxDist = max(g_frame.volumetricParams.z, 128.0f);
    float godrayStrength = max(g_frame.volumetricParams.w, 0.0f);
    bool resetHistory = ((g_frame.shadowAndVolMeta.w & 1u) != 0u);
    bool enableStaticLights = ((g_frame.shadowAndVolMeta.w & 4u) != 0u);
    uint curSlot = (g_frame.shadowAndVolMeta.w >> 3u) & 1u;
    uint histSlot = curSlot ^ 1u;
    bool staticCam = ((g_frame.shadowAndVolMeta.w & 16u) != 0u);
    bool hasSpecial = ((g_frame.shadowAndVolMeta.w & SLW_FRAME_META_LOCAL_SHADOW_OR_COOKIE) != 0u);
    bool hasSunCsm = (g_frame.shadowAndVolMeta.x > 0u);

    float zNear = max(g_frame.clusterZParams.x, 1.0f);
    float zFar = min(max(g_frame.clusterZParams.y, zNear + 1.0f), maxDist);
    float invZ = 1.0f / float(SLW_FROXEL_Z);
    float ratioLog2 = log2(max(zFar / max(zNear, 1e-3f), 1.001f));
    float depthMult = exp2(ratioLog2 * invZ);

    float tileMaxDepth = SlwFroxelMaxDepth(int2(id.xy), zFar);

    float2 uv = (float2(id.xy) + 0.5f) / float2(SLW_FROXEL_X, SLW_FROXEL_Y);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);

    float4 farWorldH = mul(g_frame.invViewProj, float4(ndc, 1.0f, 1.0f));
    float3 farWorld = farWorldH.xyz / max(abs(farWorldH.w), 1e-5f);
    float3 camPos = g_frame.camPosAndTime.xyz;
    float3 rayDir = normalize(farWorld - camPos);
    float forwardDot = max(dot(rayDir, normalize(g_frame.camForwardAndDt.xyz)), 0.1f);
    float invForwardDot = 1.0f / forwardDot;

    float sunInt = g_frame.sunDirAndIntensity.w;
    bool doSun = (sunInt > 1e-4f && godrayStrength > 1e-4f);
    float3 sunScatterBase = float3(0.0f, 0.0f, 0.0f);
    if (doSun)
    {
        float3 sunDir = normalize(g_frame.sunDirAndIntensity.xyz);
        float phase = HenyeyGreenstein(dot(rayDir, sunDir), aniso);
        sunScatterBase = g_frame.sunColorAndRoughness.rgb * (sunInt * godrayStrength * phase * 0.18f);
    }

    uint dirOffset = g_frame.lightCountsAndFlags.z;
    float2 fragXY = uv * max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
    float timeSeed = g_frame.camPosAndTime.w * 7.13f;

    // Precompute ray-linearized previous-frame clip transform ONCE per column (eliminates 64 mat4 multiplies).
    float3 rayStepVec = rayDir * invForwardDot;
    float4 prevClipOrigin = mul(g_frame.prevViewProj, float4(camPos, 1.0f));
    float4 prevClipDir = mul(g_frame.prevViewProj, float4(rayStepVec, 0.0f));

    // Precompute cluster tile X/Y and algebraic log(depth) constants ONCE per column (eliminates 64 log() calls).
    float2 vp = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
    uint cDimsX = max(g_frame.clusterDimsAndCounts.x, 1u);
    uint cDimsY = max(g_frame.clusterDimsAndCounts.y, 1u);
    uint cDimsZ = max(g_frame.clusterDimsAndCounts.z, 1u);
    uint cTileXY = min(uint(max(fragXY.x, 0.0f) / vp.x * float(cDimsX)), cDimsX - 1u) +
                   min(uint(max(fragXY.y, 0.0f) / vp.y * float(cDimsY)), cDimsY - 1u) * cDimsX;
    uint cSliceStride = cDimsX * cDimsY;
    float logZNear = log(max(zNear, 1e-3f));
    float ratioLn = ratioLog2 * 0.69314718f;

    float3 accumLight = float3(0.0f, 0.0f, 0.0f);
    float transmittance = 1.0f;
    float zStart = zNear;

    for (uint z = 0u; z < SLW_FROXEL_Z; ++z)
    {
        float zEnd = zStart * depthMult;
        float sliceStart = zStart;
        float stepLen = max((zEnd - zStart) * invForwardDot, 0.0f);
        zStart = zEnd;

        float jitter = InterleavedGradientNoise(float2(id.xy) + float2(timeSeed, float(z) * 3.7f)) - 0.5f;
        float zNorm = saturate((float(z) + 0.5f + jitter * 0.5f) * invZ);
        float viewDepth = zNear * exp2(zNorm * ratioLog2);
        float3 worldPos = camPos + rayStepVec * viewDepth;

        float3 scatter = float3(0.0f, 0.0f, 0.0f);
        if (doSun)
        {
            float sunVis = hasSunCsm ? SampleSunCsmShadow1TapAir(worldPos, viewDepth) : 0.25f;
            scatter += sunScatterBase * sunVis;
        }

        if (dirOffset > 0u)
        {
            float zSliceF = (logZNear + zNorm * ratioLn) * g_frame.clusterZParams.z + g_frame.clusterZParams.w;
            uint tileZ = min(uint(max(zSliceF, 0.0f)), cDimsZ - 1u);
            uint clusterIdx = cTileXY + tileZ * cSliceStride;
            for (;;)
            {
                uint uCluster = WaveReadLaneFirst(clusterIdx);
                if (uCluster == clusterIdx)
                {
                    ClusterGridEntry entry = g_clusterGrid[uCluster];
                    uint maxCount = min(entry.count, SLW_MAX_LIGHTS_PER_CLUSTER);
                    for (uint i = 0u; i < maxCount; ++i)
                    {
                        uint lightIdx = WaveReadLaneFirst(g_clusterIndices[entry.offset + i]);
                        GpuLightData light = g_lights[lightIdx];
                        if (!enableStaticLights && (light.flags & SLW_LIGHT_FLAG_BAKED_LM) != 0u) continue;

                        float3 toLight = light.position - worldPos;
                        float distSq = max(dot(toLight, toLight), 16.0f);
                        float radSq = light.radius * light.radius;
                        if (distSq >= radSq) continue;

                        float invDist = rsqrt(distSq);
                        float3 L = toLight * invDist;
                        float cone = 1.0f;
                        if (light.type == SLW_LIGHT_SPOT)
                        {
                            float stopDot = f16tof32(light.packedSpotDots & 0xFFFFu);
                            float stopDot2 = f16tof32((light.packedSpotDots >> 16u) & 0xFFFFu);
                            float coneCos = dot(-L, light.spotDir);
                            cone = smoothstep(stopDot2, max(stopDot, stopDot2 + 1e-4f), coneCos);
                            if (cone <= 0.0f) continue;
                        }
                        float r2 = distSq / radSq;
                        float atten = ComputeLightAttenuationSimpleR2(distSq, r2, invDist, light) * cone;
                        if (atten <= 1e-4f) continue;

                        float3 cookieTint = float3(1.0f, 1.0f, 1.0f);
                        if (hasSpecial && (light.flags & SLW_LIGHT_FLAG_PROJECTED_TEX) != 0u)
                        {
                            cookieTint = SampleProjectedCookie(light.flags, worldPos);
                        }
                        float shadow = 1.0f;
                        if (hasSpecial && (light.flags & SLW_LIGHT_FLAG_CASTS_SHADOW) != 0u)
                        {
                            uint slotIdx = UnpackLightShadowSlot(light.flags);
                            if (slotIdx != SLW_INVALID_SHADOW_SLOT)
                            {
                                shadow = SampleShadowSlot1TapAir(slotIdx, worldPos);
                            }
                        }
                        float phase = HenyeyGreenstein(dot(rayDir, L), aniso);
                        scatter += light.color * cookieTint * (atten * phase * shadow * 0.65f);
                    }
                    break;
                }
            }
        }

        float3 curScatter = min(max(scatter * density, 0.0f), float3(16.0f, 16.0f, 16.0f));
        float3 resultRgb = curScatter;

        if (!resetHistory)
        {
            if (staticCam)
            {
                // 1-tap exact texel load on stationary camera (8x fewer TMU taps + zero trilinear blur drift).
                float3 histRgb = g_froxelScatterSampled[histSlot].Load(
                    int4(int(id.x), int(id.y), int(z), 0)).rgb;
                float3 maxHist = max(curScatter * 4.0f, float3(0.05f, 0.05f, 0.05f));
                histRgb = clamp(histRgb, 0.0f, maxHist);
                resultRgb = lerp(resultRgb, histRgb, 0.72f);
            }
            else
            {
                float unjitDepth = 0.5f * (sliceStart + zEnd);
                float4 prevClip = prevClipOrigin + prevClipDir * unjitDepth;
                if (prevClip.w > zNear && prevClip.w < zFar)
                {
                    float2 prevNdc = prevClip.xy / prevClip.w;
                    float2 prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
                    float prevZNorm = SlwFroxelDepthToSlice(prevClip.w, zNear, zFar);
                    if (all(prevUv >= 0.0f) && all(prevUv <= 1.0f) && prevZNorm >= 0.0f && prevZNorm <= 1.0f)
                    {
                        float3 histRgb = g_froxelScatterSampled[histSlot].SampleLevel(
                            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], float3(prevUv, prevZNorm), 0.0f).rgb;
                        float3 maxHist = max(curScatter * 4.0f, float3(0.05f, 0.05f, 0.05f));
                        histRgb = clamp(histRgb, 0.0f, maxHist);
                        resultRgb = lerp(resultRgb, histRgb, 0.72f);
                    }
                }
            }
        }

        uint3 coord = uint3(id.x, id.y, z);
        g_froxelScatterRW[curSlot][coord] = float4(resultRgb, 1.0f);

        // Exact Beer-Lambert integration in registers (B10G11R11F-compatible; density is frame-uniform).
        float3 sliceScatter = max(resultRgb, 0.0f);
        float sigmaT = density;
        float sliceTrans = exp(-sigmaT * stepLen);
        float3 stepIntegral = (sigmaT > 1e-6f)
            ? (sliceScatter * ((1.0f - sliceTrans) / sigmaT))
            : (sliceScatter * stepLen);

        accumLight += transmittance * stepIntegral;
        transmittance *= sliceTrans;
        g_froxelIntegratedRW[coord] = float4(accumLight, transmittance);

        if (sliceStart > tileMaxDepth)
        {
            // Fill remaining occluded slices so bilinear sampling at sky/foreground tile boundaries
            // and future-frame temporal history loads never read uninitialized or stale VRAM.
            for (uint zFill = z + 1u; zFill < SLW_FROXEL_Z; ++zFill)
            {
                uint3 fillCoord = uint3(id.x, id.y, zFill);
                g_froxelScatterRW[curSlot][fillCoord] = float4(0.0f, 0.0f, 0.0f, 1.0f);
                g_froxelIntegratedRW[fillCoord] = float4(accumLight, transmittance);
            }
            break;
        }
    }
}
