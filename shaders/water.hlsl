#include "common/types.hlsli"
#include "common/materials.hlsli"
#include "common/clustered.hlsli"
#include "common/rotor_wash.hlsli"
#include "common/chemical.hlsli"

[[vk::push_constant]]
WaterPushConstants g_pc;

struct VSInput
{
    float3 position    : POSITION;
    float2 octNormal   : NORMAL;
    float2 baseUv      : TEXCOORD0;
    float2 octTangent  : TANGENT;
    float  tangentSign : TEXCOORD1;
};

struct VSOutput
{
    float4 position    : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float4 worldTan    : TEXCOORD2;
    float2 uv          : TEXCOORD3;
    float  viewDepth   : TEXCOORD4;
};

float3 RotateByQuatWater(float3 v, float4 q)
{
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float LinearizeDepthZO(float ndcDepth, float zNear, float zFar)
{
    return (zNear * zFar) / max(zFar - ndcDepth * (zFar - zNear), 1e-4f);
}

float3 DecodeNormalSample(float4 raw, bool isSnorm)
{
    float3 n;
    if (isSnorm)
    {
        float2 xy = raw.xy;
        n = float3(xy, sqrt(saturate(1.0f - dot(xy, xy))));
    }
    else
    {
        n = raw.xyz * 2.0f - 1.0f;
    }
    float len = length(n);
    return (len > 1e-4f) ? (n / len) : float3(0.0f, 0.0f, 1.0f);
}

float3 BlendWhiteout(float3 n1, float3 n2)
{
    return normalize(float3(n1.xy + n2.xy, max(n1.z * n2.z, 1e-3f)));
}

float EvalGgxSpecular(float3 N, float3 V, float3 L, float roughness)
{
    float ndotl = saturate(dot(N, L));
    float ndotv = saturate(dot(N, V));
    if (ndotl <= 1e-4f || ndotv <= 1e-4f) return 0.0f;

    float3 H = normalize(V + L);
    float ndoth = saturate(dot(N, H));
    float a = max(roughness * roughness, 1e-3f);
    float a2 = a * a;
    float denom = (ndoth * ndoth * (a2 - 1.0f) + 1.0f);
    float D = a2 / max(3.14159265f * denom * denom, 1e-5f);

    float k = ((roughness + 1.0f) * (roughness + 1.0f)) * 0.125f;
    float gv = ndotv / (ndotv * (1.0f - k) + k);
    float gl = ndotl / (ndotl * (1.0f - k) + k);
    // Cook-Torrance BRDF: (D * G) / (4 * ndotv * ndotl), times ndotl irradiance factor => (D * G) / (4 * ndotv).
    return (D * gv * gl) / max(4.0f * ndotv, 1e-4f);
}

VSOutput VSMain(VSInput input)
{
    float4 q = g_pc.modelQuat;
    float3 n = DecodeOctSnorm(input.octNormal);
    float3 t = DecodeOctSnorm(input.octTangent);
    float3 wp = RotateByQuatWater(input.position, q) + g_pc.modelPos;
    float3 wn = RotateByQuatWater(n, q);
    float3 wt = RotateByQuatWater(t, q);

    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(wp, 1.0f));
    o.worldPos = wp;
    o.worldNormal = wn;
    o.worldTan = float4(wt, input.tangentSign);
    o.uv = input.baseUv;
    o.viewDepth = o.position.w;
    return o;
}

float3 SampleAnimatedNormal(uint texIdx, uint texIdxNext, float blend, float2 uv, bool isSnorm)
{
    float4 raw = g_textures[texIdx].Sample(g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv);
    float3 n = DecodeNormalSample(raw, isSnorm);
    if (blend > 1e-3f && texIdxNext != 0u && texIdxNext != texIdx)
    {
        float4 rawNext = g_textures[texIdxNext].Sample(g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv);
        float3 nNext = DecodeNormalSample(rawNext, isSnorm);
        float3 mixed = lerp(n, nNext, blend);
        float mixedLenSq = dot(mixed, mixed);
        n = (mixedLenSq > 1e-6f) ? (mixed * rsqrt(mixedLenSq)) : float3(0.0f, 0.0f, 1.0f);
    }
    return n;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    WaterMaterialData wm = g_waterMats[g_pc.waterMatIndex];
    const uint allFlags = wm.flags | g_pc.drawFlags;

    const float3 fogColor      = wm.fogColorAndStart.rgb;
    const float  fogStart      = wm.fogColorAndStart.w;
    const float3 refractTint   = wm.refractTintAndEnd.rgb;
    const float  fogEnd        = wm.refractTintAndEnd.w;
    const float3 reflectTint   = wm.reflectTintAndReflAmt.rgb;
    const float  reflectAmount = wm.reflectTintAndReflAmt.w;
    const float  refractAmount = wm.refractAmount;

    // Broad swells carry the reflection. A shorter second wave breaks up straight silhouettes.
    float2 uv0 = input.uv * 0.72f + wm.uvOffset0AndOffset1.xy;
    float2 uv1 = input.uv * 3.8f + wm.uvOffset0AndOffset1.zw;

    // Phase 3: Prioritize $normalmap (animated when VMT has AnimatedTexture) with Whiteout blending.
    // Note: all bindless texture indices below are wave-uniform per draw call.
    float3 tNormal = float3(0.0f, 0.0f, 1.0f);
    if ((wm.flags & SLW_MAT_HAS_NORMAL) != 0u)
    {
        bool isSnorm = (wm.flags & SLW_MAT_NORMAL_SNORM) != 0u;
        float3 n0 = SampleAnimatedNormal(wm.normalTexIndex, wm.normalTexIndexNext, wm.normalFrameBlend, uv0, isSnorm);
        float3 n1 = SampleAnimatedNormal(wm.normalTexIndex, wm.normalTexIndexNext, wm.normalFrameBlend, uv1, isSnorm);
        tNormal = BlendWhiteout(n0, n1);
    }
    else if ((wm.flags & SLW_MAT_HAS_BUMP) != 0u)
    {
        bool isSnorm = (wm.flags & SLW_MAT_BUMP_SNORM) != 0u;
        float3 n0 = DecodeNormalSample(
            g_textures[wm.bumpTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv0),
            isSnorm);
        float3 n1 = DecodeNormalSample(
            g_textures[wm.bumpTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1),
            isSnorm);
        tNormal = BlendWhiteout(n0, n1);
    }

    bool aboveWater = (wm.flags & SLW_MAT_WATER_ABOVE) != 0u;
    float3 geomN = normalize(input.worldNormal);
    if (!aboveWater) geomN = -geomN;

    // Phase 3: Use vertex tangent basis orthogonalized against geomN (fallback to world axis if degenerate).
    float3 tanX = input.worldTan.xyz - geomN * dot(input.worldTan.xyz, geomN);
    float tanLen = length(tanX);
    if (tanLen > 1e-4f)
    {
        tanX /= tanLen;
    }
    else
    {
        float3 refAxis = (abs(geomN.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        tanX = normalize(cross(refAxis, geomN));
    }
    float tanSign = (input.worldTan.w < 0.0f) ? -1.0f : 1.0f;
    float3 tanY = cross(geomN, tanX) * tanSign;

    // Use the same animated surface slope for Fresnel, distortion and specular highlights.
    const bool isSky3D = (g_pc.drawFlags & SLW_MAT_SKY3D) != 0u;
    const bool isChemical = aboveWater && !isSky3D && ((wm.flags & SLW_MAT_WATER_CHEMICAL) != 0u);

    ChemicalWaveSample chem = (ChemicalWaveSample)0;
    float2 waveXY = tNormal.xy * 0.95f;
    if (isChemical)
    {
        chem = EvalChemicalWaveField(input.worldPos, tNormal, g_frame.camPosAndTime.w);
        waveXY = chem.waveSlope;
    }

    RotorWashSample wash = (RotorWashSample)0;
    if (aboveWater && !isSky3D)
    {
        wash = EvalRotorWash(input.worldPos, tanX, tanY, g_frame.rotorWashPosAndRadius,
                             g_frame.rotorWashParams, g_frame.camPosAndTime.w);
    }
    waveXY += wash.waveSlope;
    float washFoam = wash.foam;
    float washRippleShade = wash.rippleShade;
    float washTurbulence = wash.turbulence;

    float3 waveN = normalize(geomN + tanX * waveXY.x + tanY * waveXY.y);

    float3 camPos = isSky3D ? g_frame.skyCamPosAndFlags.xyz : g_frame.camPosAndTime.xyz;
    float3 toEye = camPos - input.worldPos;
    float dist = max(length(toEye), 1e-4f);
    float3 V = toEye / dist;
    float ndotv = saturate(dot(waveN, V));

    // Phase 1: Physical water Schlick Fresnel (IOR 1.333 -> F0 = 0.0204, explicit 5th power).
    // Chemical liquids use a higher viscous sheen floor so reflections remain visible at steep indoor angles.
    float oneMinusNdotV = 1.0f - ndotv;
    float f2 = oneMinusNdotV * oneMinusNdotV;
    float f5 = f2 * f2 * oneMinusNdotV;
    float reflGain = clamp(reflectAmount * 2.15f, 0.35f, 1.25f);
    float fresnel = isChemical
        ? saturate(0.085f + 0.72f * f5 * max(reflGain, 0.85f))
        : saturate(0.0204f + (1.0f - 0.0204f) * f5 * reflGain);

    // Screen-space refraction with Phase 1 depth-based foreground rejection & true submerged fog depth.
    // Simple water mode skips refraction and depth reads, using water fog color + cubemap reflection.
    float3 refractCol;
    float edgeSoftness = 1.0f;
    float chemSubmergedDepth = 256.0f;
    if ((g_pc.drawFlags & SLW_MAT_WATER_SIMPLE) != 0u)
    {
        refractCol = fogColor * refractTint;
    }
    else
    {
        float2 screenSize = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
        float2 screenUv = input.position.xy / screenSize;
        float refractScale = clamp(refractAmount, 0.0f, 2.5f) * 0.02f;
        float2 refractUv = screenUv;

        float submergedDepth = dist * (isSky3D ? max(g_frame.viewportAndSkyScale.z, 1e-3f) : 1.0f);
        if ((g_pc.drawFlags & SLW_MAT_HAS_DEPTH_TEX) != 0u && !isSky3D)
        {
            float zNear = g_frame.worldZRange.x;
            float zFar  = g_frame.worldZRange.y;
            float worldMaxDepth = max(g_frame.worldZRange.z, 1e-3f);

            float waterNdcZ = saturate(input.position.z / worldMaxDepth);
            float waterLinZ = LinearizeDepthZO(waterNdcZ, zNear, zFar);

            int2 maxPx = int2(screenSize) - int2(1, 1);
            int2 centerPx = clamp(int2(input.position.xy), int2(0, 0), maxPx);

#ifdef SLW_WATER_DEPTH_1X
            float centerRawD = g_textures[g_pc.depthTexIndex].Load(int3(centerPx, 0)).r;
#else
            // Read MSAA depth directly in DEPTH_READ_ONLY_OPTIMAL (sample 0):
            // avoids VK_RESOLVE_MODE_SAMPLE_ZERO_BIT (~1.5 ms on AMD RDNA3) and only touches water pixels.
            float centerRawD = g_depthMsaa.Load(centerPx, 0);
#endif
            float centerLinZ = LinearizeDepthZO(saturate(centerRawD / worldMaxDepth), zNear, zFar);
            float centerSubmerged = (centerRawD >= worldMaxDepth - 1e-4f)
                ? max(fogEnd, 512.0f)
                : max(0.0f, centerLinZ - waterLinZ);

            // Fade refraction distortion smoothly to zero at the shoreline meniscus.
            float shoreDistortFade = smoothstep(0.0f, 16.0f, centerSubmerged);
            refractUv = clamp(screenUv + waveXY * (refractScale * shoreDistortFade),
                              float2(0.001f, 0.001f), float2(0.999f, 0.999f));

            int2 refractPx = clamp(int2(refractUv * screenSize), int2(0, 0), maxPx);
#ifdef SLW_WATER_DEPTH_1X
            float sampleRawD = g_textures[g_pc.depthTexIndex].Load(int3(refractPx, 0)).r;
#else
            float sampleRawD = g_depthMsaa.Load(refractPx, 0);
#endif
            float sampleLinZ = LinearizeDepthZO(saturate(sampleRawD / worldMaxDepth), zNear, zFar);

            if (sampleLinZ < waterLinZ - 0.5f)
            {
                // Distorted tap hit foreground geometry in front of the water (piling/pier/prop): reject distortion.
                refractUv = screenUv;
                submergedDepth = centerSubmerged;
            }
            else
            {
                // Clamp against sky/far-plane so deep ocean reads as full fog depth rather than infinity.
                submergedDepth = (sampleRawD >= worldMaxDepth - 1e-4f)
                    ? max(fogEnd, 512.0f)
                    : max(0.0f, sampleLinZ - waterLinZ);
            }

            if (aboveWater)
            {
                edgeSoftness = smoothstep(0.0f, 20.0f, submergedDepth);
                fresnel *= smoothstep(0.0f, isChemical ? 12.0f : 36.0f, submergedDepth);
                chemSubmergedDepth = submergedDepth;
            }
        }
        else
        {
            refractUv = clamp(screenUv + waveXY * refractScale, float2(0.001f, 0.001f), float2(0.999f, 0.999f));
        }

        refractCol = g_textures[g_pc.refractTexIndex].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], refractUv).rgb * refractTint;

        if (aboveWater && !isSky3D && (g_pc.drawFlags & SLW_MAT_HAS_DEPTH_TEX) != 0u)
        {
            // Smoothly ramp wet-bed darkening from 1.0 at the shoreline so there is no hard step seam.
            refractCol *= lerp(1.0f, 0.33f, edgeSoftness);
        }

        if ((wm.flags & SLW_MAT_WATER_FOG) != 0u)
        {
            float denom = max(fogEnd - fogStart, 1.0f);
            float fogDist = aboveWater ? submergedDepth : (input.viewDepth * (isSky3D ? max(g_frame.viewportAndSkyScale.z, 1e-3f) : 1.0f));
            float distPastStart = max(fogDist - fogStart, 0.0f);
            float linearFog = saturate(distPastStart / denom);
            // Round-trip optical Beer-Lambert extinction matches HL2's rapid murky canal fog falloff.
            float absorbFog = 1.0f - exp(-distPastStart / max(denom * 0.28f, 18.0f));
            float waterFogFactor = saturate(max(linearFog, absorbFog));
            refractCol = lerp(refractCol, fogColor, waterFogFactor);
        }
    }

    // Cubemap fallback reflection
    float3 reflectCol = fogColor * 1.25f;
    if ((g_pc.drawFlags & SLW_MAT_HAS_ENVMAP) != 0u)
    {
        float3 R = reflect(-V, waveN);
        R = ParallaxCorrectDir(R, input.worldPos, g_pc.cubemapIndex);
        reflectCol = g_cubemaps[g_pc.cubemapIndex].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], R).rgb * reflectTint;
    }

    // Ray-traced water reflection (WaterDetail::RayTraced, full- or half-res per WaterReflectionQuality)
    if (aboveWater && !isSky3D && (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_RT_WATER) != 0u &&
        g_frame.rtTexMeta.z != 0xFFFFFFFFu)
    {
        bool halfRes = (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_RT_HALF_RES) != 0u;
        float4 rtWater = SampleRtReflection(
            input.position.xy, input.position.z, waveN,
            g_frame.rtTexMeta.z, g_frame.rtExtraMeta.y, 0xFFFFFFFFu, halfRes);
        if (rtWater.a > 0.5f)
        {
            float3 effReflTint = isChemical ? max(reflectTint, float3(0.45f, 0.58f, 0.38f)) : reflectTint;
            reflectCol = rtWater.rgb * effReflTint;
        }
    }
    // Phase 2: Planar reflection (full- or half-res per water_reflection_quality) on the dominant horizontal above-water plane.
    else if (aboveWater && !isSky3D && g_frame.planarReflParams.y > 0.5f &&
        geomN.z > 0.9f && abs(input.worldPos.z - g_frame.planarReflParams.x) < 2.0f)
    {
        float4 reflClip = mul(g_frame.planarReflViewProj, float4(input.worldPos, 1.0f));
        if (reflClip.w > 1e-3f)
        {
            float2 ndc = reflClip.xy / reflClip.w;
            // Vulkan negative-Y viewport: +Y clip maps to v=0 (top), -Y clip maps to v=1 (bottom).
            float2 reflUv = float2(ndc.x * 0.5f + 0.5f, -ndc.y * 0.5f + 0.5f);
            // Keep the vertical displacement inside the reflection scissor guard.
            reflUv += clamp(waveXY * float2(0.12f, 0.135f), -0.038f, 0.038f);

            float edgeX = min(reflUv.x, 1.0f - reflUv.x);
            float edgeY = min(reflUv.y, 1.0f - reflUv.y);
            float edgeFade = smoothstep(0.0f, 0.07f, min(edgeX, edgeY));
            if (edgeFade > 1e-3f)
            {
                uint reflTexIdx = g_frame.planarReflMeta.x;
                float2 clampedUv = clamp(reflUv, float2(0.002f, 0.002f), float2(0.998f, 0.998f));
                float3 planarCol = g_textures[reflTexIdx].SampleLevel(
                    g_samplers[SLW_SAMPLER_LINEAR_CLAMP], clampedUv, 0.0f).rgb;
                // Soften the reflected sky cast in linear space before applying the material tint.
                float luma = dot(planarCol, float3(0.2126f, 0.7152f, 0.0722f));
                float skyWeight = smoothstep(0.03f, 0.32f, luma);
                planarCol = lerp(planarCol, luma.xxx, 0.46f * skyWeight)
                          * reflectTint * lerp(0.42f, 0.56f, skyWeight);
                reflectCol = lerp(reflectCol, planarCol, edgeFade);
            }
        }
    }

    if (isChemical)
    {
        // Break up flat saturated toxic fog with animated rolling wave crests, troughs,
        // subsurface radioactive caustic veins, and shoreline/barrel meniscus foam.
        float waveMod = lerp(0.66f, 1.34f, chem.crestMask);
        float slopeShade = saturate(dot(waveN, normalize(float3(0.35f, 0.25f, 0.90f))));
        float3 chemGlowTint = max(fogColor, float3(0.04f, 0.14f, 0.02f));
        float vein = smoothstep(0.54f, 0.92f, chem.crestMask * 0.70f + chem.boilPattern * 0.48f);
        refractCol = refractCol * (waveMod * lerp(0.86f, 1.14f, slopeShade))
                   + chemGlowTint * (vein * 0.34f + chem.boilPattern * 0.12f);

        if ((g_pc.drawFlags & SLW_MAT_HAS_DEPTH_TEX) != 0u)
        {
            float rim = (1.0f - smoothstep(2.0f, 26.0f, chemSubmergedDepth)) * smoothstep(0.0f, 3.0f, chemSubmergedDepth);
            float foamNoise = smoothstep(0.22f, 0.78f, chem.boilPattern * 0.75f + chem.crestMask * 0.45f);
            float meniscusFoam = rim * lerp(0.35f, 1.0f, foamNoise);
            float3 foamCol = chemGlowTint * 1.75f + float3(0.12f, 0.22f, 0.05f);
            refractCol = lerp(refractCol, foamCol, meniscusFoam * 0.65f);
        }
    }

    float3 finalRgb = aboveWater
        ? lerp(refractCol, reflectCol, fresnel)
        : refractCol;

    // Modulate wave troughs/crests and blend bright frothy spray foam (faded at shorelines so mud banks stay clean).
    float shoreWashFade = smoothstep(0.0f, 0.45f, edgeSoftness);
    if (abs(washRippleShade) > 1e-3f)
    {
        finalRgb *= clamp(1.0f + washRippleShade * shoreWashFade, 0.58f, 1.28f);
    }
    if (washFoam > 1e-3f)
    {
        float3 sprayTint = lerp(saturate(fogColor * 1.55f + float3(0.42f, 0.45f, 0.46f)),
                                saturate(g_frame.sunColorAndRoughness.rgb * max(g_frame.sunDirAndIntensity.w * 0.95f, 0.90f)),
                                0.52f);
        finalRgb = lerp(finalRgb, sprayTint, washFoam * shoreWashFade * 0.92f);
    }

    // Phase 3: Optional Cook-Torrance GGX sun specular lobe scaled by physical Fresnel.
    if (aboveWater && !isSky3D && (g_pc.drawFlags & SLW_MAT_WATER_NO_SUN_GLINT) == 0u &&
        g_frame.sunDirAndIntensity.w > 0.0f)
    {
        float3 sunDir = normalize(g_frame.sunDirAndIntensity.xyz);
        float baseRough = isChemical ? 0.18f : clamp(g_frame.sunColorAndRoughness.w, 0.03f, 0.5f);
        float roughness = lerp(baseRough, clamp(g_frame.sunColorAndRoughness.w, 0.24f, 0.5f), washTurbulence);
        float spec = EvalGgxSpecular(waveN, V, sunDir, roughness);
        finalRgb += g_frame.sunColorAndRoughness.rgb * (g_frame.sunDirAndIntensity.w * spec * fresnel);
    }

    // Clustered forward: dynamic non-baked lights add specular glints only (no diffuse wash).
    if (aboveWater && !isSky3D)
    {
        float baseRough = isChemical ? 0.18f : clamp(g_frame.sunColorAndRoughness.w, 0.03f, 0.5f);
        float roughness = lerp(baseRough, clamp(g_frame.sunColorAndRoughness.w, 0.24f, 0.5f), washTurbulence);
        float specFresnel = isChemical ? max(fresnel, 0.22f) : fresnel;
        finalRgb += EvalClusteredWaterSpecular(
            input.position.xy, input.viewDepth, input.worldPos, waveN, V, roughness, specFresnel);
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, allFlags & ~SLW_MAT_ADDITIVE);
    return float4(finalRgb, 1.0f);
}
