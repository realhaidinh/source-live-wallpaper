#include "common/types.hlsli"
#include "common/clustered.hlsli"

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

float WaterHash21(float2 p)
{
    p = frac(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return frac(p.x * p.y);
}

float WaterValueNoise(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = WaterHash21(i);
    float b = WaterHash21(i + float2(1.0f, 0.0f));
    float c = WaterHash21(i + float2(0.0f, 1.0f));
    float d = WaterHash21(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float WaterCausticPattern(float2 p, float t)
{
    float2 a = p * 0.085f + float2(t * 0.28f, -t * 0.18f);
    float2 b = p * 0.110f + float2(-t * 0.22f, t * 0.25f);
    float n1 = WaterValueNoise(a + float2(sin(b.y * 2.1f), cos(b.x * 1.9f)) * 0.42f);
    float n2 = WaterValueNoise(b + float2(cos(a.y * 1.7f), sin(a.x * 2.3f)) * 0.42f);
    float ridge = 1.0f - abs(n1 - n2) * 2.0f;
    float c = saturate(ridge);
    return c * c * c * c;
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

    // Wrapped double-precision UV offsets eliminate long-session fp32 jitter with zero jump.
    float2 uv0 = input.uv + wm.uvOffset0AndOffset1.xy;
    float2 uv1 = input.uv * 1.37f + wm.uvOffset0AndOffset1.zw;

    // Phase 3: Prioritize $normalmap with Whiteout normal blending; fallback to $bumpmap (DuDv).
    // Note: all bindless texture indices below are wave-uniform per draw call.
    float3 tNormal = float3(0.0f, 0.0f, 1.0f);
    if ((wm.flags & SLW_MAT_HAS_NORMAL) != 0u)
    {
        bool isSnorm = (wm.flags & SLW_MAT_NORMAL_SNORM) != 0u;
        float3 n0 = DecodeNormalSample(
            g_textures[wm.normalTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv0),
            isSnorm);
        float3 n1 = DecodeNormalSample(
            g_textures[wm.normalTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], uv1),
            isSnorm);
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

    // Gentle wave amplitude keeps normal reflections realistic and prevents extreme distortion.
    float2 waveXY = tNormal.xy * 0.45f;
    float3 waveN = normalize(geomN + tanX * waveXY.x + tanY * waveXY.y);

    bool isSky3D = (g_pc.drawFlags & SLW_MAT_SKY3D) != 0u;
    float3 camPos = isSky3D ? g_frame.skyCamPosAndFlags.xyz : g_frame.camPosAndTime.xyz;
    float3 toEye = camPos - input.worldPos;
    float dist = max(length(toEye), 1e-4f);
    float3 V = toEye / dist;
    float ndotv = saturate(dot(waveN, V));

    // Phase 1: Physical water Schlick Fresnel (IOR 1.333 -> F0 = 0.0204, explicit 5th power).
    float oneMinusNdotV = 1.0f - ndotv;
    float f2 = oneMinusNdotV * oneMinusNdotV;
    float fresnel = 0.0204f + (1.0f - 0.0204f) * (f2 * f2 * oneMinusNdotV);
    // Deliberate artistic tuning scalar around Source's $reflectamount (default ~0.5..1.0).
    fresnel = saturate(fresnel * clamp(reflectAmount * 2.0f, 0.25f, 1.5f));

    // Screen-space refraction with Phase 1 depth-based foreground rejection & true submerged fog depth.
    // Simple water mode skips refraction and depth reads, using water fog color + cubemap reflection.
    float3 refractCol;
    if ((g_pc.drawFlags & SLW_MAT_WATER_SIMPLE) != 0u)
    {
        refractCol = fogColor * refractTint;
    }
    else
    {
        float2 screenSize = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
        float2 screenUv = input.position.xy / screenSize;
        float refractScale = clamp(refractAmount, 0.0f, 2.5f) * 0.02f;
        float2 refractUv = clamp(screenUv + waveXY * refractScale, float2(0.001f, 0.001f), float2(0.999f, 0.999f));

        float submergedDepth = dist * (isSky3D ? max(g_frame.viewportAndSkyScale.z, 1e-3f) : 1.0f);
        if ((g_pc.drawFlags & SLW_MAT_HAS_DEPTH_TEX) != 0u && !isSky3D)
        {
            float zNear = g_frame.worldZRange.x;
            float zFar  = g_frame.worldZRange.y;
            float worldMaxDepth = max(g_frame.worldZRange.z, 1e-3f);

            float waterNdcZ = saturate(input.position.z / worldMaxDepth);
            float waterLinZ = LinearizeDepthZO(waterNdcZ, zNear, zFar);

            int2 maxPx = int2(screenSize) - int2(1, 1);
            int2 refractPx = clamp(int2(refractUv * screenSize), int2(0, 0), maxPx);
            int2 centerPx = clamp(int2(input.position.xy), int2(0, 0), maxPx);

#ifdef SLW_WATER_DEPTH_1X
            float sampleRawD = g_textures[g_pc.depthTexIndex].Load(int3(refractPx, 0)).r;
#else
            // Read MSAA depth directly in DEPTH_READ_ONLY_OPTIMAL (sample 0):
            // avoids VK_RESOLVE_MODE_SAMPLE_ZERO_BIT (~1.5 ms on AMD RDNA3) and only touches water pixels.
            float sampleRawD = g_depthMsaa.Load(refractPx, 0);
#endif
            float sampleLinZ = LinearizeDepthZO(saturate(sampleRawD / worldMaxDepth), zNear, zFar);

            if (sampleLinZ < waterLinZ - 0.5f)
            {
                // Distorted tap hit foreground geometry in front of the water (piling/pier/prop): reject distortion.
                refractUv = screenUv;
#ifdef SLW_WATER_DEPTH_1X
                sampleRawD = g_textures[g_pc.depthTexIndex].Load(int3(centerPx, 0)).r;
#else
                sampleRawD = g_depthMsaa.Load(centerPx, 0);
#endif
                sampleLinZ = LinearizeDepthZO(saturate(sampleRawD / worldMaxDepth), zNear, zFar);
            }

            // Clamp against sky/far-plane so deep ocean reads as full fog depth rather than infinity.
            submergedDepth = (sampleRawD >= worldMaxDepth - 1e-4f)
                ? max(fogEnd, 512.0f)
                : max(0.0f, sampleLinZ - waterLinZ);
        }

        refractCol = g_textures[g_pc.refractTexIndex].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], refractUv).rgb * refractTint;

        if (aboveWater && !isSky3D && (g_pc.drawFlags & SLW_MAT_HAS_DEPTH_TEX) != 0u)
        {
            float simT = g_frame.camPosAndTime.w;
            // Subtle projected underwater caustics on shallow submerged surfaces (fades with depth & distance).
            float shallowMask = exp(-submergedDepth / 110.0f) * smoothstep(2.0f, 16.0f, submergedDepth);
            float distFade = saturate(1.0f - dist / 2000.0f);
            float causticMask = shallowMask * distFade;
            if (causticMask > 0.01f)
            {
                float2 cPos = input.worldPos.xy + waveXY * 14.0f + input.worldPos.z * 0.12f;
                float cVal = WaterCausticPattern(cPos, simT);
                float3 sunTint = (g_frame.sunDirAndIntensity.w > 0.0f)
                    ? g_frame.sunColorAndRoughness.rgb * min(g_frame.sunDirAndIntensity.w, 1.25f)
                    : float3(0.45f, 0.55f, 0.62f);
                refractCol += sunTint * (cVal * causticMask * 0.11f);
            }

            // Dual-scrolled procedural shoreline contact foam broken up by noise so muddy banks blend softly.
            float foamEdge = (1.0f - smoothstep(0.0f, 20.0f, submergedDepth)) * smoothstep(0.0f, 2.5f, submergedDepth);
            float shoreFade = saturate(1.0f - dist / 2200.0f);
            if (foamEdge * shoreFade > 0.01f)
            {
                float f1 = WaterValueNoise(input.worldPos.xy * 0.065f + float2(simT * 0.16f, -simT * 0.11f));
                float f2 = WaterValueNoise(input.worldPos.xy * 0.140f + float2(-simT * 0.22f, simT * 0.15f));
                float foamNoise = saturate(f1 * 0.55f + f2 * 0.45f);
                float crest = smoothstep(0.46f, 0.86f, foamNoise + foamEdge * 0.20f);
                float foamAmount = foamEdge * crest * shoreFade * 0.26f;
                float3 foamColor = lerp(fogColor * 2.2f, float3(0.58f, 0.62f, 0.64f), 0.55f);
                refractCol = lerp(refractCol, foamColor, saturate(foamAmount));
            }
        }

        if ((wm.flags & SLW_MAT_WATER_FOG) != 0u)
        {
            float denom = max(fogEnd - fogStart, 1.0f);
            float fogDist = aboveWater ? submergedDepth : (input.viewDepth * (isSky3D ? max(g_frame.viewportAndSkyScale.z, 1e-3f) : 1.0f));
            float distPastStart = max(fogDist - fogStart, 0.0f);
            float linearFog = saturate(distPastStart / denom);
            // Smooth Beer-Lambert absorption starting strictly after fogStart (no premature fogging or kink).
            float absorbFog = 1.0f - exp(-distPastStart / max(denom * 0.75f, 32.0f));
            float waterFogFactor = saturate(max(linearFog, absorbFog));
            refractCol = lerp(refractCol, fogColor, waterFogFactor);
        }
    }

    // Cubemap fallback reflection
    float3 reflectCol = fogColor * 1.25f;
    if ((g_pc.drawFlags & SLW_MAT_HAS_ENVMAP) != 0u)
    {
        float3 R = reflect(-V, waveN);
        reflectCol = g_cubemaps[g_pc.cubemapIndex].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], R).rgb * reflectTint;
    }

    // Phase 2: Half-resolution planar reflection on the dominant horizontal above-water plane.
    if (aboveWater && !isSky3D && g_frame.planarReflParams.y > 0.5f &&
        geomN.z > 0.9f && abs(input.worldPos.z - g_frame.planarReflParams.x) < 2.0f)
    {
        float4 reflClip = mul(g_frame.planarReflViewProj, float4(input.worldPos, 1.0f));
        if (reflClip.w > 1e-3f)
        {
            float2 ndc = reflClip.xy / reflClip.w;
            // Vulkan negative-Y viewport: +Y clip maps to v=0 (top), -Y clip maps to v=1 (bottom).
            float2 reflUv = float2(ndc.x * 0.5f + 0.5f, -ndc.y * 0.5f + 0.5f);
            reflUv += waveXY * 0.032f;

            float edgeX = min(reflUv.x, 1.0f - reflUv.x);
            float edgeY = min(reflUv.y, 1.0f - reflUv.y);
            float edgeFade = smoothstep(0.0f, 0.07f, min(edgeX, edgeY));
            if (edgeFade > 1e-3f)
            {
                uint reflTexIdx = g_frame.planarReflMeta.x;
                float2 clampedUv = clamp(reflUv, float2(0.002f, 0.002f), float2(0.998f, 0.998f));
                float3 planarCol = g_textures[reflTexIdx].Sample(
                    g_samplers[SLW_SAMPLER_LINEAR_CLAMP], clampedUv).rgb * reflectTint;
                reflectCol = lerp(reflectCol, planarCol, edgeFade);
            }
        }
    }

    float3 finalRgb = aboveWater
        ? lerp(refractCol, reflectCol, fresnel)
        : refractCol;

    // Phase 3: Optional Cook-Torrance GGX sun specular lobe scaled by physical Fresnel.
    if (aboveWater && !isSky3D && (g_pc.drawFlags & SLW_MAT_WATER_NO_SUN_GLINT) == 0u &&
        g_frame.sunDirAndIntensity.w > 0.0f)
    {
        float3 sunDir = normalize(g_frame.sunDirAndIntensity.xyz);
        float roughness = clamp(g_frame.sunColorAndRoughness.w, 0.03f, 0.5f);
        float spec = EvalGgxSpecular(waveN, V, sunDir, roughness);
        finalRgb += g_frame.sunColorAndRoughness.rgb * (g_frame.sunDirAndIntensity.w * spec * fresnel);
    }

    // Clustered forward: dynamic non-baked lights add specular glints only (no diffuse wash).
    if (aboveWater && !isSky3D)
    {
        float roughness = clamp(g_frame.sunColorAndRoughness.w, 0.03f, 0.5f);
        finalRgb += EvalClusteredWaterSpecular(
            input.position.xy, input.viewDepth, input.worldPos, waveN, V, roughness, fresnel);
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, allFlags & ~SLW_MAT_ADDITIVE);
    return float4(finalRgb, 1.0f);
}
