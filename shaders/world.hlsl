#include "common/types.hlsli"
#include "common/clustered.hlsli"
#include "common/materials.hlsli"
#include "common/ddgi.hlsli"

[[vk::push_constant]]
WorldPushConstants g_pc;

struct VSInput
{
    float3 position      : POSITION;
    uint normalAndStride : NORMAL;
    float2 baseUv        : TEXCOORD0;
    float2 lightmapUv    : TEXCOORD1;
    uint packedBlend     : TEXCOORD2;
    [[vk::builtin("BaseInstance")]] uint drawIndex : BASEINSTANCE;
};

struct VSOutput
{
    float4 position      : SV_Position;
    float3 worldPos      : TEXCOORD4;
    float3 worldNormal   : TEXCOORD5;
    float2 baseUv        : TEXCOORD0;
    float2 lightmapUv    : TEXCOORD1;
    float4 blendWeights  : TEXCOORD2;
    float  bumpLmStrideU : TEXCOORD3;
    float  viewDepth     : TEXCOORD6;
    nointerpolation uint drawIndex : TEXCOORD7;
};

// HL2 Radiosity Normal Mapping basis vectors in tangent space
static const float3 kBumpBasis0 = float3( 0.8164966f,  0.0f,        0.5773503f);
static const float3 kBumpBasis1 = float3(-0.4082483f,  0.7071068f,  0.5773503f);
static const float3 kBumpBasis2 = float3(-0.4082483f, -0.7071068f,  0.5773503f);

float3 PerturbNormalCotangent(float3 worldNormal, float3 dp1, float3 dp2, float2 duv1, float2 duv2, float3 tNormal)
{
    float3 dp2perp = cross(dp2, worldNormal);
    float3 dp1perp = cross(worldNormal, dp1);
    float3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float maxLenSq = max(dot(T, T), dot(B, B));
    if (maxLenSq <= 1e-10f)
    {
        return worldNormal;
    }
    float invMax = rsqrt(maxLenSq);
    float3 perturbed = T * (tNormal.x * invMax) + B * (tNormal.y * invMax) + worldNormal * tNormal.z;
    float pLen = length(perturbed);
    return (pLen > 1e-4f) ? (perturbed / pLen) : worldNormal;
}

float3 DecodeLayerNormal(float3 sampleValue, uint encoding)
{
    if (encoding == 0u) return sampleValue * 2.0f - 1.0f;
    float2 xy = encoding == 1u ? sampleValue.xy : sampleValue.xy * 2.0f - 1.0f;
    return float3(xy, sqrt(saturate(1.0f - dot(xy, xy))));
}

VSOutput VSMain(VSInput input)
{
    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(input.position, 1.0f));
    o.worldPos = input.position;
    o.worldNormal = DecodeWorldNormal(input.normalAndStride, input.packedBlend);
    o.baseUv = input.baseUv;
    o.lightmapUv = input.lightmapUv;
    o.blendWeights = DecodeWorldWeights(input.normalAndStride, input.packedBlend);
    o.bumpLmStrideU = f16tof32((input.normalAndStride >> 16u) & 0x7FFFu);
    o.viewDepth = o.position.w;
    o.drawIndex = input.drawIndex;
    return o;
}

#if defined(SLW_WORLD_SIMPLE) || defined(SLW_WORLD_BAKED) || defined(SLW_WORLD_LOCAL)
[earlydepthstencil]
#endif
float4 PSMain(VSOutput input) : SV_Target0
{
    WorldDrawData wd = g_worldDraws[input.drawIndex];
#ifdef SLW_WORLD_TERRAIN
    // Only ordinary bumped displacements, with an optional second base texture.
    wd.flags &= ~SLW_MAT_HAS_ENVMAP;
#endif
#ifdef SLW_WORLD_SIMPLE
    // Specialized low-VGPR fast path for opaque world surfaces without bump, envmap, detail, displacement, seamless, refract, or self-illum.
    // Produces bit-identical output to the full ubershader with ~2x higher RDNA 3 wave occupancy.
    float t = g_frame.camPosAndTime.w;
    float2 uv1 = input.baseUv + UnpackHalf2(wd.packedBaseScroll) * t;
    float4 albedo = SampleBindless2D(wd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1);
    float3 baseRgb = albedo.rgb * wd.tintAndAlpha.rgb;
    float outAlpha = albedo.a * wd.tintAndAlpha.a;

    float3 finalRgb;
    if ((wd.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 lm = g_textures[wd.lightmapTexIndex].Sample(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv).rgb;
        float3 geomNormal = normalize(input.worldNormal);
        lm = ShadowBakedDiffuse(lm, input.worldPos, geomNormal, input.viewDepth, wd.flags, input.position.xy);
#ifndef SLW_WORLD_BAKED
        if ((wd.flags & SLW_MAT_SKY3D) == 0u &&
            (g_frame.lightCountsAndFlags.w > 0u || (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_HAS_NONBAKED_DIR) != 0u))
        {
            lm += EvalClusteredWorldDiffuse(
                input.position.xy, input.viewDepth, input.worldPos, geomNormal);
        }
#endif
        if ((wd.flags & SLW_MAT_SKY3D) == 0u && (g_frame.postMeta.w & SLW_FRAME_META_DDGI) != 0u)
        {
            float3 toCam = g_frame.camPosAndTime.xyz - input.worldPos;
            float toCamLen = length(toCam);
            float3 ddgiV = (toCamLen > 1e-4f) ? (toCam / toCamLen) : float3(0.0f, 0.0f, 1.0f);
            float4 ddgiDyn = SampleDdgiIrradiance(
                input.worldPos, geomNormal, geomNormal, ddgiV,
                g_frame.ddgiTexMeta.y, g_frame.ddgiTexMeta.z, g_frame.ddgiTexMeta.w);
            lm += ddgiDyn.rgb * (ddgiDyn.a * g_frame.ddgiParams.z);
        }
        finalRgb = baseRgb * lm;
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, wd.flags);
    if ((wd.flags & SLW_MAT_SKY3D) == 0u)
    {
        finalRgb = ApplyClusterDebugHeatmap(finalRgb, input.position.xy, input.viewDepth);
    }
    return float4(finalRgb, outAlpha);
#else
#ifdef SLW_PLANAR_CLIP
    {
        float4 activeClip = ((wd.flags & SLW_MAT_SKY3D) != 0u) ? g_frame.skyClipPlane : g_frame.clipPlane;
        if (dot(activeClip.xyz, input.worldPos) + activeClip.w < 0.0f)
        {
            discard;
        }
    }
#endif

    float t = g_frame.camPosAndTime.w;
    float2 baseScroll = UnpackHalf2(wd.packedBaseScroll);
    float2 tex2Scroll = UnpackHalf2(wd.packedTex2Scroll);
    bool is4Way = (wd.flags & SLW_MAT_4WAY_BLEND) != 0u;
    float2 uv1 = (is4Way ? input.baseUv * tex2Scroll : input.baseUv) + baseScroll * t;

    float3 geomNormal = normalize(input.worldNormal);
#if defined(SLW_WORLD_BAKED) || defined(SLW_WORLD_LOCAL)
    // Both pipelines exclude triplanar and refractive materials.
    const bool useSeamless = false;
    const bool monitor = false;
#else
    bool monitor = (wd.flags & SLW_MAT_WORLD_MONITOR) != 0u;
    bool useSeamless = ((wd.flags & SLW_MAT_SEAMLESS) != 0u) && (wd.seamlessScale > 0.0f);
#endif
    float3 triW = geomNormal * geomNormal;
    triW /= max(triW.x + triW.y + triW.z, 1e-5f);
    float2 uvX = float2(input.worldPos.y, -input.worldPos.z) * wd.seamlessScale;
    float2 uvY = float2(input.worldPos.x, -input.worldPos.z) * wd.seamlessScale;
    float2 uvZ = float2(input.worldPos.x, -input.worldPos.y) * wd.seamlessScale;

    float4 albedo;
    if (monitor)
    {
        // Each curved strip occupies a different tile of the camera UVs. The visible
        // screen spans U=0.14..0.67 within those tiles and V=-7..-6.
        float2 slateUv = float2((frac(input.baseUv.x) - 0.14f) / 0.53f, input.baseUv.y + 7.0f);
        // The square point_camera target includes margins around the portrait display.
        // Map its central portrait area to the monitor's curved surface.
        float2 cameraUv = float2(0.22f + 0.43f * slateUv.x, slateUv.y);
        albedo = SampleBindless2D(wd.baseTexIndex, SLW_SAMPLER_LINEAR_CLAMP, cameraUv);
    }
    else if (useSeamless)
    {
        float4 ax = SampleBindless2D(wd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvX);
        float4 ay = SampleBindless2D(wd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvY);
        float4 az = SampleBindless2D(wd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvZ);
        albedo = ax * triW.x + ay * triW.y + az * triW.z;
    }
    else
    {
        albedo = SampleBindless2D(wd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1);
    }

    float4 w4 = float4(1.0f, 0.0f, 0.0f, 0.0f);
    float2 uv2_4w = input.baseUv;
    float2 uv3_4w = input.baseUv;
    float2 uv4_4w = input.baseUv;
    if (is4Way)
    {
        bool hasBase2 = (wd.flags & SLW_MAT_HAS_BASE2) != 0u;
        bool hasBase3 = (wd.baseTex3Index != 0xFFFFFFFFu);
        bool hasBase4 = (wd.baseTex4Index != 0xFFFFFFFFu);
        w4 = float4(
            max(input.blendWeights.x, 0.0f),
            hasBase2 ? max(input.blendWeights.y, 0.0f) : 0.0f,
            hasBase3 ? max(input.blendWeights.z, 0.0f) : 0.0f,
            hasBase4 ? max(input.blendWeights.w, 0.0f) : 0.0f);
        float wSum = w4.x + w4.y + w4.z + w4.w;
        w4 = (wSum > 1e-5f) ? (w4 / wSum) : float4(1.0f, 0.0f, 0.0f, 0.0f);

        float2 s2 = UnpackHalf2(wd.packedUvScale2);
        float2 s3 = UnpackHalf2(wd.packedUvScale3);
        float2 s4 = UnpackHalf2(wd.packedUvScale4);
        uv2_4w = input.baseUv * ((s2.x > 0.0f && s2.y > 0.0f) ? s2 : float2(1.0f, 1.0f));
        uv3_4w = input.baseUv * ((s3.x > 0.0f && s3.y > 0.0f) ? s3 : float2(1.0f, 1.0f));
        uv4_4w = input.baseUv * ((s4.x > 0.0f && s4.y > 0.0f) ? s4 : float2(1.0f, 1.0f));

        float4 blended = albedo * w4.x;
        if (hasBase2)
        {
            blended += SampleBindless2D(wd.baseTex2Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv2_4w) * w4.y;
        }
        if (hasBase3)
        {
            blended += SampleBindless2D(wd.baseTex3Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv3_4w) * w4.z;
        }
        if (hasBase4)
        {
            blended += SampleBindless2D(wd.baseTex4Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv4_4w) * w4.w;
        }
        albedo = blended;
    }
    else if ((wd.flags & SLW_MAT_DISPLACEMENT) != 0u && (wd.flags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float4 albedo2;
        if (useSeamless)
        {
            float4 a2x = SampleBindless2D(wd.baseTex2Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvX);
            float4 a2y = SampleBindless2D(wd.baseTex2Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvY);
            float4 a2z = SampleBindless2D(wd.baseTex2Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvZ);
            albedo2 = a2x * triW.x + a2y * triW.y + a2z * triW.z;
        }
        else
        {
            albedo2 = SampleBindless2D(wd.baseTex2Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, input.baseUv);
        }

        float blendFactor = saturate(input.blendWeights.y);
        if ((wd.flags & SLW_MAT_BLEND_MODULATE) != 0u)
        {
            uint modIdx = (wd.packedEnvTintB_Mod >> 16u) & 0xFFFFu;
            float4 blendMod = SampleBindless2D(modIdx, SLW_SAMPLER_LINEAR_WRAP_ANISO, input.baseUv);
            float minb = saturate(blendMod.g - blendMod.r);
            float maxb = max(saturate(blendMod.g + blendMod.r), minb + 1e-4f);
            blendFactor = smoothstep(minb, maxb, blendFactor);
        }
        albedo = lerp(albedo, albedo2, blendFactor);
    }

    float3 baseRgb = albedo.rgb * wd.tintAndAlpha.rgb;
    float outAlpha = albedo.a * wd.tintAndAlpha.a;

    if ((wd.flags & SLW_MAT_DECAL_MODULATE) != 0u)
    {
        return ModulateOutput(baseRgb, outAlpha, wd.flags);
    }

    if ((wd.flags & SLW_MAT_HAS_DETAIL) != 0u)
    {
        ApplyDetailTexture(
            baseRgb, wd.detailTexIndex, uv1,
            wd.detailScale, wd.detailBlendFactor, wd.detailBlendMode & 0x00FFFFFFu);
    }

#if !defined(SLW_WORLD_BAKED) && !defined(SLW_WORLD_LOCAL)
    if ((wd.flags & SLW_MAT_ALPHA_TEST) != 0u)
    {
#if defined(SLW_PLANAR_CLIP) || defined(SLW_ALPHA_TEST_DISCARD)
        if (outAlpha < wd.alphaTestRef)
        {
            discard;
        }
#endif
        // Alpha-to-coverage with fwidth derivative sharpening (Spec v3.1 Section 7.3)
        float fw = max(fwidth(outAlpha), 1e-4f);
        outAlpha = saturate((outAlpha - wd.alphaTestRef) / fw + 0.5f);
    }
#endif

    float3 finalRgb;
    if ((wd.flags & SLW_MAT_UNLIT_TWO_TEX) != 0u && (wd.flags & SLW_MAT_HAS_BASE2) != 0u)
    {
        float2 uv2 = input.baseUv + tex2Scroll * t;
        float4 tex2 = SampleBindless2D(wd.baseTex2Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv2);
        float mult = ((wd.flags & SLW_MAT_MOD2X) != 0u) ? 2.0f : 1.0f;
        if (monitor)
        {
            // Composite the three panes with finite opacity so bright sky cannot erase the image.
            float luma = dot(baseRgb, float3(0.2126f, 0.7152f, 0.0722f));
            float intensity = min(luma * 0.01f, 1.0f);
            float3 emission = float3(0.004f, 0.045f, 0.07f) + float3(1.3f, 3.6f, 4.4f) * intensity;
            finalRgb = emission * lerp(0.58f, 1.25f, tex2.g);
            outAlpha = 0.56f * wd.tintAndAlpha.a;
        }
        else
        {
            finalRgb = baseRgb * tex2.rgb * mult;
            outAlpha *= tex2.a;
        }
    }
    else if ((wd.flags & SLW_MAT_SOLID_ENERGY) != 0u)
    {
        // Unlit scrolling emissive energy tinted by $flow_color (passed in tintAndAlpha.rgb).
        finalRgb = baseRgb;
    }
    else if ((wd.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 lm;
        float bumpAlpha = 1.0f;
        float3 bumpTangentNormal = float3(0.0f, 0.0f, 1.0f);
        float3 seamlessWorldNormal = geomNormal;
        bool hasBumpTangentNormal = false;
        bool hasSeamlessBumpNormal = false;

        // Sample bump texture in draw-uniform control flow when bump is present (supports both RNM and envmap normal perturbation).
        float4 rawBumpSample = float4(0.5f, 0.5f, 1.0f, 1.0f);
        bool hasAny4WayBump = is4Way && ((wd.flags & SLW_MAT_HAS_BUMP) != 0u ||
            wd.bumpTex2Index != 0xFFFFFFFFu || wd.bumpTex3Index != 0xFFFFFFFFu || wd.bumpTex4Index != 0xFFFFFFFFu);
        if (hasAny4WayBump)
        {
            float4 neutralBump = ((wd.flags & SLW_MAT_SSBUMP) != 0u)
                ? float4(0.5773503f, 0.5773503f, 0.5773503f, 1.0f)
                : (((wd.flags & SLW_MAT_BUMP_SNORM) != 0u)
                    ? float4(0.0f, 0.0f, 1.0f, 1.0f)
                    : float4(0.5f, 0.5f, 1.0f, 1.0f));
            float4 b1 = ((wd.flags & SLW_MAT_HAS_BUMP) != 0u)
                ? SampleBindless2D(wd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1) : neutralBump;
            float4 b2 = (wd.bumpTex2Index != 0xFFFFFFFFu)
                ? SampleBindless2D(wd.bumpTex2Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv2_4w) : neutralBump;
            float4 b3 = (wd.bumpTex3Index != 0xFFFFFFFFu)
                ? SampleBindless2D(wd.bumpTex3Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv3_4w) : neutralBump;
            float4 b4 = (wd.bumpTex4Index != 0xFFFFFFFFu)
                ? SampleBindless2D(wd.bumpTex4Index, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv4_4w) : neutralBump;
            rawBumpSample = b1 * w4.x + b2 * w4.y + b3 * w4.z + b4 * w4.w;
            bumpAlpha = rawBumpSample.a;
            if ((wd.flags & SLW_MAT_SSBUMP) != 0u)
            {
                float3 ssN = rawBumpSample.x * kBumpBasis0 + rawBumpSample.y * kBumpBasis1 + rawBumpSample.z * kBumpBasis2;
                float ssLen = length(ssN);
                bumpTangentNormal = (ssLen > 1e-4f) ? (ssN / ssLen) : float3(0.0f, 0.0f, 1.0f);
                hasBumpTangentNormal = true;
            }
            else
            {
                uint formats = wd.detailBlendMode >> 24u;
                float3 flatNormal = float3(0.0f, 0.0f, 1.0f);
                float3 n1 = (wd.flags & SLW_MAT_HAS_BUMP) != 0u ? DecodeLayerNormal(b1.xyz, formats & 3u) : flatNormal;
                float3 n2 = wd.bumpTex2Index != 0xFFFFFFFFu ? DecodeLayerNormal(b2.xyz, (formats >> 2u) & 3u) : flatNormal;
                float3 n3 = wd.bumpTex3Index != 0xFFFFFFFFu ? DecodeLayerNormal(b3.xyz, (formats >> 4u) & 3u) : flatNormal;
                float3 n4 = wd.bumpTex4Index != 0xFFFFFFFFu ? DecodeLayerNormal(b4.xyz, formats >> 6u) : flatNormal;
                float3 nSample = n1 * w4.x + n2 * w4.y + n3 * w4.z + n4 * w4.w;
                float nLen = length(nSample);
                bumpTangentNormal = (nLen > 1e-4f) ? (nSample / nLen) : float3(0.0f, 0.0f, 1.0f);
                hasBumpTangentNormal = true;
            }
        }
        else if ((wd.flags & SLW_MAT_HAS_BUMP) != 0u)
        {
            if (useSeamless)
            {
                float4 bx = SampleBindless2D(wd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvX);
                float4 by = SampleBindless2D(wd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvY);
                float4 bz = SampleBindless2D(wd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uvZ);
                rawBumpSample = bx * triW.x + by * triW.y + bz * triW.z;
                bumpAlpha = rawBumpSample.a;

                float3 tNx, tNy, tNz;
                if ((wd.flags & SLW_MAT_SSBUMP) != 0u)
                {
                    float3 sx = bx.x * kBumpBasis0 + bx.y * kBumpBasis1 + bx.z * kBumpBasis2;
                    float3 sy = by.x * kBumpBasis0 + by.y * kBumpBasis1 + by.z * kBumpBasis2;
                    float3 sz = bz.x * kBumpBasis0 + bz.y * kBumpBasis1 + bz.z * kBumpBasis2;
                    tNx = (length(sx) > 1e-4f) ? normalize(sx) : float3(0.0f, 0.0f, 1.0f);
                    tNy = (length(sy) > 1e-4f) ? normalize(sy) : float3(0.0f, 0.0f, 1.0f);
                    tNz = (length(sz) > 1e-4f) ? normalize(sz) : float3(0.0f, 0.0f, 1.0f);
                }
                else if ((wd.flags & SLW_MAT_BUMP_SNORM) != 0u)
                {
                    tNx = float3(bx.xy, sqrt(saturate(1.0f - dot(bx.xy, bx.xy))));
                    tNy = float3(by.xy, sqrt(saturate(1.0f - dot(by.xy, by.xy))));
                    tNz = float3(bz.xy, sqrt(saturate(1.0f - dot(bz.xy, bz.xy))));
                }
                else
                {
                    float3 vx = bx.xyz * 2.0f - 1.0f;
                    float3 vy = by.xyz * 2.0f - 1.0f;
                    float3 vz = bz.xyz * 2.0f - 1.0f;
                    tNx = (length(vx) > 1e-4f) ? normalize(vx) : float3(0.0f, 0.0f, 1.0f);
                    tNy = (length(vy) > 1e-4f) ? normalize(vy) : float3(0.0f, 0.0f, 1.0f);
                    tNz = (length(vz) > 1e-4f) ? normalize(vz) : float3(0.0f, 0.0f, 1.0f);
                }

                // UDN triplanar normal blend preserving smooth displacement curvature.
                float3 nX = float3(geomNormal.x, geomNormal.y + tNx.x, geomNormal.z - tNx.y);
                float3 nY = float3(geomNormal.x + tNy.x, geomNormal.y, geomNormal.z - tNy.y);
                float3 nZ = float3(geomNormal.x + tNz.x, geomNormal.y - tNz.y, geomNormal.z);
                float3 blendedN = nX * triW.x + nY * triW.y + nZ * triW.z;
                seamlessWorldNormal = (length(blendedN) > 1e-4f) ? normalize(blendedN) : geomNormal;
                hasSeamlessBumpNormal = true;
            }
            else
            {
                rawBumpSample = SampleBindless2D(wd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1);
                bumpAlpha = rawBumpSample.a;
            }

            if (!useSeamless || input.bumpLmStrideU > 0.0f)
            {
                if ((wd.flags & SLW_MAT_SSBUMP) != 0u)
                {
                    float3 ssN = rawBumpSample.x * kBumpBasis0 + rawBumpSample.y * kBumpBasis1 + rawBumpSample.z * kBumpBasis2;
                    float ssLen = length(ssN);
                    bumpTangentNormal = (ssLen > 1e-4f) ? (ssN / ssLen) : float3(0.0f, 0.0f, 1.0f);
                    hasBumpTangentNormal = true;
                }
                else
                {
                    float3 nSample;
                    if ((wd.flags & SLW_MAT_BUMP_SNORM) != 0u)
                    {
                        float2 xy = rawBumpSample.xy;
                        nSample = float3(xy, sqrt(saturate(1.0f - dot(xy, xy))));
                    }
                    else
                    {
                        nSample = rawBumpSample.xyz * 2.0f - 1.0f;
                    }
                    float nLen = length(nSample);
                    bumpTangentNormal = (nLen > 1e-4f) ? (nSample / nLen) : float3(0.0f, 0.0f, 1.0f);
                    hasBumpTangentNormal = true;
                }
            }
        }

        if (input.bumpLmStrideU > 0.0f && ((wd.flags & SLW_MAT_HAS_BUMP) != 0u || hasAny4WayBump))
        {
            float3 lm1 = g_textures[wd.lightmapTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 1.0f, 0.0f)).rgb;
            float3 lm2 = g_textures[wd.lightmapTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 2.0f, 0.0f)).rgb;
            float3 lm3 = g_textures[wd.lightmapTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv + float2(input.bumpLmStrideU * 3.0f, 0.0f)).rgb;

            if ((wd.flags & SLW_MAT_SSBUMP) != 0u)
            {
                // Source Engine Self-Shadowed Bump Map ($ssbump 1): RGB directly stores directional
                // self-shadowed weights for the 3 radiosity normal basis lightmaps (no 2*n - 1 unpack).
                lm = rawBumpSample.x * lm1 + rawBumpSample.y * lm2 + rawBumpSample.z * lm3;
            }
            else
            {
                float3 dp = float3(
                    saturate(dot(bumpTangentNormal, kBumpBasis0)),
                    saturate(dot(bumpTangentNormal, kBumpBasis1)),
                    saturate(dot(bumpTangentNormal, kBumpBasis2)));
                dp *= dp;
                float dpSum = max(dp.x + dp.y + dp.z, 1e-4f);
                lm = (lm1 * dp.x + lm2 * dp.y + lm3 * dp.z) / dpSum;
            }
        }
        else
        {
            lm = g_textures[wd.lightmapTexIndex].Sample(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.lightmapUv).rgb;
        }

        // Compute world-space bumped normal only for waves that actually have tangent-space bump maps.
        float3 shadingNormal = geomNormal;
        if (hasSeamlessBumpNormal)
        {
            shadingNormal = seamlessWorldNormal;
        }
        else if (WaveActiveAnyTrue(hasBumpTangentNormal))
        {
            float3 dp1 = ddx(input.worldPos);
            float3 dp2 = ddy(input.worldPos);
            float2 duv1 = ddx(uv1);
            float2 duv2 = ddy(uv1);
            if (hasBumpTangentNormal)
            {
                shadingNormal = PerturbNormalCotangent(geomNormal, dp1, dp2, duv1, duv2, bumpTangentNormal);
            }
        }

        if (!monitor)
            lm = ShadowBakedDiffuse(lm, input.worldPos, geomNormal, input.viewDepth, wd.flags, input.position.xy);
#if !defined(SLW_PLANAR_CLIP) && !defined(SLW_WORLD_BAKED)
        // Clustered forward: layer non-baked dynamic lights cleanly on top of baked BSP lightmaps.
        if ((wd.flags & SLW_MAT_SKY3D) == 0u)
        {
            lm += EvalClusteredWorldDiffuse(
                input.position.xy, input.viewDepth, input.worldPos, shadingNormal);
        }
#endif
#if !defined(SLW_PLANAR_CLIP)
        if (!monitor && (wd.flags & SLW_MAT_SKY3D) == 0u &&
            (g_frame.postMeta.w & SLW_FRAME_META_DDGI) != 0u)
        {
            float3 toCam = g_frame.camPosAndTime.xyz - input.worldPos;
            float toCamLen = length(toCam);
            float3 ddgiV = (toCamLen > 1e-4f) ? (toCam / toCamLen) : float3(0.0f, 0.0f, 1.0f);
            float4 ddgiDyn = SampleDdgiIrradiance(
                input.worldPos, shadingNormal, geomNormal, ddgiV,
                g_frame.ddgiTexMeta.y, g_frame.ddgiTexMeta.z, g_frame.ddgiTexMeta.w);
            lm += ddgiDyn.rgb * (ddgiDyn.a * g_frame.ddgiParams.z);
        }
#endif

        float3 litRgb = baseRgb * lm;
        if ((wd.flags & SLW_MAT_SELF_ILLUM) != 0u &&
            (wd.flags & SLW_MAT_ALPHA_TEST) == 0u &&
            (wd.flags & SLW_MAT_TRANSLUCENT) == 0u)
        {
            finalRgb = lerp(litRgb, baseRgb, albedo.a);
        }
        else
        {
            finalRgb = litRgb;
        }

        if ((wd.flags & SLW_MAT_SCREEN_REFRACT) != 0u) finalRgb = 0.0f;

        // env_cubemap specular reflection (parallax-corrected + 2-probe blend + optional $envmapfresnel)
        if ((wd.flags & SLW_MAT_HAS_ENVMAP) != 0u)
        {
            uint cubeIdx = wd.packedEnvIndices & 0xFFFFu;
            uint maskIdx = (wd.packedEnvIndices >> 16u) & 0xFFFFu;
            float2 envRG = UnpackHalf2(wd.packedEnvTintRG);
            float envB = UnpackHalf2(wd.packedEnvTintB_Mod).x;
            float3 envTint = float3(envRG.x, envRG.y, envB);

            float mask = 1.0f;
            if ((wd.flags & SLW_MAT_ENVMAP_MASK) != 0u)
            {
                mask = SampleBindless2D(maskIdx, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv1).r;
            }
            else if ((wd.flags & SLW_MAT_NORMAL_ALPHA_MASK) != 0u)
            {
                mask = bumpAlpha;
            }
            else if ((wd.flags & SLW_MAT_BASE_ALPHA_MASK) != 0u)
            {
                mask = 1.0f - albedo.a;
            }

            float3 camPos = ((wd.flags & SLW_MAT_SKY3D) != 0u)
                ? g_frame.skyCamPosAndFlags.xyz
                : g_frame.camPosAndTime.xyz;
            float3 viewVec = input.worldPos - camPos;
            float viewLen = length(viewVec);
            float3 viewDir = (viewLen > 1e-4f) ? (viewVec / viewLen) : float3(0.0f, 0.0f, -1.0f);
            float3 reflDir = reflect(viewDir, shadingNormal);
            float3 envRgb = SampleCubemapBlended(
                input.worldPos, reflDir, cubeIdx, wd.packedEnvCube2AndBlend);
#if !defined(SLW_PLANAR_CLIP) && !defined(SLW_MONITOR_CAMERA)
            if ((wd.flags & (SLW_MAT_SKY3D | SLW_MAT_TRANSLUCENT)) == 0u &&
                (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_RT_REFLECT) != 0u)
            {
                float maxTint = max(envTint.r, max(envTint.g, envTint.b));
                float reflStrength = mask * maxTint;
                float minRtThreshold = ((wd.flags & SLW_MAT_LIGHTMAPPED_REFLECTIVE) != 0u) ? 0.02f : 0.15f;
                if (reflStrength >= minRtThreshold)
                {
                    float4 centerMask = LoadRtReflectionMask(input.position.xy, g_frame.rtExtraMeta.x);
                    float roughness = centerMask.w > 1e-3f ? centerMask.b : saturate(wd.baseRoughness);
                    float roughFade = 1.0f - smoothstep(0.65f, 0.75f, roughness);
                    if (roughFade > 1e-3f)
                    {
                        bool halfRes = (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_RT_HALF_RES) != 0u;
                        float4 rtRefl = SampleRtReflection(
                            input.position.xy, input.position.z, shadingNormal,
                            g_frame.rtTexMeta.y, g_frame.rtTexMeta.w, g_frame.rtExtraMeta.x, halfRes, centerMask);
                        if (rtRefl.a > 1e-3f)
                        {
                            float rtWeight = smoothstep(minRtThreshold, minRtThreshold + 0.10f, reflStrength)
                                * saturate(rtRefl.a) * roughFade;
                            envRgb = lerp(envRgb, rtRefl.rgb, rtWeight);
                        }
                    }
                }
            }
#endif
            float2 envCS = UnpackHalf2(wd.packedEnvContrastSat);
            if (envCS.x > 1e-3f)
            {
                envRgb = lerp(envRgb, envRgb * envRgb, saturate(envCS.x));
            }
            if (abs(envCS.y - 1.0f) > 1e-3f)
            {
                float envLuma = dot(envRgb, float3(0.2126f, 0.7152f, 0.0722f));
                envRgb = max(lerp(float3(envLuma, envLuma, envLuma), envRgb, envCS.y), 0.0f);
            }
            if ((wd.flags & SLW_MAT_ENV_FRESNEL) != 0u)
            {
                float ndotv = saturate(dot(shadingNormal, -viewDir));
                mask *= EvalEnvFresnel(ndotv, wd.packedEnvFresnelRG, wd.envFresnelExp);
            }
            finalRgb += envRgb * envTint * mask;
        }

#if !defined(SLW_PLANAR_CLIP) && !defined(SLW_WORLD_BAKED) && !defined(SLW_WORLD_LOCAL)
        if ((wd.flags & SLW_MAT_REFRACT) != 0u)
        {
            float3 viewVec = input.worldPos - g_frame.camPosAndTime.xyz;
            float viewLen = length(viewVec);
            float3 viewDir = (viewLen > 1e-4f) ? (viewVec / viewLen) : float3(0.0f, 0.0f, -1.0f);
            bool screenOnly = (wd.flags & SLW_MAT_SCREEN_REFRACT) != 0u;
            float amount = screenOnly ? wd.alphaTestRef : 0.35f;
            float3 refracted = SampleScreenRefract(input.position.xy, viewDir, shadingNormal, wd.tintAndAlpha.rgb, amount);
            finalRgb = screenOnly ? refracted + finalRgb : lerp(refracted, finalRgb, saturate(outAlpha * 0.5f));
            if (!screenOnly) outAlpha = 1.0f;
        }
#endif
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, wd.flags);
#ifndef SLW_PLANAR_CLIP
    if ((wd.flags & SLW_MAT_SKY3D) == 0u)
    {
        finalRgb = ApplyClusterDebugHeatmap(finalRgb, input.position.xy, input.viewDepth);
    }
#endif
    return float4(finalRgb, outAlpha);
#endif
}
