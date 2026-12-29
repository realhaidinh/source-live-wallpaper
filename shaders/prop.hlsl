#include "common/types.hlsli"
#include "common/clustered.hlsli"
#include "common/materials.hlsli"
#include "common/chemical.hlsli"
#include "common/ddgi.hlsli"

[[vk::push_constant]]
PropPushConstants g_pc;

struct VSInput
{
    float3 position    : POSITION;
    float2 octNormal   : NORMAL;
    float2 uv          : TEXCOORD0;
#ifdef SLW_SKINNED
    float4 boneWeights : BLENDWEIGHT0;
    uint4  boneIndices : BLENDINDICES0;
#else
    uint   rgb9e5Color : COLOR0;
#endif
    [[vk::builtin("BaseInstance")]] uint drawIndex : BASEINSTANCE;
};

struct VSOutput
{
    float4 position    : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv          : TEXCOORD2;
    float3 vertexColor : COLOR0;
    float  viewDepth   : TEXCOORD3;
    nointerpolation uint drawIndex : TEXCOORD4;
};

float3 RotateByQuat(float3 v, float4 q)
{
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

VSOutput VSMain(VSInput input)
{
    PropDrawData pd = g_propDraws[input.drawIndex];
    VSOutput o;
    float3 localPos = input.position;
    float3 localNrm = DecodeOctSnorm(input.octNormal);

#ifdef SLW_SKINNED
    uint b0 = (pd.boneOffset + input.boneIndices.x) * 3u;
    uint b1 = (pd.boneOffset + input.boneIndices.y) * 3u;
    uint b2 = (pd.boneOffset + input.boneIndices.z) * 3u;
    uint b3 = (pd.boneOffset + input.boneIndices.w) * 3u;

    float4 r0 = g_boneMatrices[b0 + 0u] * input.boneWeights.x
              + g_boneMatrices[b1 + 0u] * input.boneWeights.y
              + g_boneMatrices[b2 + 0u] * input.boneWeights.z
              + g_boneMatrices[b3 + 0u] * input.boneWeights.w;
    float4 r1 = g_boneMatrices[b0 + 1u] * input.boneWeights.x
              + g_boneMatrices[b1 + 1u] * input.boneWeights.y
              + g_boneMatrices[b2 + 1u] * input.boneWeights.z
              + g_boneMatrices[b3 + 1u] * input.boneWeights.w;
    float4 r2 = g_boneMatrices[b0 + 2u] * input.boneWeights.x
              + g_boneMatrices[b1 + 2u] * input.boneWeights.y
              + g_boneMatrices[b2 + 2u] * input.boneWeights.z
              + g_boneMatrices[b3 + 2u] * input.boneWeights.w;

    float4 p4 = float4(input.position, 1.0f);
    float3 origNrm = localNrm;
    localPos = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));
    localNrm = float3(dot(r0.xyz, origNrm), dot(r1.xyz, origNrm), dot(r2.xyz, origNrm));
    float nLen = length(localNrm);
    localNrm = (nLen > 1e-5f) ? (localNrm / nLen) : origNrm;
#endif

    float3 wp = RotateByQuat(localPos, pd.modelQuat) + pd.modelPos;
    float3 wn = RotateByQuat(localNrm, pd.modelQuat);
    o.position = mul(g_pc.viewProj, float4(wp, 1.0f));
    o.worldPos = wp;
    o.worldNormal = wn;
    o.uv = input.uv;
#ifdef SLW_SKINNED
    o.vertexColor = float3(1.0f, 1.0f, 1.0f);
#else
    o.vertexColor = UnpackRgb9e5(input.rgb9e5Color);
#endif
    o.viewDepth = o.position.w;
    o.drawIndex = input.drawIndex;
    return o;
}

float PropAlphaCoverage(float alpha, float alphaTestRef)
{
    float fw = max(fwidth(alpha), 1e-4f);
    return saturate((alpha - alphaTestRef) / fw + 0.5f);
}

#ifdef SLW_PROP_BAKED_COVERAGE
float4 PSMain(VSOutput input) : SV_Target0
{
    PropDrawData pd = g_propDraws[input.drawIndex];
    float2 uv = input.uv + UnpackHalf2(pd.packedBaseScroll) * g_frame.camPosAndTime.w;
    float4 albedo = SampleBindless2D(pd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv);
    float outAlpha = PropAlphaCoverage(albedo.a * pd.tintAndAlpha.a, pd.alphaTestRef);
    if (outAlpha == 0.0f)
    {
        discard;
    }

    float3 baseRgb = albedo.rgb * pd.tintAndAlpha.rgb;
    float3 litRgb = baseRgb * input.vertexColor;
    return float4(EvalFog(input.worldPos, input.viewDepth, litRgb, pd.flags), outAlpha);
}

#else

float3 EvalAmbientCube(float3 n, PropLightingEntry entry)
{
    float3 nSq = n * n;
    float3 c =
        nSq.x * ((n.x >= 0.0f) ? entry.ambientCube[0].rgb : entry.ambientCube[1].rgb) +
        nSq.y * ((n.y >= 0.0f) ? entry.ambientCube[2].rgb : entry.ambientCube[3].rgb) +
        nSq.z * ((n.z >= 0.0f) ? entry.ambientCube[4].rgb : entry.ambientCube[5].rgb);
    return max(c, 0.0f);
}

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

float EvalSourceFresnel(float ndotv, float3 ranges)
{
    float x = 1.0f - saturate(ndotv);
    float t = x * x;
    return (t < 0.5f)
        ? lerp(ranges.x, ranges.y, t * 2.0f)
        : lerp(ranges.y, ranges.z, (t - 0.5f) * 2.0f);
}

float3 ComputePropViewDir(float3 worldPos, uint flags)
{
    float3 camPos = ((flags & SLW_MAT_SKY3D) != 0u)
        ? g_frame.skyCamPosAndFlags.xyz
        : g_frame.camPosAndTime.xyz;
    float3 toCam = camPos - worldPos;
    float toCamLen = length(toCam);
    return (toCamLen > 1e-4f) ? (toCam / toCamLen) : float3(0.0f, 0.0f, 1.0f);
}

#if defined(SLW_PROP_SIMPLE) && !defined(SLW_PLANAR_CLIP) && !defined(SLW_ALPHA_TEST_DISCARD) && !defined(SLW_PROP_ZERO_COVERAGE)
[earlydepthstencil]
#endif
float4 PSMain(VSOutput input) : SV_Target0
{
    PropDrawData pd = g_propDraws[input.drawIndex];
#ifdef SLW_PROP_SIMPLE
    // Pipeline selection guarantees both features are absent. Keep all other material flags.
    pd.extraFlags &= ~(SLW_PROP_PHONG | SLW_PROP_RIMLIGHT);
#endif
#ifdef SLW_PLANAR_CLIP
    {
        float4 activeClip = ((pd.flags & SLW_MAT_SKY3D) != 0u) ? g_frame.skyClipPlane : g_frame.clipPlane;
        if (dot(activeClip.xyz, input.worldPos) + activeClip.w < 0.0f)
        {
            discard;
        }
    }
#endif

    float2 uv = input.uv + UnpackHalf2(pd.packedBaseScroll) * g_frame.camPosAndTime.w;
    float4 albedo = SampleBindless2D(pd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv);

    float3 baseRgb = albedo.rgb * pd.tintAndAlpha.rgb;
    float outAlpha = albedo.a * pd.tintAndAlpha.a;

    if ((pd.flags & SLW_MAT_DECAL_MODULATE) != 0u)
    {
        return ModulateOutput(baseRgb, outAlpha, pd.flags);
    }

    if ((pd.flags & SLW_MAT_HAS_DETAIL) != 0u)
    {
        ApplyDetailTexture(
            baseRgb, pd.detailTexIndex, uv,
            pd.detailScale, pd.detailBlendFactor, pd.detailBlendMode);
    }

#if !defined(SLW_PROP_SIMPLE) || defined(SLW_PLANAR_CLIP) || defined(SLW_ALPHA_TEST_DISCARD) || defined(SLW_PROP_ZERO_COVERAGE)
    if ((pd.flags & SLW_MAT_ALPHA_TEST) != 0u)
    {
#if defined(SLW_PLANAR_CLIP) || defined(SLW_ALPHA_TEST_DISCARD)
        if (outAlpha < pd.alphaTestRef)
        {
            discard;
        }
#endif
        outAlpha = PropAlphaCoverage(outAlpha, pd.alphaTestRef);
#ifdef SLW_PROP_ZERO_COVERAGE
        // Zero alpha-to-coverage cannot write any color/depth samples. Keep the coverage ramp
        // unchanged and skip lighting only for exactly zero coverage. Vulkan 1.3 DXC emits
        // demote-to-helper here, preserving quad derivatives for surviving fragments.
        if (outAlpha == 0.0f)
        {
            discard;
        }
#endif
    }
#endif

    float3 finalRgb;
    if ((pd.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb * input.vertexColor;
    }
    else
    {
        float3 geomN = normalize(input.worldNormal);
        float3 n = geomN;
        float bumpAlpha = 1.0f;

        // Compute screen-space derivatives only for waves that actually contain bump-mapped props.
        bool hasBump = (pd.flags & SLW_MAT_HAS_BUMP) != 0u;
        if (WaveActiveAnyTrue(hasBump))
        {
            float3 dp1 = ddx(input.worldPos);
            float3 dp2 = ddy(input.worldPos);
            float2 duv1 = ddx(uv);
            float2 duv2 = ddy(uv);
            if (hasBump)
            {
                float4 rawBump = SampleBindless2D(pd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv);
                bumpAlpha = rawBump.a;
                float3 nSample;
                if ((pd.flags & SLW_MAT_BUMP_SNORM) != 0u)
                {
                    float2 xy = rawBump.xy;
                    nSample = float3(xy, sqrt(saturate(1.0f - dot(xy, xy))));
                }
                else
                {
                    nSample = rawBump.xyz * 2.0f - 1.0f;
                }
                float nLen = length(nSample);
                float3 tNormal = (nLen > 1e-4f) ? (nSample / nLen) : float3(0.0f, 0.0f, 1.0f);
                n = PerturbNormalCotangent(geomN, dp1, dp2, duv1, duv2, tNormal);
            }
        }

        const bool isChemSlime = (pd.extraFlags & SLW_PROP_CHEMICAL_SLIME) != 0u;
        ChemicalWaveSample chem = (ChemicalWaveSample)0;
        if (isChemSlime)
        {
            chem = EvalChemicalPropWaveField(input.worldPos, geomN, g_frame.camPosAndTime.w);
            n = PerturbChemicalNormal(geomN, chem.waveSlope * 1.15f);
            float waveMod = lerp(0.56f, 1.38f, chem.crestMask);
            float slopeShade = saturate(dot(n, normalize(float3(0.35f, 0.25f, 0.90f))));
            float vein = smoothstep(0.52f, 0.90f, chem.crestMask * 0.68f + chem.boilPattern * 0.50f);
            float3 chemGlowTint = max(baseRgb, float3(0.04f, 0.14f, 0.02f));
            baseRgb = baseRgb * (waveMod * lerp(0.84f, 1.16f, slopeShade))
                    + chemGlowTint * (vein * 0.36f + chem.boilPattern * 0.14f);
        }

        bool needViewDir =
            isChemSlime ||
            ((pd.extraFlags & (SLW_PROP_PHONG | SLW_PROP_RIMLIGHT)) != 0u) ||
            ((pd.flags & (SLW_MAT_HAS_ENVMAP | SLW_MAT_REFRACT)) != 0u) ||
            (((pd.flags & SLW_MAT_SELF_ILLUM) != 0u) &&
             ((pd.flags & (SLW_MAT_ALPHA_TEST | SLW_MAT_TRANSLUCENT)) == 0u) &&
             ((pd.extraFlags & SLW_PROP_SELFILLUM_FRESNEL) != 0u));
#ifndef SLW_PLANAR_CLIP
        if ((pd.flags & SLW_MAT_SKY3D) == 0u && (g_frame.postMeta.w & SLW_FRAME_META_DDGI) != 0u)
        {
            needViewDir = true;
        }
#endif
        float3 V = needViewDir ? ComputePropViewDir(input.worldPos, pd.flags) : float3(0.0f, 0.0f, 1.0f);

        // Pre-fetch $phong / $rimlight parameters once so clustered diffuse + specular share a single loop.
        float phongExp = pd.phongParams.x;
        float phongBoost = pd.phongParams.y;
        float rimExp = pd.phongParams.z;
        float rimBoost = pd.phongParams.w;
        float rimMask = 1.0f;
        float albedoTintMask = 0.0f;
        if ((pd.extraFlags & (SLW_PROP_PHONG | SLW_PROP_RIMLIGHT)) != 0u &&
            (pd.extraFlags & SLW_PROP_PHONG_EXP_TEX) != 0u)
        {
            float4 expTex = SampleBindless2D(pd.phongExpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv);
            phongExp = max(expTex.r * 150.0f, 1.0f);
            albedoTintMask = expTex.g;
            rimMask = expTex.a;
        }
        float3 precomputedPhongSpec = float3(0.0f, 0.0f, 0.0f);
        bool didCombinedPhongLoop = false;

        float3 litRgb;
        if ((pd.flags & SLW_MAT_PROP_VHV) != 0u)
        {
            // Static prop pre-baked vertex lighting (.vhv) + bumped modulation & dynamic clustered lights.
            float3 vhvIrradiance = ShadowBakedDiffuse(input.vertexColor, input.worldPos, geomN, input.viewDepth, pd.flags, input.position.xy);
#ifndef SLW_PLANAR_CLIP
            if ((pd.flags & SLW_MAT_SKY3D) == 0u)
            {
                vhvIrradiance += EvalClusteredWorldDiffuse(
                    input.position.xy, input.viewDepth, input.worldPos, n);
                if ((g_frame.postMeta.w & SLW_FRAME_META_DDGI) != 0u)
                {
                    float4 ddgiDyn = SampleDdgiIrradiance(
                        input.worldPos, n, geomN, V,
                        g_frame.ddgiTexMeta.y, g_frame.ddgiTexMeta.z, g_frame.ddgiTexMeta.w);
                    vhvIrradiance += ddgiDyn.rgb * (ddgiDyn.a * g_frame.ddgiParams.z);
                }
            }
#endif
            litRgb = baseRgb * vhvIrradiance;
        }
        else
        {
            // Evaluate ambient cube faces before the clustered loop so the 96-byte PropLightingEntry
            // dies prior to light iteration (frees ~21 VGPRs while preserving exact addition order).
            PropLightingEntry entry = g_propLights[pd.lightEntryIndex];
            float3 irradiance = EvalAmbientCube(n, entry);
#ifndef SLW_PLANAR_CLIP
            float3 oppositeAmb = ((pd.flags & SLW_MAT_SKY3D) == 0u && (pd.flags & SLW_MAT_HALF_LAMBERT) != 0u)
                ? (EvalAmbientCube(-n, entry) * 0.14f)
                : float3(0.0f, 0.0f, 0.0f);
#endif

#ifdef SLW_PLANAR_CLIP
            // Planar reflection pass skips clustered lookups; keep lightweight directional sun.
            if (g_frame.sunDirAndIntensity.w > 0.0f)
            {
                irradiance += g_frame.sunColorAndRoughness.rgb *
                    (g_frame.sunDirAndIntensity.w * saturate(dot(n, normalize(g_frame.sunDirAndIntensity.xyz))));
            }
#else
            if ((pd.flags & SLW_MAT_SKY3D) != 0u)
            {
                // 3D skybox uses lightweight directional sun + ambientCube (no second cluster grid).
                if (g_frame.sunDirAndIntensity.w > 0.0f)
                {
                    float ndl = dot(n, normalize(g_frame.sunDirAndIntensity.xyz));
                    float diff = ((pd.flags & SLW_MAT_HALF_LAMBERT) != 0u)
                        ? pow(saturate(ndl * 0.5f + 0.5f), 2.0f)
                        : saturate(ndl);
                    irradiance += g_frame.sunColorAndRoughness.rgb * (g_frame.sunDirAndIntensity.w * diff);
                }
            }
            else
            {
                if ((g_frame.postMeta.w & SLW_FRAME_META_DDGI) != 0u)
                {
                    float4 ddgiFull = SampleDdgiIrradiance(
                        input.worldPos, n, geomN, V,
                        g_frame.ddgiTexMeta.x, g_frame.ddgiTexMeta.z, g_frame.ddgiTexMeta.w);
                    irradiance = lerp(irradiance, ddgiFull.rgb, ddgiFull.a);
                }
                if ((pd.extraFlags & SLW_PROP_PHONG) != 0u)
                {
                    float3 clusteredDiff;
                    EvalClusteredPropDiffuseAndSpecular(
                        input.position.xy, input.viewDepth, input.worldPos, n, V, phongExp,
                        clusteredDiff, precomputedPhongSpec);
                    irradiance += clusteredDiff;
                    didCombinedPhongLoop = true;
                }
                else if (!isChemSlime)
                {
                    irradiance += EvalClusteredPropIrradiance(
                        input.position.xy, input.viewDepth, input.worldPos, n);
                }
                if ((pd.flags & SLW_MAT_HALF_LAMBERT) != 0u)
                {
                    // Gentle Valve-style wrap ambient fill for softer character shading.
                    irradiance += oppositeAmb;
                }
            }
#endif

            litRgb = baseRgb * irradiance;
        }

        finalRgb = litRgb;

        // Source VertexLitGeneric $phong and $rimlight specular lighting
        if ((pd.extraFlags & (SLW_PROP_PHONG | SLW_PROP_RIMLIGHT)) != 0u)
        {
            PropLightingEntry entry = g_propLights[pd.lightEntryIndex];
            float phongMask = ((pd.flags & SLW_MAT_HAS_BUMP) != 0u) ? bumpAlpha : 1.0f;

            float ndotv = saturate(dot(n, V));
            float fresnel = EvalSourceFresnel(ndotv, pd.phongFresnelAndSiMin.xyz);
            float3 specTint = ((pd.extraFlags & SLW_PROP_PHONG_ALBEDO_TINT) != 0u)
                ? lerp(float3(1.0f, 1.0f, 1.0f), baseRgb, albedoTintMask)
                : float3(1.0f, 1.0f, 1.0f);

            if ((pd.extraFlags & SLW_PROP_PHONG) != 0u)
            {
                float3 specAccum = precomputedPhongSpec;
#ifndef SLW_PLANAR_CLIP
                if ((pd.flags & SLW_MAT_SKY3D) == 0u && !didCombinedPhongLoop)
                {
                    specAccum += EvalClusteredPropSpecular(
                        input.position.xy, input.viewDepth, input.worldPos, n, V, phongExp);
                }
#endif
                // Extract dominant directional lobe from ambient cube so baked-lit props (e.g. cave hives) still catch Phong highlights.
                float3 lumaW = float3(0.2126f, 0.7152f, 0.0722f);
                float3 domVec = float3(
                    dot(entry.ambientCube[0].rgb - entry.ambientCube[1].rgb, lumaW),
                    dot(entry.ambientCube[2].rgb - entry.ambientCube[3].rgb, lumaW),
                    dot(entry.ambientCube[4].rgb - entry.ambientCube[5].rgb, lumaW));
                float domLen = length(domVec);
                float3 domDir = (domLen > 1e-4f) ? (domVec / domLen) : float3(0.0f, 0.0f, 1.0f);
                float3 ambRefl = EvalAmbientCube(reflect(-V, n), entry);
                float3 hDomSum = domDir + V;
                float hDomLen = length(hDomSum);
                float3 Hdom = (hDomLen > 1e-4f) ? (hDomSum / hDomLen) : n;
                float domSpec = pow(saturate(dot(n, Hdom)), max(phongExp, 1.0f)) * saturate(dot(n, domDir) * 0.5f + 0.5f);
                specAccum += ambRefl * (domSpec * 0.35f + 0.03f);

                // Match Source VertexLitGeneric Phong energy scaling so specular catches sculpted detail without harsh white clipping.
                finalRgb += specAccum * specTint * (fresnel * phongBoost * phongMask * 0.45f);
            }

            if ((pd.extraFlags & SLW_PROP_RIMLIGHT) != 0u)
            {
                float rimFactor = pow(1.0f - ndotv, max(rimExp, 0.5f));
                float3 rimColor = EvalAmbientCube(reflect(-V, n), entry);
                rimColor = max(rimColor, baseRgb * 0.02f);
                finalRgb += rimColor * (rimFactor * rimBoost * rimMask * phongMask * 0.10f);
            }
        }

        if ((pd.flags & SLW_MAT_SCREEN_REFRACT) != 0u) finalRgb = 0.0f;

        // Source VertexLitGeneric $envmap cubemap reflection (e.g. wet stalactites, metallic props)
        if ((pd.flags & SLW_MAT_HAS_ENVMAP) != 0u)
        {
            uint cubeIdx = pd.packedEnvIndices & 0xFFFFu;
            uint maskIdx = (pd.packedEnvIndices >> 16u) & 0xFFFFu;
            float3 envTint = pd.envTintAndSiExp.rgb;

            float mask = 1.0f;
            if ((pd.flags & SLW_MAT_ENVMAP_MASK) != 0u)
            {
                mask = SampleBindless2D(maskIdx, SLW_SAMPLER_LINEAR_WRAP_ANISO, uv).r;
            }
            else if ((pd.flags & SLW_MAT_NORMAL_ALPHA_MASK) != 0u)
            {
                mask = bumpAlpha;
            }
            else if ((pd.flags & SLW_MAT_BASE_ALPHA_MASK) != 0u)
            {
                mask = 1.0f - albedo.a;
            }

            float3 reflDir = reflect(-V, n);
            float3 envRgb = SampleCubemapBlended(
                input.worldPos, reflDir, cubeIdx, pd.packedEnvCube2AndBlend);
#if !defined(SLW_PLANAR_CLIP) && !defined(SLW_MONITOR_CAMERA)
            if ((pd.flags & (SLW_MAT_SKY3D | SLW_MAT_TRANSLUCENT)) == 0u &&
                (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_RT_REFLECT) != 0u)
            {
                float maxTint = max(envTint.r, max(envTint.g, envTint.b));
                float reflStrength = mask * maxTint;
                if (reflStrength >= 0.15f)
                {
                    float4 centerMask = LoadRtReflectionMask(input.position.xy, g_frame.rtExtraMeta.x);
                    float roughness = centerMask.w > 1e-3f ? centerMask.b : saturate(pd.baseRoughness);
                    float roughFade = 1.0f - smoothstep(0.65f, 0.75f, roughness);
                    if (roughFade > 1e-3f)
                    {
                        bool halfRes = (g_frame.shadowAndVolMeta.w & SLW_FRAME_META_RT_HALF_RES) != 0u;
                        float4 rtRefl = SampleRtReflection(
                            input.position.xy, input.position.z, n,
                            g_frame.rtTexMeta.y, g_frame.rtTexMeta.w, g_frame.rtExtraMeta.x, halfRes, centerMask);
                        if (rtRefl.a > 1e-3f)
                        {
                            float rtWeight = smoothstep(0.15f, 0.25f, reflStrength) * saturate(rtRefl.a) * roughFade;
                            envRgb = lerp(envRgb, rtRefl.rgb, rtWeight);
                        }
                    }
                }
            }
#endif
            if (isChemSlime)
            {
                float ndotv = saturate(dot(n, V));
                float oneMinusNdotV = 1.0f - ndotv;
                float f2 = oneMinusNdotV * oneMinusNdotV;
                float f5 = f2 * f2 * oneMinusNdotV;
                mask *= saturate(0.12f + 0.68f * f5);
            }
            else if ((pd.flags & SLW_MAT_ENV_FRESNEL) != 0u)
            {
                float ndotv = saturate(dot(n, V));
                mask *= EvalEnvFresnel(ndotv, pd.packedEnvFresnelRG, pd.envFresnelExp);
            }
            finalRgb += envRgb * envTint * mask;
        }

        if (isChemSlime)
        {
            float ndotv = saturate(dot(n, V));
            float oneMinusNdotV = 1.0f - ndotv;
            float f2 = oneMinusNdotV * oneMinusNdotV;
            float specFresnel = saturate(0.06f + 0.35f * f2 * f2 * oneMinusNdotV);
            finalRgb += EvalClusteredWaterSpecular(
                input.position.xy, input.viewDepth, input.worldPos, n, V, 0.38f, specFresnel) * 0.45f;
        }

#ifndef SLW_PLANAR_CLIP
        if ((pd.flags & SLW_MAT_REFRACT) != 0u)
        {
            bool screenOnly = (pd.flags & SLW_MAT_SCREEN_REFRACT) != 0u;
            float amount = screenOnly ? pd.alphaTestRef : 0.35f;
            float3 refracted = SampleScreenRefract(input.position.xy, -V, n, pd.tintAndAlpha.rgb, amount);
            finalRgb = screenOnly ? refracted + finalRgb : lerp(refracted, finalRgb, saturate(outAlpha * 0.5f));
            if (!screenOnly) outAlpha = 1.0f;
        }
#endif

        // Source VertexLitGeneric $selfillum / $selfIllumFresnel
        if ((pd.flags & SLW_MAT_SELF_ILLUM) != 0u &&
            (pd.flags & SLW_MAT_ALPHA_TEST) == 0u &&
            (pd.flags & SLW_MAT_TRANSLUCENT) == 0u)
        {
            float3 selfIllumRgb = baseRgb * pd.selfIllumTintAndMax.rgb;
            if ((pd.extraFlags & SLW_PROP_SELFILLUM_FRESNEL) != 0u)
            {
                float siMin = pd.phongFresnelAndSiMin.w;
                float siMax = pd.selfIllumTintAndMax.w;
                float siExp = max(pd.envTintAndSiExp.w, 0.01f);
                // Source VertexLitGeneric $selfIllumFresnel: glowing core brightens toward camera-facing center
                // while fading to translucent edges; modulated by base alpha mask so non-emissive parts stay dark.
                float ndotvClamped = saturate(dot(geomN, V));
                float siFresnel = saturate(pow(ndotvClamped, siExp) * (siMax - siMin) + siMin);
                float coreGlow = pow(ndotvClamped, 1.5f);
                float siMask = saturate(albedo.a * 1.8f);
                finalRgb = lerp(finalRgb, selfIllumRgb * 0.9f, siMask * (0.35f + 0.45f * siFresnel));
                finalRgb += selfIllumRgb * (albedo.a * (0.45f + 1.35f * siFresnel + 0.55f * coreGlow));
            }
            else
            {
                finalRgb = lerp(finalRgb, selfIllumRgb, albedo.a);
            }
        }
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, pd.flags);
#ifndef SLW_PLANAR_CLIP
    if ((pd.flags & SLW_MAT_SKY3D) == 0u)
    {
        finalRgb = ApplyClusterDebugHeatmap(finalRgb, input.position.xy, input.viewDepth);
    }
#endif
    return float4(finalRgb, outAlpha);
}
#endif
