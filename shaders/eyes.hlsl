#include "common/types.hlsli"
#include "common/clustered.hlsli"
#include "common/materials.hlsli"

// Matches VSOutput from shaders/prop.hlsl (reuses prop_vs.spv / prop_skinned_vs.spv).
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

float3 TransformPointByBone(float3 localPos, PropDrawData pd)
{
    float3 p = localPos;
    if ((pd.extraFlags & SLW_PROP_IS_SKINNED) != 0u && pd.detailBlendMode != 0xFFFFFFFFu)
    {
        uint b = (pd.boneOffset + pd.detailBlendMode) * 3u;
        float4 p4 = float4(localPos, 1.0f);
        p = float3(
            dot(g_boneMatrices[b + 0u], p4),
            dot(g_boneMatrices[b + 1u], p4),
            dot(g_boneMatrices[b + 2u], p4));
    }
    return RotateByQuat(p, pd.modelQuat) + pd.modelPos;
}

float3 TransformDirByBone(float3 localDir, PropDrawData pd, float3 fallbackDir)
{
    float3 d = localDir;
    if ((pd.extraFlags & SLW_PROP_IS_SKINNED) != 0u && pd.detailBlendMode != 0xFFFFFFFFu)
    {
        uint b = (pd.boneOffset + pd.detailBlendMode) * 3u;
        d = float3(
            dot(g_boneMatrices[b + 0u].xyz, localDir),
            dot(g_boneMatrices[b + 1u].xyz, localDir),
            dot(g_boneMatrices[b + 2u].xyz, localDir));
    }
    float3 wd = RotateByQuat(d, pd.modelQuat);
    float len = length(wd);
    return (len > 1e-5f) ? (wd / len) : fallbackDir;
}

float3 EvalAmbientCube(float3 n, PropLightingEntry entry)
{
    float3 nSq = n * n;
    float3 c =
        nSq.x * ((n.x >= 0.0f) ? entry.ambientCube[0].rgb : entry.ambientCube[1].rgb) +
        nSq.y * ((n.y >= 0.0f) ? entry.ambientCube[2].rgb : entry.ambientCube[3].rgb) +
        nSq.z * ((n.z >= 0.0f) ? entry.ambientCube[4].rgb : entry.ambientCube[5].rgb);
    return max(c, 0.0f);
}

// Source Engine Eyes / EyeRefract shader
// PropDrawData mapping:
//   baseTexIndex         = $basetexture (sclera for Eyes; fallback for EyeRefract)
//   bumpTexIndex         = $iris (pupil_l/r for Eyes; iris sheet for EyeRefract)
//   phongExpTexIndex     = $corneatexture (EyeRefract)
//   detailTexIndex       = $ambientoccltexture (EyeRefract)
//   packedEnvIndices     = low16: $envmap cubemap slot (EyeRefract Engine/eye-reflection-cubemap- or nearest)
//   phongParams          = float4(eyeOriginLocal.xyz, eyeRadius)
//   phongFresnelAndSiMin = float4(eyeUpLocal.xyz, eyeIrisScale)
//   selfIllumTintAndMax  = float4(eyeForwardLocal.xyz, 0)
//   envTintAndSiExp      = float4(ambientOcclColor.rgb, dilation)
//   detailScale          = $parallaxstrength
//   detailBlendFactor    = $corneabumpstrength
//   detailBlendMode      = eyeBoneIndex (0xFFFFFFFFu if unboned)
float4 PSMain(VSOutput input) : SV_Target0
{
    PropDrawData pd = g_propDraws[input.drawIndex];
#ifdef SLW_PLANAR_CLIP
    {
        float4 activeClip = ((pd.flags & SLW_MAT_SKY3D) != 0u) ? g_frame.skyClipPlane : g_frame.clipPlane;
        if (dot(activeClip.xyz, input.worldPos) + activeClip.w < 0.0f)
        {
            discard;
        }
    }
#endif

#ifdef SLW_PLANAR_CLIP
    float3 camPos = ((pd.flags & SLW_MAT_SKY3D) != 0u)
        ? g_frame.skyCamPosAndFlags.xyz
        : g_frame.reflCamPosAndFlags.xyz;
#else
    float3 camPos = ((pd.flags & SLW_MAT_SKY3D) != 0u)
        ? g_frame.skyCamPosAndFlags.xyz
        : g_frame.camPosAndTime.xyz;
#endif
    float3 toCam = camPos - input.worldPos;
    float toCamLen = length(toCam);
    float3 V = (toCamLen > 1e-4f) ? (toCam / toCamLen) : float3(0.0f, 0.0f, 1.0f);

    float3 eyeOrigin = TransformPointByBone(pd.phongParams.xyz, pd);
    float3 eyeUp     = TransformDirByBone(pd.phongFresnelAndSiMin.xyz, pd, float3(0.0f, 0.0f, 1.0f));
    float3 eyeFwd    = TransformDirByBone(pd.selfIllumTintAndMax.xyz, pd, float3(0.0f, -1.0f, 0.0f));
    // Re-orthonormalize tangent basis (right = up x fwd matches Source left-to-right iris UVs when facing character).
    float3 rightRaw = cross(eyeUp, eyeFwd);
    float rightLen = length(rightRaw);
    float3 fallbackRight = (abs(eyeFwd.x) > 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 eyeRight = (rightLen > 1e-4f) ? (rightRaw / rightLen) : normalize(cross(fallbackRight, eyeFwd));
    float3 upOrthoRaw = cross(eyeFwd, eyeRight);
    float upOrthoLen = length(upOrthoRaw);
    eyeUp = (upOrthoLen > 1e-4f) ? (upOrthoRaw / upOrthoLen) : float3(0.0f, 0.0f, 1.0f);

    float eyeRadius = max(pd.phongParams.w, 0.05f);
    float irisScale = max(pd.phongFresnelAndSiMin.w, 0.05f);

    float3 geomN = normalize(input.worldNormal);
    float3 samplePos = input.worldPos;

#ifdef SLW_EYEREFRACT
    // Optional ray-vs-sphere intersection for perfectly spherical EyeRefract silhouette & shading normal.
    if ((pd.extraFlags & SLW_PROP_EYE_RAYTRACE) != 0u)
    {
        float3 oc = camPos - eyeOrigin;
        float b = dot(oc, -V);
        float c = dot(oc, oc) - eyeRadius * eyeRadius;
        float disc = b * b - c;
        if (disc > 0.0f)
        {
            float tHit = -b - sqrt(disc);
            if (tHit > 0.0f)
            {
                samplePos = camPos - V * tHit;
            }
        }
        else if ((pd.extraFlags & SLW_PROP_EYE_SPHERE_KILL) != 0u)
        {
            discard;
        }
    }
#endif

    float3 rel = samplePos - eyeOrigin;
    float relLen = length(rel);
    float3 sphereN = (relLen > 1e-4f) ? (rel / relLen) : geomN;
    float frontDot = dot(sphereN, eyeFwd);

    // Iris tangent-plane projection (centered at 0.5, 0.5).
    float2 irisUv = float2(
        dot(rel, eyeRight) * irisScale + 0.5f,
        dot(rel, -eyeUp) * irisScale + 0.5f);

    float3 baseRgb;
    float3 shadingN = sphereN;
    float corneaMask = 1.0f;
    float outAlpha = pd.tintAndAlpha.a;

#ifdef SLW_EYEREFRACT
    float2 corneaUv = irisUv;
    float parallaxAmount = pd.detailScale;
    float bumpStrength = pd.detailBlendFactor;
    float dilation = saturate(pd.envTintAndSiExp.w);
    float3 aoColor = pd.envTintAndSiExp.rgb;

    float heightMask = 1.0f;
    if ((pd.extraFlags & SLW_PROP_EYE_HAS_CORNEA) != 0u)
    {
        float4 corneaTex = SampleBindless2D(pd.phongExpTexIndex, SLW_SAMPLER_LINEAR_CLAMP, corneaUv);
        float2 cNorm = (corneaTex.rg * 2.0f - 1.0f) * bumpStrength;
        shadingN = normalize(eyeRight * cNorm.x - eyeUp * cNorm.y + sphereN);
        heightMask = corneaTex.b;
        corneaMask = saturate(corneaTex.a > 0.001f ? corneaTex.a : heightMask);
    }

    // Parallax refraction offset pushes the iris visually behind the curved cornea.
    float2 viewTanXY = float2(dot(V, eyeRight), dot(V, -eyeUp));
    float2 refrUv = irisUv - viewTanXY * (parallaxAmount * heightMask * 0.25f);

    // Smooth radial pupil dilation around iris center (0.5, 0.5).
    float2 fromCenter = refrUv - 0.5f;
    float dist = length(fromCenter);
    float dilationFactor = lerp(1.22f, 0.78f, dilation);
    float dilateBlend = smoothstep(0.45f, 0.0f, dist);
    float2 finalIrisUv = 0.5f + fromCenter * lerp(1.0f, dilationFactor, dilateBlend);

    float4 irisTex = SampleBindless2D(pd.bumpTexIndex, SLW_SAMPLER_LINEAR_CLAMP, finalIrisUv);
    baseRgb = irisTex.rgb * pd.tintAndAlpha.rgb;
    if (frontDot <= 0.0f)
    {
        baseRgb *= 0.25f;
    }

    // Eyelid ambient occlusion texture ($ambientoccltexture, e.g. Engine/eye-extra).
    if ((pd.extraFlags & SLW_PROP_EYE_HAS_AO) != 0u)
    {
        float3 aoSample = SampleBindless2D(pd.detailTexIndex, SLW_SAMPLER_LINEAR_CLAMP, input.uv).rgb;
        baseRgb *= lerp(aoColor, float3(1.0f, 1.0f, 1.0f), aoSample);
    }
#else
    // Standard HL2 Eyes shader: sclera ($basetexture) + projected iris ($iris).
    float4 scleraTex = SampleBindless2D(pd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, input.uv);
    float4 irisTex = SampleBindless2D(pd.bumpTexIndex, SLW_SAMPLER_LINEAR_CLAMP, irisUv);

    bool inIrisBounds =
        frontDot > 0.0f &&
        irisUv.x >= 0.0f && irisUv.x <= 1.0f &&
        irisUv.y >= 0.0f && irisUv.y <= 1.0f;
    float irisMask = inIrisBounds ? saturate(irisTex.a) : 0.0f;

    baseRgb = lerp(scleraTex.rgb, irisTex.rgb, irisMask) * pd.tintAndAlpha.rgb;
    // Slight soft shading toward the outer edges of the eyeball for socket depth.
    float socketAo = lerp(0.55f, 1.0f, saturate(frontDot * 1.15f + 0.1f));
    baseRgb *= socketAo;
    corneaMask = lerp(0.55f, 1.0f, irisMask);
    shadingN = normalize(lerp(geomN, sphereN, 0.7f));
    outAlpha *= scleraTex.a;
#endif

    float3 finalRgb;
    if ((pd.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        PropLightingEntry entry = g_propLights[pd.lightEntryIndex];
        float3 irradiance = EvalAmbientCube(sphereN, entry);

#ifdef SLW_PLANAR_CLIP
        if (g_frame.sunDirAndIntensity.w > 0.0f)
        {
            float ndl = dot(sphereN, normalize(g_frame.sunDirAndIntensity.xyz));
            float diff = ((pd.flags & SLW_MAT_HALF_LAMBERT) != 0u)
                ? pow(saturate(ndl * 0.5f + 0.5f), 2.0f)
                : saturate(ndl);
            irradiance += g_frame.sunColorAndRoughness.rgb * (g_frame.sunDirAndIntensity.w * diff);
        }
#else
        irradiance += EvalClusteredPropIrradiance(input.position.xy, input.viewDepth, samplePos, sphereN);
        if ((pd.flags & SLW_MAT_HALF_LAMBERT) != 0u)
        {
            irradiance += EvalAmbientCube(-sphereN, entry) * 0.16f;
        }
#endif

        finalRgb = baseRgb * irradiance;

        // Wet cornea catchlight (sharp specular from clustered lights + dominant ambient cube lobe).
        float specExp = 128.0f;
        float3 specAccum = float3(0.0f, 0.0f, 0.0f);
#ifndef SLW_PLANAR_CLIP
        specAccum += EvalClusteredPropSpecular(input.position.xy, input.viewDepth, samplePos, shadingN, V, specExp);
#endif
        float3 lumaW = float3(0.2126f, 0.7152f, 0.0722f);
        float3 domVec = float3(
            dot(entry.ambientCube[0].rgb - entry.ambientCube[1].rgb, lumaW),
            dot(entry.ambientCube[2].rgb - entry.ambientCube[3].rgb, lumaW),
            dot(entry.ambientCube[4].rgb - entry.ambientCube[5].rgb, lumaW));
        float domLen = length(domVec);
        float3 domDir = (domLen > 1e-4f) ? (domVec / domLen) : normalize(eyeFwd + eyeUp * 0.5f);
        float3 hSum = domDir + V;
        float hLen = length(hSum);
        float3 H = (hLen > 1e-4f) ? (hSum / hLen) : shadingN;
        float domSpec = pow(saturate(dot(shadingN, H)), specExp) * saturate(dot(shadingN, domDir) * 0.5f + 0.5f);
        specAccum += EvalAmbientCube(reflect(-V, shadingN), entry) * (domSpec * 1.15f);

        float ndotv = saturate(dot(shadingN, V));
        float fresnel = lerp(0.06f, 0.85f, pow(1.0f - ndotv, 4.0f));
        finalRgb += specAccum * (corneaMask * (0.45f + 0.55f * fresnel));

        // Cornea cubemap reflection ($envmap Engine/eye-reflection-cubemap- or nearest scene cubemap).
        if ((pd.flags & SLW_MAT_HAS_ENVMAP) != 0u)
        {
            uint cubeIdx = pd.packedEnvIndices & 0xFFFFu;
            float3 reflDir = reflect(-V, shadingN);
            float3 envRgb = SampleCubemapBlended(samplePos, reflDir, cubeIdx, pd.packedEnvCube2AndBlend);
#ifdef SLW_EYEREFRACT
            finalRgb += envRgb * (corneaMask * fresnel * 0.85f);
#else
            finalRgb += envRgb * (corneaMask * fresnel * 0.25f);
#endif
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
