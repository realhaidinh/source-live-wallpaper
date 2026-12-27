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

float3 TransformMouthForward(float3 localFwd, PropDrawData pd)
{
    float3 d = localFwd;
    if ((pd.extraFlags & SLW_PROP_IS_SKINNED) != 0u && pd.detailBlendMode != 0xFFFFFFFFu)
    {
        uint b = (pd.boneOffset + pd.detailBlendMode) * 3u;
        d = float3(
            dot(g_boneMatrices[b + 0u].xyz, localFwd),
            dot(g_boneMatrices[b + 1u].xyz, localFwd),
            dot(g_boneMatrices[b + 2u].xyz, localFwd));
    }
    float3 wd = RotateByQuat(d, pd.modelQuat);
    float len = length(wd);
    return (len > 1e-5f) ? (wd / len) : float3(0.0f, -1.0f, 0.0f);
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

// Source Engine Teeth shader (HL2 Teeth / MouthShader)
// PropDrawData mapping:
//   baseTexIndex         = $basetexture (teeth/mouth albedo)
//   bumpTexIndex         = optional $bumpmap (alpha = specular mask)
//   phongParams          = float4(phongExponent, phongBoost, mouthOpen, 0)
//   phongFresnelAndSiMin = float4(mouthForwardLocal.xyz, 0)
//   detailBlendMode      = mouthBoneIndex (0xFFFFFFFFu if unboned)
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

    float4 albedo = SampleBindless2D(pd.baseTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, input.uv);
    float3 baseRgb = albedo.rgb * pd.tintAndAlpha.rgb;
    float outAlpha = albedo.a * pd.tintAndAlpha.a;

    float3 finalRgb;
    if ((pd.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 geomN = normalize(input.worldNormal);
        float3 n = geomN;
        float specMask = 0.25f;

        float3 dp1 = ddx(input.worldPos);
        float3 dp2 = ddy(input.worldPos);
        float2 duv1 = ddx(input.uv);
        float2 duv2 = ddy(input.uv);

        bool hasBump = (pd.flags & SLW_MAT_HAS_BUMP) != 0u;
        if (hasBump)
        {
            float4 rawBump = SampleBindless2D(pd.bumpTexIndex, SLW_SAMPLER_LINEAR_WRAP_ANISO, input.uv);
            specMask = rawBump.a;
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

        // Source mouth-forward darkening: front teeth catch light; rear molars/inner mouth stay shadowed.
        float3 mouthFwd = TransformMouthForward(pd.phongFresnelAndSiMin.xyz, pd);
        float mouthOpen = saturate(pd.phongParams.z);
        float mouthFacing = saturate(dot(geomN, mouthFwd));
        float mouthIllum = lerp(0.16f, 1.0f, mouthFacing * mouthFacing) * lerp(0.55f, 1.0f, mouthOpen);

        PropLightingEntry entry = g_propLights[pd.lightEntryIndex];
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

        // Wet enamel specular highlight (stronger and sharper when $bumpmap + $phongexponent are provided, e.g. Alyx).
        float specExp = hasBump ? max(pd.phongParams.x, 12.0f) : 48.0f;
        float specScale = hasBump ? (0.45f * max(pd.phongParams.y, 0.25f)) : 0.18f;
        float3 specAccum = float3(0.0f, 0.0f, 0.0f);

        float3 irradiance = EvalAmbientCube(n, entry);
#ifdef SLW_PLANAR_CLIP
        if (g_frame.sunDirAndIntensity.w > 0.0f)
        {
            float ndl = dot(n, normalize(g_frame.sunDirAndIntensity.xyz));
            float diff = ((pd.flags & SLW_MAT_HALF_LAMBERT) != 0u)
                ? pow(saturate(ndl * 0.5f + 0.5f), 2.0f)
                : saturate(ndl);
            irradiance += g_frame.sunColorAndRoughness.rgb * (g_frame.sunDirAndIntensity.w * diff);
        }
#else
        float3 oppositeAmb = ((pd.flags & SLW_MAT_HALF_LAMBERT) != 0u)
            ? (EvalAmbientCube(-n, entry) * 0.14f)
            : float3(0.0f, 0.0f, 0.0f);
        float3 clusteredDiff;
        EvalClusteredPropDiffuseAndSpecular(
            input.position.xy, input.viewDepth, input.worldPos, n, V, specExp,
            clusteredDiff, specAccum);
        irradiance += clusteredDiff;
        if ((pd.flags & SLW_MAT_HALF_LAMBERT) != 0u)
        {
            irradiance += oppositeAmb;
        }
#endif

        finalRgb = baseRgb * irradiance * mouthIllum;
        float3 lumaW = float3(0.2126f, 0.7152f, 0.0722f);
        float3 domVec = float3(
            dot(entry.ambientCube[0].rgb - entry.ambientCube[1].rgb, lumaW),
            dot(entry.ambientCube[2].rgb - entry.ambientCube[3].rgb, lumaW),
            dot(entry.ambientCube[4].rgb - entry.ambientCube[5].rgb, lumaW));
        float domLen = length(domVec);
        float3 domDir = (domLen > 1e-4f) ? (domVec / domLen) : mouthFwd;
        float3 hSum = domDir + V;
        float hLen = length(hSum);
        float3 H = (hLen > 1e-4f) ? (hSum / hLen) : n;
        float domSpec = pow(saturate(dot(n, H)), specExp) * saturate(dot(n, domDir) * 0.5f + 0.5f);
        specAccum += EvalAmbientCube(reflect(-V, n), entry) * (domSpec * 0.6f);

        float ndotv = saturate(dot(n, V));
        float fresnel = lerp(0.04f, 0.65f, pow(1.0f - ndotv, 4.0f));
        finalRgb += specAccum * (specMask * specScale * fresnel * mouthIllum);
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
