#include "common/types.hlsli"

[[vk::push_constant]]
PropPushConstants g_pc;

struct VSInput
{
    float3 position    : POSITION;
    float3 normal      : NORMAL;
    float2 uv          : TEXCOORD0;
    float3 vertexColor : COLOR0;
};

struct VSOutput
{
    float4 position    : SV_Position;
    float3 worldPos    : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv          : TEXCOORD2;
    float3 vertexColor : COLOR0;
    float  viewDepth   : TEXCOORD3;
};

float3 RotateByQuat(float3 v, float4 q)
{
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

VSOutput VSMain(VSInput input)
{
    VSOutput o;
    float3 wp = RotateByQuat(input.position, g_pc.modelQuat) + g_pc.modelPos;
    float3 wn = RotateByQuat(input.normal, g_pc.modelQuat);
    o.position = mul(g_pc.viewProj, float4(wp, 1.0f));
    o.worldPos = wp;
    o.worldNormal = wn;
    o.uv = input.uv;
    o.vertexColor = input.vertexColor;
    o.viewDepth = o.position.w;
    return o;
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

float4 PSMain(VSOutput input) : SV_Target0
{
#ifdef SLW_PLANAR_CLIP
    {
        float4 activeClip = ((g_pc.flags & SLW_MAT_SKY3D) != 0u) ? g_frame.skyClipPlane : g_frame.clipPlane;
        if (dot(activeClip.xyz, input.worldPos) + activeClip.w < 0.0f)
        {
            discard;
        }
    }
#endif

    float4 albedo = g_textures[g_pc.baseTexIndex].Sample(
        g_samplers[SLW_SAMPLER_LINEAR_WRAP_ANISO], input.uv);

    float3 baseRgb = albedo.rgb * g_pc.tintAndAlpha.rgb;
    float outAlpha = albedo.a * g_pc.tintAndAlpha.a;

    if ((g_pc.flags & SLW_MAT_ALPHA_TEST) != 0u)
    {
#ifdef SLW_PLANAR_CLIP
        if (outAlpha < g_pc.alphaTestRef)
        {
            discard;
        }
#endif
        float fw = max(fwidth(outAlpha), 1e-4f);
        outAlpha = saturate((outAlpha - g_pc.alphaTestRef) / fw + 0.5f);
    }

    float3 finalRgb;
    if ((g_pc.flags & SLW_MAT_UNLIT) != 0u)
    {
        finalRgb = baseRgb;
    }
    else
    {
        float3 litRgb;
        if ((g_pc.flags & SLW_MAT_PROP_VHV) != 0u)
        {
            // Static prop pre-baked vertex lighting (.vhv) for background06 / background07
            litRgb = baseRgb * input.vertexColor;
        }
        else
        {
            float3 n = normalize(input.worldNormal);
            PropLightingEntry entry = g_propLights[g_pc.lightEntryIndex];
            float3 irradiance = EvalAmbientCube(n, entry);

            // Add up to 4 strongest static WorldLights (primary path for background01..05)
            for (uint i = 0u; i < g_pc.lightCount; ++i)
            {
                float4 pt = entry.lightPosType[i];
                float4 cc = entry.lightColorConst[i];
                float4 lqs = entry.lightLinQuadStop[i];
                float4 sdr = entry.lightSpotDirRad[i];

                if (pt.w > 2.5f)
                {
                    // Directional skylight
                    float ndl = saturate(dot(n, normalize(pt.xyz)));
                    irradiance += cc.rgb * ndl;
                }
                else if (pt.w > 0.5f)
                {
                    float3 toLight = pt.xyz - input.worldPos;
                    float distSq = max(dot(toLight, toLight), 1.0f);
                    float dist = sqrt(distSq);
                    if (sdr.w > 0.0f && dist > sdr.w)
                    {
                        continue;
                    }
                    float3 lDir = toLight / dist;
                    float ndl = saturate(dot(n, lDir));
                    float denom = cc.w + lqs.x * dist + lqs.y * distSq;
                    float atten = (denom > 1e-4f) ? (1.0f / denom) : (1.0f / distSq);
                    if (pt.w > 1.5f)
                    {
                        // Spotlight cone falloff (stopDot = inner, stopDot2 = outer)
                        float coneCos = dot(-lDir, sdr.xyz);
                        if (coneCos <= lqs.w)
                        {
                            continue;
                        }
                        float inner = max(lqs.z, lqs.w + 1e-4f);
                        atten *= saturate((coneCos - lqs.w) / (inner - lqs.w));
                    }
                    irradiance += cc.rgb * (ndl * atten);
                }
            }

            litRgb = baseRgb * irradiance;
        }

        if ((g_pc.flags & SLW_MAT_SELF_ILLUM) != 0u &&
            (g_pc.flags & SLW_MAT_ALPHA_TEST) == 0u &&
            (g_pc.flags & SLW_MAT_TRANSLUCENT) == 0u)
        {
            finalRgb = lerp(litRgb, baseRgb, albedo.a);
        }
        else
        {
            finalRgb = litRgb;
        }
    }

    finalRgb = EvalFog(input.worldPos, input.viewDepth, finalRgb, g_pc.flags);
    return float4(finalRgb, outAlpha);
}
