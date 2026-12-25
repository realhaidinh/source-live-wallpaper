#include "common/types.hlsli"
#include "common/clustered.hlsli"

[[vk::push_constant]]
DustMotePushConstants g_pc;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    float3 color    : TEXCOORD1;
    float  alpha    : TEXCOORD2;
};

float Hash11(float p)
{
    p = frac(p * 0.1031f);
    p *= p + 33.33f;
    p *= p + p;
    return frac(p);
}

VSOutput VSMain(uint vertexId : SV_VertexID, uint instanceId : SV_InstanceID)
{
    float fid = float(instanceId);
    float r0 = Hash11(fid * 1.13f + 0.17f);
    float r1 = Hash11(fid * 2.71f + 0.53f);
    float r2 = Hash11(fid * 3.97f + 0.89f);
    float r3 = Hash11(fid * 5.23f + 0.31f);

    float t = fmod(max(g_frame.camPosAndTime.w, 0.0f), 3600.0f);
    float3 camPos = g_frame.camPosAndTime.xyz;

    // Wrap each mote inside a camera-centered 3D volume so motes stay lush everywhere without CPU updates.
    const float3 boxSize = float3(720.0f, 720.0f, 380.0f);
    float3 base = float3(r0, r1, r2) * boxSize;
    float3 drift = float3(
        t * (4.0f + r3 * 6.0f) + sin(t * (0.35f + r1 * 0.45f) + r0 * 6.283f) * 18.0f,
        t * (2.5f + r0 * 4.0f) + cos(t * (0.30f + r2 * 0.50f) + r1 * 6.283f) * 18.0f,
        t * (2.0f + r2 * 4.0f) + sin(t * (0.25f + r3 * 0.40f) + r2 * 6.283f) * 12.0f);

    float3 rel = frac((base + drift - camPos) / boxSize) * boxSize - boxSize * 0.5f;
    float3 worldCenter = camPos + rel;
    float dist = length(rel);

    // Smoothly fade motes near camera lens and near outer box boundary.
    float distFade = smoothstep(42.0f, 120.0f, dist) * (1.0f - smoothstep(260.0f, 355.0f, dist));
    float twinkle = 0.55f + 0.45f * sin(t * (0.8f + r3 * 1.6f) + r0 * 12.566f);
    float alpha = g_pc.camUpAndAlpha.w * distFade * twinkle;

    // Gentle sunlit/ambient tint, boosted when catching nearby sun or clustered dynamic lights.
    float3 moteColor = float3(0.45f, 0.44f, 0.40f);
    if (g_frame.sunDirAndIntensity.w > 0.0f)
    {
        float sunVis = (g_frame.shadowAndVolMeta.x > 0u)
            ? SampleSunCsmShadow1TapAir(worldCenter, max(dist, 8.0f))
            : 0.65f;
        moteColor += g_frame.sunColorAndRoughness.rgb * (g_frame.sunDirAndIntensity.w * sunVis * 0.85f);
    }

    // Quad corners from 6 vertices (2 triangles, no vertex buffer required).
    static const float2 kCorners[6] = {
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f,  1.0f),
    };
    float2 c = kCorners[vertexId];
    float size = g_pc.camRightAndSize.w * (0.65f + r3 * 0.95f);
    float3 worldPos = worldCenter + g_pc.camRightAndSize.xyz * (c.x * size) + g_pc.camUpAndAlpha.xyz * (c.y * size);

    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(worldPos, 1.0f));
    o.uv = c;
    o.color = moteColor;
    o.alpha = alpha;

    // Compute clustered dynamic light tint uniformly from the mote center (not corner position).
    float4 clipCenter = mul(g_pc.viewProj, float4(worldCenter, 1.0f));
    if (g_frame.lightCountsAndFlags.z > 0u && clipCenter.w > 4.0f)
    {
        float2 ndc = clipCenter.xy / clipCenter.w;
        float2 vp = max(g_frame.viewportAndSkyScale.xy, float2(1.0f, 1.0f));
        float2 fragXY = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f) * vp;
        uint clusterIdx = GetClusterIndex(fragXY, clipCenter.w);
        ClusterGridEntry entry = g_clusterGrid[clusterIdx];
        uint n = min(entry.count, 8u);
        for (uint i = 0u; i < n; ++i)
        {
            GpuLightData light = g_lights[g_clusterIndices[entry.offset + i]];
            if ((light.flags & SLW_LIGHT_FLAG_ENABLED) == 0u || light.type == SLW_LIGHT_DIRECTIONAL) continue;
            float3 d = light.position - worldCenter;
            float distSq = max(dot(d, d), 16.0f);
            float ld = sqrt(distSq);
            float att = ComputeLightAttenuation(ld, distSq, light);
            o.color += light.color * (att * 2.5f);
        }
    }
    return o;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    float r2 = dot(input.uv, input.uv);
    if (r2 >= 1.0f)
    {
        discard;
    }
    float soft = pow(saturate(1.0f - r2), 2.2f);
    return float4(input.color * (soft * input.alpha), 1.0f);
}
