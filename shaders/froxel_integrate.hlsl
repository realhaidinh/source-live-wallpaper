#include "common/types.hlsli"

static const uint FROXEL_X = 160u;
static const uint FROXEL_Y = 90u;
static const uint FROXEL_Z = 64u;

float SliceToDepth(float zNorm, float zNear, float zFar)
{
    return zNear * pow(max(zFar / max(zNear, 1e-3f), 1.001f), saturate(zNorm));
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= FROXEL_X || id.y >= FROXEL_Y)
    {
        return;
    }

    float maxDist = max(g_frame.volumetricParams.z, 128.0f);
    float zNear = max(g_frame.clusterZParams.x, 1.0f);
    float zFar = min(max(g_frame.clusterZParams.y, zNear + 1.0f), maxDist);
    bool resetHistory = ((g_frame.shadowAndVolMeta.w & 1u) != 0u);

    float2 uv = (float2(id.xy) + 0.5f) / float2(FROXEL_X, FROXEL_Y);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float4 farWorldH = mul(g_frame.invViewProj, float4(ndc, 1.0f, 1.0f));
    float3 farWorld = farWorldH.xyz / max(abs(farWorldH.w), 1e-5f);
    float3 camPos = g_frame.camPosAndTime.xyz;
    float3 rayDir = normalize(farWorld - camPos);
    float forwardDot = max(dot(rayDir, normalize(g_frame.camForwardAndDt.xyz)), 0.1f);

    float3 accumLight = float3(0.0f, 0.0f, 0.0f);
    float transmittance = 1.0f;
    float prevDepth = zNear;

    for (uint z = 0u; z < FROXEL_Z; ++z)
    {
        float zNorm = (float(z) + 0.5f) / float(FROXEL_Z);
        float depth = SliceToDepth(zNorm, zNear, zFar);
        float stepLen = max((depth - prevDepth) / forwardDot, 0.0f);
        prevDepth = depth;

        float4 s = g_froxelScatterSampled.Load(int4(int(id.x), int(id.y), int(z), 0));
        float3 sliceScatter = max(s.rgb, 0.0f);
        float sigmaT = max(s.a, 0.0f);

        float sliceTrans = exp(-sigmaT * stepLen);
        float3 stepIntegral = (sigmaT > 1e-6f)
            ? (sliceScatter * ((1.0f - sliceTrans) / sigmaT))
            : (sliceScatter * stepLen);

        accumLight += transmittance * stepIntegral;
        transmittance *= sliceTrans;

        float4 integrated = float4(accumLight, transmittance);

        // Temporal reprojection blend for smooth jitter-free godrays.
        if (!resetHistory)
        {
            float3 worldPos = camPos + rayDir * (depth / forwardDot);
            float4 prevClip = mul(g_frame.prevViewProj, float4(worldPos, 1.0f));
            if (prevClip.w > 1e-3f)
            {
                float2 prevNdc = prevClip.xy / prevClip.w;
                float2 prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
                if (all(prevUv >= 0.0f) && all(prevUv <= 1.0f))
                {
                    float4 hist = g_froxelHistorySampled.SampleLevel(
                        g_samplers[SLW_SAMPLER_LINEAR_CLAMP], float3(prevUv, zNorm), 0.0f);
                    integrated = lerp(integrated, hist, 0.85f);
                }
            }
        }

        g_froxelIntegratedRW[uint3(id.x, id.y, z)] = integrated;
    }
}
