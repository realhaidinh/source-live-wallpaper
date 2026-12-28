#include "common/types.hlsli"

[[vk::push_constant]]
RtSkinPushConstants g_pc;

// Deforms GpuSkinnedVertex (32 B: float3 pos @0, snorm16x2 octNrm @12, float2 uv @16, unorm8x4 weights @24, uint8x4 indices @28)
// into tightly packed local-space float3 positions (12 B) for per-frame BLAS refit.
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID)
{
    uint idx = tid.x;
    if (idx >= g_pc.vertexCount)
    {
        return;
    }

    uint srcByte = (g_pc.srcVertexOffset + idx) * 32u;
    float3 pos = asfloat(g_rtSkinnedSrc.Load3(srcByte));
    uint wRaw = g_rtSkinnedSrc.Load(srcByte + 24u);
    uint iRaw = g_rtSkinnedSrc.Load(srcByte + 28u);

    float4 weights = float4(
        float((wRaw >> 0u) & 0xFFu),
        float((wRaw >> 8u) & 0xFFu),
        float((wRaw >> 16u) & 0xFFu),
        float((wRaw >> 24u) & 0xFFu)) * (1.0f / 255.0f);

    uint4 indices = uint4(
        (iRaw >> 0u) & 0xFFu,
        (iRaw >> 8u) & 0xFFu,
        (iRaw >> 16u) & 0xFFu,
        (iRaw >> 24u) & 0xFFu);

    uint b0 = (g_pc.boneOffset + indices.x) * 3u;
    uint b1 = (g_pc.boneOffset + indices.y) * 3u;
    uint b2 = (g_pc.boneOffset + indices.z) * 3u;
    uint b3 = (g_pc.boneOffset + indices.w) * 3u;

    float4 r0 = g_boneMatrices[b0 + 0u] * weights.x
              + g_boneMatrices[b1 + 0u] * weights.y
              + g_boneMatrices[b2 + 0u] * weights.z
              + g_boneMatrices[b3 + 0u] * weights.w;
    float4 r1 = g_boneMatrices[b0 + 1u] * weights.x
              + g_boneMatrices[b1 + 1u] * weights.y
              + g_boneMatrices[b2 + 1u] * weights.z
              + g_boneMatrices[b3 + 1u] * weights.w;
    float4 r2 = g_boneMatrices[b0 + 2u] * weights.x
              + g_boneMatrices[b1 + 2u] * weights.y
              + g_boneMatrices[b2 + 2u] * weights.z
              + g_boneMatrices[b3 + 2u] * weights.w;

    float4 p4 = float4(pos, 1.0f);
    float3 deformed = float3(dot(r0, p4), dot(r1, p4), dot(r2, p4));

    uint dstByte = (g_pc.dstVertexOffset + idx) * 12u;
    g_rtSkinnedDst[g_pc.ringSlot].Store3(dstByte, asuint(deformed));
}
