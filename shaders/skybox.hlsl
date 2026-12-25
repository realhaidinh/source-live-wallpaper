#include "common/types.hlsli"

[[vk::push_constant]]
SkyPushConstants g_pc;

struct VSOutput
{
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
};

// Generates a unit cube face quad centered at the camera origin in Source Z-up right-handed space,
// matching Valve's skybox VTF edge adjacency and world yaw orientation (verified against HL2
// background01 sky_day01_01_hdr and background02 sky_day01_05_hdr light_environment sun directions):
//   Ring left->right (clockwise viewed from +Z): bk -> rt -> ft -> lf -> bk
//   0: bk (+Y)  right = +X, up = +Z   (bk.right meets rt.left)
//   1: dn (-Z)  right = -Y, up = +X
//   2: ft (-Y)  right = -X, up = +Z   (ft.right meets lf.left)
//   3: lf (-X)  right = +Y, up = +Z   (lf.right meets bk.left)
//   4: rt (+X)  right = -Y, up = +Z   (rt.right meets ft.left)
//   5: up (+Z)  right = -Y, up = -X
VSOutput VSMain(uint vertexId : SV_VertexID)
{
    static const float2 kUvs[6] = {
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(1.0f, 1.0f),
        float2(0.0f, 0.0f),
        float2(1.0f, 1.0f),
        float2(0.0f, 1.0f),
    };

    float2 uv = kUvs[vertexId];
    float s = uv.x * 2.0f - 1.0f; // -1 (left) -> +1 (right)
    float t = 1.0f - uv.y * 2.0f; // +1 (top)  -> -1 (bottom)

    float3 forward;
    float3 right;
    float3 up;

    if (g_pc.faceIndex == 0u) // bk (+Y)
    {
        forward = float3(0.0f, 1.0f, 0.0f);
        right   = float3(1.0f, 0.0f, 0.0f);
        up      = float3(0.0f, 0.0f, 1.0f);
    }
    else if (g_pc.faceIndex == 1u) // dn (-Z)
    {
        forward = float3(0.0f, 0.0f, -1.0f);
        right   = float3(0.0f, -1.0f, 0.0f);
        up      = float3(1.0f, 0.0f, 0.0f);
    }
    else if (g_pc.faceIndex == 2u) // ft (-Y)
    {
        forward = float3(0.0f, -1.0f, 0.0f);
        right   = float3(-1.0f, 0.0f, 0.0f);
        up      = float3(0.0f, 0.0f, 1.0f);
    }
    else if (g_pc.faceIndex == 3u) // lf (-X)
    {
        forward = float3(-1.0f, 0.0f, 0.0f);
        right   = float3(0.0f, 1.0f, 0.0f);
        up      = float3(0.0f, 0.0f, 1.0f);
    }
    else if (g_pc.faceIndex == 4u) // rt (+X)
    {
        forward = float3(1.0f, 0.0f, 0.0f);
        right   = float3(0.0f, -1.0f, 0.0f);
        up      = float3(0.0f, 0.0f, 1.0f);
    }
    else // up (+Z)
    {
        forward = float3(0.0f, 0.0f, 1.0f);
        right   = float3(0.0f, -1.0f, 0.0f);
        up      = float3(-1.0f, 0.0f, 0.0f);
    }

    float3 pos = forward + right * s + up * t;

    VSOutput o;
    // Project onto the exact far plane (z/w = 1.0) so early-Z skips skybox pixels occluded by world/sky3D.
    float4 clipPos = mul(g_pc.viewProj, float4(pos, 1.0f));
    o.position = clipPos.xyww;
    o.uv = uv;
    return o;
}

float3 SrgbToLinearApprox(float3 c)
{
    return pow(max(c, 0.0f), 2.2f);
}

float4 PSMain(VSOutput input) : SV_Target0
{
    // Valve 2:1 half-height side skybox textures (e.g. 512x256 with $basetexturetransform scale 1 2)
    // cover zenith (v=0) down to horizon (v=1) and clamp below horizon.
    float2 sampleUv = float2(input.uv.x, saturate(input.uv.y * g_pc.vScale));
    float4 tex = g_textures[g_pc.faceTexIndex].Sample(
        g_samplers[SLW_SAMPLER_LINEAR_CLAMP], sampleUv);

    float3 sky = tex.rgb;
    if (g_pc.hdrMode == 2u)
    {
        // Source Engine compressed HDR skybox (BGRA8888): sRGB RGB * (alpha * 16.0)
        sky = SrgbToLinearApprox(tex.rgb) * (tex.a * 16.0f);
    }
    return float4(sky, 1.0f);
}
