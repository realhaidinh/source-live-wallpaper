#include "common/types.hlsli"

static const uint SLW_PARTICLE_FLAG_ADDITIVE      = 1u << 0u;
static const uint SLW_PARTICLE_FLAG_RIBBON        = 1u << 1u;
static const uint SLW_PARTICLE_FLAG_WORLD_ALIGNED = 1u << 2u;
static const uint SLW_PARTICLE_FLAG_SKY3D         = 1u << 3u;

// 112 bytes exact (matches ParticlePushConstants in world_renderer_internal.hpp)
struct ParticlePushConstants
{
    float4x4 viewProj;
    float4   camRightAndPad;
    float4   camUpAndPad;
    float4   camPosAndFlags;
};

[[vk::push_constant]]
ParticlePushConstants g_pc;

struct VSInput
{
    [[vk::location(0)]] float4 posAndSize        : TEXCOORD0; // xyz = pos, w = size
    [[vk::location(1)]] float4 axisAndRot        : TEXCOORD1; // xyz = axis/normal, w = rot (rad)
    [[vk::location(2)]] uint4  packedColorUv     : TEXCOORD2; // x = colorRG f16x2, y = colorBA f16x2, z = uvMin unorm16x2, w = uvMax unorm16x2
    [[vk::location(3)]] uint   texIndex          : TEXCOORD3;
    [[vk::location(4)]] uint   flags             : TEXCOORD4;
    [[vk::location(5)]] float2 overbrightAddSelf : TEXCOORD5; // x = overbright, y = addSelf
};

struct VSOutput
{
    float4 position  : SV_Position;
    float2 uv        : TEXCOORD0;
    float3 worldPos  : TEXCOORD1;
    float  viewDepth : TEXCOORD2;
    nointerpolation float4 colorAlpha        : TEXCOORD3;
    nointerpolation uint   texIndex          : TEXCOORD4;
    nointerpolation uint   flags             : TEXCOORD5;
    nointerpolation float2 overbrightAddSelf : TEXCOORD6;
};

float2 UnpackUnorm16x2(uint packed)
{
    return float2(float(packed & 0xFFFFu), float(packed >> 16u)) * (1.0f / 65535.0f);
}

VSOutput VSMain(VSInput input, uint vertexId : SV_VertexID)
{
    static const float2 kCorners[6] = {
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f, -1.0f),
        float2( 1.0f,  1.0f),
        float2(-1.0f,  1.0f),
    };
    static const float2 kUvs[6] = {
        float2(0.0f, 1.0f),
        float2(1.0f, 1.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 0.0f),
    };

    const float2 c = kCorners[vertexId];
    const float3 pos = input.posAndSize.xyz;
    const float  size = input.posAndSize.w;
    const float3 axis = input.axisAndRot.xyz;
    const float  rot = input.axisAndRot.w;
    const uint   flags = input.flags;

    float3 wp = pos;
    if ((flags & SLW_PARTICLE_FLAG_RIBBON) != 0u)
    {
        // Mode 1: Ribbon / streak spanning pos to pos + axis with half-width size.
        const float axisLen = length(axis);
        if (axisLen > 1e-5f)
        {
            const float3 mid = pos + 0.5f * axis;
            const float3 toCam = g_pc.camPosAndFlags.xyz - mid;
            const float3 sideRaw = cross(axis, toCam);
            const float  sideLen = length(sideRaw);
            if (sideLen > 1e-5f)
            {
                const float3 side = sideRaw / sideLen;
                const float  tAlong = c.y * 0.5f + 0.5f;
                wp = pos + axis * tAlong + side * (c.x * size);
            }
        }
    }
    else if ((flags & SLW_PARTICLE_FLAG_WORLD_ALIGNED) != 0u)
    {
        // Mode 2: World-aligned quad in plane perpendicular to unit normal axis.
        const float  nLen = length(axis);
        const float3 n = (nLen > 1e-5f) ? (axis / nLen) : float3(0.0f, 0.0f, 1.0f);
        const float3 refAxis = (abs(n.z) < 0.99f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        const float3 t0 = normalize(cross(refAxis, n));
        const float3 b0 = cross(n, t0);
        const float  ca = cos(rot);
        const float  sa = sin(rot);
        const float3 right = t0 * ca + b0 * sa;
        const float3 up = -t0 * sa + b0 * ca;
        wp = pos + (right * c.x + up * c.y) * size;
    }
    else
    {
        // Mode 0: Camera-aligned billboard rotated by rot.
        const float  ca = cos(rot);
        const float  sa = sin(rot);
        const float3 camR = g_pc.camRightAndPad.xyz;
        const float3 camU = g_pc.camUpAndPad.xyz;
        const float3 right = camR * ca + camU * sa;
        const float3 up = -camR * sa + camU * ca;
        wp = pos + (right * c.x + up * c.y) * size;
    }

    const float2 uvMin = UnpackUnorm16x2(input.packedColorUv.z);
    const float2 uvMax = UnpackUnorm16x2(input.packedColorUv.w);

    VSOutput o;
    o.position = mul(g_pc.viewProj, float4(wp, 1.0f));
    o.uv = lerp(uvMin, uvMax, kUvs[vertexId]);
    o.worldPos = wp;
    o.viewDepth = o.position.w;
    o.colorAlpha = float4(UnpackHalf2(input.packedColorUv.x), UnpackHalf2(input.packedColorUv.y));
    o.texIndex = input.texIndex;
    o.flags = flags;
    o.overbrightAddSelf = input.overbrightAddSelf;
    return o;
}

float4 PSMain(VSOutput input) : SV_Target0
{
    float4 tex;
    if (input.texIndex == 0xFFFFFFFFu)
    {
        // Procedural soft radial glow fallback.
        const float r = length(input.uv * 2.0f - 1.0f);
        float a = saturate(1.0f - r * r);
        a = a * a;
        tex = float4(1.0f, 1.0f, 1.0f, a);
    }
    else
    {
        tex = g_textures[NonUniformResourceIndex(input.texIndex)].Sample(g_samplers[SLW_SAMPLER_LINEAR_CLAMP], input.uv);
    }

    const float overbright = input.overbrightAddSelf.x;
    const float addSelf = input.overbrightAddSelf.y;

    float3 rgb = tex.rgb * input.colorAlpha.rgb * overbright;
    const float alpha = saturate(tex.a * input.colorAlpha.a);

    uint fogFlags = 0u;
    if ((input.flags & SLW_PARTICLE_FLAG_ADDITIVE) != 0u) fogFlags |= SLW_MAT_ADDITIVE;
    if ((input.flags & SLW_PARTICLE_FLAG_SKY3D) != 0u) fogFlags |= SLW_MAT_SKY3D;
    rgb = EvalFog(input.worldPos, input.viewDepth, rgb, fogFlags);

#ifdef SLW_PARTICLE_ALPHA
    return float4(rgb * alpha, alpha * saturate(1.0f - addSelf));
#else
    return float4(rgb, alpha);
#endif
}
