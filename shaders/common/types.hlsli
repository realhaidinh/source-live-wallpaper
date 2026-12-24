#ifndef SLW_COMMON_TYPES_HLSLI
#define SLW_COMMON_TYPES_HLSLI

// Shared bindless descriptor set (Set 0) matching VkDeviceContext:
//   binding 0: 3 static samplers (0 = LinearWrapAniso, 1 = LinearClamp, 2 = PointClamp)
//   binding 1: unbounded runtime array of sampled 2D textures
[[vk::binding(0, 0)]] SamplerState g_samplers[3];
[[vk::binding(1, 0)]] Texture2D g_textures[];

static const uint SLW_SAMPLER_LINEAR_WRAP_ANISO = 0u;
static const uint SLW_SAMPLER_LINEAR_CLAMP      = 1u;
static const uint SLW_SAMPLER_POINT_CLAMP       = 2u;

// Material / draw flags for WorldPushConstants.flags
static const uint SLW_MAT_UNLIT        = 1u << 0u;
static const uint SLW_MAT_DISPLACEMENT = 1u << 1u;
static const uint SLW_MAT_ALPHA_TEST   = 1u << 2u;
static const uint SLW_MAT_HAS_BASE2    = 1u << 3u;
static const uint SLW_MAT_TRANSLUCENT  = 1u << 4u;
static const uint SLW_MAT_SELF_ILLUM   = 1u << 5u;

// 112 bytes (<= 128 byte push constant budget)
struct WorldPushConstants
{
    float4x4 viewProj;
    uint baseTexIndex;
    uint baseTex2Index;
    uint lightmapTexIndex;
    uint flags;
    float4 tintAndAlpha;
    float alphaTestRef;
    float _pad0;
    float _pad1;
    float _pad2;
};

// 80 bytes (<= 128 byte push constant budget)
struct SkyPushConstants
{
    float4x4 viewProj;
    uint faceTexIndex;
    uint faceIndex; // 0=bk(-X), 1=dn(-Z), 2=ft(+X), 3=lf(-Y), 4=rt(+Y), 5=up(+Z)
    uint hdrMode;   // 0=LDR/sRGB, 1=RGBA16F linear HDR, 2=Compressed HDR (BGRA8 RGBM)
    float vScale;   // 2.0 for half-height (2:1) side skybox textures, 1.0 otherwise
};

// 16 bytes
struct TonemapPushConstants
{
    uint hdrTextureIndex;
    float exposure;
    uint mode; // 0 = sample bindless HDR texture, 1 = debug gradient
    float _pad1;
};

#endif
