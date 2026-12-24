#ifndef SLW_COMMON_TYPES_HLSLI
#define SLW_COMMON_TYPES_HLSLI

// Shared bindless descriptor set (Set 0) matching VkDeviceContext:
//   binding 0: 3 static samplers (0 = LinearWrapAniso, 1 = LinearClamp, 2 = PointClamp)
//   binding 1: unbounded runtime array of sampled 2D textures
//   binding 2: global per-prop lighting structured buffer (M5)
struct PropLightingEntry
{
    float4 ambientCube[6];    // +X, -X, +Y, -Y, +Z, -Z linear HDR RGB
    float4 lightPosType[4];   // xyz = pos (or dir-to-light for type 3), w = type (0=none,1=point,2=spot,3=dir)
    float4 lightColorConst[4];// rgb = linear HDR intensity, w = constant attenuation
    float4 lightLinQuadStop[4];// x = linearAttn, y = quadraticAttn, z = stopDot, w = stopDot2
    float4 lightSpotDirRad[4];// xyz = normalized spot direction (from light), w = radius (0=infinite)
};

[[vk::binding(0, 0)]] SamplerState g_samplers[3];
[[vk::binding(1, 0)]] Texture2D g_textures[];
[[vk::binding(2, 0)]] StructuredBuffer<PropLightingEntry> g_propLights;

static const uint SLW_SAMPLER_LINEAR_WRAP_ANISO = 0u;
static const uint SLW_SAMPLER_LINEAR_CLAMP      = 1u;
static const uint SLW_SAMPLER_POINT_CLAMP       = 2u;

// Material / draw flags
static const uint SLW_MAT_UNLIT        = 1u << 0u;
static const uint SLW_MAT_DISPLACEMENT = 1u << 1u;
static const uint SLW_MAT_ALPHA_TEST   = 1u << 2u;
static const uint SLW_MAT_HAS_BASE2    = 1u << 3u;
static const uint SLW_MAT_TRANSLUCENT  = 1u << 4u;
static const uint SLW_MAT_SELF_ILLUM   = 1u << 5u;
static const uint SLW_MAT_HAS_BUMP     = 1u << 6u;
static const uint SLW_MAT_PROP_VHV     = 1u << 7u;
static const uint SLW_MAT_BUMP_SNORM   = 1u << 8u;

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
    uint bumpTexIndex;
    float _pad1;
    float _pad2;
};

// 128 bytes (exact Vulkan minimum guaranteed push constant budget)
struct PropPushConstants
{
    float4x4 viewProj;
    uint baseTexIndex;
    uint flags;
    uint lightEntryIndex;
    uint lightCount;
    float4 tintAndAlpha;
    float alphaTestRef;
    float3 modelPos;   // World translation for dynamic props (0 for static props)
    float4 modelQuat;  // Unit rotation quaternion (x,y,z,w) for dynamic props ((0,0,0,1) for static)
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
