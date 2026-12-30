#ifndef SLW_COMMON_TYPES_HLSLI
#define SLW_COMMON_TYPES_HLSLI

#ifdef SLW_DX12
#define SLW_PUSH_CONSTANT(Type, Name) ConstantBuffer<Type> Name : register(b0, space0)
#define SLW_BASE_INSTANCE_ATTR uint drawIndex : BASEINSTANCE
#define SLW_VK_LOC(idx)
#else
#define SLW_PUSH_CONSTANT(Type, Name) [[vk::push_constant]] Type Name
#define SLW_BASE_INSTANCE_ATTR [[vk::builtin("BaseInstance")]] uint drawIndex : BASEINSTANCE
#define SLW_VK_LOC(idx) [[vk::location(idx)]]
#endif

// Shared bindless descriptor set (Set 0) matching VkDeviceContext:
//   binding 0: 3 static samplers (0 = LinearWrapAniso, 1 = LinearClamp, 2 = PointClamp)
//   binding 1: unbounded runtime array of sampled 2D textures
//   binding 2: global per-prop lighting structured buffer (M5)
//   binding 3: unbounded runtime array of sampled cube textures (M7)
//   binding 4: global FrameGlobals uniform buffer (M7: fog, time, camera, viewport, planar refl, sun, clip)
//   binding 5: RW auto-exposure state float buffer (M7)
//   binding 6: global per-material water parameter structured buffer (full fp32, Phase 1-3)
//   binding 7: 4x MSAA D32F depth attachment read directly by water (avoids slow SAMPLE_ZERO resolve on RDNA3)
//   binding 8: global GpuLightData buffer (clustered forward, 1024 max x 64 B)
//   binding 9: cluster view-space AABBs (3456 x 32 B)
//   binding 10: cluster grid (offset, count) (3456 x 8 B)
//   binding 11: compacted cluster light index pool (slot 0 = atomic counter), followed by monitor indices
//   binding 12: GPU skinning bone matrices (M9: 3 x float4 row-major 3x4 per bone)
//   binding 13: per-draw WorldDrawData[] SSBO (multi-draw indirect)
//   binding 14: per-draw PropDrawData[] SSBO (multi-draw indirect)
static const uint SLW_CLUSTER_X = 16u;
static const uint SLW_CLUSTER_Y = 9u;
static const uint SLW_CLUSTER_Z = 24u;
static const uint SLW_CLUSTER_COUNT = SLW_CLUSTER_X * SLW_CLUSTER_Y * SLW_CLUSTER_Z; // 3456
static const uint SLW_MAX_GPU_LIGHTS = 1024u;
static const uint SLW_MAX_LIGHTS_PER_CLUSTER = SLW_MAX_GPU_LIGHTS;
// Tail appended to the main cluster pool for the independently culled monitor view.
// Must match k_cluster_index_pool_capacity in world_renderer.cpp.
static const uint SLW_MONITOR_LIGHT_INDEX_BASE = 1u + SLW_CLUSTER_COUNT * SLW_MAX_LIGHTS_PER_CLUSTER;
static const uint SLW_MAX_DIRECTIONAL_LIGHTS = 8u;

static const uint SLW_LIGHT_POINT       = 0u;
static const uint SLW_LIGHT_SPOT        = 1u;
static const uint SLW_LIGHT_DIRECTIONAL = 2u;

static const uint SLW_LIGHT_FLAG_ENABLED      = 1u << 0u;
static const uint SLW_LIGHT_FLAG_BAKED_LM     = 1u << 1u;
static const uint SLW_LIGHT_FLAG_DYNAMIC      = 1u << 2u;
static const uint SLW_LIGHT_FLAG_CASTS_SHADOW = 1u << 3u;
static const uint SLW_LIGHT_FLAG_PROJECTED_TEX = 1u << 4u;
static const uint SLW_LIGHT_SHADOW_SLOT_SHIFT = 16u;
static const uint SLW_INVALID_SHADOW_SLOT     = 0xFFu;
static const uint SLW_MAX_SHADOW_SLOTS        = 32u;
static const uint SLW_SHADOW_FLAG_DYNAMIC_ONLY = 1u << 0u;
static const uint SLW_FROXEL_X                = 160u;
static const uint SLW_FROXEL_Y                = 90u;
static const uint SLW_FROXEL_Z                = 64u;
static const uint SLW_FRAME_META_CONTACT                = 1u << 1u;
static const uint SLW_FRAME_META_LOCAL_SHADOW_OR_COOKIE = 1u << 5u;
static const uint SLW_FRAME_META_HAS_NONBAKED_DIR       = 1u << 6u;
static const uint SLW_FRAME_META_STATIC_CAM             = 1u << 4u;
static const uint SLW_FRAME_META_RT_CONTACT             = 1u << 7u;
static const uint SLW_FRAME_META_TLAS_SLOT_SHIFT        = 8u;
static const uint SLW_FRAME_META_RT_REFLECT             = 1u << 10u;
static const uint SLW_FRAME_META_RT_WATER               = 1u << 11u;
static const uint SLW_FRAME_META_RT_HALF_RES            = 1u << 12u;
static const uint SLW_FRAME_META_DDGI                   = 1u << 13u;

float SlwFroxelSliceToDepth(float zNorm, float zNear, float zFar)
{
    return zNear * exp2(saturate(zNorm) * log2(max(zFar / max(zNear, 1e-3f), 1.001f)));
}

float SlwFroxelDepthToSlice(float viewDepth, float zNear, float zFar)
{
    return saturate(log2(max(viewDepth, zNear) / max(zNear, 1e-3f)) / max(log2(zFar / max(zNear, 1e-3f)), 1e-4f));
}

// 96 bytes exact (matches ShadowSlotDataGpu in world_renderer.cpp)
struct ShadowSlotData
{
    float4x4 lightViewProj;
    float4   uvRect; // xy = atlas offset [0,1], zw = atlas size [0,1]
    float4   params; // bias, normalOffset, texelSize, asfloat(flags). Contact uses the clip-space ray delta.
};

// 96 bytes (shrunk from 352 B; point/spot lights now come from clustered forward grid)
struct PropLightingEntry
{
    float4 ambientCube[6]; // +X, -X, +Y, -Y, +Z, -Z linear HDR RGB
};

// 64 bytes exact
struct GpuLightData
{
    float3 position;       // world pos (or normalized dir-to-light for directional)
    float  radius;         // cull sphere radius (0 for directional)
    float3 color;          // linear HDR intensity (pre-multiplied by lightstyle)
    uint   type;           // SLW_LIGHT_*
    float3 spotDir;        // normalized direction FROM light (Spot)
    uint   flags;          // SLW_LIGHT_FLAG_*
    float  constantAttn;
    float  linearAttn;
    float  quadraticAttn;
    uint   packedSpotDots; // f16x2: low16 = stopDot (inner), high16 = stopDot2 (outer)
};

float SpotConeFactor(uint flags, float outer, float inner, float cosine)
{
    float cone = smoothstep(outer, max(inner, outer + 1e-4f), cosine);
    uint falloff = (flags >> 8u) & 255u;
    return falloff == 0u ? cone : pow(cone, float(falloff) / 16.0f);
}

// 32 bytes exact
struct ClusterAabb
{
    float4 minBounds;
    float4 maxBounds;
};

// 8 bytes exact
struct ClusterGridEntry
{
    uint offset;
    uint count;
};

struct WaterMaterialData
{
    float4 fogColorAndStart;      // rgb = linear water fog color, w = fogStart
    float4 refractTintAndEnd;     // rgb = linear refract tint, w = fogEnd
    float4 reflectTintAndReflAmt; // rgb = linear reflect tint, w = reflectAmount
    float4 uvOffset0AndOffset1;   // xy = wrapped double-precision scroll1*t, zw = wrapped scroll2*t
    uint   bumpTexIndex;          // $bumpmap (DuDv / bump) bindless index
    uint   normalTexIndex;        // $normalmap bindless index (current animated frame)
    float  refractAmount;         // $refractamount
    uint   flags;                 // SLW_MAT_HAS_BUMP | SLW_MAT_BUMP_SNORM | SLW_MAT_HAS_NORMAL | SLW_MAT_WATER_ABOVE | SLW_MAT_WATER_FOG
    uint   normalTexIndexNext;    // Next animated $normalmap frame bindless index (0 if static)
    float  normalFrameBlend;      // [0, 1) temporal blend factor between normalTexIndex and normalTexIndexNext
    uint   padWater0;
    uint   padWater1;
};

// 48 bytes exact (parallax-corrected env_cubemap proxy box)
struct CubemapProbeData
{
    float4 originAndTexIdx; // xyz = world origin, w = asfloat(cubemapBindlessIdx)
    float4 boxMin;          // xyz = proxy box min
    float4 boxMax;          // xyz = proxy box max
};

// 848 bytes (exact 16-byte aligned)
struct FrameGlobalsData
{
    float4   camPosAndTime;        // xyz = world camera pos, w = sim time (seconds)
    float4   camForwardAndDt;      // xyz = normalized camera forward, w = frame dt (seconds)
    float4   viewportAndSkyScale;  // xy = target width/height, z = sky_camera scale, w = unused
    float4   skyCamPosAndFlags;    // xyz = 3D skybox camera pos, w = unused
    float4   fogColorAndStart;     // rgb = linear fogColor, w = fogStart
    float4   fogColor2AndEnd;      // rgb = linear fogColor2, w = fogEnd
    float4   fogDirAndMaxDensity;  // xyz = fogDir, w = fogMaxDensity
    float4   fogFlags;             // x = enable, y = blend, z = radial, w = farZ
    float4   skyFogColorAndStart;  // rgb = linear sky fogColor, w = sky fogStart (world units)
    float4   skyFogColor2AndEnd;   // rgb = linear sky fogColor2, w = sky fogEnd (world units)
    float4   skyFogDirAndMaxDens;  // xyz = sky fogDir, w = sky fogMaxDensity
    float4   skyFogFlags;          // x = enable, y = blend, z = radial, w = unused
    float4   tonemapParams;        // x = autoExposureMin, y = autoExposureMax, z = tonemapRate, w = bloomScale
    float4   planarReflParams;     // x = planeZ, y = enabled (0/1), z = skyPlaneZ, w = unused
    uint4    planarReflMeta;       // x = planarReflColorTexIdx (exact uint, avoids subnormal float bitcast)
    float4x4 planarReflViewProj;   // Mirrors world geometry across z = planeZ for exact UV projection
    float4   sunDirAndIntensity;   // xyz = normalized dir TO sun, w = linear intensity (0 = disabled)
    float4   sunColorAndRoughness; // rgb = normalized linear sun color, w = water GGX roughness
    float4   clipPlane;            // xyz = outward normal, w = -dot(normal, planePoint)
    float4   skyClipPlane;         // 3D skybox clip plane for planar reflection pass
    float4   worldZRange;          // x = zNear, y = zFar, z = worldMaxDepth, w = sky3DScale
    float4   reflCamPosAndFlags;   // xyz = reflected camera pos (used by radial fog in SLW_PLANAR_CLIP)
    uint4    clusterDimsAndCounts; // x = 16, y = 9, z = 24, w = debugClusters (0/1)
    float4   clusterZParams;       // x = zNear, y = zFar, z = scale, w = bias
    uint4    lightCountsAndFlags;  // x = totalLightCount, y = dirLightCount, z = dirLightOffset, w = nonBakedPointSpotCount
    float4   volumetricParams;     // x = density, y = anisotropy, z = maxDist, w = godrayStrength
    uint4    shadowAndVolMeta;     // x = sunCascadeCount, y = sunCascadeSlotOffset, z = volQualityMode, w = resetFroxelHistory
    float4   csmSplits;            // x = split0, y = split1, z = split2, w = maxDist
    float4x4 prevViewProj;         // Previous frame viewProj for temporal froxel and reflection reprojection
    float4   screenGodrayParams;   // xy = sunScreenUV, z = sunInFront01, w = intensity
    float4x4 invViewProj;          // Current frame inverse viewProj for froxel world reconstruction
    uint4    postMeta;             // x = refractColorTexIdx, y = lutTexIdx, z = cubemapProbeCount, w = flags
    float4   colorGradeParams;     // x = lutStrength, y = vignetteStrength, z = rcasStrength, w = lutSize
    float4   rotorWashPosAndRadius;// xyz = helicopter water hit point, w = downwash radius
    float4   rotorWashParams;      // x = strength [0..1], y = unused, zw = horizontal velocity
    uint4    rtTexMeta;            // x = rtContactVisTexIdx, y = rtReflectTexIdx, z = rtWaterReflectTexIdx, w = rtOpaqueDepthTexIdx
    uint4    rtExtraMeta;          // x = rtNormalMaskTexIdx, y = rtWaterDepthTexIdx, z = rtReflectWidth, w = rtReflectHeight
    uint4    skyFaceTex03;         // x = bk(0), y = dn(1), z = ft(2), w = lf(3) bindless 2D texture indices
    uint4    skyFaceTex45AndHdr;   // x = rt(4), y = up(5), z = hdrMode (0/1/2), w = asuint(vScale)
    float4   ddgiOriginAndSpacing; // xyz = world origin of cell (0,0,0), w = probeSpacing
    int4     ddgiDimsAndRays;      // xyz = grid dims, w = raysPerProbe
    int4     ddgiScrollAndFlags;   // xyz = scrollOffset, w = flags/active
    uint4    ddgiTexMeta;          // x = fullIrrTexIdx, y = dynIrrTexIdx, z = visTexIdx, w = probeDataTexIdx
    float4   ddgiParams;           // x = normalBias, y = viewBias, z = dynBounceStrength, w = hysteresis
};

#ifdef SLW_DX12
SamplerState g_samplers[4] : register(s0, space0);
SamplerComparisonState g_shadowSamplers[4] : register(s0, space1);
Texture2D g_textures[] : register(t0, space1);
StructuredBuffer<PropLightingEntry> g_propLights : register(t0, space0);
TextureCube g_cubemaps[] : register(t0, space2);
ConstantBuffer<FrameGlobalsData> g_frame : register(b1, space0);
#ifdef SLW_EXPOSURE_WRITE
RWStructuredBuffer<float> g_exposureRW : register(u0, space0);
#else
StructuredBuffer<float> g_exposure : register(t1, space0);
#endif
StructuredBuffer<WaterMaterialData> g_waterMats : register(t2, space0);
#ifndef SLW_WATER_DEPTH_1X
Texture2DMS<float> g_depthMsaa : register(t3, space0);
#endif
StructuredBuffer<GpuLightData> g_lights : register(t4, space0);
#ifdef SLW_CLUSTER_BUILD_WRITE
RWStructuredBuffer<ClusterAabb> g_clusterAabbsRW : register(u1, space0);
#else
StructuredBuffer<ClusterAabb> g_clusterAabbs : register(t5, space0);
#endif
#ifdef SLW_CLUSTER_WRITE
RWStructuredBuffer<ClusterGridEntry> g_clusterGridRW : register(u2, space0);
RWStructuredBuffer<uint> g_clusterIndicesRW : register(u3, space0);
#else
StructuredBuffer<ClusterGridEntry> g_clusterGrid : register(t6, space0);
StructuredBuffer<uint> g_clusterIndices : register(t7, space0);
#endif
#else
[[vk::binding(0, 0)]] SamplerState g_samplers[4];
[[vk::binding(0, 0)]] SamplerComparisonState g_shadowSamplers[4];
[[vk::binding(1, 0)]] Texture2D g_textures[];
[[vk::binding(2, 0)]] StructuredBuffer<PropLightingEntry> g_propLights;
[[vk::binding(3, 0)]] TextureCube g_cubemaps[];
[[vk::binding(4, 0)]] ConstantBuffer<FrameGlobalsData> g_frame;
#ifdef SLW_EXPOSURE_WRITE
[[vk::binding(5, 0)]] RWStructuredBuffer<float> g_exposureRW;
#else
[[vk::binding(5, 0)]] StructuredBuffer<float> g_exposure;
#endif
[[vk::binding(6, 0)]] StructuredBuffer<WaterMaterialData> g_waterMats;
#ifndef SLW_WATER_DEPTH_1X
[[vk::binding(7, 0)]] Texture2DMS<float> g_depthMsaa;
#endif
[[vk::binding(8, 0)]] StructuredBuffer<GpuLightData> g_lights;
#ifdef SLW_CLUSTER_BUILD_WRITE
[[vk::binding(9, 0)]] RWStructuredBuffer<ClusterAabb> g_clusterAabbsRW;
#else
[[vk::binding(9, 0)]] StructuredBuffer<ClusterAabb> g_clusterAabbs;
#endif
#ifdef SLW_CLUSTER_WRITE
[[vk::binding(10, 0)]] RWStructuredBuffer<ClusterGridEntry> g_clusterGridRW;
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> g_clusterIndicesRW;
#else
[[vk::binding(10, 0)]] StructuredBuffer<ClusterGridEntry> g_clusterGrid;
[[vk::binding(11, 0)]] StructuredBuffer<uint> g_clusterIndices;
#endif
#endif
// 144 bytes exact (per-draw payload for World multi-draw indirect)
struct WorldDrawData
{
    uint   baseTexIndex;
    uint   baseTex2Index;
    uint   lightmapTexIndex;
    uint   flags;
    float4 tintAndAlpha;
    float  alphaTestRef;
    uint   bumpTexIndex;
    uint   packedEnvIndices;   // low16 = cubemap bindless idx, high16 = envMapMask bindless idx
    uint   packedEnvTintRG;    // f16x2 (envTint.r, envTint.g)
    uint   packedEnvTintB_Mod; // low16 = f16(envTint.b), high16 = blendModulateTexIndex
    uint   packedBaseScroll;   // f16x2 (baseScroll.x, baseScroll.y)
    uint   packedTex2Scroll;   // f16x2 secondary scroll, or first layer UV scale for 4-way
    float  seamlessScale;      // $seamless_scale (>0 enables triplanar UV projection)
    uint   detailTexIndex;
    float  detailScale;
    float  detailBlendFactor;
    uint   detailBlendMode; // high byte stores four 2-bit bump encodings for 4-way
    uint   packedEnvCube2AndBlend; // low16 = cubemap2 bindless idx, high16 = f16(blendWeight)
    uint   packedEnvFresnelRG;     // f16x2 (fresnelMin, fresnelMax)
    float  envFresnelExp;
    uint   packedEnvContrastSat;   // f16x2 (envContrast, envSaturation)
    uint   baseTex3Index;          // 0xFFFFFFFFu when unbound
    uint   baseTex4Index;          // 0xFFFFFFFFu when unbound
    uint   bumpTex2Index;          // 0xFFFFFFFFu when unbound
    uint   bumpTex3Index;          // 0xFFFFFFFFu when unbound
    uint   bumpTex4Index;          // 0xFFFFFFFFu when unbound
    uint   packedUvScale2;         // f16x2 (layer_uv_scale[1].x, layer_uv_scale[1].y)
    uint   packedUvScale3;         // f16x2 (layer_uv_scale[2].x, layer_uv_scale[2].y)
    uint   packedUvScale4;         // f16x2 (layer_uv_scale[3].x, layer_uv_scale[3].y)
    uint   roughnessTexIndex;      // 0xFFFFFFFFu when scalar
    float  baseRoughness;
    uint   _padRough0;
    uint   _padRough1;
};

// 192 bytes exact (per-draw payload for Prop multi-draw indirect)
struct PropDrawData
{
    uint   baseTexIndex;
    uint   flags;
    uint   lightEntryIndex;
    uint   boneOffset;
    float4 tintAndAlpha;
    float  alphaTestRef;
    float3 modelPos;
    float4 modelQuat;
    uint   bumpTexIndex;
    uint   phongExpTexIndex;
    uint   packedEnvIndices;     // low16 = cubemap bindless idx, high16 = envMapMask bindless idx
    uint   extraFlags;           // SLW_PROP_*
    float4 envTintAndSiExp;      // rgb = envMapTint, w = selfIllumFresnelExp
    float4 phongParams;          // x = phongExponent, y = phongBoost, z = rimExponent, w = rimBoost
    float4 phongFresnelAndSiMin; // xyz = phongFresnelRanges, w = selfIllumFresnelMin
    float4 selfIllumTintAndMax;  // rgb = selfIllumTint, w = selfIllumFresnelMax
    uint   detailTexIndex;
    float  detailScale;
    float  detailBlendFactor;
    uint   detailBlendMode;
    uint   packedEnvCube2AndBlend; // low16 = cubemap2 bindless idx, high16 = f16(blendWeight)
    uint   packedEnvFresnelRG;     // f16x2 (fresnelMin, fresnelMax)
    float  envFresnelExp;
    uint   packedBaseScroll;       // f16x2 (baseScroll.x, baseScroll.y)
    uint   roughnessTexIndex;      // 0xFFFFFFFFu when scalar
    float  baseRoughness;
    uint   _padRough0;
    uint   _padRough1;
};

#ifdef SLW_DX12
StructuredBuffer<float4> g_boneMatrices : register(t8, space0);
StructuredBuffer<WorldDrawData> g_worldDraws : register(t9, space0);
StructuredBuffer<PropDrawData> g_propDraws : register(t10, space0);
StructuredBuffer<ShadowSlotData> g_shadowSlots : register(t11, space0);
Texture2D<float> g_shadowAtlas : register(t12, space0);
RWTexture3D<float4> g_froxelScatterRW[2] : register(u4, space0);
RWTexture3D<float4> g_froxelIntegratedRW : register(u6, space0);
Texture3D<float4> g_froxelIntegratedSampled : register(t13, space0);
Texture3D<float4> g_froxelScatterSampled[2] : register(t14, space0);
RWTexture2D<float4> g_rwTex2D[24] : register(u7, space0);
StructuredBuffer<CubemapProbeData> g_cubemapProbes : register(t16, space0);
RWTexture2D<float> g_rwTex2DFloat[8] : register(u31, space0);
#if defined(SLW_RT_CONTACT) || defined(SLW_RT_PIPELINE)
RaytracingAccelerationStructure g_tlas[4] : register(t17, space0);
#endif
#ifdef SLW_RT_SKIN
ByteAddressBuffer g_rtSkinnedSrc : register(t21, space0);
RWByteAddressBuffer g_rtSkinnedDst[3] : register(u39, space0);
#endif
#else
[[vk::binding(12, 0)]] StructuredBuffer<float4> g_boneMatrices;
[[vk::binding(13, 0)]] StructuredBuffer<WorldDrawData> g_worldDraws;
[[vk::binding(14, 0)]] StructuredBuffer<PropDrawData> g_propDraws;
[[vk::binding(15, 0)]] StructuredBuffer<ShadowSlotData> g_shadowSlots;
[[vk::binding(16, 0)]] Texture2D<float> g_shadowAtlas;
[[vk::binding(17, 0)]] RWTexture3D<float4> g_froxelScatterRW[2];
[[vk::binding(18, 0)]] RWTexture3D<float4> g_froxelIntegratedRW;
[[vk::binding(19, 0)]] Texture3D<float4> g_froxelIntegratedSampled;
[[vk::binding(20, 0)]] Texture3D<float4> g_froxelScatterSampled[2];
[[vk::binding(21, 0)]] RWTexture2D<float4> g_rwTex2D[24];
[[vk::binding(22, 0)]] StructuredBuffer<CubemapProbeData> g_cubemapProbes;
[[vk::binding(23, 0)]] RWTexture2D<float> g_rwTex2DFloat[8];
#if defined(SLW_RT_CONTACT) || defined(SLW_RT_PIPELINE)
[[vk::binding(24, 0)]] RaytracingAccelerationStructure g_tlas[4];
#endif
#ifdef SLW_RT_SKIN
[[vk::binding(25, 0)]] ByteAddressBuffer g_rtSkinnedSrc;
[[vk::binding(26, 0)]] RWByteAddressBuffer g_rtSkinnedDst[3];
#endif
#endif
#ifdef SLW_RT_SKIN

// 32 bytes (matches RtSkinPushConstantsGpu in rt_scene.cpp)
struct RtSkinPushConstants
{
    uint srcVertexOffset;
    uint dstVertexOffset;
    uint vertexCount;
    uint boneOffset;
    uint ringSlot;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};
#endif
#ifdef SLW_RT_PIPELINE
// 16 bytes exact (matches RtInstanceMetaGpu in rt_scene.hpp)
struct RtInstanceMeta
{
    uint geomBase;
    uint geomClass;  // 0=World, 1=RigidProp, 2=SkinnedProp, 3=Sky3DWorld, 4=Sky3DProp
    uint extraIndex; // skinned srcVertexOffset or unused
    uint flags;
};

// 64 bytes exact (matches RtGeometryMetaGpu in rt_scene.hpp)
struct RtGeometryMeta
{
    uint   firstIndex;
    uint   vertexOffset;
    uint   baseTexIndex;
    uint   baseTex2Index;
    uint   lightmapOrLightEntry;
    uint   matFlags;
    uint   flags; // bit 0 = 16-bit index, bit 1 = alpha-test
    float  alphaTestRef;
    float4 tintAndAlpha;
    float4 selfIllumTint;
};

static const uint SLW_RT_CLASS_WORLD        = 0u;
static const uint SLW_RT_CLASS_RIGID_PROP   = 1u;
static const uint SLW_RT_CLASS_SKINNED_PROP = 2u;
static const uint SLW_RT_CLASS_SKY3D_WORLD  = 3u;
static const uint SLW_RT_CLASS_SKY3D_PROP   = 4u;

static const uint SLW_RT_GEOM_FLAG_INDEX_U16  = 1u << 0u;
static const uint SLW_RT_GEOM_FLAG_ALPHA_TEST = 1u << 1u;

static const uint SLW_RT_INST_FLAG_DYNAMIC = 1u << 0u;

static const uint SLW_RT_MASK_STATIC  = 0x01u;
static const uint SLW_RT_MASK_DYNAMIC = 0x02u;
static const uint SLW_RT_MASK_ALL     = 0xFFu;

#ifdef SLW_DX12
ByteAddressBuffer g_rtSkinnedPosRead[3] : register(t22, space0);
StructuredBuffer<RtInstanceMeta> g_rtInstances : register(t25, space0);
StructuredBuffer<RtGeometryMeta> g_rtGeometries : register(t26, space0);
ByteAddressBuffer g_rtGeoBuffers[6] : register(t27, space0); // 0=world_vb, 1=world_ib, 2=prop_vb, 3=prop_ib, 4=skinned_vb, 5=skinned_rt_ib
#else
[[vk::binding(26, 0)]] ByteAddressBuffer g_rtSkinnedPosRead[3];
[[vk::binding(27, 0)]] StructuredBuffer<RtInstanceMeta> g_rtInstances;
[[vk::binding(28, 0)]] StructuredBuffer<RtGeometryMeta> g_rtGeometries;
[[vk::binding(29, 0)]] ByteAddressBuffer g_rtGeoBuffers[6]; // 0=world_vb, 1=world_ib, 2=prop_vb, 3=prop_ib, 4=skinned_vb, 5=skinned_rt_ib
#endif

// 64 bytes exact (matches RtTracePushConstantsGpu in rt_pipeline.hpp)
struct RtTracePushConstants
{
    uint2  traceExtent;
    uint2  fullExtent;
    uint   depthTexIdx;
    uint   normalMaskTexIdx;
    uint   outRwSlot;
    uint   tlasSlot;
    uint   flags; // bit 0 = hasSky3D, bit 1 = halfRes
    float  maxReflectDist;
    float  zNear;
    float  zFar;
    uint   frameIndex;
    uint   hitDistRwSlot;
    uint   _pad0;
    uint   _pad1;
};

// 96 bytes exact (matches DdgiTracePushConstantsGpu in rt_pipeline.hpp)
struct DdgiTracePushConstants
{
    float4 rotRow0;          // xyz = random rotation row 0, w = maxRayDist
    float4 rotRow1;          // xyz = random rotation row 1, w = unused/0
    float4 rotRow2;          // xyz = random rotation row 2, w = unused/0
    uint4  rwSlotsAndFlags;  // x = ray_hit_a RW slot, y = ray_hit_b RW slot, z = probe_data bindless tex idx, w = flags (bit 0 = hasSky3D, bit 1 = hasPrevDynAtlas, bit 2 = fullReset)
    uint4  tlasAndFrame;     // x = tlasSlot, y = frameIndex, z = raysPerProbe, w = totalProbes
    int4   resetDeltaAndPad; // xyz = resetDelta, w = unused
};
#endif

static const uint SLW_SAMPLER_LINEAR_WRAP_ANISO = 0u;
static const uint SLW_SAMPLER_LINEAR_CLAMP      = 1u;
static const uint SLW_SAMPLER_POINT_CLAMP       = 2u;
static const uint SLW_SAMPLER_SHADOW_COMPARE    = 3u;

float SlwFroxelMaxDepth(int2 column, float zFar)
{
    uint depthIdx = asuint(g_frame.viewportAndSkyScale.w);
    if (depthIdx == 0u) return zFar;

    // Bilinear XY filtering lets pixels in all eight adjacent tiles sample this column.
    float maxDepth = 0.0f;
    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            int2 tile = clamp(column + int2(x, y), int2(0, 0), int2(SLW_FROXEL_X - 1u, SLW_FROXEL_Y - 1u));
            maxDepth = max(maxDepth, g_textures[depthIdx].Load(int3(tile, 0)).r);
        }
    }
    return maxDepth;
}

float4 SlwSampleIntegratedFroxel(float2 uv, float zNorm)
{
    // Texel i stores the integral through boundary i+1. Boundary zero is clear air.
    float slice = zNorm * float(SLW_FROXEL_Z);
    float sampleZ = (max(slice, 1.0f) - 0.5f) / float(SLW_FROXEL_Z);
    float4 integrated = g_froxelIntegratedSampled.SampleLevel(
        g_samplers[SLW_SAMPLER_LINEAR_CLAMP], float3(uv, sampleZ), 0.0f);
    return lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), integrated, saturate(slice));
}

// Material / draw flags
static const uint SLW_MAT_UNLIT             = 1u << 0u;
static const uint SLW_MAT_DISPLACEMENT      = 1u << 1u;
static const uint SLW_MAT_ALPHA_TEST        = 1u << 2u;
static const uint SLW_MAT_HAS_BASE2         = 1u << 3u;
static const uint SLW_MAT_TRANSLUCENT       = 1u << 4u;
static const uint SLW_MAT_SELF_ILLUM        = 1u << 5u;
static const uint SLW_MAT_HAS_BUMP          = 1u << 6u;
static const uint SLW_MAT_PROP_VHV          = 1u << 7u;
static const uint SLW_MAT_WORLD_MONITOR     = 1u << 7u; // World-only alias.
static const uint SLW_MAT_BUMP_SNORM        = 1u << 8u;
static const uint SLW_MAT_UNLIT_TWO_TEX     = 1u << 9u;
static const uint SLW_MAT_MOD2X             = 1u << 10u;
static const uint SLW_MAT_HAS_ENVMAP        = 1u << 11u;
static const uint SLW_MAT_ENVMAP_MASK       = 1u << 12u;
static const uint SLW_MAT_NORMAL_ALPHA_MASK = 1u << 13u;
static const uint SLW_MAT_BASE_ALPHA_MASK   = 1u << 14u;
static const uint SLW_MAT_ADDITIVE          = 1u << 15u;
static const uint SLW_MAT_SKY3D                   = 1u << 16u;
static const uint SLW_MAT_WATER_ABOVE             = 1u << 17u;
static const uint SLW_MAT_4WAY_BLEND              = 1u << 17u; // World-only alias of SLW_MAT_WATER_ABOVE.
static const uint SLW_MAT_WATER_FOG               = 1u << 18u;
static const uint SLW_MAT_DECAL_MODULATE          = 1u << 18u; // Non-water alias of SLW_MAT_WATER_FOG.
static const uint SLW_MAT_HAS_NORMAL              = 1u << 19u;
static const uint SLW_MAT_HAS_DEPTH_TEX           = 1u << 20u;
static const uint SLW_MAT_LIGHTMAPPED_REFLECTIVE  = 1u << 20u; // World-only alias of SLW_MAT_HAS_DEPTH_TEX.
static const uint SLW_MAT_NORMAL_SNORM            = 1u << 21u;
static const uint SLW_MAT_NO_FOG                  = 1u << 22u;
static const uint SLW_MAT_WATER_SIMPLE            = 1u << 23u;
static const uint SLW_MAT_SOLID_ENERGY            = 1u << 23u; // World-only alias of SLW_MAT_WATER_SIMPLE.
static const uint SLW_MAT_WATER_NO_SUN_GLINT      = 1u << 24u;
static const uint SLW_MAT_SCREEN_REFRACT         = 1u << 24u; // World/prop only. alphaTestRef stores $refractamount.
static const uint SLW_MAT_SSBUMP              = 1u << 25u;
static const uint SLW_MAT_WATER_CHEMICAL      = 1u << 25u; // Water-only alias of SLW_MAT_SSBUMP.
static const uint SLW_MAT_BLEND_MODULATE      = 1u << 26u;
static const uint SLW_MAT_SEAMLESS            = 1u << 27u;
static const uint SLW_MAT_HAS_DETAIL          = 1u << 28u;
static const uint SLW_MAT_ENV_FRESNEL         = 1u << 29u;
static const uint SLW_MAT_REFRACT             = 1u << 30u;
static const uint SLW_MAT_HALF_LAMBERT        = 1u << 31u;

// Prop-specific extra flags (PropDrawData.extraFlags)
static const uint SLW_PROP_PHONG              = 1u << 0u;
static const uint SLW_PROP_PHONG_EXP_TEX      = 1u << 1u;
static const uint SLW_PROP_PHONG_ALBEDO_TINT  = 1u << 2u;
static const uint SLW_PROP_RIMLIGHT           = 1u << 3u;
static const uint SLW_PROP_SELFILLUM_FRESNEL  = 1u << 4u;
static const uint SLW_PROP_SHADER_TEETH       = 1u << 5u;
static const uint SLW_PROP_SHADER_EYES        = 1u << 6u;
static const uint SLW_PROP_SHADER_EYEREFRACT  = 1u << 7u;
static const uint SLW_PROP_EYE_HAS_CORNEA     = 1u << 8u;
static const uint SLW_PROP_EYE_HAS_AO         = 1u << 9u;
static const uint SLW_PROP_EYE_SPHERE_KILL    = 1u << 10u;
static const uint SLW_PROP_EYE_RAYTRACE       = 1u << 11u;
static const uint SLW_PROP_IS_SKINNED         = 1u << 12u;
static const uint SLW_PROP_CHEMICAL_SLIME     = 1u << 13u;

static const uint SLW_TONEMAP_FLAG_SUPERSAMPLE = 1u << 0u;
static const uint SLW_TONEMAP_FLAG_WRITE_LUMA  = 1u << 1u;
static const uint SLW_TONEMAP_FLAG_BLOOM       = 1u << 2u;

float2 UnpackHalf2(uint packed)
{
    return float2(f16tof32(packed & 0xFFFFu), f16tof32((packed >> 16u) & 0xFFFFu));
}

float2 EncodeOctSnorm(float3 n)
{
    float2 p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6f);
    if (n.z < 0.0f)
    {
        p = (1.0f - abs(p.yx)) * select(p >= 0.0f, float2(1.0f, 1.0f), float2(-1.0f, -1.0f));
    }
    return clamp(p, -1.0f, 1.0f);
}

float3 DecodeOctSnorm(float2 e)
{
    float3 v = float3(e.x, e.y, 1.0f - abs(e.x) - abs(e.y));
    float t = saturate(-v.z);
    v.xy += select(v.xy >= 0.0f, float2(-t, -t), float2(t, t));
    return normalize(v);
}

float2 DecodeSnorm8x2(uint packed)
{
    int x = int(packed << 24u) >> 24;
    int y = int(packed << 16u) >> 24;
    return clamp(float2(float(x), float(y)) / 127.0f, -1.0f, 1.0f);
}

float2 DecodeSnorm16x2(uint packed)
{
    int x = int(packed << 16u) >> 16;
    int y = int(packed) >> 16;
    return clamp(float2(float(x), float(y)) / 32767.0f, -1.0f, 1.0f);
}

// GpuWorldVertex uses the nonnegative lightmap stride's sign bit as a layout tag.
float3 DecodeWorldNormal(uint normalAndStride, uint packedBlend)
{
    float2 oct = (normalAndStride & 0x80000000u) != 0u
        ? DecodeSnorm16x2((normalAndStride & 0xFFFFu) | (packedBlend & 0xFFFF0000u))
        : DecodeSnorm8x2(normalAndStride);
    return DecodeOctSnorm(oct);
}

float4 DecodeWorldWeights(uint normalAndStride, uint packedBlend)
{
    if ((normalAndStride & 0x80000000u) != 0u)
    {
        float alpha = float(packedBlend & 0xFFFFu) / 65535.0f;
        return float4(1.0f - alpha, alpha, 0.0f, 0.0f);
    }
    return float4((packedBlend.xxxx >> uint4(0, 8, 16, 24)) & 255u) / 255.0f;
}


float3 UnpackRgb9e5(uint packed)
{
    int exp = int((packed >> 27u) & 0x1Fu) - 24;
    float scale = exp2(float(exp));
    return float3(
        float(packed & 0x1FFu),
        float((packed >> 9u) & 0x1FFu),
        float((packed >> 18u) & 0x1FFu)) * scale;
}

float3 EvalFog(float3 samplePos, float viewDepth, float3 color, uint flags)
{
    if ((flags & SLW_MAT_NO_FOG) != 0u)
    {
        return color;
    }
    bool isSky3D = (flags & SLW_MAT_SKY3D) != 0u;
    float enable = isSky3D ? g_frame.skyFogFlags.x : g_frame.fogFlags.x;
    if (enable < 0.5f)
    {
        return color;
    }

#ifdef SLW_PLANAR_CLIP
    float3 camPos = isSky3D ? g_frame.skyCamPosAndFlags.xyz : g_frame.reflCamPosAndFlags.xyz;
#else
    float3 camPos = isSky3D ? g_frame.skyCamPosAndFlags.xyz : g_frame.camPosAndTime.xyz;
#endif
    float distScale = isSky3D ? max(g_frame.viewportAndSkyScale.z, 1e-3f) : 1.0f;
    float radial = isSky3D ? g_frame.skyFogFlags.z : g_frame.fogFlags.z;
    float3 delta = float3(0.0f, 0.0f, 0.0f);
    float distLen = 0.0f;
    float eyeDist = max(0.0f, viewDepth);
    if (radial > 0.5f)
    {
        delta = samplePos - camPos;
        distLen = length(delta);
        eyeDist = distLen;
    }
    eyeDist *= distScale;

    float fogStart = isSky3D ? g_frame.skyFogColorAndStart.w : g_frame.fogColorAndStart.w;
    float fogEnd   = isSky3D ? g_frame.skyFogColor2AndEnd.w : g_frame.fogColor2AndEnd.w;
    float maxDens  = isSky3D ? g_frame.skyFogDirAndMaxDens.w : g_frame.fogDirAndMaxDensity.w;

    float denom = max(fogEnd - fogStart, 1e-3f);
    float fogFactor = saturate((eyeDist - fogStart) / denom) * saturate(maxDens);
    if (fogFactor <= 1e-4f)
    {
        return color;
    }

    // Additive blends fade to black in fog rather than toward fog color (avoids bright glow in mist).
    if ((flags & SLW_MAT_ADDITIVE) != 0u)
    {
        return color * (1.0f - fogFactor);
    }

    float3 fc = isSky3D ? g_frame.skyFogColorAndStart.rgb : g_frame.fogColorAndStart.rgb;
    float blend = isSky3D ? g_frame.skyFogFlags.y : g_frame.fogFlags.y;
    if (blend > 0.5f)
    {
        if (radial <= 0.5f)
        {
            delta = samplePos - camPos;
            distLen = length(delta);
        }
        if (distLen > 1e-4f)
        {
            float3 fc2 = isSky3D ? g_frame.skyFogColor2AndEnd.rgb : g_frame.fogColor2AndEnd.rgb;
            float3 fDir = isSky3D ? g_frame.skyFogDirAndMaxDens.xyz : g_frame.fogDirAndMaxDensity.xyz;
            float d = saturate(dot(delta / distLen, fDir) * 0.5f + 0.5f);
            fc = lerp(fc2, fc, d);
        }
    }

    // Source Engine DX9 perceptual (gamma-space) fog blend:
    // Matches HL2/EP2 fog density falloff on near/midground dark geometry without washing out
    // shadows into milky haze, while commuting exactly with linear auto-exposure.
    float3 cGamma = pow(max(color, 0.0f), 1.0f / 2.2f);
    float3 fGamma = pow(max(fc, 0.0f), 1.0f / 2.2f);
    return pow(max(lerp(cGamma, fGamma, fogFactor), 0.0f), 2.2f);
}

// 64 bytes (view-projection matrix shared across an indirect draw batch)
struct WorldPushConstants
{
    float4x4 viewProj;
};

// 64 bytes (view-projection matrix shared across an indirect draw batch)
struct PropPushConstants
{
    float4x4 viewProj;
};

// 112 bytes (<= 128 byte budget; full fp32 indices & transforms, static params in g_waterMats[waterMatIndex])
struct WaterPushConstants
{
    float4x4 viewProj;
    float3   modelPos;        // bytes 64..75: dynamic brush entity translation (0 for static)
    uint     waterMatIndex;   // bytes 76..79: index into g_waterMats[]
    float4   modelQuat;       // bytes 80..95: full fp32 unit quaternion
    uint     cubemapIndex;    // bytes 96..99: per-batch cubemap slot in g_cubemaps[]
    uint     refractTexIndex; // bytes 100..103: 1x opaque scene color slot in g_textures[]
    uint     depthTexIndex;   // bytes 104..107: 1x depth bindless slot (SLW_WATER_DEPTH_1X)
    uint     drawFlags;       // bytes 108..111: SLW_MAT_HAS_ENVMAP | SLW_MAT_SKY3D | SLW_MAT_HAS_DEPTH_TEX | SLW_MAT_WATER_*
};

// 128 bytes (exact Vulkan minimum guaranteed push constant budget)
struct SpritePushConstants
{
    float4x4 viewProj;
    float4 centerAndScale;    // xyz = world center, w = half width
    float4 camRightAndHeight; // xyz = camera right, w = half height
    float4 camUpAndTexFlags;  // xyz = camera up, w = asfloat(baseTexIndex | (flagsBits << 16u))
    float4 tintAndAlpha;      // rgb = linear color * hdrColorScale, a = alpha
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

// 56 bytes (tonemap, bloom, froxel volumetrics and 3D LUT)
struct TonemapPushConstants
{
    uint   hdrTextureIndex;
    float  exposure;
    uint   mode;              // 0 = sample HDR texture (manual exposure), 1 = debug gradient, 2 = auto-exposure * exposure
    uint   flags;             // SLW_TONEMAP_FLAG_* (bit 4 = froxel vol, bit 5 = 1x linear depth)
    float2 invSrcSize;        // 1.0 / internal HDR target dimensions
    uint   bloomTextureIndex; // Bindless index of bloom mip 0 when SLW_TONEMAP_FLAG_BLOOM is set
    float  bloomStrength;     // Final bloom multiplier (already incorporates env_tonemap_controller bloomScale)
    uint   lutTextureIndex;   // Bindless index of 2D-unwrapped 3D LUT strip (size*size x size)
    float  lutSize;           // 0 = disabled, e.g. 32.0
    float  lutStrength;       // Blend factor [0, 1]
    float  vignetteStrength;  // Subtle edge vignette [0, 1]
    uint   depthTexIndex;     // 1x linear depth (or 1x raw depth) bindless index (0 when MSAA fallback)
    uint   _padTone;
};

// 48 bytes
struct BloomPushConstants
{
    uint   srcTextureIndex;
    float  exposure;     // Manual exposure multiplier (prefilter)
    uint   mode;         // 0 = manual, 2 = auto-exposure * exposure (prefilter)
    float  threshold;    // Soft-knee bright threshold (prefilter)
    float2 invSrcSize;   // 1.0 / source texture dimensions
    float  knee;         // Soft-knee width (prefilter) or additive blend weight (upsample)
    float  filterRadius; // Tent filter radius in source texels (upsample)
    uint   dstRwSlot;    // Slot in g_rwTex2D[] (compute bloom)
    uint   dstWidth;
    uint   dstHeight;
    uint   _padBloom;
};

// 16 bytes
struct ExposurePushConstants
{
    uint hdrTextureIndex;
    uint reset; // 1 = snap immediately to target exposure
    float keyValue;
    float _pad;
};

// 80 bytes
struct ClusterBuildPushConstants
{
    float4x4 invProj;
    float zNear;
    float zFar;
    float screenWidth;
    float screenHeight;
};

// 64 bytes (depth-only shadow push constant)
struct ShadowPushConstants
{
    float4x4 lightViewProj;
};

// 16 bytes (froxel volumetric composite push constant)
struct VolumetricCompositePushConstants
{
    uint depthTexIndex;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// 80 bytes
struct ClusterCullPushConstants
{
    float4x4 view;
    uint lightCount;
    uint maxLightsPerCluster;
    uint clusterCount;
    uint maxTotalIndices;
};

// 96 bytes exact (matches DdgiUpdatePushConstantsGpu in ddgi_volume.hpp)
struct DdgiUpdatePushConstants
{
    int4   resetDeltaAndFull; // xyz = resetDelta, w = fullReset ? 1 : 0
    uint4  rwSlotsA;          // x = ray_hit_a, y = ray_hit_b, z = full_irr, w = dyn_irr
    uint4  rwSlotsB;          // x = visibility, y = probe_data, z = frameIndex, w = flags
    float4 rotRow0;           // xyz = random rotation row 0, w = hysteresis
    float4 rotRow1;           // xyz = random rotation row 1, w = maxRayDist
    float4 rotRow2;           // xyz = random rotation row 2, w = probeSpacing
};

// 80 bytes exact (matches RtDenoisePushConstantsGpu in world_renderer_internal.hpp)
struct RtDenoisePushConstants
{
    uint2 traceExtent;
    uint2 fullExtent;
    uint  rawReflTexIdx;
    uint  hitDistTexIdx;
    uint  depthTexIdx;
    uint  normalMaskTexIdx;
    uint  prevHistoryTexIdx;
    uint  prevMomentsTexIdx;
    uint  prevDepthTexIdx;
    uint  prevNormalRoughTexIdx;
    uint  outHistoryRwSlot;
    uint  outMomentsRwSlot;
    uint  outPrevNormalRoughRwSlot;
    uint  outPrevDepthRwSlot;
    uint  stepSize;
    uint  flags; // bit 0 = resetHistory, bit 1 = halfRes
    float zNear;
    float zFar;
};

#endif
