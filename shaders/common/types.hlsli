#ifndef SLW_COMMON_TYPES_HLSLI
#define SLW_COMMON_TYPES_HLSLI

struct TonemapPushConstants
{
    uint hdrTextureIndex;
    float exposure;
    float _pad0;
    float _pad1;
};

#endif
