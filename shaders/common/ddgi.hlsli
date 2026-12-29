#ifndef SLW_COMMON_DDGI_HLSLI
#define SLW_COMMON_DDGI_HLSLI

#include "types.hlsli"

static const uint SLW_DDGI_IRR_TILE_SIZE = 10u; // 8x8 interior + 1px octahedral border
static const uint SLW_DDGI_IRR_INTERIOR  = 8u;
static const uint SLW_DDGI_VIS_TILE_SIZE = 18u; // 16x16 interior + 1px octahedral border
static const uint SLW_DDGI_VIS_INTERIOR  = 16u;

float2 DdgiOctSignNotZero(float2 v)
{
    return float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
}

// Standard Cigolle octahedral mapping in [-1, 1]^2 (matches ddgi_detail::oct_encode).
float2 DdgiOctEncode(float3 n)
{
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (l1 <= 1e-8f)
    {
        return float2(0.0f, 0.0f);
    }
    float2 p = n.xy / l1;
    if (n.z < 0.0f)
    {
        p = (1.0f - abs(p.yx)) * DdgiOctSignNotZero(p);
    }
    return p;
}

// Standard Cigolle octahedral inverse mapping (matches ddgi_detail::oct_decode).
float3 DdgiOctDecode(float2 oct)
{
    float3 v = float3(oct.x, oct.y, 1.0f - abs(oct.x) - abs(oct.y));
    if (v.z < 0.0f)
    {
        v.xy = (1.0f - abs(v.yx)) * DdgiOctSignNotZero(v.xy);
    }
    float lenSq = dot(v, v);
    return (lenSq > 1e-12f) ? (v * rsqrt(lenSq)) : float3(0.0f, 0.0f, 1.0f);
}

// Maps a 1px octahedral tile border texel (tx, ty) in [0..n+1]^2 to its wrapped interior texel in [0..n-1]^2.
uint2 DdgiOctBorderToInterior(uint tx, uint ty, uint n)
{
    bool left = (tx == 0u);
    bool right = (tx == n + 1u);
    bool top = (ty == 0u);
    bool bottom = (ty == n + 1u);

    if ((left || right) && (top || bottom))
    {
        return uint2(left ? (n - 1u) : 0u, top ? (n - 1u) : 0u);
    }
    if (top || bottom)
    {
        uint ix = tx - 1u;
        return uint2((n - 1u) - ix, top ? 0u : (n - 1u));
    }
    uint iy = ty - 1u;
    return uint2(left ? 0u : (n - 1u), (n - 1u) - iy);
}

int DdgiEuclidMod(int v, int m)
{
    int r = v % m;
    return (r < 0) ? (r + m) : r;
}

int3 DdgiProbeGridToStorage(int3 gridCoord, int3 scrollOffset, int3 dims)
{
    return int3(
        DdgiEuclidMod(gridCoord.x + scrollOffset.x, dims.x),
        DdgiEuclidMod(gridCoord.y + scrollOffset.y, dims.y),
        DdgiEuclidMod(gridCoord.z + scrollOffset.z, dims.z));
}

// Linear probe index convention: idx = x + z * dims.x + y * (dims.x * dims.z)
int3 DdgiProbeIndexToGrid(uint probeIdx, int3 dims)
{
    uint dx = uint(dims.x);
    uint dz = uint(dims.z);
    uint x = probeIdx % dx;
    uint z = (probeIdx / dx) % dz;
    uint y = probeIdx / (dx * dz);
    return int3(int(x), int(y), int(z));
}

int2 DdgiStorageToAtlasProbeXY(int3 storageCoord, int3 dims)
{
    return int2(storageCoord.x + storageCoord.z * dims.x, storageCoord.y);
}

bool DdgiIsProbeInResetSlice(int3 gridCoord, int3 resetDelta, int fullReset, int3 dims)
{
    if (fullReset != 0)
    {
        return true;
    }
    bool rx = (resetDelta.x > 0 && gridCoord.x >= (dims.x - resetDelta.x)) ||
              (resetDelta.x < 0 && gridCoord.x < -resetDelta.x);
    bool ry = (resetDelta.y > 0 && gridCoord.y >= (dims.y - resetDelta.y)) ||
              (resetDelta.y < 0 && gridCoord.y < -resetDelta.y);
    bool rz = (resetDelta.z > 0 && gridCoord.z >= (dims.z - resetDelta.z)) ||
              (resetDelta.z < 0 && gridCoord.z < -resetDelta.z);
    return rx || ry || rz;
}

float3 DdgiFibonacciSphereDir(uint rayIdx, uint rayCount, float3x3 randomRot)
{
    const float kGoldenRatio = 1.6180339887498949f;
    const float kTwoPi = 6.2831853071795865f;
    float i = float(rayIdx) + 0.5f;
    float n = max(float(rayCount), 1.0f);
    float phi = kTwoPi * frac(i / kGoldenRatio);
    float cosTheta = 1.0f - (2.0f * i) / n;
    float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    float3 localDir = float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    return normalize(mul(randomRot, localDir));
}

float2 DdgiAtlasUv(int2 atlasProbeXY, float2 oct, uint tileSize, uint interior, float2 atlasSize)
{
    float2 tileOrigin = float2(atlasProbeXY) * float(tileSize);
    float2 localPx = float2(1.0f, 1.0f) + (oct * 0.5f + 0.5f) * float(interior);
    return (tileOrigin + localPx) / atlasSize;
}

// Samples DDGI irradiance with trilinear interpolation, smooth back-face weighting,
// Chebyshev visibility testing, crush threshold, and smooth volume edge fade.
// Returns float4(irradianceRgb, totalWeight * edgeFade).
float4 SampleDdgiIrradiance(
    float3 worldPos,
    float3 shadingNormal,
    float3 geomNormal,
    float3 viewDir,
    uint irrTexIdx,
    uint visTexIdx,
    uint probeDataTexIdx)
{
    float3 origin = g_frame.ddgiOriginAndSpacing.xyz;
    float spacing = g_frame.ddgiOriginAndSpacing.w;
    int3 dims = g_frame.ddgiDimsAndRays.xyz;
    int3 scrollOffset = g_frame.ddgiScrollAndFlags.xyz;

    if (spacing <= 0.0f || dims.x <= 1 || dims.y <= 1 || dims.z <= 1 || irrTexIdx == 0u || visTexIdx == 0u)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float normalBias = g_frame.ddgiParams.x;
    float viewBias = g_frame.ddgiParams.y;
    float3 biasedPos = worldPos + geomNormal * normalBias + viewDir * viewBias;

    float3 gridPos = (biasedPos - origin) / spacing;
    float3 maxCoord = float3(dims - 1);

    float3 distToEdge = min(gridPos, maxCoord - gridPos);
    float minEdge = min(distToEdge.x, min(distToEdge.y, distToEdge.z));
    float edgeFade = smoothstep(0.0f, 1.5f, minEdge);
    if (edgeFade <= 1e-4f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float3 clampedGridPos = clamp(gridPos, float3(0.0f, 0.0f, 0.0f), maxCoord - 1e-4f);
    int3 baseCoord = clamp(int3(floor(clampedGridPos)), int3(0, 0, 0), dims - 2);
    float3 alpha = saturate(clampedGridPos - float3(baseCoord));

    float2 irrAtlasSize = float2(
        float(dims.x * dims.z * int(SLW_DDGI_IRR_TILE_SIZE)),
        float(dims.y * int(SLW_DDGI_IRR_TILE_SIZE)));
    float2 visAtlasSize = float2(
        float(dims.x * dims.z * int(SLW_DDGI_VIS_TILE_SIZE)),
        float(dims.y * int(SLW_DDGI_VIS_TILE_SIZE)));

    float2 irrOct = DdgiOctEncode(shadingNormal);
    float3 sumIrr = float3(0.0f, 0.0f, 0.0f);
    float sumWeight = 0.0f;

    [unroll]
    for (int i = 0; i < 8; ++i)
    {
        int3 offset = int3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        int3 probeGridCoord = baseCoord + offset;
        int3 storageCoord = DdgiProbeGridToStorage(probeGridCoord, scrollOffset, dims);
        int2 atlasXY = DdgiStorageToAtlasProbeXY(storageCoord, dims);

        float3 probeOffset = float3(0.0f, 0.0f, 0.0f);
        if (probeDataTexIdx != 0u)
        {
            float4 pData = g_textures[NonUniformResourceIndex(probeDataTexIdx)].Load(int3(atlasXY, 0));
            if (pData.w > 0.5f)
            {
                continue;
            }
            probeOffset = pData.xyz;
        }

        float3 probeWorldPos = origin + float3(probeGridCoord) * spacing + probeOffset;

        // Trilinear interpolation weight
        float3 trilinear = lerp(1.0f - alpha, alpha, float3(offset));
        float weight = trilinear.x * trilinear.y * trilinear.z;

        // Smooth back-face weight
        float3 toProbeVec = probeWorldPos - worldPos;
        float toProbeLenSq = dot(toProbeVec, toProbeVec);
        float3 dirToProbe = (toProbeLenSq > 1e-8f) ? (toProbeVec * rsqrt(toProbeLenSq)) : shadingNormal;
        float backFace = pow(max(0.0001f, (dot(dirToProbe, shadingNormal) + 1.0f) * 0.5f), 2.0f) + 0.2f;
        weight *= backFace;

        // Chebyshev visibility test
        float3 biasedToProbe = probeWorldPos - biasedPos;
        float distToProbe = length(biasedToProbe);
        if (distToProbe > 1e-4f)
        {
            float3 dirFromProbe = -biasedToProbe / distToProbe;
            float2 visUv = DdgiAtlasUv(
                atlasXY, DdgiOctEncode(dirFromProbe), SLW_DDGI_VIS_TILE_SIZE, SLW_DDGI_VIS_INTERIOR, visAtlasSize);
            float2 moments = g_textures[NonUniformResourceIndex(visTexIdx)].SampleLevel(
                g_samplers[SLW_SAMPLER_LINEAR_CLAMP], visUv, 0.0f).rg;
            float mean = moments.x;
            float meanSq = moments.y;
            if (distToProbe > mean)
            {
                float variance = abs(meanSq - mean * mean);
                float diff = distToProbe - mean;
                float chebyshev = variance / (variance + diff * diff + 1e-5f);
                chebyshev = max(chebyshev * chebyshev * chebyshev, 0.0f);
                weight *= max(chebyshev, 0.05f);
            }
        }

        // Crush threshold to suppress light leaking from very low-weight probes
        const float kCrushThreshold = 0.2f;
        if (weight < kCrushThreshold)
        {
            weight *= (weight * weight) * (1.0f / (kCrushThreshold * kCrushThreshold));
        }
        weight = max(weight, 1e-6f);

        float2 irrUv = DdgiAtlasUv(atlasXY, irrOct, SLW_DDGI_IRR_TILE_SIZE, SLW_DDGI_IRR_INTERIOR, irrAtlasSize);
        float3 probeIrr = g_textures[NonUniformResourceIndex(irrTexIdx)].SampleLevel(
            g_samplers[SLW_SAMPLER_LINEAR_CLAMP], irrUv, 0.0f).rgb;

        sumIrr += sqrt(max(probeIrr, 0.0f)) * weight;
        sumWeight += weight;
    }

    if (sumWeight <= 1e-5f)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float3 avgIrr = sumIrr / sumWeight;
    avgIrr = avgIrr * avgIrr;
    return float4(avgIrr, smoothstep(0.0f, 0.1f, sumWeight) * edgeFade);
}

#endif
