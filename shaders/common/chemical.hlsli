#ifndef SLW_CHEMICAL_HLSLI
#define SLW_CHEMICAL_HLSLI

// Shared chemical / toxic slime wave field used by both rasterized water.hlsl
// and ray-traced rt_water_prepass.hlsl so reflections match visible waves 1:1.

struct ChemicalWaveSample
{
    float2 waveSlope;
    float  crestMask;
    float  boilPattern;
};

float ChemHash21(float2 p)
{
    p = frac(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return frac(p.x * p.y);
}

// Smooth value noise returning (value, d/dx, d/dy).
float3 ChemNoiseGrad(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0f - 2.0f * f);
    float2 du = 6.0f * f * (1.0f - f);

    float a = ChemHash21(i);
    float b = ChemHash21(i + float2(1.0f, 0.0f));
    float c = ChemHash21(i + float2(0.0f, 1.0f));
    float d = ChemHash21(i + float2(1.0f, 1.0f));

    float k0 = a;
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;

    float val = k0 + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
    float2 grad = du * float2(k1 + k3 * u.y, k2 + k3 * u.x);
    return float3(val, grad);
}

ChemicalWaveSample EvalChemicalWaveField(
    float3 worldPos,
    float3 tNormal,
    float  timeSec)
{
    ChemicalWaveSample o;
    float2 p = worldPos.xy;
    float t = timeSec;

    // 1. Broad rolling viscous swells (3 non-orthogonal wave directions in Hammer units)
    const float2 d0 = float2(0.866f, 0.500f);
    const float2 d1 = float2(-0.643f, 0.766f);
    const float2 d2 = float2(0.259f, -0.966f);

    float ph0 = dot(p, d0) * 0.042f + t * 1.35f;
    float ph1 = dot(p, d1) * 0.068f - t * 1.10f;
    float ph2 = dot(p, d2) * 0.105f + t * 1.75f;

    float s0 = sin(ph0); float c0 = cos(ph0);
    float s1 = sin(ph1); float c1 = cos(ph1);
    float s2 = sin(ph2); float c2 = cos(ph2);

    float swellHeight = s0 * 0.45f + s1 * 0.35f + s2 * 0.20f;
    float2 swellSlope =
        d0 * (c0 * 0.45f * 0.32f) +
        d1 * (c1 * 0.35f * 0.40f) +
        d2 * (c2 * 0.20f * 0.46f);

    // 2. Domain-warped organic sludge currents & roiling noise
    float2 warp = float2(
        sin(p.y * 0.026f + t * 0.65f),
        cos(p.x * 0.026f - t * 0.55f)) * 0.45f;

    float2 nUv0 = p * 0.024f + warp + float2(t * 0.14f, -t * 0.11f);
    float2 nUv1 = p * 0.058f - warp * 0.6f + float2(-t * 0.21f, t * 0.17f);

    float3 ng0 = ChemNoiseGrad(nUv0);
    float3 ng1 = ChemNoiseGrad(nUv1);

    float2 noiseSlope = ng0.yz * 0.36f + ng1.yz * 0.28f;

    // 3. Slow bubbling / cellular caustic ridge pattern
    float2 boilUv = p * 0.048f + float2(ng0.x, ng1.x) * 0.65f + float2(0.0f, t * 0.12f);
    float3 ngBoil = ChemNoiseGrad(boilUv);
    float ridge = 1.0f - abs(ngBoil.x * 2.0f - 1.0f);
    float boil = pow(saturate(ridge), 2.2f);

    // Combine VMT scrolling normal map with procedural viscous swells
    float2 vmtSlope = tNormal.xy * 0.90f;
    o.waveSlope = vmtSlope + swellSlope + noiseSlope;

    float combinedHeight = swellHeight * 0.5f + (ng0.x - 0.5f) * 0.65f + (ng1.x - 0.5f) * 0.45f;
    o.crestMask = saturate(combinedHeight * 0.75f + 0.5f);
    o.boilPattern = saturate(boil * 0.85f + saturate(ng1.x * 1.4f - 0.35f) * 0.35f);
    return o;
}

// Variant for chemical/slime river and waterfall prop surfaces (e.g., c1a4e_slimeriver)
// that supports both horizontal pools and vertical pouring sheets.
ChemicalWaveSample EvalChemicalPropWaveField(
    float3 worldPos,
    float3 geomN,
    float  timeSec)
{
    const bool isVertical = abs(geomN.z) < 0.5f;
    float3 samplePos;
    if (isVertical)
    {
        // Pouring waterfall: stretch waves vertically and advect rapidly downward along -Z.
        float horiz = dot(worldPos.xy, float2(0.70710678f, 0.70710678f));
        samplePos = float3(horiz * 1.65f, worldPos.z * 0.45f + timeSec * 72.0f, 0.0f);
    }
    else
    {
        // Horizontal toxic vat/river surface: drift steadily across world XY.
        samplePos = float3(worldPos.x + timeSec * 12.0f, worldPos.y - timeSec * 8.0f, worldPos.z);
    }
    return EvalChemicalWaveField(samplePos, float3(0.0f, 0.0f, 1.0f), timeSec);
}

float3 PerturbChemicalNormal(float3 geomN, float2 waveSlope)
{
    float3 refAxis = (abs(geomN.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 tanX = normalize(cross(refAxis, geomN));
    float3 tanY = cross(geomN, tanX);
    return normalize(geomN + tanX * waveSlope.x + tanY * waveSlope.y);
}

#endif // SLW_CHEMICAL_HLSLI
