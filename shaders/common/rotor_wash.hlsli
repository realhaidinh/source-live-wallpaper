#ifndef SLW_ROTOR_WASH_HLSLI
#define SLW_ROTOR_WASH_HLSLI

// Shared by visible water shading and the RT normal prepass.
struct RotorWashSample
{
    float2 waveSlope;
    float foam;
    float rippleShade;
    float turbulence;
};

float WaterHash21(float2 p)
{
    p = frac(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return frac(p.x * p.y);
}

float WaterValueNoise(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0f - 2.0f * f);
    float a = WaterHash21(i);
    float b = WaterHash21(i + float2(1.0f, 0.0f));
    float c = WaterHash21(i + float2(0.0f, 1.0f));
    float d = WaterHash21(i + float2(1.0f, 1.0f));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

RotorWashSample EvalRotorWash(float3 worldPos, float3 tanX, float3 tanY,
                                 float4 washPosAndRadius, float4 washParams, float simTime)
{
    float2 waveXY = 0.0f;
    float washFoam = 0.0f;
    float washRippleShade = 0.0f;
    float washTurbulence = 0.0f;
    float washStrength = washParams.x;
    if (washStrength > 1e-3f)
    {
        float2 heliVel = washParams.zw;
        float velLen = length(heliVel);
        float2 velDir = (velLen > 10.0f) ? (heliVel / velLen) : float2(0.0f, 1.0f);
        float2 velSide = float2(-velDir.y, velDir.x);

        // Keep the impact point directly below the interpolated helicopter. Only the
        // trailing half spreads with velocity; moving the whole footprint detaches the splash.
        float2 toWash = worldPos.xy - washPosAndRadius.xy;
        float washR = max(washPosAndRadius.w, 64.0f);
        float along = dot(toWash, velDir);
        along /= 1.0f + saturate(-along / washR) * saturate(velLen / 750.0f) * 0.38f;
        float across = dot(toWash, velSide);
        float dWash = length(float2(along, across));
        float outerR = washR * 1.65f;

        if (dWash < outerR && abs(worldPos.z - washPosAndRadius.z) < 24.0f)
        {
            float simT = simTime;
            float toWashLen = length(toWash);
            float2 dirWash = (toWashLen > 1e-3f) ? (toWash / toWashLen) : float2(1.0f, 0.0f);
            float2 tangentWash = float2(-dirWash.y, dirWash.x);

            // Organic turbulence warp breaks up rigid circular rings into realistic gusty air-blast waves.
            // Advect continuous noise fields. Using dirWash here makes the noise
            // discontinuous at the impact point and stretches it into radial spokes.
            float2 pN0 = worldPos.xy * 0.011f + float2(-0.37f, 0.21f) * simT;
            float2 pN1 = worldPos.xy * 0.026f + float2(0.53f, -0.41f) * simT + float2(17.3f, -9.1f);
            float2 pN2 = worldPos.xy * 0.062f + float2(-0.71f, -0.58f) * simT + float2(-23.7f, 14.9f);
            float n0 = WaterValueNoise(pN0);
            float n1 = WaterValueNoise(pN1);
            float n2 = WaterValueNoise(pN2);
            float warp = (n0 - 0.5f) * 58.0f + (n1 - 0.5f) * 26.0f;

            float dWarped = dWash + warp;
            float normR = dWash / washR;
            float env = (1.0f - smoothstep(0.60f, 1.65f, normR)) * washStrength;
            washTurbulence = env;

            // Layered expanding wave packets with asymmetric steep crests and broad troughs.
            float phaseA = dWarped * 0.058f - simT * 10.8f;
            float phaseB = dWarped * 0.112f - simT * 15.2f + n0 * 2.1f;
            float waveA = sin(phaseA);
            float crestA = pow(max(saturate(waveA * 0.5f + 0.5f), 1e-4f), 2.2f) * 2.0f - 0.7f;
            float waveB = sin(phaseB) * 0.45f;
            float chop = (n1 - 0.5f) * 1.6f + (n2 - 0.5f) * 1.1f;

            float radialSlope = env * (crestA * 1.15f + waveB * 0.85f + chop * 0.65f) * 0.28f;
            float swirlSlope = env * (n1 - 0.5f) * 0.10f;
            // Radial directions are world XY; the material normal uses the face's
            // tangent basis (which may be rotated or mirrored by the BSP texture axes).
            float3 washSlope = float3(dirWash * radialSlope + tangentWash * swirlSlope, 0.0f);
            waveXY += float2(dot(washSlope, tanX), dot(washSlope, tanY));
            washRippleShade = env * (crestA * 0.12f + waveB * 0.06f);

            // Ridged lacy foam filaments clinging to expanding wave crests + frothy core spray.
            float ridge = 1.0f - abs(n1 * 2.0f - 1.0f);
            float fineSpray = smoothstep(0.30f, 0.88f, n2);
            float outerRing = smoothstep(0.18f, 0.48f, normR) * (1.0f - smoothstep(0.75f, 1.38f, normR));
            float innerChurn = (1.0f - smoothstep(0.0f, 0.52f, normR)) * 0.70f;
            float crestMask = smoothstep(0.18f, 0.92f, crestA * 0.5f + 0.5f);
            float filament = saturate(ridge * 0.72f + fineSpray * 0.52f);
            float sprayMask = outerRing * (0.38f + 0.85f * crestMask) + innerChurn * (0.45f + 0.55f * crestMask);
            washFoam = saturate(sprayMask * filament * smoothstep(0.18f, 0.78f, n0 * 0.55f + n1 * 0.65f) * env);
        }
    }

    RotorWashSample result;
    result.waveSlope = waveXY;
    result.foam = washFoam;
    result.rippleShade = washRippleShade;
    result.turbulence = washTurbulence;
    return result;
}

#endif
