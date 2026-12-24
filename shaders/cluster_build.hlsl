#define SLW_CLUSTER_BUILD_WRITE
#include "common/types.hlsli"

[[vk::push_constant]]
ClusterBuildPushConstants g_pc;

float3 ScreenToView(float2 screenUv, float ndcZ)
{
    // Vulkan negative-Y viewport: v=0 maps to ndc.y=+1 (top), v=1 maps to ndc.y=-1 (bottom).
    float4 ndc = float4(screenUv.x * 2.0f - 1.0f, 1.0f - screenUv.y * 2.0f, ndcZ, 1.0f);
    float4 view = mul(g_pc.invProj, ndc);
    return view.xyz / max(abs(view.w), 1e-6f);
}

float3 RayIntersectZPlane(float3 rayDirView, float zView)
{
    // Right-handed view space: forward is -Z, so target plane z is negative (-viewDepth).
    float denom = rayDirView.z;
    if (abs(denom) < 1e-6f) denom = -1e-6f;
    float t = zView / denom;
    return rayDirView * t;
}

[numthreads(16, 9, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= SLW_CLUSTER_X || dtid.y >= SLW_CLUSTER_Y || dtid.z >= SLW_CLUSTER_Z)
    {
        return;
    }

    float2 tileMinUv = float2(float(dtid.x) / float(SLW_CLUSTER_X), float(dtid.y) / float(SLW_CLUSTER_Y));
    float2 tileMaxUv = float2(float(dtid.x + 1u) / float(SLW_CLUSTER_X), float(dtid.y + 1u) / float(SLW_CLUSTER_Y));

    float3 minDir = ScreenToView(tileMinUv, 1.0f);
    float3 maxDir = ScreenToView(tileMaxUv, 1.0f);
    float3 mixADir = ScreenToView(float2(tileMinUv.x, tileMaxUv.y), 1.0f);
    float3 mixBDir = ScreenToView(float2(tileMaxUv.x, tileMinUv.y), 1.0f);

    float zNear = max(g_pc.zNear, 1e-3f);
    float zFar = max(g_pc.zFar, zNear + 1.0f);
    float ratio = zFar / zNear;
    float sliceNear = -zNear * pow(ratio, float(dtid.z) / float(SLW_CLUSTER_Z));
    float sliceFar  = -zNear * pow(ratio, float(dtid.z + 1u) / float(SLW_CLUSTER_Z));

    float3 p0 = RayIntersectZPlane(minDir, sliceNear);
    float3 p1 = RayIntersectZPlane(maxDir, sliceNear);
    float3 p2 = RayIntersectZPlane(mixADir, sliceNear);
    float3 p3 = RayIntersectZPlane(mixBDir, sliceNear);
    float3 p4 = RayIntersectZPlane(minDir, sliceFar);
    float3 p5 = RayIntersectZPlane(maxDir, sliceFar);
    float3 p6 = RayIntersectZPlane(mixADir, sliceFar);
    float3 p7 = RayIntersectZPlane(mixBDir, sliceFar);

    float3 bMin = min(min(min(p0, p1), min(p2, p3)), min(min(p4, p5), min(p6, p7)));
    float3 bMax = max(max(max(p0, p1), max(p2, p3)), max(max(p4, p5), max(p6, p7)));

    uint clusterIdx = dtid.x + dtid.y * SLW_CLUSTER_X + dtid.z * (SLW_CLUSTER_X * SLW_CLUSTER_Y);
    ClusterAabb aabb;
    aabb.minBounds = float4(bMin, 0.0f);
    aabb.maxBounds = float4(bMax, 0.0f);
    g_clusterAabbsRW[clusterIdx] = aabb;
}
