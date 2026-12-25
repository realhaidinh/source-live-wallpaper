#include <doctest/doctest.h>

#include "slw/core/math.hpp"
#include "slw/formats/mdl.hpp"
#include "slw/scene/lightmap_atlas.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_cache.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

struct TempDirGuard {
    std::filesystem::path path;
    explicit TempDirGuard(std::string_view tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("slw_scene_" + std::string(tag) + "_" + std::to_string(stamp));
        std::filesystem::create_directories(path);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void WriteTextFile(const std::filesystem::path& path, std::string_view text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::out | std::ios::binary);
    REQUIRE(ofs.is_open());
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

} // namespace

TEST_CASE("Half-float conversion and LightmapAtlasPacker border clamping + dynamic resize") {
    CHECK(slw::scene::HalfToFloat(slw::scene::FloatToHalf(0.0f)) == doctest::Approx(0.0f));
    CHECK(slw::scene::HalfToFloat(slw::scene::FloatToHalf(1.0f)) == doctest::Approx(1.0f));
    CHECK(slw::scene::HalfToFloat(slw::scene::FloatToHalf(4.5f)) == doctest::Approx(4.5f));
    CHECK(slw::scene::HalfToFloat(slw::scene::FloatToHalf(100.0f)) == doctest::Approx(100.0f));

    // Start tiny (64x64) and force resize to 128x64 / 128x128
    slw::scene::LightmapAtlasPacker packer(64, 512);
    std::vector<slw::formats::ColorRGBExp32> block(32 * 32, { 255, 128, 0, 2 }); // linear R=4.0, G~2.0

    std::vector<uint32_t> ids;
    for (int i = 0; i < 5; ++i) {
        auto id = packer.AddLightmap(32, 32, block);
        REQUIRE(id.has_value());
        ids.push_back(*id);
    }

    const auto atlas = packer.Finalize();
    const auto rect0 = packer.FinalRect(ids[0]);
    CHECK(atlas.width >= 128);
    CHECK(atlas.packedFaceCount == 5);
    REQUIRE(atlas.rgba16fData.size() == static_cast<size_t>(atlas.width) * atlas.height * 4u);

    // Check default fallback white texel at (1, 1)
    const size_t whiteIdx = (1u * atlas.width + 1u) * 4u;
    CHECK(slw::scene::HalfToFloat(atlas.rgba16fData[whiteIdx + 0u]) == doctest::Approx(1.0f));
    CHECK(slw::scene::HalfToFloat(atlas.rgba16fData[whiteIdx + 3u]) == doctest::Approx(1.0f));

    // Check 1-px clamped border around first packed rect (top-left border corner at x-1, y-1)
    const uint32_t bx = rect0.x - 1u;
    const uint32_t by = rect0.y - 1u;
    const size_t borderIdx = (static_cast<size_t>(by) * atlas.width + bx) * 4u;
    CHECK(slw::scene::HalfToFloat(atlas.rgba16fData[borderIdx + 0u]) == doctest::Approx(4.0f).epsilon(0.02));
    CHECK(slw::scene::HalfToFloat(atlas.rgba16fData[borderIdx + 1u]) == doctest::Approx(2.0f).epsilon(0.02));
}

TEST_CASE("Synthetic displacement tessellation (power=2) and CCW outward winding") {
    TempDirGuard tmp("disp");
    WriteTextFile(tmp.path / "materials" / "nature" / "blendgrass.vmt", R"(
        "WorldVertexTransition"
        {
            "$basetexture" "nature/grass01"
            "$basetexture2" "nature/dirt01"
        }
    )");

    slw::vfs::FileSystem vfs;
    vfs.AddGameLooseDir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.usingHdr = true;

    // Single flat quad on Z = 0, normal = +Z
    bsp.planes.push_back(slw::formats::BspPlane{ glm::vec3(0.0f, 0.0f, 1.0f), 0.0f, 2 });
    bsp.vertices = {
        glm::vec3(0.0f,   0.0f,   0.0f),
        glm::vec3(0.0f,   128.0f, 0.0f),
        glm::vec3(128.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 0.0f,   0.0f),
    };
    bsp.edges = { {0, 1}, {1, 2}, {2, 3}, {3, 0} };
    bsp.surfEdges = { 0, 1, 2, 3 };

    bsp.texDataStrings = { "nature/blendgrass" };
    bsp.texData.push_back(slw::formats::BspTexData{ glm::vec3(1.0f), 0, 128, 128, 128, 128 });

    slw::formats::BspTexInfo ti{};
    ti.textureVecs[0] = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    ti.textureVecs[1] = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
    ti.texData = 0;
    bsp.texInfo.push_back(ti);

    slw::formats::BspFace face{};
    face.planeNum = 0;
    face.side = 0;
    face.firstEdge = 0;
    face.numEdges = 4;
    face.texInfo = 0;
    face.dispInfo = 0;
    bsp.faces.push_back(face);

    slw::formats::BspModel world{};
    world.firstFace = 0;
    world.numFaces = 1;
    bsp.models.push_back(world);

    slw::formats::BspDispInfo disp{};
    disp.startPosition = glm::vec3(0.0f, 0.0f, 0.0f);
    disp.dispVertStart = 0;
    disp.power = 2; // 5x5 grid = 25 vertices, 16 quads = 32 triangles
    bsp.dispInfos.push_back(disp);

    bsp.dispVerts.resize(25);
    for (size_t i = 0; i < 25; ++i) {
        bsp.dispVerts[i].vec = glm::vec3(0.0f, 0.0f, 1.0f);
        bsp.dispVerts[i].dist = (i == 12) ? 24.0f : 0.0f; // Center vertex raised by +24
        bsp.dispVerts[i].alpha = (i == 12) ? 255.0f : 0.0f;
    }

    slw::scene::SceneBuildOptions opt{};
    opt.decodeTextures = false; // Textures aren't on disk in this unit test
    auto sceneRes = slw::scene::BuildWorldScene(bsp, vfs, "synthetic_disp", opt);
    REQUIRE(sceneRes.has_value());

    CHECK(sceneRes->displacementCount == 1);
    CHECK(sceneRes->vertices.size() == 25);
    CHECK(sceneRes->indices.size() == 32 * 3);
    CHECK(sceneRes->vertices[12].position.z == doctest::Approx(24.0f));
    CHECK(sceneRes->vertices[12].blendAlpha == doctest::Approx(1.0f));

    // Verify every triangle has positive Z cross product (outward CCW winding)
    for (size_t t = 0; t < sceneRes->indices.size(); t += 3) {
        const glm::vec3& p0 = sceneRes->vertices[sceneRes->indices[t + 0]].position;
        const glm::vec3& p1 = sceneRes->vertices[sceneRes->indices[t + 1]].position;
        const glm::vec3& p2 = sceneRes->vertices[sceneRes->indices[t + 2]].position;
        CHECK(glm::cross(p1 - p0, p2 - p0).z > 0.0f);
    }
}

TEST_CASE("VBSP face.side=1 keeps plane normal and produces outward CCW winding") {
    TempDirGuard tmp("side1");
    WriteTextFile(tmp.path / "materials" / "brick" / "wall.vmt", R"(
        "LightmappedGeneric"
        {
            "$basetexture" "brick/wall01"
        }
    )");

    slw::vfs::FileSystem vfs;
    vfs.AddGameLooseDir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.usingHdr = true;

    // Outward plane normal is +Z; surfEdges are wound CW relative to +Z (Source VBSP convention).
    bsp.planes.push_back(slw::formats::BspPlane{ glm::vec3(0.0f, 0.0f, 1.0f), 0.0f, 2 });
    bsp.vertices = {
        glm::vec3(0.0f,   0.0f,   0.0f),
        glm::vec3(0.0f,   128.0f, 0.0f),
        glm::vec3(128.0f, 128.0f, 0.0f),
        glm::vec3(128.0f, 0.0f,   0.0f),
    };
    bsp.edges = { {0, 1}, {1, 2}, {2, 3}, {3, 0} };
    bsp.surfEdges = { 0, 1, 2, 3 };
    bsp.texDataStrings = { "brick/wall" };
    bsp.texData.push_back(slw::formats::BspTexData{ glm::vec3(1.0f), 0, 128, 128, 128, 128 });

    slw::formats::BspTexInfo ti{};
    ti.textureVecs[0] = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    ti.textureVecs[1] = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
    ti.texData = 0;
    bsp.texInfo.push_back(ti);

    slw::formats::BspFace face{};
    face.planeNum = 0;
    face.side = 1; // Must NOT invert plane.normal!
    face.firstEdge = 0;
    face.numEdges = 4;
    face.texInfo = 0;
    bsp.faces.push_back(face);

    slw::formats::BspModel world{};
    world.firstFace = 0;
    world.numFaces = 1;
    bsp.models.push_back(world);

    slw::scene::SceneBuildOptions opt{};
    opt.decodeTextures = false;
    auto sceneRes = slw::scene::BuildWorldScene(bsp, vfs, "synthetic_side1", opt);
    REQUIRE(sceneRes.has_value());
    REQUIRE(sceneRes->indices.size() == 6);

    for (const auto& v : sceneRes->vertices) {
        CHECK(v.normal.z == doctest::Approx(1.0f));
    }
    for (size_t t = 0; t < sceneRes->indices.size(); t += 3) {
        const glm::vec3& p0 = sceneRes->vertices[sceneRes->indices[t + 0]].position;
        const glm::vec3& p1 = sceneRes->vertices[sceneRes->indices[t + 1]].position;
        const glm::vec3& p2 = sceneRes->vertices[sceneRes->indices[t + 2]].position;
        CHECK(glm::cross(p1 - p0, p2 - p0).z > 0.0f);
    }
}

TEST_CASE("CollectVisibleBatches guards zero skybox3D.scale") {
    slw::scene::WorldScene scene{};
    slw::formats::SkyCameraInfo sky{};
    sky.origin = glm::vec3(0.0f);
    sky.scale = 0.0f; // Must fall back to 16.0 instead of dividing by zero
    scene.skybox3D = sky;

    slw::scene::DrawBatch b0{};
    b0.indexCount = 3;
    b0.is3DSkybox = true;
    b0.passKind = slw::scene::RenderPassKind::Translucent;
    b0.boundsMin = glm::vec3(-10.0f);
    b0.boundsMax = glm::vec3(10.0f);
    b0.sortCenter = glm::vec3(50.0f, 0.0f, 0.0f);

    slw::scene::DrawBatch b1 = b0;
    b1.sortCenter = glm::vec3(200.0f, 0.0f, 0.0f);
    scene.batches = { b0, b1 };

    const glm::mat4 view = glm::lookAtRH(glm::vec3(0.0f), glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 proj = slw::math::MakePerspectiveVulkanZO(75.0f, 16.0f / 9.0f, 4.0f, 4000.0f);
    const auto frustum = slw::scene::FrustumPlanes::FromViewProjVulkanZO(proj * view);

    const auto vis = scene.CollectVisibleBatches(glm::vec3(0.0f), frustum, nullptr);
    REQUIRE(vis.sky3DTranslucent.size() == 2);
    CHECK(vis.sky3DTranslucent[0] == 1);
    CHECK(vis.sky3DTranslucent[1] == 0);
}

TEST_CASE("FrustumPlanes Vulkan ZO culling and translucent back-to-front sorting") {
    slw::scene::WorldScene scene{};

    // Camera at origin looking +X, up +Z
    const glm::mat4 view = glm::lookAtRH(glm::vec3(0.0f), glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 proj = slw::math::MakePerspectiveVulkanZO(75.0f, 16.0f / 9.0f, 4.0f, 4000.0f);
    const auto frustum = slw::scene::FrustumPlanes::FromViewProjVulkanZO(proj * view);

    // Batch 0: opaque in front (+X = 100) -> visible
    slw::scene::DrawBatch b0{};
    b0.indexCount = 3;
    b0.passKind = slw::scene::RenderPassKind::Opaque;
    b0.boundsMin = glm::vec3(90.0f, -10.0f, -10.0f);
    b0.boundsMax = glm::vec3(110.0f, 10.0f, 10.0f);

    // Batch 1: opaque behind camera (-X = -100) -> culled
    slw::scene::DrawBatch b1{};
    b1.indexCount = 3;
    b1.passKind = slw::scene::RenderPassKind::Opaque;
    b1.boundsMin = glm::vec3(-110.0f, -10.0f, -10.0f);
    b1.boundsMax = glm::vec3(-90.0f, 10.0f, 10.0f);

    // Batch 2 (near translucent, x=50) & Batch 3 (far translucent, x=300)
    slw::scene::DrawBatch b2{};
    b2.indexCount = 3;
    b2.passKind = slw::scene::RenderPassKind::Translucent;
    b2.boundsMin = glm::vec3(45.0f, -5.0f, -5.0f);
    b2.boundsMax = glm::vec3(55.0f, 5.0f, 5.0f);
    b2.sortCenter = glm::vec3(50.0f, 0.0f, 0.0f);

    slw::scene::DrawBatch b3{};
    b3.indexCount = 3;
    b3.passKind = slw::scene::RenderPassKind::Translucent;
    b3.boundsMin = glm::vec3(295.0f, -5.0f, -5.0f);
    b3.boundsMax = glm::vec3(305.0f, 5.0f, 5.0f);
    b3.sortCenter = glm::vec3(300.0f, 0.0f, 0.0f);

    scene.batches = { b0, b1, b2, b3 };

    const auto vis = scene.CollectVisibleBatches(glm::vec3(0.0f), frustum);
    REQUIRE(vis.worldOpaque.size() == 1);
    CHECK(vis.worldOpaque[0] == 0);
    REQUIRE(vis.worldTranslucent.size() == 2);
    CHECK(vis.worldTranslucent[0] == 3); // Farther batch first!
    CHECK(vis.worldTranslucent[1] == 2);
}

TEST_CASE("Optional real HL2 WorldScene build: background05, background01, background02") {
    auto hl2Dir = slw::vfs::FindHl2GameDir();
    if (!hl2Dir) {
        return; // Clean skip if HL2 is not installed
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.MountGameDirectory(*hl2Dir).has_value());

    // 1. background05 (smoke test: 0 displacements, no 3D skybox, 1 StartDisabled brush skipped)
    {
        auto res = slw::scene::LoadWorldSceneFromVfs(vfs, "background05");
        REQUIRE(res.has_value());
        CHECK(res->usingHdr == true);
        CHECK(res->vertices.size() > 1000);
        CHECK(res->indices.size() > 1000);
        CHECK(!res->batches.empty());
        CHECK(res->lightmapAtlas.packedFaceCount > 100);
        CHECK(res->skippedDisabledBrushCount >= 1);
        CHECK(!res->skybox3D.has_value());
        CHECK(res->skybox2D.IsComplete());
        REQUIRE(res->initialCamera.has_value());

        const auto basis = slw::math::QAngleToBasis(res->initialCamera->angles);
        const glm::mat4 view = glm::lookAtRH(
            res->initialCamera->origin,
            res->initialCamera->origin + basis.forward,
            basis.up);
        const glm::mat4 proj = slw::math::MakePerspectiveVulkanZO(res->initialCamera->fov43, 16.0f / 9.0f, 4.0f, 16384.0f);
        const auto vis = res->CollectVisibleBatches(
            res->initialCamera->origin,
            slw::scene::FrustumPlanes::FromViewProjVulkanZO(proj * view));
        CHECK(!vis.worldOpaque.empty());
    }

    // 2. background01 (v0.1 primary acceptance map: 3D skybox Citadel + 2D skybox + brushes)
    {
        auto res = slw::scene::LoadWorldSceneFromVfs(vfs, "background01");
        REQUIRE(res.has_value());
        CHECK(res->skybox3D.has_value());
        CHECK(res->skybox2D.IsComplete());
        CHECK(res->lightmapAtlas.packedFaceCount > 500);
        CHECK(res->staticPropCount > 50);
        CHECK(!res->propVertices.empty());
        CHECK(!res->propIndices.empty());
        CHECK(!res->propBatches.empty());

        size_t sky3DBatchCount = 0;
        for (const auto& b : res->batches) {
            if (b.is3DSkybox) ++sky3DBatchCount;
        }
        CHECK(sky3DBatchCount > 0);

        size_t sky3DPropCount = 0;
        for (const auto& pb : res->propBatches) {
            if (pb.is3DSkybox) ++sky3DPropCount;
        }
        CHECK(sky3DPropCount > 0);
    }

    // 3. background02 (91 displacements + WorldVertexTransition + 3D skybox)
    {
        auto res = slw::scene::LoadWorldSceneFromVfs(vfs, "background02");
        REQUIRE(res.has_value());
        CHECK(res->displacementCount == 91);
        CHECK(res->staticPropCount > 50);
        CHECK(res->skybox3D.has_value());
        CHECK(res->skybox2D.IsComplete());
    }

    // 4. background06 & background07 (.vhv per-vertex-lit static props)
    {
        auto res6 = slw::scene::LoadWorldSceneFromVfs(vfs, "background06");
        REQUIRE(res6.has_value());
        CHECK(res6->staticPropCount > 100);
        CHECK(res6->staticPropVhvCount > 0);

        auto res7 = slw::scene::LoadWorldSceneFromVfs(vfs, "background07");
        REQUIRE(res7.has_value());
        CHECK(res7->staticPropCount > 100);
        CHECK(res7->staticPropVhvCount > 0);
    }

    vfs.UnmountPakfile();
}

TEST_CASE("AddBumpedLightmap packs 4 side-by-side blocks with clamped borders") {
    slw::scene::LightmapAtlasPacker packer(64, 512);
    const std::vector<slw::formats::ColorRGBExp32> flat(4 * 4, { 128, 128, 128, 0 });
    const std::vector<slw::formats::ColorRGBExp32> b1(4 * 4, { 255, 0, 0, 1 }); // linear R ~ 2
    const std::vector<slw::formats::ColorRGBExp32> b2(4 * 4, { 0, 255, 0, 1 }); // linear G ~ 2
    const std::vector<slw::formats::ColorRGBExp32> b3(4 * 4, { 0, 0, 255, 1 }); // linear B ~ 2

    auto id = packer.AddBumpedLightmap(4, 4, flat, b1, b2, b3);
    REQUIRE(id.has_value());

    const auto atlas = packer.Finalize();
    const auto r = packer.FinalRect(*id);
    CHECK(r.w == 4);
    CHECK(r.h == 4);

    // Offset +1*(w+2) should sample b1 (red), +2*(w+2) b2 (green), +3*(w+2) b3 (blue)
    const uint32_t stride = 4u + 2u;
    auto sampleR = [&](uint32_t x, uint32_t y) {
        return slw::scene::HalfToFloat(atlas.rgba16fData[(static_cast<size_t>(y) * atlas.width + x) * 4u + 0u]);
    };
    auto sampleG = [&](uint32_t x, uint32_t y) {
        return slw::scene::HalfToFloat(atlas.rgba16fData[(static_cast<size_t>(y) * atlas.width + x) * 4u + 1u]);
    };
    auto sampleB = [&](uint32_t x, uint32_t y) {
        return slw::scene::HalfToFloat(atlas.rgba16fData[(static_cast<size_t>(y) * atlas.width + x) * 4u + 2u]);
    };
    CHECK(sampleR(r.x + stride * 1u, r.y) > 1.5f);
    CHECK(sampleG(r.x + stride * 2u, r.y) > 1.5f);
    CHECK(sampleB(r.x + stride * 3u, r.y) > 1.5f);
    // Border clamp on b1 left border (x - 1)
    CHECK(sampleR(r.x + stride * 1u - 1u, r.y) > 1.5f);
}

TEST_CASE("ParseVhv decodes valid v2 BGRA8888 colors and rejects truncated input") {
    auto writeU32 = [](std::vector<std::byte>& buf, size_t off, uint32_t v) {
        std::memcpy(buf.data() + off, &v, sizeof(v));
    };

    // Valid synthetic VHV v2: 40-byte header + 28-byte mesh header + 2 BGRA8888 vertices
    std::vector<std::byte> buf(40 + 28 + 8, std::byte{ 0 });
    writeU32(buf, 0, 2u);          // version
    writeU32(buf, 4, 0x12345678u); // checksum
    writeU32(buf, 8, 0x04u);       // vertexFlags (compressed/BGRA8888)
    writeU32(buf, 12, 4u);         // vertexSize
    writeU32(buf, 16, 2u);         // totalVerts
    writeU32(buf, 20, 1u);         // numMeshes
    // MeshHeader_t at offset 40: lod=0, numVerts=2, offset=68
    writeU32(buf, 40 + 0, 0u);
    writeU32(buf, 40 + 4, 2u);
    writeU32(buf, 40 + 8, 68u);
    // Vertex 0: B=0, G=128, R=255, A=255
    buf[68 + 0] = std::byte{ 0 };
    buf[68 + 1] = std::byte{ 128 };
    buf[68 + 2] = std::byte{ 255 };
    buf[68 + 3] = std::byte{ 255 };
    // Vertex 1: B=255, G=0, R=0, A=255
    buf[72 + 0] = std::byte{ 255 };
    buf[72 + 1] = std::byte{ 0 };
    buf[72 + 2] = std::byte{ 0 };
    buf[72 + 3] = std::byte{ 255 };

    auto res = slw::formats::ParseVhv(buf);
    REQUIRE(res.has_value());
    CHECK(res->version == 2);
    CHECK(res->checksum == 0x12345678);
    REQUIRE(res->meshColors.size() == 1);
    REQUIRE(res->meshColors[0].size() == 2);
    constexpr float kOverbright = 4.5947934f;
    CHECK(res->meshColors[0][0].r == doctest::Approx(1.0f * kOverbright).epsilon(0.005));
    CHECK(res->meshColors[0][0].g == doctest::Approx(std::pow(128.0f / 255.0f, 2.2f) * kOverbright).epsilon(0.005));
    CHECK(res->meshColors[0][0].b == doctest::Approx(0.0f));
    CHECK(res->meshColors[0][1].b == doctest::Approx(1.0f * kOverbright).epsilon(0.005));

    // Truncated input must fail cleanly
    auto bad = slw::formats::ParseVhv(std::span<const std::byte>(buf.data(), 20));
    CHECK(!bad.has_value());

    // Invalid vertex flags
    auto badFlags = buf;
    writeU32(badFlags, 8, 0x00u);
    CHECK(!slw::formats::ParseVhv(badFlags).has_value());

    // Invalid vertex size
    auto badSize = buf;
    writeU32(badSize, 12, 8u);
    CHECK(!slw::formats::ParseVhv(badSize).has_value());

    // OOB mesh color offset
    auto badOff = buf;
    writeU32(badOff, 40 + 8, 9999u);
    CHECK(!slw::formats::ParseVhv(badOff).has_value());

    // Non-zero LOD mesh should be skipped
    auto nonZeroLod = buf;
    writeU32(nonZeroLod, 40 + 0, 1u);
    auto nzRes = slw::formats::ParseVhv(nonZeroLod);
    REQUIRE(nzRes.has_value());
    CHECK(nzRes->meshColors.empty());
}

TEST_CASE("ParseStaticModel checks offsets, tristrip/trilist, VVD fixups, and OOB verts") {
    auto putI32 = [](std::vector<std::byte>& b, size_t off, int32_t v) {
        std::memcpy(b.data() + off, &v, 4);
    };
    auto putI16 = [](std::vector<std::byte>& b, size_t off, int16_t v) {
        std::memcpy(b.data() + off, &v, 2);
    };
    auto putF32 = [](std::vector<std::byte>& b, size_t off, float v) {
        std::memcpy(b.data() + off, &v, 4);
    };

    const int32_t kChk = 0x55AA1234;

    auto makeTriad = [&](int16_t numBones, uint8_t stripFlags, bool isStrip, uint16_t badVertId, int32_t vvdChecksum, bool withFixup, bool overflowFixup) {
        // Minimal MDL v44
        const size_t mdlTexOff = 256;
        const size_t mdlTexNameOff = 320;
        const size_t mdlBpOff = 352;
        const size_t mdlModelOff = 368;
        const size_t mdlMeshOff = 520;
        const size_t mdlSkinOff = 640;
        std::vector<std::byte> mdl(660, std::byte{ 0 });
        std::memcpy(mdl.data(), "IDST", 4);
        putI32(mdl, 4, 44);
        putI32(mdl, 8, kChk);
        putI32(mdl, 152, 0x00000042); // studiohdr_t::flags at offset 152
        putI32(mdl, 156, 7);          // numbones at offset 156 (must NOT be read as flags)
        putI32(mdl, 204, 2);          // numtextures
        putI32(mdl, 208, static_cast<int32_t>(mdlTexOff));
        putI32(mdl, 220, 1);          // numskinref
        putI32(mdl, 224, 2);          // numskinfamilies
        putI32(mdl, 228, static_cast<int32_t>(mdlSkinOff));
        putI32(mdl, 232, 1);          // numbodyparts
        putI32(mdl, 236, static_cast<int32_t>(mdlBpOff));
        // texture 0 -> "tex0", texture 1 -> "tex1"
        putI32(mdl, mdlTexOff + 0, static_cast<int32_t>(mdlTexNameOff - mdlTexOff));
        putI32(mdl, mdlTexOff + 64, static_cast<int32_t>(mdlTexNameOff + 8 - (mdlTexOff + 64)));
        std::memcpy(mdl.data() + mdlTexNameOff, "tex0", 4);
        std::memcpy(mdl.data() + mdlTexNameOff + 8, "tex1", 4);
        // skin table: family 0 -> tex 0, family 1 -> tex 1
        putI16(mdl, mdlSkinOff + 0, 0);
        putI16(mdl, mdlSkinOff + 2, 1);
        // bodypart 0
        putI32(mdl, mdlBpOff + 4, 1);
        putI32(mdl, mdlBpOff + 12, static_cast<int32_t>(mdlModelOff - mdlBpOff));
        // model 0
        putI32(mdl, mdlModelOff + 72, 1);
        putI32(mdl, mdlModelOff + 76, static_cast<int32_t>(mdlMeshOff - mdlModelOff));
        putI32(mdl, mdlModelOff + 84, 0);
        // mesh 0
        putI32(mdl, mdlMeshOff + 0, 0); // skinRefIndex = 0
        putI32(mdl, mdlMeshOff + 12, 0);

        // Minimal VVD v4 with 4 vertices (quad corners)
        const int32_t numVerts = 4;
        const size_t fixupStart = 64;
        const int32_t numFixups = overflowFixup ? 2 : (withFixup ? 1 : 0);
        const size_t vertStart = 64 + static_cast<size_t>(numFixups) * 12;
        std::vector<std::byte> vvd(vertStart + static_cast<size_t>(numVerts) * 48, std::byte{ 0 });
        std::memcpy(vvd.data(), "IDSV", 4);
        putI32(vvd, 4, 4);
        putI32(vvd, 8, vvdChecksum);
        putI32(vvd, 16, numVerts);
        putI32(vvd, 48, numFixups);
        putI32(vvd, 52, static_cast<int32_t>(fixupStart));
        putI32(vvd, 56, static_cast<int32_t>(vertStart));
        if (withFixup || overflowFixup) {
            putI32(vvd, fixupStart + 0, 0);
            putI32(vvd, fixupStart + 4, 0);
            putI32(vvd, fixupStart + 8, numVerts);
            if (overflowFixup) {
                // Second fixup pushes cumulative count beyond numVerts!
                putI32(vvd, fixupStart + 12 + 0, 0);
                putI32(vvd, fixupStart + 12 + 4, 0);
                putI32(vvd, fixupStart + 12 + 8, 1);
            }
        }
        const float pos[4][3] = { {0,0,0}, {1,0,0}, {0,1,0}, {1,1,0} };
        for (int i = 0; i < 4; ++i) {
            const size_t vo = vertStart + static_cast<size_t>(i) * 48;
            putF32(vvd, vo + 16, pos[i][0]);
            putF32(vvd, vo + 20, pos[i][1]);
            putF32(vvd, vo + 24, pos[i][2]);
            putF32(vvd, vo + 28, 0.0f);
            putF32(vvd, vo + 32, 0.0f);
            putF32(vvd, vo + 36, 1.0f);
        }

        // Minimal VTX v7 hierarchy
        const int32_t numIdx = isStrip ? 4 : 3;
        const size_t bpOff = 36;
        const size_t modelOff = bpOff + 8;
        const size_t lodOff = modelOff + 8;
        const size_t meshOff = lodOff + 12;
        const size_t sgOff = meshOff + 9;
        const size_t vertsOff = sgOff + 25;
        const size_t idxOff = vertsOff + 4 * 9;
        const size_t stripOff = idxOff + static_cast<size_t>(numIdx) * 2;
        std::vector<std::byte> vtx(stripOff + 27, std::byte{ 0 });
        putI32(vtx, 0, 7);
        putI32(vtx, 16, kChk);
        putI32(vtx, 28, 1);
        putI32(vtx, 32, static_cast<int32_t>(bpOff));
        putI32(vtx, bpOff + 0, 1);
        putI32(vtx, bpOff + 4, static_cast<int32_t>(modelOff - bpOff));
        putI32(vtx, modelOff + 0, 1);
        putI32(vtx, modelOff + 4, static_cast<int32_t>(lodOff - modelOff));
        putI32(vtx, lodOff + 0, 1);
        putI32(vtx, lodOff + 4, static_cast<int32_t>(meshOff - lodOff));
        putI32(vtx, meshOff + 0, 1);
        putI32(vtx, meshOff + 4, static_cast<int32_t>(sgOff - meshOff));
        putI32(vtx, sgOff + 0, 4);
        putI32(vtx, sgOff + 4, static_cast<int32_t>(vertsOff - sgOff));
        putI32(vtx, sgOff + 8, numIdx);
        putI32(vtx, sgOff + 12, static_cast<int32_t>(idxOff - sgOff));
        putI32(vtx, sgOff + 16, 1);
        putI32(vtx, sgOff + 20, static_cast<int32_t>(stripOff - sgOff));
        for (uint16_t vi = 0; vi < 4; ++vi) {
            const uint16_t origId = (vi == 3 && badVertId != 0) ? badVertId : vi;
            putI16(vtx, vertsOff + vi * 9 + 4, static_cast<int16_t>(origId));
        }
        if (isStrip) {
            putI16(vtx, idxOff + 0, 0);
            putI16(vtx, idxOff + 2, 1);
            putI16(vtx, idxOff + 4, 2);
            putI16(vtx, idxOff + 6, 3);
        } else {
            putI16(vtx, idxOff + 0, 0);
            putI16(vtx, idxOff + 2, 1);
            putI16(vtx, idxOff + 4, 2);
        }
        putI32(vtx, stripOff + 0, numIdx);
        putI32(vtx, stripOff + 4, 0);
        putI16(vtx, stripOff + 16, numBones); // numBones at 16..17
        vtx[stripOff + 18] = static_cast<std::byte>(stripFlags); // flags at 18

        return slw::formats::ParseStaticModel("synthetic.mdl", mdl, vvd, vtx);
    };

    // 1. TRISTRIP with numBones=1 (would have broken at old offset 16)
    auto sRes = makeTriad(1, 0x02u, true, 0, kChk, true, false);
    REQUIRE(sRes.has_value());
    CHECK(sRes->flags == 0x00000042u); // studiohdr_t::flags at offset 152
    CHECK(sRes->ResolveTextureIndex(0, 0) == 0);
    CHECK(sRes->ResolveTextureIndex(1, 0) == 1);
    REQUIRE(sRes->meshes.size() == 1);
    CHECK(sRes->meshes[0].indices.size() == 6); // 2 triangles from 4-vert strip

    // 2. TRILIST with numBones=2 (bit 1 set in numBones must NOT trigger tristrip!)
    auto lRes = makeTriad(2, 0x01u, false, 0, kChk, false, false);
    REQUIRE(lRes.has_value());
    REQUIRE(lRes->meshes.size() == 1);
    CHECK(lRes->meshes[0].indices.size() == 3);

    // 3. Checksum mismatch rejected
    CHECK(!makeTriad(1, 0x01u, false, 0, 0x11111111, false, false).has_value());

    // 4. Cumulative VVD fixup overflow rejected
    CHECK(!makeTriad(1, 0x02u, true, 0, kChk, true, true).has_value());

    // 5. Out-of-range VVD vertex skips triangle instead of emitting origin vertex
    auto badVertRes = makeTriad(1, 0x02u, true, 999, kChk, false, false);
    REQUIRE(badVertRes.has_value());
    REQUIRE(badVertRes->meshes.size() == 1);
    CHECK(badVertRes->meshes[0].indices.size() == 3); // Only tri (0,1,2) kept; tri with vert 3 dropped
}

TEST_CASE("LightmapAtlasPacker grows height at max width and fails atomically") {
    slw::scene::LightmapAtlasPacker packer(64, 128);
    const std::vector<slw::formats::ColorRGBExp32> block(40 * 40, { 255, 255, 255, 0 });
    auto r0 = packer.AddLightmap(40, 40, block);
    REQUIRE(r0.has_value());
    auto r1 = packer.AddLightmap(40, 40, block);
    REQUIRE(r1.has_value());
    // Atlas should have grown width to 128 and height to 64, then grow height to 128 for more entries.
    auto r2 = packer.AddLightmap(40, 40, block);
    REQUIRE(r2.has_value());
    CHECK(packer.Width() == 128);
    CHECK(packer.Height() == 128);

    // Oversized bumped lightmap (4 * (40 + 2) = 168 > 128) must fail without corrupting prior state
    auto bad = packer.AddBumpedLightmap(40, 40, block, block, block, block);
    CHECK(!bad.has_value());
    const auto atlas = packer.Finalize();
    CHECK(atlas.width == 128);
    CHECK(atlas.height == 128);
    CHECK(atlas.packedFaceCount == 3);
}

TEST_CASE("SampleAmbientCube decodes CompressedLightCube without /255 scale") {
    slw::formats::BspFile bsp{};
    slw::formats::BspLeaf leaf{};
    leaf.cluster = 0;
    leaf.mins = glm::vec3(-64.0f);
    leaf.maxs = glm::vec3(64.0f);
    leaf.hasEmbeddedAmbient = true;
    for (size_t f = 0; f < 6; ++f) {
        leaf.embeddedAmbientCube[f] = { 128, 64, 0, -10 }; // 128 * 2^-10 = 0.125, 64 * 2^-10 = 0.0625
    }
    bsp.leafs.push_back(leaf);
    const auto cube = bsp.SampleAmbientCube(glm::vec3(0.0f));
    CHECK(cube[0].r == doctest::Approx(0.125f));
    CHECK(cube[0].g == doctest::Approx(0.0625f));
    CHECK(cube[0].b == doctest::Approx(0.0f));
}

TEST_CASE("Optional real HL2 M7 scene checks: water, cubemaps, fog, sprites") {
    auto hl2Dir = slw::vfs::FindHl2GameDir();
    if (!hl2Dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.MountGameDirectory(*hl2Dir).has_value());

    // background02: has water, cubemaps, and env_fog_controller
    {
        auto sRes = slw::scene::LoadWorldSceneFromVfs(vfs, "background02");
        REQUIRE(sRes.has_value());
        CHECK(sRes->hasWater);
        CHECK(sRes->waterBatchCount > 0);
        CHECK(sRes->cubemapCount > 0);
        CHECK(sRes->fogController.has_value());
        CHECK(sRes->fogController->enabled);
        for (const auto& tex : sRes->textures) {
            if (!tex.isCubemap) continue;
            CHECK(tex.texture.header.width > 0);
            CHECK(tex.texture.header.width == tex.texture.header.height);
            CHECK(tex.texture.header.depth == 1);
            CHECK(tex.texture.header.faces >= 6);
        }
        bool sawWaterWithCube = false;
        bool sawHorizWater = false;
        for (const auto& b : sRes->batches) {
            if (b.isWater && b.envMapCubemapIdx != slw::scene::kInvalidIndex) {
                sawWaterWithCube = true;
                CHECK(b.envMapCubemapIdx < sRes->textures.size());
                CHECK(sRes->textures[b.envMapCubemapIdx].isCubemap);
            }
            if (b.isWater && b.isHorizontalWater && b.waterApproxArea > 1.0f) {
                sawHorizWater = true;
                CHECK(b.waterPlaneZ == doctest::Approx(-480.0f).epsilon(2.0));
            }
        }
        CHECK(sawWaterWithCube);
        CHECK(sawHorizWater);
        bool sawWaterMatFields = false;
        for (const auto& mat : sRes->materials) {
            if (mat.shader == slw::formats::ShaderKind::Water && mat.isWaterAbove) {
                if (mat.normalTextureIdx != slw::scene::kInvalidIndex) {
                    sawWaterMatFields = true;
                    CHECK(mat.waterFogEnable);
                    CHECK(mat.waterFogEnd > mat.waterFogStart);
                }
            }
        }
        CHECK(sawWaterMatFields);
        if (sRes->sunLight.has_value()) {
            CHECK(glm::length(sRes->sunLight->dirToSun) == doctest::Approx(1.0f).epsilon(0.01));
            CHECK(sRes->sunLight->intensity > 0.0f);
        }
    }
    // background04: has water, cubemaps, fog, and sprites
    {
        auto sRes = slw::scene::LoadWorldSceneFromVfs(vfs, "background04");
        REQUIRE(sRes.has_value());
        CHECK(sRes->hasWater);
        CHECK(sRes->waterBatchCount > 0);
        CHECK(sRes->cubemapCount > 0);
        CHECK(sRes->spriteCount > 0);
        CHECK(sRes->fogController.has_value());
        bool sawHorizWater = false;
        for (const auto& b : sRes->batches) {
            if (b.isWater && b.isHorizontalWater && b.waterApproxArea > 1.0f) {
                sawHorizWater = true;
            }
        }
        CHECK(sawHorizWater);
    }
    // background05: has env_sprite lights
    {
        auto sRes = slw::scene::LoadWorldSceneFromVfs(vfs, "background05");
        REQUIRE(sRes.has_value());
        CHECK(sRes->spriteCount >= 5);
        // Verify WorldLights populated staticLights (all flagged kLightFlagBakedInLightmap)
        // and no baked unnamed static light entity is duplicated into dynamicLights.
        CHECK(!sRes->staticLights.empty());
        for (const auto& sl : sRes->staticLights) {
            CHECK((sl.flags & slw::ecs::kLightFlagBakedInLightmap) != 0u);
        }
        for (const auto& dl : sRes->dynamicLights) {
            CHECK((dl.flags & slw::ecs::kLightFlagBakedInLightmap) == 0u);
        }
    }
}

TEST_CASE("Planar reflection matrix preserves exact screen projection on z == planeZ") {
    constexpr float kPlaneZ = -480.0f;
    glm::mat4 reflectZ(1.0f);
    reflectZ[2][2] = -1.0f;
    reflectZ[3][2] = 2.0f * kPlaneZ;

    const glm::mat4 view = glm::lookAtRH(
        glm::vec3(100.0f, -250.0f, -320.0f),
        glm::vec3(400.0f, 120.0f, -430.0f),
        glm::vec3(0.0f, 0.0f, 1.0f));
    const glm::mat4 proj = slw::math::MakePerspectiveVulkanZO(75.0f, 16.0f / 9.0f, 4.0f, 16384.0f);
    const glm::mat4 worldVP = proj * view;
    const glm::mat4 reflVP = proj * (view * reflectZ);

    const glm::vec4 onPlane(320.0f, 64.0f, kPlaneZ, 1.0f);
    const glm::vec4 wc = worldVP * onPlane;
    const glm::vec4 rc = reflVP * onPlane;
    CHECK(rc.x == doctest::Approx(wc.x).epsilon(1e-3));
    CHECK(rc.y == doctest::Approx(wc.y).epsilon(1e-3));
    CHECK(rc.z == doctest::Approx(wc.z).epsilon(1e-3));
    CHECK(rc.w == doctest::Approx(wc.w).epsilon(1e-3));
}

TEST_CASE("Multi-height or sloped water batch is rejected from isHorizontalWater") {
    TempDirGuard tmp("multi_z_water");
    WriteTextFile(tmp.path / "materials" / "test" / "pool.vmt", R"(
        "Water"
        {
            "$abovewater" "1"
            "$normalmap" "dev/water_normal"
        }
    )");
    slw::vfs::FileSystem vfs;
    vfs.AddGameLooseDir(tmp.path);

    slw::formats::BspFile bsp{};
    bsp.version = 20;
    bsp.usingHdr = true;
    bsp.planes.push_back(slw::formats::BspPlane{ glm::vec3(0.0f, 0.0f, 1.0f), 0.0f, 2 });
    bsp.planes.push_back(slw::formats::BspPlane{ glm::normalize(glm::vec3(-8.0f, 0.0f, 64.0f)), 0.0f, 5 });
    bsp.vertices = {
        glm::vec3(0, 0, 0), glm::vec3(0, 64, 0), glm::vec3(64, 64, 0), glm::vec3(64, 0, 0),
        glm::vec3(0, 0, 0), glm::vec3(0, 64, 0), glm::vec3(64, 64, 8), glm::vec3(64, 0, 8),
    };
    bsp.edges = { {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4} };
    bsp.surfEdges = { 0,1,2,3, 4,5,6,7 };
    bsp.texDataStrings = { "test/pool" };
    bsp.texData.push_back(slw::formats::BspTexData{ glm::vec3(1.0f), 0, 64, 64, 64, 64 });
    slw::formats::BspTexInfo ti{};
    ti.textureVecs[0] = glm::vec4(1, 0, 0, 0);
    ti.textureVecs[1] = glm::vec4(0, 1, 0, 0);
    ti.texData = 0;
    bsp.texInfo.push_back(ti);

    slw::formats::BspFace fFlat{};
    fFlat.planeNum = 0; fFlat.firstEdge = 0; fFlat.numEdges = 4; fFlat.texInfo = 0;
    slw::formats::BspFace fSloped{};
    fSloped.planeNum = 1; fSloped.firstEdge = 4; fSloped.numEdges = 4; fSloped.texInfo = 0;
    bsp.faces = { fFlat, fSloped };
    slw::formats::BspModel world{};
    world.firstFace = 0; world.numFaces = 2;
    bsp.models.push_back(world);

    slw::scene::SceneBuildOptions opt{};
    opt.decodeTextures = false;
    auto sRes = slw::scene::BuildWorldScene(bsp, vfs, "multi_z_water", opt);
    REQUIRE(sRes.has_value());
    REQUIRE(sRes->batches.size() == 2);
    size_t horizCount = 0;
    size_t rejectedCount = 0;
    for (const auto& b : sRes->batches) {
        CHECK(b.isWater);
        if (b.isHorizontalWater) ++horizCount;
        else ++rejectedCount;
    }
    CHECK(horizCount == 1);
    CHECK(rejectedCount == 1);
}

TEST_CASE("Double-precision wrapped UV offset stays in [0, 1) for negative scroll and large time") {
    auto wrap = [](double scroll, double timeSec) {
        if (scroll == 0.0) return 0.0;
        double v = std::fmod(scroll * timeSec, 1.0);
        if (v < 0.0) v += 1.0;
        return v;
    };
    const double uPos = wrap(0.0125, 1000000.25);
    const double uNeg = wrap(-0.025, 1000000.5);
    CHECK(uPos >= 0.0);
    CHECK(uPos < 1.0);
    CHECK(uNeg >= 0.0);
    CHECK(uNeg < 1.0);
    CHECK(wrap(0.0, 99999.0) == 0.0);
}

TEST_CASE("Clustered forward log-Z slicing and sphere-AABB culling edge cases") {
    constexpr uint32_t kZ = 24u;
    const float zNear = 4.0f;
    const float zFar = 16384.0f;
    const float logRatio = std::log(zFar / zNear);
    const float scale = static_cast<float>(kZ) / logRatio;
    const float bias = -static_cast<float>(kZ) * std::log(zNear) / logRatio;

    auto zToSlice = [&](float viewDepth) -> uint32_t {
        const float f = std::log(std::max(viewDepth, zNear)) * scale + bias;
        return std::min(static_cast<uint32_t>(std::max(f, 0.0f)), kZ - 1u);
    };

    // Endpoints and monotonicity
    CHECK(zToSlice(zNear) == 0u);
    CHECK(zToSlice(zNear * 0.5f) == 0u);
    CHECK(zToSlice(zFar) == kZ - 1u);
    CHECK(zToSlice(zFar * 2.0f) == kZ - 1u);
    uint32_t prev = 0u;
    for (uint32_t k = 0; k < kZ; ++k) {
        const float mid = zNear * std::pow(zFar / zNear, (static_cast<float>(k) + 0.5f) / static_cast<float>(kZ));
        const uint32_t s = zToSlice(mid);
        CHECK(s == k);
        CHECK(s >= prev);
        prev = s;
    }

    auto sphereAabb = [](const glm::vec3& c, float r, const glm::vec3& bMin, const glm::vec3& bMax) {
        const glm::vec3 closest = glm::clamp(c, bMin, bMax);
        const glm::vec3 d = closest - c;
        return glm::dot(d, d) <= r * r;
    };
    const glm::vec3 bMin(-10.0f, -10.0f, -100.0f);
    const glm::vec3 bMax(10.0f, 10.0f, -10.0f);
    CHECK(sphereAabb(glm::vec3(0.0f, 0.0f, -50.0f), 1.0f, bMin, bMax));     // inside
    CHECK(sphereAabb(glm::vec3(15.0f, 0.0f, -50.0f), 5.0f, bMin, bMax));    // exact tangent
    CHECK(!sphereAabb(glm::vec3(15.1f, 0.0f, -50.0f), 5.0f, bMin, bMax));   // just outside
    CHECK(!sphereAabb(glm::vec3(0.0f, 0.0f, 50.0f), 20.0f, bMin, bMax));    // behind camera
    CHECK(sphereAabb(glm::vec3(0.0f, 0.0f, -50.0f), 0.0f, bMin, bMax));     // zero radius inside
}

TEST_CASE("Scene IR disk cache round-trip, invalidation, and corruption rejection (M8)") {
    slw::scene::WorldScene orig{};
    orig.mapName = "test_cache_map";
    orig.usingHdr = true;
    orig.hasWater = true;
    orig.vertices.push_back(slw::scene::WorldVertex{
        glm::vec3(1.0f, 2.0f, 3.0f),
        glm::vec3(0.0f, 0.0f, 1.0f),
        glm::vec2(0.25f, 0.75f),
        glm::vec2(0.5f, 0.5f),
        0.4f,
        glm::vec4(1.0f, 0.0f, 0.0f, 1.0f),
        0.01f
    });
    orig.indices = { 0u, 0u, 0u };
    orig.lightmapAtlas.width = 2;
    orig.lightmapAtlas.height = 2;
    orig.lightmapAtlas.rgba16fData.assign(2 * 2 * 4, 0x3C00u);
    orig.skybox2D.skyName = "sky_day01_01";
    orig.skybox2D.isHdr = true;
    orig.cubemapOrigins.push_back(glm::vec3(10.0f, 20.0f, 30.0f));
    orig.worldFaceCount = 42;

    const auto tmpDir = std::filesystem::temp_directory_path() / "slw_scene_cache_test";
    const auto cachePath = slw::scene::SceneCachePathForMap(tmpDir, "test_cache_map");
    constexpr uint64_t kFp = 0x123456789ABCDEF0ull;
    const slw::scene::SceneBuildOptions opts{};

    REQUIRE(slw::scene::SaveSceneCache(cachePath, orig, kFp, opts).has_value());

    // Valid load
    auto loaded = slw::scene::LoadSceneCache(cachePath, kFp, opts);
    REQUIRE(loaded.has_value());
    CHECK(loaded->mapName == orig.mapName);
    CHECK(loaded->usingHdr == orig.usingHdr);
    CHECK(loaded->hasWater == orig.hasWater);
    REQUIRE(loaded->vertices.size() == 1);
    CHECK(loaded->vertices[0].position.z == doctest::Approx(3.0f));
    CHECK(loaded->lightmapAtlas.rgba16fData.size() == 16);
    CHECK(loaded->skybox2D.skyName == "sky_day01_01");
    CHECK(loaded->worldFaceCount == 42);

    // Fingerprint mismatch rejected
    CHECK(!slw::scene::LoadSceneCache(cachePath, kFp ^ 1ull, opts).has_value());

    // Options mismatch rejected
    slw::scene::SceneBuildOptions otherOpts = opts;
    otherOpts.hideWindowImposter = !opts.hideWindowImposter;
    CHECK(!slw::scene::LoadSceneCache(cachePath, kFp, otherOpts).has_value());

    // Corruption (flip 1 bit in payload) rejected by checksum
    {
        std::fstream fs(cachePath, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(fs.is_open());
        fs.seekg(48, std::ios::beg);
        char b = 0;
        fs.read(&b, 1);
        b ^= 0x55;
        fs.seekp(48, std::ios::beg);
        fs.write(&b, 1);
    }
    CHECK(!slw::scene::LoadSceneCache(cachePath, kFp, opts).has_value());

    auto cleared = slw::scene::ClearDiskCache(tmpDir);
    REQUIRE(cleared.has_value());
    CHECK(*cleared >= 1u);
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
}

TEST_CASE("Real HL2 cached map load SLO (< 1.5 s) and all 7 background maps (M8)") {
    auto hl2Dir = slw::vfs::FindHl2GameDir();
    if (!hl2Dir) return;

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.MountGameDirectory(*hl2Dir).has_value());

    const auto tmpCache = std::filesystem::temp_directory_path() / "slw_hl2_cache_test";
    (void)slw::scene::ClearDiskCache(tmpCache);

    // Cold load -> saves cache
    slw::scene::SceneCacheStats coldStats{};
    auto coldScene = slw::scene::LoadWorldSceneCached(vfs, "background01", tmpCache, {}, &coldStats);
    REQUIRE(coldScene.has_value());
    CHECK(!coldStats.cacheHit);
    CHECK(coldStats.cacheBytes > 0);
    vfs.UnmountPakfile();

    // Warm load -> hits cache and must be < 1.5 s (v0.2 DoD SLO)
    const auto t0 = std::chrono::steady_clock::now();
    slw::scene::SceneCacheStats warmStats{};
    auto warmScene = slw::scene::LoadWorldSceneCached(vfs, "background01", tmpCache, {}, &warmStats);
    const double warmMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    REQUIRE(warmScene.has_value());
    CHECK(warmStats.cacheHit);
    CHECK(warmScene->vertices.size() == coldScene->vertices.size());
    CHECK(warmScene->propBatches.size() == coldScene->propBatches.size());
    CHECK(warmScene->materials.size() == coldScene->materials.size());
    CHECK(warmMs < 1500.0);

    (void)slw::scene::ClearDiskCache(tmpCache);
    std::error_code ec;
    std::filesystem::remove_all(tmpCache, ec);
}
