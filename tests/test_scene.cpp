#include <doctest/doctest.h>

#include "slw/core/math.hpp"
#include "slw/scene/lightmap_atlas.hpp"
#include "slw/scene/scene_builder.hpp"
#include "slw/scene/scene_ir.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <chrono>
#include <cmath>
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

        size_t sky3DBatchCount = 0;
        for (const auto& b : res->batches) {
            if (b.is3DSkybox) ++sky3DBatchCount;
        }
        CHECK(sky3DBatchCount > 0);
    }

    // 3. background02 (91 displacements + WorldVertexTransition + 3D skybox)
    {
        auto res = slw::scene::LoadWorldSceneFromVfs(vfs, "background02");
        REQUIRE(res.has_value());
        CHECK(res->displacementCount == 91);
        CHECK(res->skybox3D.has_value());
        CHECK(res->skybox2D.IsComplete());
    }

    vfs.UnmountPakfile();
}
