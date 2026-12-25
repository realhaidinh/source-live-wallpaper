#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/core/math.hpp"
#include "slw/core/pause_state.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/vfs/vfs.hpp"

#include <atomic>
#include <cmath>
#include <vector>

TEST_CASE("Error and Result<T>") {
    slw::Result<int> ok = 42;
    REQUIRE(ok.has_value());
    CHECK(*ok == 42);

    slw::Result<int> err = slw::MakeError(slw::ErrorCode::OutOfBounds, "offset {} > {}", 128, 64);
    REQUIRE(!err.has_value());
    CHECK(err.error().code == slw::ErrorCode::OutOfBounds);
    CHECK(err.error().message == "offset 128 > 64");
    CHECK(slw::ErrorCodeName(slw::ErrorCode::DeviceLost) == "DeviceLost");
    CHECK(slw::ErrorCodeName(slw::ErrorCode::SurfaceLost) == "SurfaceLost");
}

TEST_CASE("PauseState overlapping reasons bitmask") {
    slw::PauseState ps;
    CHECK(!ps.IsPaused());
    CHECK(slw::FormatPauseReasons(ps.Reasons()) == "none");

    // Overlapping lock + battery
    CHECK(ps.SetReason(slw::PauseReason::SessionLocked, true));   // running -> paused
    CHECK(ps.IsPaused());
    CHECK(!ps.SetReason(slw::PauseReason::OnBattery, true));      // already paused
    CHECK(ps.HasReason(slw::PauseReason::SessionLocked));
    CHECK(ps.HasReason(slw::PauseReason::OnBattery));
    CHECK(!ps.HasReason(slw::PauseReason::None));
    CHECK(slw::FormatPauseReasons(ps.Reasons()) == "locked|battery");

    // Clearing one reason keeps paused while another remains active
    CHECK(!ps.SetReason(slw::PauseReason::OnBattery, false));
    CHECK(ps.IsPaused());
    CHECK(slw::FormatPauseReasons(ps.Reasons()) == "locked");

    // Session inactive (user switch)
    CHECK(!ps.SetReason(slw::PauseReason::SessionInactive, true));
    CHECK(slw::FormatPauseReasons(ps.Reasons()) == "locked|session-inactive");
    CHECK(!ps.SetReason(slw::PauseReason::SessionInactive, false));

    // Clearing final reason resumes
    CHECK(ps.SetReason(slw::PauseReason::SessionLocked, false));
    CHECK(!ps.IsPaused());

    // Manual toggle
    CHECK(ps.ToggleReason(slw::PauseReason::Manual));
    CHECK(ps.IsPaused());
    CHECK(ps.ToggleReason(slw::PauseReason::Manual));
    CHECK(!ps.IsPaused());
}

TEST_CASE("TOML Config parsing") {
    constexpr std::string_view kValid = R"(
        game_dir = "E:/SteamLibrary/steamapps/common/Half-Life 2/hl2"
        map = "background01"
        fps_cap = 60
        exposure = 1.25
        pause_on_battery = false

        [camera_override]
        origin = [-2856.0, -1656.0, 64.0]
        angles = [5.0, 90.0, 0.0]
        fov = 75.0
    )";

    auto cfg = slw::ParseConfig(kValid);
    REQUIRE(cfg.has_value());
    CHECK(cfg->map == "background01");
    CHECK(cfg->fpsCap == 60);
    CHECK(cfg->exposure == doctest::Approx(1.25f));
    CHECK(cfg->pauseOnBattery == false);
    REQUIRE(cfg->cameraOverride.has_value());
    CHECK(cfg->cameraOverride->origin.x == doctest::Approx(-2856.0f));
    CHECK(cfg->cameraOverride->angles.y == doctest::Approx(90.0f));
    CHECK(cfg->cameraOverride->fov == doctest::Approx(75.0f));

    auto badFps = slw::ParseConfig("fps_cap = 144");
    CHECK(!badFps.has_value());
    CHECK(badFps.error().code == slw::ErrorCode::ConfigError);
}

TEST_CASE("Source coordinate system and 4:3 Hor+ FOV conversion") {
    // Identity QAngle (0, 0, 0) -> +X forward, +Y left, +Z up
    auto id = slw::math::QAngleToBasis({ 0.0f, 0.0f, 0.0f });
    CHECK(id.forward.x == doctest::Approx(1.0f));
    CHECK(id.left.y == doctest::Approx(1.0f));
    CHECK(id.up.z == doctest::Approx(1.0f));

    // Positive pitch (+90 deg) looks straight DOWN (-Z)
    auto pitchDown = slw::math::QAngleToBasis({ 90.0f, 0.0f, 0.0f });
    CHECK(pitchDown.forward.z == doctest::Approx(-1.0f));

    // Positive yaw (+90 deg) turns left (+Y)
    auto yawLeft = slw::math::QAngleToBasis({ 0.0f, 90.0f, 0.0f });
    CHECK(yawLeft.forward.y == doctest::Approx(1.0f));

    // 75 deg at 4:3 -> ~91.31 deg horizontal at 16:9
    const float hFov169 = slw::math::SourceFov43ToHorizontalDeg(75.0f, 16.0f / 9.0f);
    CHECK(hFov169 == doctest::Approx(91.31f).epsilon(0.001));
}

TEST_CASE("VFS path normalization rejects traversal and absolute paths") {
    auto ok = slw::vfs::NormalizeVirtualPath(R"(Materials\Brick\Wall01.VMT)");
    REQUIRE(ok.has_value());
    CHECK(*ok == "materials/brick/wall01.vmt");

    CHECK(!slw::vfs::NormalizeVirtualPath("/etc/passwd").has_value());
    CHECK(!slw::vfs::NormalizeVirtualPath("C:/Windows/win.ini").has_value());
    CHECK(!slw::vfs::NormalizeVirtualPath("materials/../../secret.txt").has_value());
}

TEST_CASE("BSP header bounds check") {
    std::vector<std::byte> tooSmall(16);
    auto r = slw::formats::InspectBspHeader(tooSmall);
    CHECK(!r.has_value());
    CHECK(r.error().code == slw::ErrorCode::OutOfBounds);
}

TEST_CASE("ThreadPool stress test (TSan target)") {
    slw::ThreadPool pool(4);
    REQUIRE(pool.WorkerCount() == 4);

    constexpr uint32_t kItems = 20'000;
    std::vector<uint32_t> values(kItems, 0u);

    pool.ParallelFor(kItems, 64, slw::JobPriority::High, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            values[i] = i * 3u + 1u;
        }
    });

    for (uint32_t i = 0; i < kItems; ++i) {
        REQUIRE(values[i] == i * 3u + 1u);
    }

    // Mix High and Background submissions simultaneously
    std::atomic<uint32_t> bgSum{ 0 };
    std::atomic<uint32_t> hiSum{ 0 };
    slw::JobCounter bgCounter;
    slw::JobCounter hiCounter;
    constexpr uint32_t kJobs = 500;
    bgCounter.Increment(kJobs);
    hiCounter.Increment(kJobs);

    for (uint32_t i = 0; i < kJobs; ++i) {
        pool.Submit(slw::Job{
            [](void* p) { static_cast<std::atomic<uint32_t>*>(p)->fetch_add(1, std::memory_order_relaxed); },
            &bgSum,
            &bgCounter,
        }, slw::JobPriority::Background);

        pool.Submit(slw::Job{
            [](void* p) { static_cast<std::atomic<uint32_t>*>(p)->fetch_add(1, std::memory_order_relaxed); },
            &hiSum,
            &hiCounter,
        }, slw::JobPriority::High);
    }

    pool.Wait(hiCounter, slw::JobPriority::High);
    pool.Wait(bgCounter, slw::JobPriority::Background);
    CHECK(hiSum.load() == kJobs);
    CHECK(bgSum.load() == kJobs);
}

TEST_CASE("Config serialization and atomic SaveConfigFile round-trip (M8)") {
    slw::Config orig{};
    orig.gameDir = std::filesystem::path("E:/SteamLibrary/steamapps/common/Half-Life 2/hl2");
    orig.map = "background02";
    orig.fpsCap = 60;
    orig.exposure = 1.35f;
    orig.pauseOnBattery = false;
    orig.monitor = "\\\\.\\DISPLAY2";
    orig.enableDiskCache = false;
    orig.cacheDir = std::filesystem::path("C:/slw_cache");
    orig.cameraOverride = slw::CameraOverride{
        glm::vec3(10.5f, -20.25f, 300.0f),
        glm::vec3(5.0f, 180.0f, 0.0f),
        90.0f
    };

    const std::string tomlText = slw::SerializeConfig(orig);
    auto parsed = slw::ParseConfig(tomlText);
    REQUIRE(parsed.has_value());
    CHECK(parsed->gameDir == orig.gameDir);
    CHECK(parsed->map == orig.map);
    CHECK(parsed->fpsCap == orig.fpsCap);
    CHECK(parsed->exposure == doctest::Approx(orig.exposure));
    CHECK(parsed->pauseOnBattery == orig.pauseOnBattery);
    CHECK(parsed->monitor == orig.monitor);
    CHECK(parsed->enableDiskCache == orig.enableDiskCache);
    CHECK(parsed->cacheDir == orig.cacheDir);
    REQUIRE(parsed->cameraOverride.has_value());
    CHECK(parsed->cameraOverride->origin.x == doctest::Approx(orig.cameraOverride->origin.x));
    CHECK(parsed->cameraOverride->angles.y == doctest::Approx(orig.cameraOverride->angles.y));
    CHECK(parsed->cameraOverride->fov == doctest::Approx(orig.cameraOverride->fov));

    const auto tmpFile = std::filesystem::temp_directory_path() / "slw_test_config_roundtrip.toml";
    auto saveRes = slw::SaveConfigFile(tmpFile, orig);
    REQUIRE(saveRes.has_value());
    auto loaded = slw::LoadConfigFile(tmpFile);
    REQUIRE(loaded.has_value());
    CHECK(loaded->map == "background02");
    CHECK(loaded->monitor == "\\\\.\\DISPLAY2");
    CHECK(loaded->enableDiskCache == false);
    std::error_code ec;
    std::filesystem::remove(tmpFile, ec);
}
