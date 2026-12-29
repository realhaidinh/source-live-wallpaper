#include <doctest/doctest.h>

#include "slw/core/binary_reader.hpp"
#include "slw/core/config.hpp"
#include "slw/core/error.hpp"
#include "slw/core/hash.hpp"
#include "slw/core/math.hpp"
#include "slw/core/pause_state.hpp"
#include "slw/core/string_util.hpp"
#include "slw/core/thread_pool.hpp"
#include "slw/formats/bsp.hpp"
#include "slw/vfs/vfs.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

TEST_CASE("Error and Result<T>") {
    slw::Result<int> ok = 42;
    REQUIRE(ok.has_value());
    CHECK(*ok == 42);

    slw::Result<int> err = slw::make_error(slw::ErrorCode::OutOfBounds, "offset {} > {}", 128, 64);
    REQUIRE(!err.has_value());
    CHECK(err.error().code == slw::ErrorCode::OutOfBounds);
    CHECK(err.error().message == "offset 128 > 64");
    CHECK(slw::error_code_name(slw::ErrorCode::DeviceLost) == "DeviceLost");
    CHECK(slw::error_code_name(slw::ErrorCode::SurfaceLost) == "SurfaceLost");
}

TEST_CASE("PauseState overlapping reasons bitmask") {
    slw::PauseState ps;
    CHECK(!ps.is_paused());
    CHECK(slw::format_pause_reasons(ps.reasons()) == "none");

    // Overlapping lock + battery
    CHECK(ps.set_reason(slw::PauseReason::SessionLocked, true)); // running -> paused
    CHECK(ps.is_paused());
    CHECK(!ps.set_reason(slw::PauseReason::OnBattery, true)); // already paused
    CHECK(ps.has_reason(slw::PauseReason::SessionLocked));
    CHECK(ps.has_reason(slw::PauseReason::OnBattery));
    CHECK(!ps.has_reason(slw::PauseReason::None));
    CHECK(slw::format_pause_reasons(ps.reasons()) == "locked|battery");

    // Clearing one reason keeps paused while another remains active
    CHECK(!ps.set_reason(slw::PauseReason::OnBattery, false));
    CHECK(ps.is_paused());
    CHECK(slw::format_pause_reasons(ps.reasons()) == "locked");

    // Session inactive (user switch)
    CHECK(!ps.set_reason(slw::PauseReason::SessionInactive, true));
    CHECK(slw::format_pause_reasons(ps.reasons()) == "locked|session-inactive");
    CHECK(!ps.set_reason(slw::PauseReason::SessionInactive, false));

    // Clearing final reason resumes
    CHECK(ps.set_reason(slw::PauseReason::SessionLocked, false));
    CHECK(!ps.is_paused());

    // Manual toggle
    CHECK(ps.toggle_reason(slw::PauseReason::Manual));
    CHECK(ps.is_paused());
    CHECK(ps.toggle_reason(slw::PauseReason::Manual));
    CHECK(!ps.is_paused());
}

TEST_CASE("TOML Config parsing") {
    constexpr std::string_view k_valid = R"(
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

    auto cfg = slw::parse_config(k_valid);
    REQUIRE(cfg.has_value());
    CHECK(cfg->map == "background01");
    CHECK(cfg->fps_cap == 60);
    CHECK(cfg->exposure == doctest::Approx(1.25f));
    CHECK(cfg->pause_on_battery == false);
    REQUIRE(cfg->camera_override.has_value());
    CHECK(cfg->camera_override->origin.x == doctest::Approx(-2856.0f));
    CHECK(cfg->camera_override->angles.y == doctest::Approx(90.0f));
    CHECK(cfg->camera_override->fov == doctest::Approx(75.0f));

    auto bad_fps = slw::parse_config("fps_cap = 144");
    CHECK(!bad_fps.has_value());
    CHECK(bad_fps.error().code == slw::ErrorCode::ConfigError);

    auto uncapped_fps = slw::parse_config("fps_cap = 0");
    REQUIRE(uncapped_fps.has_value());
    CHECK(uncapped_fps->fps_cap == 0u);
    auto reparsed_uncapped = slw::parse_config(slw::serialize_config(*uncapped_fps));
    REQUIRE(reparsed_uncapped.has_value());
    CHECK(reparsed_uncapped->fps_cap == 0u);
}

TEST_CASE("Source coordinate system and 4:3 Hor+ FOV conversion") {
    // Identity QAngle (0, 0, 0) -> +X forward, +Y left, +Z up
    auto id = slw::math::qangle_to_basis({ 0.0f, 0.0f, 0.0f });
    CHECK(id.forward.x == doctest::Approx(1.0f));
    CHECK(id.left.y == doctest::Approx(1.0f));
    CHECK(id.up.z == doctest::Approx(1.0f));

    // Positive pitch (+90 deg) looks straight DOWN (-Z)
    auto pitch_down = slw::math::qangle_to_basis({ 90.0f, 0.0f, 0.0f });
    CHECK(pitch_down.forward.z == doctest::Approx(-1.0f));

    // Positive yaw (+90 deg) turns left (+Y)
    auto yaw_left = slw::math::qangle_to_basis({ 0.0f, 90.0f, 0.0f });
    CHECK(yaw_left.forward.y == doctest::Approx(1.0f));

    // 75 deg at 4:3 -> ~91.31 deg horizontal at 16:9
    const float h_fov_169 = slw::math::source_fov43_to_horizontal_deg(75.0f, 16.0f / 9.0f);
    CHECK(h_fov_169 == doctest::Approx(91.31f).epsilon(0.001));
}

TEST_CASE("VFS path normalization rejects traversal and absolute paths") {
    auto ok = slw::vfs::normalize_virtual_path(R"(Materials\Brick\Wall01.VMT)");
    REQUIRE(ok.has_value());
    CHECK(*ok == "materials/brick/wall01.vmt");

    CHECK(!slw::vfs::normalize_virtual_path("/etc/passwd").has_value());
    CHECK(!slw::vfs::normalize_virtual_path("C:/Windows/win.ini").has_value());
    CHECK(!slw::vfs::normalize_virtual_path("materials/../../secret.txt").has_value());
}

TEST_CASE("BSP header bounds check") {
    std::vector<std::byte> too_small(16);
    auto r = slw::formats::inspect_bsp_header(too_small);
    CHECK(!r.has_value());
    CHECK(r.error().code == slw::ErrorCode::OutOfBounds);
}

TEST_CASE("ThreadPool stress test (TSan target)") {
    slw::ThreadPool pool(4);
    REQUIRE(pool.worker_count() == 4);

    constexpr uint32_t k_items = 20'000;
    std::vector<uint32_t> values(k_items, 0u);

    pool.parallel_for(k_items, 64, slw::JobPriority::High, [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            values[i] = i * 3u + 1u;
        }
    });

    for (uint32_t i = 0; i < k_items; ++i) {
        REQUIRE(values[i] == i * 3u + 1u);
    }

    // Mix High and Background submissions simultaneously
    std::atomic<uint32_t> bg_sum{ 0 };
    std::atomic<uint32_t> hi_sum{ 0 };
    slw::JobCounter bg_counter;
    slw::JobCounter hi_counter;
    constexpr uint32_t k_jobs = 500;
    bg_counter.increment(k_jobs);
    hi_counter.increment(k_jobs);

    for (uint32_t i = 0; i < k_jobs; ++i) {
        pool.submit(
            slw::Job{
                [](void* p) { static_cast<std::atomic<uint32_t>*>(p)->fetch_add(1, std::memory_order_relaxed); },
                &bg_sum,
                &bg_counter,
            },
            slw::JobPriority::Background);

        pool.submit(
            slw::Job{
                [](void* p) { static_cast<std::atomic<uint32_t>*>(p)->fetch_add(1, std::memory_order_relaxed); },
                &hi_sum,
                &hi_counter,
            },
            slw::JobPriority::High);
    }

    pool.wait(hi_counter, slw::JobPriority::High);
    pool.wait(bg_counter, slw::JobPriority::Background);
    CHECK(hi_sum.load() == k_jobs);
    CHECK(bg_sum.load() == k_jobs);
}

TEST_CASE("ThreadPool stack JobCounter lifetime stress test") {
    slw::ThreadPool pool(4);
    std::atomic<uint64_t> total{ 0 };

    // Repeatedly allocate JobCounter on a nested stack frame and immediately clobber that stack
    // region after wait() / parallel_for() returns. Triggers the decrement/notify UAF reliably
    // if JobCounter::decrement() notifies or unlocks after the waiter observes completion.
    auto run_nested_high = [&](uint32_t chunks) {
        pool.parallel_for(chunks, 1u, slw::JobPriority::High, [&](uint32_t begin, uint32_t end) {
            total.fetch_add(end - begin, std::memory_order_relaxed);
        });
    };
    auto clobber_stack = [](uint64_t seed) {
        volatile uint64_t buf[64];
        for (size_t i = 0; i < 64; ++i) {
            buf[i] = seed ^ 0x8000000200000000ULL;
        }
        return buf[seed & 63u];
    };

    constexpr uint32_t k_iters = 5'000;
    uint64_t sink = 0;
    for (uint32_t i = 0; i < k_iters; ++i) {
        run_nested_high(4u);
        sink += clobber_stack(i);
    }
    CHECK(total.load() == static_cast<uint64_t>(k_iters) * 4u);
    CHECK(sink != 0u);
}

TEST_CASE("Config serialization and atomic SaveConfigFile round-trip (M8)") {
    slw::Config orig{};
    orig.game_dir = std::filesystem::path("E:/SteamLibrary/steamapps/common/Half-Life 2/hl2");
    orig.map = "background02";
    orig.fps_cap = 60;
    orig.exposure = 1.35f;
    orig.pause_when_occluded = false;
    orig.pause_on_battery = false;
    orig.monitor = "\\\\.\\DISPLAY2";
    orig.enable_disk_cache = false;
    orig.cache_dir = std::filesystem::path("C:/slw_cache");
    orig.camera_override =
        slw::CameraOverride{ glm::vec3(10.5f, -20.25f, 300.0f), glm::vec3(5.0f, 180.0f, 0.0f), 90.0f };

    const std::string toml_text = slw::serialize_config(orig);
    auto parsed = slw::parse_config(toml_text);
    REQUIRE(parsed.has_value());
    CHECK(parsed->game_dir == orig.game_dir);
    CHECK(parsed->map == orig.map);
    CHECK(parsed->fps_cap == orig.fps_cap);
    CHECK(parsed->exposure == doctest::Approx(orig.exposure));
    CHECK(parsed->pause_when_occluded == orig.pause_when_occluded);
    CHECK(parsed->pause_on_battery == orig.pause_on_battery);
    CHECK(parsed->monitor == orig.monitor);
    CHECK(parsed->enable_disk_cache == orig.enable_disk_cache);
    CHECK(parsed->cache_dir == orig.cache_dir);
    REQUIRE(parsed->camera_override.has_value());
    CHECK(parsed->camera_override->origin.x == doctest::Approx(orig.camera_override->origin.x));
    CHECK(parsed->camera_override->angles.y == doctest::Approx(orig.camera_override->angles.y));
    CHECK(parsed->camera_override->fov == doctest::Approx(orig.camera_override->fov));

    const auto tmp_file = std::filesystem::temp_directory_path() / "slw_test_config_roundtrip.toml";
    auto save_res = slw::save_config_file(tmp_file, orig);
    REQUIRE(save_res.has_value());
    auto loaded = slw::load_config_file(tmp_file);
    REQUIRE(loaded.has_value());
    CHECK(loaded->map == "background02");
    CHECK(loaded->monitor == "\\\\.\\DISPLAY2");
    CHECK(loaded->enable_disk_cache == false);
    CHECK(loaded->pause_when_occluded == false);
    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);

    // Default and invalid type checks for pause_when_occluded
    auto default_pwo = slw::parse_config(R"(map = "background01")");
    REQUIRE(default_pwo.has_value());
    CHECK(default_pwo->pause_when_occluded == true);

    auto bad_pwo_str = slw::parse_config(R"(pause_when_occluded = "no")");
    CHECK(!bad_pwo_str.has_value());
    if (!bad_pwo_str.has_value()) CHECK(bad_pwo_str.error().code == slw::ErrorCode::ConfigError);

    auto bad_pwo_int = slw::parse_config("pause_when_occluded = 0\n");
    CHECK(!bad_pwo_int.has_value());
    if (!bad_pwo_int.has_value()) CHECK(bad_pwo_int.error().code == slw::ErrorCode::ConfigError);
}

TEST_CASE("GraphicsConfig WaterDetail::RayTraced and rt_material_reflections round-trip") {
    slw::Config cfg{};
    cfg.graphics.water_detail = slw::WaterDetail::RayTraced;
    cfg.graphics.water_reflection_quality = slw::WaterReflectionQuality::Medium;
    cfg.graphics.rt_material_reflections = true;
    CHECK(slw::is_valid_graphics_config(cfg.graphics));
    CHECK(slw::detect_graphics_preset(cfg.graphics) == slw::QualityPreset::Custom);

    const std::string toml = slw::serialize_config(cfg);
    auto parsed = slw::parse_config(toml);
    REQUIRE(parsed.has_value());
    CHECK(parsed->graphics.water_detail == slw::WaterDetail::RayTraced);
    CHECK(parsed->graphics.water_reflection_quality == slw::WaterReflectionQuality::Medium);
    CHECK(parsed->graphics.rt_material_reflections == true);

    // Presets keep RT reflections off by default
    for (auto p : { slw::QualityPreset::Low, slw::QualityPreset::Medium, slw::QualityPreset::High }) {
        const auto g = slw::graphics_preset_config(p);
        CHECK(g.water_detail != slw::WaterDetail::RayTraced);
        CHECK(g.rt_material_reflections == false);
    }

    // Out-of-range WaterDetail rejected (Review Focus #4)
    slw::GraphicsConfig invalid{};
    invalid.water_detail = static_cast<slw::WaterDetail>(4);
    CHECK(!slw::is_valid_graphics_config(invalid));
}

TEST_CASE("slw::util binary_reader bounds checks and writer/reader round-trip") {
    constexpr size_t k_max = std::numeric_limits<size_t>::max();
    CHECK(slw::util::has_range(16, 4, 12));
    CHECK(!slw::util::has_range(16, 17, 0));
    CHECK(!slw::util::has_range(16, 4, k_max));
    CHECK(slw::util::has_array_range(16, 8, 0, 0));
    CHECK(!slw::util::has_array_range(16, 8, 1, 0));
    CHECK(!slw::util::has_array_range(16, 0, k_max, 2));
    CHECK(slw::util::has_array_range(16, 0, 4, 4));

    const std::byte raw[] = {
        std::byte{ 0x34 }, std::byte{ 0x12 }, std::byte{ 0x78 }, std::byte{ 0x56 },
        std::byte{ 'h' },  std::byte{ 'i' },  std::byte{ 0x00 }, std::byte{ 'x' },
    };
    const std::span<const std::byte> raw_span(raw);
    CHECK(slw::util::read_u16_le(raw_span, 0) == 0x1234u);
    CHECK(slw::util::read_u32_le(raw_span, 0) == 0x56781234u);
    CHECK(slw::util::read_le<uint16_t>(raw_span, 2) == 0x5678u);
    size_t ofs = 0;
    uint32_t word = 0;
    REQUIRE(slw::util::read_le_checked(raw_span, ofs, word));
    CHECK(word == 0x56781234u);
    CHECK(ofs == 4);
    uint64_t too_wide = 0;
    CHECK(!slw::util::read_le_checked(raw_span, ofs, too_wide));
    CHECK(ofs == 4); // offset unchanged on failure
    CHECK(slw::util::read_cstr_bounded(raw_span, 4, 8) == "hi");
    CHECK(slw::util::read_cstr_bounded(raw_span, 4, 1) == "h");
    CHECK(slw::util::read_cstr_bounded(raw_span, 99, 8).empty());

    slw::util::BinaryWriter writer(32);
    writer.write_pod<uint32_t>(0xDEADBEEFu);
    writer.write_bool(true);
    writer.write_string("slw");
    writer.write_pod_vector<int32_t>({ -1, 0, 7 });
    writer.write_optional_pod<float>(std::nullopt);
    writer.write_optional_pod<float>(2.5f);
    const auto buf = writer.take_bytes();

    slw::util::BinaryReader reader(buf);
    uint32_t magic = 0;
    bool flag = false;
    std::string label;
    std::vector<int32_t> nums;
    std::optional<float> opt_empty;
    std::optional<float> opt_val;
    REQUIRE(reader.read_pod(magic));
    REQUIRE(reader.read_bool(flag));
    REQUIRE(reader.read_string(label));
    REQUIRE(reader.read_pod_vector(nums));
    REQUIRE(reader.read_optional_pod(opt_empty));
    REQUIRE(reader.read_optional_pod(opt_val));
    CHECK(magic == 0xDEADBEEFu);
    CHECK(flag);
    CHECK(label == "slw");
    REQUIRE(nums.size() == 3);
    CHECK(nums[0] == -1);
    CHECK(nums[2] == 7);
    CHECK(!opt_empty.has_value());
    REQUIRE(opt_val.has_value());
    CHECK(*opt_val == doctest::Approx(2.5f));
    CHECK(reader.at_end());
    CHECK(reader.remaining() == 0);

    // Reject invalid bool byte and exceeded caps
    const std::byte bad_bool[] = { std::byte{ 2 } };
    slw::util::BinaryReader bad_bool_reader(bad_bool);
    CHECK(!bad_bool_reader.read_bool(flag));

    slw::util::BinaryWriter cap_writer;
    cap_writer.write_string("abcdef");
    cap_writer.write_pod_vector<uint16_t>({ 1, 2, 3 });
    const auto cap_buf = cap_writer.take_bytes();
    slw::util::BinaryReader cap_reader(cap_buf);
    CHECK(!cap_reader.read_string(label, 4));
    CHECK(cap_reader.position() == 0);
    REQUIRE(cap_reader.read_string(label, 6));
    std::vector<uint16_t> shorts;
    CHECK(!cap_reader.read_pod_vector(shorts, 2));
}

TEST_CASE("slw::util string_util parsing and path normalization") {
    CHECK(slw::util::to_lower_ascii("AbC_123") == "abc_123");
    CHECK(slw::util::equals_ignore_case("Maps/BG", "maps/bg"));
    CHECK(!slw::util::equals_ignore_case("abc", "ab"));
    CHECK(slw::util::starts_with_ignore_case("Maps/foo.bsp", "maps/"));
    CHECK(slw::util::ends_with_ignore_case("foo.BSP", ".bsp"));
    CHECK(slw::util::trim_ascii(" \t\r\nhi \n") == "hi");
    CHECK(slw::util::is_all_digits("0123456789"));
    CHECK(!slw::util::is_all_digits(""));
    CHECK(!slw::util::is_all_digits("12a3"));

    CHECK(slw::util::parse_int(" -42 ").value() == -42);
    CHECK(!slw::util::parse_int("12x").has_value());
    CHECK(slw::util::parse_uint32("99").value() == 99u);
    CHECK(!slw::util::parse_uint32("-1").has_value());
    CHECK(slw::util::parse_float(" +3.25 ").value() == doctest::Approx(3.25f));
    CHECK(!slw::util::parse_float("nan").has_value());
    CHECK(!slw::util::parse_float("inf").has_value());
    CHECK(!slw::util::parse_float("1.5px").has_value());
    CHECK(!slw::util::parse_float("+").has_value());

    CHECK(slw::util::normalize_map_virtual_path("background01") == "maps/background01.bsp");
    CHECK(slw::util::normalize_map_virtual_path(R"(Maps\BG02.BSP)") == "maps/bg02.bsp");
    CHECK(slw::util::normalize_map_virtual_path("BG02", false) == "maps/BG02.bsp");
    CHECK(slw::util::strip_map_path_to_stem("maps/background01.bsp") == "background01");
    CHECK(slw::util::strip_map_path_to_stem("Maps/Test.BSP") == "Test");
}

TEST_CASE("slw::util hash FNV-1a and TransparentStringHash") {
    const std::span<const std::byte> empty;
    CHECK(slw::util::fnv1a_32(empty) == slw::util::k_fnv1a_32_basis);
    CHECK(slw::util::fnv1a_64(empty) == slw::util::k_fnv1a_64_basis);

    const std::string_view text = "slw_hash";
    const auto text_bytes = std::as_bytes(std::span<const char>(text.data(), text.size()));
    CHECK(slw::util::fnv1a_64(text) == slw::util::fnv1a_64(text_bytes));
    CHECK(slw::util::fnv1a_32_update(slw::util::k_fnv1a_32_basis, 1u) !=
          slw::util::fnv1a_32_update(slw::util::k_fnv1a_32_basis, 2u));
    CHECK(slw::util::fnv1a_64_update_u64(slw::util::k_fnv1a_64_basis, 123ull) !=
          slw::util::fnv1a_64_update_u64(slw::util::k_fnv1a_64_basis, 124ull));

    std::unordered_map<std::string, int, slw::util::TransparentStringHash, std::equal_to<>> map;
    map.emplace("alpha", 1);
    auto it = map.find(std::string_view("alpha"));
    REQUIRE(it != map.end());
    CHECK(it->second == 1);
}

TEST_CASE("slw::math wrap_angle_deg, qangle/quat, transform_aabb, parse_vec3_ascii") {
    CHECK(slw::math::wrap_angle_deg(0.0f) == doctest::Approx(0.0f));
    CHECK(slw::math::wrap_angle_deg(270.0f) == doctest::Approx(-90.0f));
    CHECK(slw::math::wrap_angle_deg(-270.0f) == doctest::Approx(90.0f));
    CHECK(slw::math::wrap_angle_deg(720.0f) == doctest::Approx(0.0f));
    CHECK(slw::math::wrap_angle_deg(540.0f) == doctest::Approx(-180.0f));
    CHECK(slw::math::wrap_angle_deg(-181.0f) == doctest::Approx(179.0f));

    // General QAngle <-> quat round-trip
    const glm::vec3 angles(15.0f, -45.0f, 10.0f);
    const glm::quat q = slw::math::qangle_to_quat(angles);
    const glm::vec3 back = slw::math::quat_to_qangle(q);
    CHECK(back.x == doctest::Approx(angles.x).epsilon(0.01));
    CHECK(back.y == doctest::Approx(angles.y).epsilon(0.01));
    CHECK(back.z == doctest::Approx(angles.z).epsilon(0.01));

    // Gimbal pitch (+90 deg looks straight down)
    const glm::quat q_down = slw::math::qangle_to_quat(glm::vec3(90.0f, 30.0f, 0.0f));
    const glm::vec3 down_back = slw::math::quat_to_qangle(q_down);
    CHECK(down_back.x == doctest::Approx(90.0f).epsilon(0.01));

    // transform_aabb with 90 deg yaw + translation swaps X/Y extents
    glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(10.0f, 20.0f, 30.0f));
    m = glm::rotate(m, glm::radians(90.0f), glm::vec3(0.0f, 0.0f, 1.0f));
    glm::vec3 out_min(0.0f), out_max(0.0f);
    slw::math::transform_aabb(m, glm::vec3(-2.0f, -5.0f, -1.0f), glm::vec3(2.0f, 5.0f, 1.0f), out_min, out_max);
    CHECK(out_min.x == doctest::Approx(5.0f).epsilon(0.001));
    CHECK(out_max.x == doctest::Approx(15.0f).epsilon(0.001));
    CHECK(out_min.y == doctest::Approx(18.0f).epsilon(0.001));
    CHECK(out_max.y == doctest::Approx(22.0f).epsilon(0.001));
    CHECK(out_min.z == doctest::Approx(29.0f).epsilon(0.001));
    CHECK(out_max.z == doctest::Approx(31.0f).epsilon(0.001));

    auto v = slw::math::parse_vec3_ascii("  1.5\t-2.25  +3 ");
    REQUIRE(v.has_value());
    CHECK(v->x == doctest::Approx(1.5f));
    CHECK(v->y == doctest::Approx(-2.25f));
    CHECK(v->z == doctest::Approx(3.0f));
    CHECK(!slw::math::parse_vec3_ascii("1.0 2.0").has_value());
    CHECK(!slw::math::parse_vec3_ascii("1.0 bad 3.0").has_value());
}

TEST_CASE("GraphicsConfig presets and resolve_internal_resolution") {
    const slw::GraphicsConfig low = slw::graphics_preset_config(slw::QualityPreset::Low);
    CHECK(low.resolution == slw::ResolutionTarget::P720);
    CHECK(low.anti_aliasing == slw::AntiAliasingMode::None);
    CHECK(low.texture_filtering == slw::TextureFilterMode::Bilinear);
    CHECK(low.model_detail == slw::QualityLevel::Low);
    CHECK(low.lighting_detail == slw::QualityLevel::Low);
    CHECK(low.water_detail == slw::WaterDetail::Simple);
    CHECK(low.particle_detail == slw::QualityLevel::Low);
    CHECK(low.water_reflection_quality == slw::WaterReflectionQuality::Medium);
    CHECK(slw::detect_graphics_preset(low) == slw::QualityPreset::Low);

    const slw::GraphicsConfig med = slw::graphics_preset_config(slw::QualityPreset::Medium);
    CHECK(med.resolution == slw::ResolutionTarget::P900);
    CHECK(med.anti_aliasing == slw::AntiAliasingMode::Msaa2x);
    CHECK(med.texture_filtering == slw::TextureFilterMode::Aniso4x);
    CHECK(med.model_detail == slw::QualityLevel::Medium);
    CHECK(med.lighting_detail == slw::QualityLevel::Medium);
    CHECK(med.water_detail == slw::WaterDetail::ReflectWorld);
    CHECK(med.particle_detail == slw::QualityLevel::Medium);
    CHECK(med.water_reflection_quality == slw::WaterReflectionQuality::Medium);
    CHECK(slw::detect_graphics_preset(med) == slw::QualityPreset::Medium);

    const slw::GraphicsConfig high = slw::graphics_preset_config(slw::QualityPreset::High);
    CHECK(high == slw::GraphicsConfig{});
    CHECK(high.resolution == slw::ResolutionTarget::Native);
    CHECK(high.anti_aliasing == slw::AntiAliasingMode::Msaa4x);
    CHECK(high.texture_filtering == slw::TextureFilterMode::Aniso8x);
    CHECK(high.model_detail == slw::QualityLevel::High);
    CHECK(high.lighting_detail == slw::QualityLevel::High);
    CHECK(high.water_detail == slw::WaterDetail::ReflectAll);
    CHECK(high.particle_detail == slw::QualityLevel::High);
    CHECK(high.water_reflection_quality == slw::WaterReflectionQuality::High);
    CHECK(slw::detect_graphics_preset(high) == slw::QualityPreset::High);

    slw::GraphicsConfig custom = high;
    custom.water_detail = slw::WaterDetail::ReflectWorld;
    CHECK(slw::detect_graphics_preset(custom) == slw::QualityPreset::Custom);
    CHECK(slw::is_valid_graphics_config(custom));

    slw::GraphicsConfig bad = high;
    bad.anti_aliasing = static_cast<slw::AntiAliasingMode>(99);
    CHECK(!slw::is_valid_graphics_config(bad));

    // Exact target dimensions: supersampling (uncapped) and stretching
    const auto r_nat = slw::resolve_internal_resolution(1920, 1080, slw::ResolutionTarget::Native);
    CHECK(r_nat.first == 1920u);
    CHECK(r_nat.second == 1080u);

    const auto r_1440_on_1080 = slw::resolve_internal_resolution(1920, 1080, slw::ResolutionTarget::P1440);
    CHECK(r_1440_on_1080.first == 2560u);
    CHECK(r_1440_on_1080.second == 1440u);

    const auto r_1440_on_720 = slw::resolve_internal_resolution(1280, 720, slw::ResolutionTarget::P1440);
    CHECK(r_1440_on_720.first == 2560u);
    CHECK(r_1440_on_720.second == 1440u);

    const auto r_720_on_uw = slw::resolve_internal_resolution(2560, 1080, slw::ResolutionTarget::P720);
    CHECK(r_720_on_uw.first == 1280u);
    CHECK(r_720_on_uw.second == 720u);

    const auto r_900 = slw::resolve_internal_resolution(1920, 1080, slw::ResolutionTarget::P900);
    CHECK(r_900.first == 1600u);
    CHECK(r_900.second == 900u);

    const auto r_1080 = slw::resolve_internal_resolution(1280, 720, slw::ResolutionTarget::P1080);
    CHECK(r_1080.first == 1920u);
    CHECK(r_1080.second == 1080u);
}

TEST_CASE("TOML [graphics] round-trip, legacy defaults, and invalid value rejection") {
    // Legacy TOML without [graphics] defaults to High
    auto legacy = slw::parse_config(R"(map = "background01")");
    REQUIRE(legacy.has_value());
    CHECK(legacy->graphics == slw::graphics_preset_config(slw::QualityPreset::High));

    // Custom [graphics] round-trip
    slw::Config cfg{};
    cfg.graphics.resolution = slw::ResolutionTarget::P1440;
    cfg.graphics.anti_aliasing = slw::AntiAliasingMode::Msaa2x;
    cfg.graphics.texture_filtering = slw::TextureFilterMode::Aniso16x;
    cfg.graphics.model_detail = slw::QualityLevel::Low;
    cfg.graphics.lighting_detail = slw::QualityLevel::Medium;
    cfg.graphics.water_detail = slw::WaterDetail::ReflectWorld;
    cfg.graphics.particle_detail = slw::QualityLevel::Low;
    cfg.graphics.water_reflection_quality = slw::WaterReflectionQuality::Medium;

    const std::string serialized = slw::serialize_config(cfg);
    auto reparsed = slw::parse_config(serialized);
    REQUIRE(reparsed.has_value());
    CHECK(reparsed->graphics == cfg.graphics);

    // Edge AA (Fast 1x) round-trip
    cfg.graphics.anti_aliasing = slw::AntiAliasingMode::EdgeAa;
    CHECK(slw::is_valid_graphics_config(cfg.graphics));
    auto reparsed_edge = slw::parse_config(slw::serialize_config(cfg));
    REQUIRE(reparsed_edge.has_value());
    CHECK(reparsed_edge->graphics.anti_aliasing == slw::AntiAliasingMode::EdgeAa);

    // Invalid strings and wrong-type TOML values rejected with ConfigError
    const std::string_view bad_configs[] = {
        "[graphics]\nresolution = \"4k\"\n",
        "[graphics]\nanti_aliasing = \"msaa8x\"\n",
        "[graphics]\ntexture_filtering = \"aniso32x\"\n",
        "[graphics]\nmodel_detail = \"ultra\"\n",
        "[graphics]\nlighting_detail = \"off\"\n",
        "[graphics]\nwater_detail = \"ultra\"\n",
        "[graphics]\nparticle_detail = \"extreme\"\n",
        "[graphics]\nwater_reflection_quality = \"low\"\n",
        "graphics = \"low\"\n",
        "[graphics]\nresolution = 720\n",
        "[graphics]\nanti_aliasing = false\n",
        "[graphics]\nwater_detail = 2\n",
        "[graphics]\nwater_reflection_quality = 1\n",
    };
    for (const auto bad_toml : bad_configs) {
        auto r = slw::parse_config(bad_toml);
        CHECK(!r.has_value());
        if (!r.has_value()) {
            CHECK(r.error().code == slw::ErrorCode::ConfigError);
        }
    }
}

TEST_CASE("Config audio fields round-trip, defaults, and invalid value rejection") {
    // Legacy TOML without audio fields uses defaults
    auto legacy = slw::parse_config(R"(map = "background01")");
    REQUIRE(legacy.has_value());
    CHECK(legacy->enable_audio == true);
    CHECK(legacy->audio_volume == doctest::Approx(0.5f));
    CHECK(legacy->auto_mute_other_audio == true);
    CHECK(legacy->mute_when_paused == true);

    slw::Config cfg{};
    cfg.enable_audio = false;
    cfg.audio_volume = 0.75f;
    cfg.auto_mute_other_audio = false;
    cfg.mute_when_paused = false;

    const std::string text = slw::serialize_config(cfg);
    auto reparsed = slw::parse_config(text);
    REQUIRE(reparsed.has_value());
    CHECK(reparsed->enable_audio == false);
    CHECK(reparsed->audio_volume == doctest::Approx(0.75f));
    CHECK(reparsed->auto_mute_other_audio == false);
    CHECK(reparsed->mute_when_paused == false);

    // Out-of-range / non-finite audio_volume rejected
    CHECK(!slw::parse_config("audio_volume = -0.1\n").has_value());
    CHECK(!slw::parse_config("audio_volume = 1.5\n").has_value());
    CHECK(!slw::parse_config("audio_volume = nan\n").has_value());
}

TEST_CASE("GraphicsConfig shadows, volumetrics, and bloom defaults, round-trip, and validation") {
    const slw::GraphicsConfig defaults{};
    CHECK(defaults.shadow_quality == slw::ShadowQuality::Off);
    CHECK(defaults.volumetric_quality == slw::VolumetricQuality::Off);
    CHECK(defaults.enable_bloom == false);
    CHECK(slw::is_valid_graphics_config(defaults));

    slw::Config cfg{};
    cfg.graphics.shadow_quality = slw::ShadowQuality::High;
    cfg.graphics.volumetric_quality = slw::VolumetricQuality::Froxel;
    cfg.graphics.enable_bloom = true;

    const std::string text = slw::serialize_config(cfg);
    auto reparsed = slw::parse_config(text);
    REQUIRE(reparsed.has_value());
    CHECK(reparsed->graphics.shadow_quality == slw::ShadowQuality::High);
    CHECK(reparsed->graphics.volumetric_quality == slw::VolumetricQuality::Froxel);
    CHECK(reparsed->graphics.enable_bloom == true);

    auto contact =
        slw::parse_config("[graphics]\nshadows = \"contact\"\nvolumetrics = \"screen_space\"\nbloom = false\n");
    REQUIRE(contact.has_value());
    CHECK(contact->graphics.shadow_quality == slw::ShadowQuality::Contact);
    CHECK(contact->graphics.volumetric_quality == slw::VolumetricQuality::ScreenSpace);
    CHECK(contact->graphics.enable_bloom == false);

    auto dynamic_s = slw::parse_config("[graphics]\nshadows = \"dynamic\"\nvolumetrics = \"off\"\n");
    REQUIRE(dynamic_s.has_value());
    CHECK(dynamic_s->graphics.shadow_quality == slw::ShadowQuality::Dynamic);
    CHECK(dynamic_s->graphics.volumetric_quality == slw::VolumetricQuality::Off);

    auto rt_contact = slw::parse_config("[graphics]\nshadows = \"rt_contact\"\n");
    REQUIRE(rt_contact.has_value());
    CHECK(rt_contact->graphics.shadow_quality == slw::ShadowQuality::RtContact);
    CHECK(slw::is_valid_graphics_config(rt_contact->graphics));
    const std::string rt_text = slw::serialize_config(*rt_contact);
    CHECK(rt_text.find("rt_contact") != std::string::npos);
    auto rt_reparsed = slw::parse_config(rt_text);
    REQUIRE(rt_reparsed.has_value());
    CHECK(rt_reparsed->graphics.shadow_quality == slw::ShadowQuality::RtContact);

    const std::string_view bad_configs[] = {
        "[graphics]\nshadows = \"raytraced\"\n",
        "[graphics]\nvolumetrics = \"raymarch\"\n",
        "[graphics]\nshadows = 1\n",
        "[graphics]\nvolumetrics = true\n",
        "[graphics]\nbloom = \"yes\"\n",
    };
    for (const auto bad_toml : bad_configs) {
        auto r = slw::parse_config(bad_toml);
        CHECK(!r.has_value());
        if (!r.has_value()) {
            CHECK(r.error().code == slw::ErrorCode::ConfigError);
        }
    }

    slw::GraphicsConfig bad_enum = defaults;
    bad_enum.shadow_quality = static_cast<slw::ShadowQuality>(99);
    CHECK(!slw::is_valid_graphics_config(bad_enum));

    bad_enum = defaults;
    bad_enum.volumetric_quality = static_cast<slw::VolumetricQuality>(99);
    CHECK(!slw::is_valid_graphics_config(bad_enum));
}

TEST_CASE("GraphicsConfig color grading, RCAS, and vignette round-trip and validation") {
    slw::Config cfg{};
    cfg.graphics.color_grade = slw::ColorGradePreset::ColdTeal;
    cfg.graphics.lut_path = "C:/luts/test.cube";
    cfg.graphics.lut_strength = 0.65f;
    cfg.graphics.vignette_strength = 0.2f;
    cfg.graphics.rcas_strength = 0.4f;

    const std::string text = slw::serialize_config(cfg);
    auto reparsed = slw::parse_config(text);
    REQUIRE(reparsed.has_value());
    CHECK(reparsed->graphics.color_grade == slw::ColorGradePreset::ColdTeal);
    CHECK(reparsed->graphics.lut_path == "C:/luts/test.cube");
    CHECK(reparsed->graphics.lut_strength == doctest::Approx(0.65f));
    CHECK(reparsed->graphics.vignette_strength == doctest::Approx(0.2f));
    CHECK(reparsed->graphics.rcas_strength == doctest::Approx(0.4f));

    const std::string_view bad_configs[] = {
        "[graphics]\ncolor_grade = \"neon\"\n", "[graphics]\nlut_strength = \"high\"\n",
        "[graphics]\nlut_strength = 1.5\n",     "[graphics]\nvignette_strength = -0.1\n",
        "[graphics]\nrcas_strength = nan\n",
    };
    for (const auto bad_toml : bad_configs) {
        auto r = slw::parse_config(bad_toml);
        CHECK(!r.has_value());
        if (!r.has_value()) {
            CHECK(r.error().code == slw::ErrorCode::ConfigError);
        }
    }
}

TEST_CASE("Audio upgrade Config defaults, round-trip, and validation") {
    const slw::Config defaults{};
    CHECK(defaults.audio_ambience_volume == doctest::Approx(1.0f));
    CHECK(defaults.audio_music_volume == doctest::Approx(0.8f));
    CHECK(defaults.audio_sfx_volume == doctest::Approx(1.0f));
    CHECK(defaults.audio_dialogue_volume == doctest::Approx(1.0f));
    CHECK(defaults.audio_output_mode == slw::AudioOutputMode::Headphones);
    CHECK(defaults.audio_acoustics_quality == slw::AcousticsQuality::High);

    slw::Config cfg{};
    cfg.audio_ambience_volume = 0.65f;
    cfg.audio_music_volume = 0.4f;
    cfg.audio_sfx_volume = 0.9f;
    cfg.audio_dialogue_volume = 0.75f;
    cfg.audio_output_mode = slw::AudioOutputMode::Speakers;
    cfg.audio_acoustics_quality = slw::AcousticsQuality::Low;

    const std::string text = slw::serialize_config(cfg);
    auto reparsed = slw::parse_config(text);
    REQUIRE(reparsed.has_value());
    CHECK(reparsed->audio_ambience_volume == doctest::Approx(0.65f));
    CHECK(reparsed->audio_music_volume == doctest::Approx(0.4f));
    CHECK(reparsed->audio_sfx_volume == doctest::Approx(0.9f));
    CHECK(reparsed->audio_dialogue_volume == doctest::Approx(0.75f));
    CHECK(reparsed->audio_output_mode == slw::AudioOutputMode::Speakers);
    CHECK(reparsed->audio_acoustics_quality == slw::AcousticsQuality::Low);

    auto off_cfg = slw::parse_config("audio_output_mode = \"headphones\"\naudio_acoustics_quality = \"off\"\n");
    REQUIRE(off_cfg.has_value());
    CHECK(off_cfg->audio_output_mode == slw::AudioOutputMode::Headphones);
    CHECK(off_cfg->audio_acoustics_quality == slw::AcousticsQuality::Off);

    const std::string_view bad_configs[] = {
        "audio_ambience_volume = -0.1\n", "audio_ambience_volume = 1.2\n",         "audio_music_volume = nan\n",
        "audio_sfx_volume = inf\n",       "audio_dialogue_volume = -0.5\n",        "audio_output_mode = \"surround\"\n",
        "audio_output_mode = 1\n",        "audio_acoustics_quality = \"ultra\"\n", "audio_acoustics_quality = false\n",
    };
    for (const auto bad_toml : bad_configs) {
        auto r = slw::parse_config(bad_toml);
        CHECK(!r.has_value());
        if (!r.has_value()) {
            CHECK(r.error().code == slw::ErrorCode::ConfigError);
        }
    }
}

TEST_CASE("Config::game parsing, normalization, defaults, and round-trip") {
    // Omitting game defaults to ""
    auto omitted = slw::parse_config(R"(map = "background01")");
    REQUIRE(omitted.has_value());
    CHECK(omitted->game.empty());

    // Exact lowercase game id
    auto bms = slw::parse_config(R"(game = "bms")");
    REQUIRE(bms.has_value());
    CHECK(bms->game == "bms");

    // Trimmed and lowercased on parse
    auto padded_upper = slw::parse_config(R"(game = " BMS ")");
    REQUIRE(padded_upper.has_value());
    CHECK(padded_upper->game == "bms");

    // Round-trip serialization
    slw::Config orig{};
    orig.game = "bms";
    const std::string serialized = slw::serialize_config(orig);
    const bool has_game_line =
        serialized.find("game = 'bms'") != std::string::npos || serialized.find("game = \"bms\"") != std::string::npos;
    CHECK(has_game_line);
    auto reparsed = slw::parse_config(serialized);
    REQUIRE(reparsed.has_value());
    CHECK(reparsed->game == "bms");

    // Non-string game rejected with ConfigError
    auto bad_game = slw::parse_config("game = 2\n");
    CHECK(!bad_game.has_value());
    if (!bad_game.has_value()) {
        CHECK(bad_game.error().code == slw::ErrorCode::ConfigError);
    }
}

TEST_CASE("GraphicsConfig DdgiQuality defaults, TOML parsing, round-trip, and validation") {
    const slw::GraphicsConfig defaults{};
    CHECK(defaults.ddgi_quality == slw::DdgiQuality::Off);
    CHECK(slw::is_valid_graphics_config(defaults));

    // Presets keep DDGI off by default (opt-in like rt_material_reflections)
    for (auto p : { slw::QualityPreset::Low, slw::QualityPreset::Medium, slw::QualityPreset::High }) {
        const auto g = slw::graphics_preset_config(p);
        CHECK(g.ddgi_quality == slw::DdgiQuality::Off);
    }

    // Parse off / low / high
    auto parsed_off = slw::parse_config("[graphics]\nddgi_quality = \"off\"\n");
    REQUIRE(parsed_off.has_value());
    CHECK(parsed_off->graphics.ddgi_quality == slw::DdgiQuality::Off);
    CHECK(slw::is_valid_graphics_config(parsed_off->graphics));

    auto parsed_low = slw::parse_config("[graphics]\nddgi_quality = \"low\"\n");
    REQUIRE(parsed_low.has_value());
    CHECK(parsed_low->graphics.ddgi_quality == slw::DdgiQuality::Low);
    CHECK(slw::is_valid_graphics_config(parsed_low->graphics));

    auto parsed_high = slw::parse_config("[graphics]\nddgi_quality = \"high\"\n");
    REQUIRE(parsed_high.has_value());
    CHECK(parsed_high->graphics.ddgi_quality == slw::DdgiQuality::High);
    CHECK(slw::is_valid_graphics_config(parsed_high->graphics));

    // Reject unknown string and non-string values with ConfigError
    for (const std::string_view bad_toml : {
             std::string_view("[graphics]\nddgi_quality = \"ultra\"\n"),
             std::string_view("[graphics]\nddgi_quality = 1\n"),
         }) {
        auto r = slw::parse_config(bad_toml);
        CHECK(!r.has_value());
        if (!r.has_value()) {
            CHECK(r.error().code == slw::ErrorCode::ConfigError);
        }
    }

    // Serialize round-trip for Low and High
    for (const auto q : { slw::DdgiQuality::Low, slw::DdgiQuality::High }) {
        slw::Config cfg{};
        cfg.graphics.ddgi_quality = q;
        CHECK(slw::detect_graphics_preset(cfg.graphics) == slw::QualityPreset::Custom);
        const std::string text = slw::serialize_config(cfg);
        auto reparsed = slw::parse_config(text);
        REQUIRE(reparsed.has_value());
        CHECK(reparsed->graphics.ddgi_quality == q);
    }

    // Out-of-range enum rejected by is_valid_graphics_config
    slw::GraphicsConfig bad_enum = defaults;
    bad_enum.ddgi_quality = static_cast<slw::DdgiQuality>(99);
    CHECK(!slw::is_valid_graphics_config(bad_enum));
}
