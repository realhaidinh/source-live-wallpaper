#include <doctest/doctest.h>

#include "slw/formats/pcf.hpp"
#include "slw/vfs/steam.hpp"
#include "slw/vfs/vfs.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace slw::formats;

// Helper to construct synthetic binary DMX v2 .pcf buffers in tests.
class DmxV2Builder {
public:
    uint16_t intern(std::string_view s) {
        for (size_t i = 0; i < m_strings.size(); ++i) {
            if (m_strings[i] == s) return static_cast<uint16_t>(i);
        }
        m_strings.emplace_back(s);
        return static_cast<uint16_t>(m_strings.size() - 1u);
    }

    struct Attr {
        uint16_t name_idx = 0;
        uint8_t type = 0;
        std::vector<std::byte> payload;
    };

    struct Elem {
        uint16_t type_idx = 0;
        std::string name;
        std::array<uint8_t, 16> guid{};
        std::vector<Attr> attrs;
    };

    int32_t add_element(std::string_view type_name, std::string_view elem_name) {
        Elem e{};
        e.type_idx = intern(type_name);
        e.name = std::string(elem_name);
        e.guid[0] = static_cast<uint8_t>(m_elems.size() + 1u);
        m_elems.push_back(std::move(e));
        return static_cast<int32_t>(m_elems.size() - 1u);
    }

    void add_element_ref(int32_t elem, std::string_view attr_name, int32_t target_idx) {
        Attr a{ intern(attr_name), 1u, {} };
        append_pod(a.payload, target_idx);
        m_elems[static_cast<size_t>(elem)].attrs.push_back(std::move(a));
    }

    void add_element_array(int32_t elem, std::string_view attr_name, const std::vector<int32_t>& indices) {
        Attr a{ intern(attr_name), 15u, {} }; // 1 + 14
        append_pod(a.payload, static_cast<uint32_t>(indices.size()));
        for (int32_t idx : indices) {
            append_pod(a.payload, idx);
        }
        m_elems[static_cast<size_t>(elem)].attrs.push_back(std::move(a));
    }

    void add_int(int32_t elem, std::string_view attr_name, int32_t v) {
        Attr a{ intern(attr_name), 2u, {} };
        append_pod(a.payload, v);
        m_elems[static_cast<size_t>(elem)].attrs.push_back(std::move(a));
    }

    void add_float(int32_t elem, std::string_view attr_name, float v) {
        Attr a{ intern(attr_name), 3u, {} };
        append_pod(a.payload, v);
        m_elems[static_cast<size_t>(elem)].attrs.push_back(std::move(a));
    }

    void add_bool(int32_t elem, std::string_view attr_name, bool v) {
        Attr a{ intern(attr_name), 4u, {} };
        const uint8_t b = v ? 1u : 0u;
        append_pod(a.payload, b);
        m_elems[static_cast<size_t>(elem)].attrs.push_back(std::move(a));
    }

    void add_string(int32_t elem, std::string_view attr_name, std::string_view s) {
        Attr a{ intern(attr_name), 5u, {} };
        append_cstr(a.payload, s);
        m_elems[static_cast<size_t>(elem)].attrs.push_back(std::move(a));
    }

    void add_color(int32_t elem, std::string_view attr_name, uint8_t r, uint8_t g, uint8_t b, uint8_t a_val) {
        Attr a{ intern(attr_name), 8u, {} };
        append_pod(a.payload, r);
        append_pod(a.payload, g);
        append_pod(a.payload, b);
        append_pod(a.payload, a_val);
        m_elems[static_cast<size_t>(elem)].attrs.push_back(std::move(a));
    }

    void add_vec3(int32_t elem, std::string_view attr_name, float x, float y, float z) {
        Attr a{ intern(attr_name), 10u, {} };
        append_pod(a.payload, x);
        append_pod(a.payload, y);
        append_pod(a.payload, z);
        m_elems[static_cast<size_t>(elem)].attrs.push_back(std::move(a));
    }

    std::vector<std::byte> build(std::string_view header = "<!-- dmx encoding binary 2 format pcf 1 -->\n") const {
        std::vector<std::byte> out;
        append_cstr(out, header);

        // String table (v2: uint16 count)
        append_pod(out, static_cast<uint16_t>(m_strings.size()));
        for (const auto& s : m_strings) {
            append_cstr(out, s);
        }

        // Element headers (v2: uint32 count, uint16 type_idx, cstr name, 16-byte guid)
        append_pod(out, static_cast<uint32_t>(m_elems.size()));
        for (const auto& e : m_elems) {
            append_pod(out, e.type_idx);
            append_cstr(out, e.name);
            out.insert(out.end(), reinterpret_cast<const std::byte*>(e.guid.data()),
                       reinterpret_cast<const std::byte*>(e.guid.data() + e.guid.size()));
        }

        // Element attributes
        for (const auto& e : m_elems) {
            append_pod(out, static_cast<uint32_t>(e.attrs.size()));
            for (const auto& a : e.attrs) {
                append_pod(out, a.name_idx);
                append_pod(out, a.type);
                out.insert(out.end(), a.payload.begin(), a.payload.end());
            }
        }
        return out;
    }

private:
    template <typename T>
    static void append_pod(std::vector<std::byte>& buf, const T& val) {
        const size_t pos = buf.size();
        buf.resize(pos + sizeof(T));
        std::memcpy(buf.data() + pos, &val, sizeof(T));
    }

    static void append_cstr(std::vector<std::byte>& buf, std::string_view s) {
        for (char c : s) {
            buf.push_back(static_cast<std::byte>(c));
        }
        buf.push_back(std::byte{ 0 });
    }

    std::vector<std::string> m_strings;
    std::vector<Elem> m_elems;
};

} // namespace

TEST_CASE("PCF manifest parser strips precache prefix and normalizes slashes") {
    constexpr std::string_view k_manifest = R"(
        // Particles manifest
        particles_manifest
        {
            "file"  "!particles\fire_01.pcf"
            "file"  "particles/c1a1x_effects.pcf"
            "file"  "!particles/c1a4x_blastpit.pcf"
        }
    )";

    auto res = parse_particles_manifest(k_manifest);
    REQUIRE(res.has_value());
    REQUIRE(res->size() == 3u);
    CHECK((*res)[0] == "particles/fire_01.pcf");
    CHECK((*res)[1] == "particles/c1a1x_effects.pcf");
    CHECK((*res)[2] == "particles/c1a4x_blastpit.pcf");
}

TEST_CASE("Xen PCF parses spillway aliases and local velocity vectors") {
    DmxV2Builder b;
    const auto root = b.add_element("DmeElement", "root");
    const auto fx = b.add_element("DmeParticleSystemDefinition", "spillway");
    const auto life = b.add_element("DmeParticleOperator", "lifetime_random");
    const auto vel = b.add_element("DmeParticleOperator", "Velocity Random");
    b.add_vec3(vel, "speed_in_local_coordinate_system_min", 1000, 0, 0);
    const auto path = b.add_element("DmeParticleOperator", "Position Along Path Random");
    b.add_int(path, "end control point number", 1);
    const auto offset = b.add_element("DmeParticleOperator", "Position Modify Offset Random");
    b.add_vec3(offset, "offset min", 0, 0, 4);
    const auto move = b.add_element("DmeParticleOperator", "basic_movement");
    b.add_vec3(move, "gravity", 0, 0, -200);
    const auto decay = b.add_element("DmeParticleOperator", "lifespan_decay");
    const auto limit = b.add_element("DmeParticleOperator", "Movement Max Velocity");
    b.add_float(limit, "Maximum Velocity", 40);
    b.add_element_array(fx, "initializers", { life, vel, path, offset });
    b.add_element_array(fx, "operators", { move, decay, limit });
    b.add_element_array(root, "particleSystemDefinitions", { fx });
    auto parsed = parse_pcf(b.build());
    REQUIRE(parsed.has_value());
    REQUIRE(parsed->systems.size() == 1u);
    const auto& def = parsed->systems.front();
    REQUIRE(def.operators.size() == 3u);
    CHECK(def.operators[2].max_velocity == 40.0f);
    REQUIRE(def.initializers.size() == 4u);
    CHECK(def.initializers[1].min_v.x == 1000.0f);
    CHECK(def.initializers[3].min_v.z == 4.0f);
}

TEST_CASE("PCF binary DMX v2 parser extracts parent/child systems, operators, and ignores unknown ops/constraints") {
    DmxV2Builder b;
    const int32_t root = b.add_element("DmeElement", "untitled");
    const int32_t parent_sys = b.add_element("DmeParticleSystemDefinition", "test_parent_fx");
    const int32_t child_sys = b.add_element("DmeParticleSystemDefinition", "test_child_fx");
    const int32_t child_ref = b.add_element("DmeParticleChild", "test_child_fx");

    // Emitters, initializers, operators, constraints, renderers for parent_sys
    const int32_t emit = b.add_element("DmeParticleOperator", "emit_continuously");
    b.add_string(emit, "functionName", "emit_continuously");
    b.add_float(emit, "emission_rate", 25.5f);
    b.add_float(emit, "emission_start_time", 0.25f);
    b.add_float(emit, "emission_duration", 3.0f);

    const int32_t init_life = b.add_element("DmeParticleOperator", "Lifetime Random");
    b.add_string(init_life, "functionName", "Lifetime Random");
    b.add_float(init_life, "lifetime_min", 0.5f);
    b.add_float(init_life, "lifetime_max", 1.75f);

    const int32_t init_rad = b.add_element("DmeParticleOperator", "Radius Random");
    b.add_string(init_rad, "functionName", "Radius Random");
    b.add_float(init_rad, "radius_min", 4.0f);
    b.add_float(init_rad, "radius_max", 12.0f);

    const int32_t op_move = b.add_element("DmeParticleOperator", "Movement Basic");
    b.add_string(op_move, "functionName", "Movement Basic");
    b.add_vec3(op_move, "gravity", 0.0f, 0.0f, -300.0f);
    b.add_float(op_move, "drag", 0.15f);

    const int32_t op_fade = b.add_element("DmeParticleOperator", "Alpha Fade and Decay");
    b.add_string(op_fade, "functionName", "Alpha Fade and Decay");
    b.add_float(op_fade, "start_fade_in_time", 0.0f);
    b.add_float(op_fade, "end_fade_in_time", 0.2f);
    b.add_float(op_fade, "start_fade_out_time", 0.7f);
    b.add_float(op_fade, "end_fade_out_time", 1.0f);

    const int32_t op_unknown = b.add_element("DmeParticleOperator", "Super Esoteric TF2 Operator");
    b.add_string(op_unknown, "functionName", "Super Esoteric TF2 Operator");
    b.add_float(op_unknown, "mystery_param", 42.0f);

    const int32_t constraint = b.add_element("DmeParticleOperator", "Collision via traces");
    b.add_string(constraint, "functionName", "Collision via traces");
    b.add_bool(constraint, "brush only", true);

    const int32_t renderer = b.add_element("DmeParticleOperator", "render_animated_sprites");
    b.add_string(renderer, "functionName", "render_animated_sprites");
    b.add_int(renderer, "orientation_type", 2);
    b.add_float(renderer, "animation rate", 0.5f);

    b.add_element_ref(child_ref, "child", child_sys);
    b.add_float(child_ref, "delay", 0.4f);
    b.add_bool(child_ref, "end_cap", true);

    b.add_string(parent_sys, "material", R"(effects\splashwake1.vmt)");
    b.add_int(parent_sys, "max_particles", 10000); // should clamp to 4096
    b.add_int(parent_sys, "initial_particles", 8);
    b.add_color(parent_sys, "color", 255, 128, 0, 255);
    b.add_float(parent_sys, "radius", 6.5f);
    b.add_vec3(parent_sys, "bounding_box_min", -32.0f, -32.0f, -16.0f);
    b.add_vec3(parent_sys, "bounding_box_max", 32.0f, 32.0f, 64.0f);
    b.add_bool(parent_sys, "view model effect", true);
    b.add_element_array(parent_sys, "children", { child_ref });
    b.add_element_array(parent_sys, "emitters", { emit });
    b.add_element_array(parent_sys, "initializers", { init_life, init_rad });
    b.add_element_array(parent_sys, "operators", { op_move, op_fade, op_unknown });
    b.add_element_array(parent_sys, "constraints", { constraint });
    b.add_element_array(parent_sys, "renderers", { renderer });

    b.add_string(child_sys, "material", "particle/smoke.vmt");
    b.add_int(child_sys, "max_particles", 0); // should clamp to 1

    b.add_element_array(root, "particleSystemDefinitions", { parent_sys, child_sys });

    const auto bytes = b.build();

    // Fast pre-scan check
    const std::array<std::string, 1> want_hit = { "test_parent_fx" };
    const std::array<std::string, 1> want_miss = { "nonexistent_fx" };
    CHECK(pcf_buffer_contains_any_name(bytes, want_hit));
    CHECK(!pcf_buffer_contains_any_name(bytes, want_miss));

    auto parsed = parse_pcf(bytes);
    REQUIRE(parsed.has_value());
    REQUIRE(parsed->systems.size() == 2u);

    const auto& p = parsed->systems[0];
    CHECK(p.name == "test_parent_fx");
    CHECK(p.material == "effects/splashwake1.vmt");
    CHECK(p.max_particles == 4096);
    CHECK(p.initial_particles == 8);
    CHECK(p.base_color.r == doctest::Approx(1.0f));
    CHECK(p.base_color.g == doctest::Approx(128.0f / 255.0f));
    CHECK(p.base_color.b == doctest::Approx(0.0f));
    CHECK(p.base_color.a == doctest::Approx(1.0f));
    CHECK(p.base_radius == doctest::Approx(6.5f));
    CHECK(p.bbox_min.z == doctest::Approx(-16.0f));
    CHECK(p.bbox_max.z == doctest::Approx(64.0f));
    CHECK(p.view_model_effect == true);

    REQUIRE(p.children.size() == 1u);
    CHECK(p.children[0].name == "test_child_fx");
    CHECK(p.children[0].delay == doctest::Approx(0.4f));
    CHECK(p.children[0].end_cap == true);

    REQUIRE(p.emitters.size() == 1u);
    CHECK(p.emitters[0].kind == PcfEmitterKind::Continuously);
    CHECK(p.emitters[0].emit_rate == doctest::Approx(25.5f));
    CHECK(p.emitters[0].start_time == doctest::Approx(0.25f));
    CHECK(p.emitters[0].duration == doctest::Approx(3.0f));

    REQUIRE(p.initializers.size() == 2u);
    CHECK(p.initializers[0].kind == PcfInitKind::LifetimeRandom);
    CHECK(p.initializers[0].min_f == doctest::Approx(0.5f));
    CHECK(p.initializers[0].max_f == doctest::Approx(1.75f));
    CHECK(p.initializers[1].kind == PcfInitKind::RadiusRandom);
    CHECK(p.initializers[1].min_f == doctest::Approx(4.0f));
    CHECK(p.initializers[1].max_f == doctest::Approx(12.0f));

    // Unknown operator is skipped or marked Unknown cleanly without failing parse
    REQUIRE(p.operators.size() >= 2u);
    CHECK(p.operators[0].kind == PcfOpKind::MovementBasic);
    CHECK(p.operators[0].gravity.z == doctest::Approx(-300.0f));
    CHECK(p.operators[0].drag == doctest::Approx(0.15f));
    CHECK(p.operators[1].kind == PcfOpKind::AlphaFadeAndDecay);
    CHECK(p.operators[1].start_time == doctest::Approx(0.2f));
    CHECK(p.operators[1].end_time == doctest::Approx(0.7f));

    REQUIRE(p.renderers.size() == 1u);
    CHECK(p.renderers[0].kind == PcfRendererKind::AnimatedSprites);
    CHECK(p.renderers[0].orientation_type == 2);
    CHECK(p.renderers[0].animation_rate == doctest::Approx(0.5f));

    const auto& c = parsed->systems[1];
    CHECK(c.name == "test_child_fx");
    CHECK(c.max_particles == 1);
}

TEST_CASE("PCF parser fuzz and adversarial inputs fail safely without crash or OOB") {
    // 1. Empty / truncated header
    {
        const std::vector<std::byte> empty;
        CHECK(!parse_pcf(empty).has_value());
        const std::array<std::string, 1> names = { "a" };
        CHECK(!pcf_buffer_contains_any_name(empty, names));
    }

    // 2. Bad magic
    {
        constexpr std::string_view bad = "NOT A DMX HEADER\n";
        std::vector<std::byte> buf(bad.size() + 1u, std::byte{ 0 });
        std::memcpy(buf.data(), bad.data(), bad.size());
        CHECK(!parse_pcf(buf).has_value());
    }

    // 3. Unsupported enc_ver = 99
    {
        DmxV2Builder b;
        b.add_element("DmeElement", "root");
        auto buf = b.build("<!-- dmx encoding binary 99 format pcf 1 -->\n");
        CHECK(!parse_pcf(buf).has_value());
    }

    // 4. Out-of-bounds string table index in element header
    {
        std::vector<std::byte> buf;
        constexpr std::string_view hdr = "<!-- dmx encoding binary 2 format pcf 1 -->\n";
        for (char c : hdr)
            buf.push_back(static_cast<std::byte>(c));
        buf.push_back(std::byte{ 0 });
        // string_count = 1: "DmeElement"
        buf.push_back(std::byte{ 1 });
        buf.push_back(std::byte{ 0 });
        constexpr std::string_view s0 = "DmeElement";
        for (char c : s0)
            buf.push_back(static_cast<std::byte>(c));
        buf.push_back(std::byte{ 0 });
        // element_count = 1
        const uint32_t ec = 1u;
        const size_t ec_off = buf.size();
        buf.resize(ec_off + 4u);
        std::memcpy(buf.data() + ec_off, &ec, 4u);
        // type_idx = 999 (OOB!)
        const uint16_t bad_idx = 999u;
        const size_t idx_off = buf.size();
        buf.resize(idx_off + 2u);
        std::memcpy(buf.data() + idx_off, &bad_idx, 2u);
        buf.push_back(std::byte{ 0 }); // empty name
        buf.resize(buf.size() + 16u, std::byte{ 0 }); // guid
        CHECK(!parse_pcf(buf).has_value());
    }

    // 5. Huge element_count = 0xFFFFFFFF
    {
        std::vector<std::byte> buf;
        constexpr std::string_view hdr = "<!-- dmx encoding binary 2 format pcf 1 -->\n";
        for (char c : hdr)
            buf.push_back(static_cast<std::byte>(c));
        buf.push_back(std::byte{ 0 });
        buf.push_back(std::byte{ 0 }); // string_count = 0
        buf.push_back(std::byte{ 0 });
        const uint32_t huge = 0xFFFFFFFFu;
        const size_t off = buf.size();
        buf.resize(off + 4u);
        std::memcpy(buf.data() + off, &huge, 4u);
        CHECK(!parse_pcf(buf).has_value());
    }

    // 6. Cyclic child reference (A -> B -> A) must terminate cleanly
    {
        DmxV2Builder b;
        const int32_t root = b.add_element("DmeElement", "untitled");
        const int32_t sys_a = b.add_element("DmeParticleSystemDefinition", "cycle_a");
        const int32_t sys_b = b.add_element("DmeParticleSystemDefinition", "cycle_b");
        const int32_t ref_ab = b.add_element("DmeParticleChild", "cycle_b");
        const int32_t ref_ba = b.add_element("DmeParticleChild", "cycle_a");
        b.add_element_ref(ref_ab, "child", sys_b);
        b.add_element_ref(ref_ba, "child", sys_a);
        b.add_element_array(sys_a, "children", { ref_ab });
        b.add_element_array(sys_b, "children", { ref_ba });
        b.add_element_array(root, "particleSystemDefinitions", { sys_a, sys_b });

        auto parsed = parse_pcf(b.build());
        REQUIRE(parsed.has_value());
        CHECK(parsed->systems.size() == 2u);
    }
}

TEST_CASE("PCF real-game integration: Black Mesa manifest and .pcf files" * doctest::test_suite("integration")) {
    auto bms_dir = slw::vfs::find_game_dir("bms");
    if (!bms_dir.has_value()) {
        MESSAGE("Skipping real-game PCF integration test: Black Mesa not installed");
        return;
    }

    slw::vfs::FileSystem vfs;
    REQUIRE(vfs.mount_game_directory(*bms_dir).has_value());

    // 1. Parse particles/particles_manifest.txt
    auto manifest_bytes = vfs.read_file("particles/particles_manifest.txt");
    REQUIRE(manifest_bytes.has_value());
    const std::string_view manifest_text(reinterpret_cast<const char*>(manifest_bytes->data.data()),
                                         manifest_bytes->data.size());
    auto manifest = parse_particles_manifest(manifest_text);
    REQUIRE(manifest.has_value());
    CHECK(manifest->size() > 10u);

    // 2. Parse particles/c1a1x_effects.pcf -> c1a1a_testroom_fog
    {
        auto pcf_bytes = vfs.read_file("particles/c1a1x_effects.pcf");
        REQUIRE(pcf_bytes.has_value());
        const std::array<std::string, 1> names = { "c1a1a_testroom_fog" };
        CHECK(pcf_buffer_contains_any_name(pcf_bytes->data, names));

        auto parsed = parse_pcf(pcf_bytes->data);
        REQUIRE(parsed.has_value());
        bool found_fog = false;
        for (const auto& sys : parsed->systems) {
            if (sys.name == "c1a1a_testroom_fog") {
                found_fog = true;
                CHECK(!sys.material.empty());
                CHECK(!sys.emitters.empty());
                CHECK(!sys.renderers.empty());
            }
        }
        CHECK(found_fog);
    }

    // 3. Parse particles/c1a4x_blastpit.pcf -> c1a4e_slimefall_small, c1a4e_slimefall_splash
    {
        auto pcf_bytes = vfs.read_file("particles/c1a4x_blastpit.pcf");
        REQUIRE(pcf_bytes.has_value());
        const std::array<std::string, 2> names = { "c1a4e_slimefall_small", "c1a4e_slimefall_splash" };
        CHECK(pcf_buffer_contains_any_name(pcf_bytes->data, names));

        auto parsed = parse_pcf(pcf_bytes->data);
        REQUIRE(parsed.has_value());
        bool found_small = false;
        bool found_splash = false;
        for (const auto& sys : parsed->systems) {
            if (sys.name == "c1a4e_slimefall_small") {
                found_small = true;
                CHECK(!sys.material.empty());
            }
            if (sys.name == "c1a4e_slimefall_splash") {
                found_splash = true;
                CHECK(!sys.material.empty());
                CHECK(!sys.children.empty());
            }
        }
        CHECK(found_small);
        CHECK(found_splash);
    }
}
