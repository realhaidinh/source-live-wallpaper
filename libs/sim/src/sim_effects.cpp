#include "sim_world_internal.hpp"

#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace slw::sim {

namespace {

constexpr uint32_t k_max_bolts_per_tesla = 64u;
constexpr uint32_t k_max_particles_per_emitter = 256u;
constexpr float k_two_pi = 6.28318530717958647692f;
constexpr float k_spark_gravity = -600.0f;

float smooth_fade(float u, float fade_in_end, float fade_out_start) noexcept {
    if (u <= 0.0f || u >= 1.0f) return 0.0f;
    float a = 1.0f;
    if (fade_in_end > 1e-4f && u < fade_in_end) {
        a *= (u / fade_in_end);
    }
    if (fade_out_start < 1.0f - 1e-4f && u > fade_out_start) {
        a *= (1.0f - u) / (1.0f - fade_out_start);
    }
    return std::clamp(a, 0.0f, 1.0f);
}

void build_orthonormal_basis(const glm::vec3& dir, glm::vec3& out_u, glm::vec3& out_v) noexcept {
    const glm::vec3 up = (std::abs(dir.z) < 0.9f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    out_u = glm::normalize(glm::cross(up, dir));
    out_v = glm::cross(dir, out_u);
}

void step_effect_particle_list(std::vector<EffectParticle>& particles, float fdt, float fade_in_end,
                               float fade_out_start) {
    size_t write = 0u;
    for (size_t i = 0; i < particles.size(); ++i) {
        EffectParticle& p = particles[i];
        p.prev_pos = p.pos;
        p.prev_vel = p.vel;
        p.prev_alpha = p.alpha;
        p.prev_size = p.size;
        p.prev_rot = p.rot;

        p.age += fdt;
        if (p.age >= p.lifetime) {
            continue;
        }
        p.vel.z += p.gravity * fdt;
        if (p.drag > 0.0f) {
            const float damp = std::max(0.0f, 1.0f - p.drag * fdt);
            p.vel *= damp;
        }
        p.pos += p.vel * fdt;
        p.rot += p.rot_speed * fdt;

        const float u = std::clamp(p.age / std::max(p.lifetime, 1e-4f), 0.0f, 1.0f);
        p.size = glm::mix(p.start_size, p.end_size, u);
        p.alpha = p.base_alpha * smooth_fade(u, fade_in_end, fade_out_start);

        if (write != i) {
            particles[write] = p;
        }
        ++write;
    }
    particles.resize(write);
}

void append_effect_particles(std::vector<ParticleInstanceSnapshot>& out, const std::vector<EffectParticle>& particles,
                             uint32_t cap) {
    for (const EffectParticle& p : particles) {
        if (out.size() >= cap) return;
        ParticleInstanceSnapshot dst{};
        dst.prev_pos = p.prev_pos;
        dst.curr_pos = p.pos;
        if (p.trail_scale > 0.0f) {
            dst.prev_end = p.prev_pos - p.prev_vel * p.trail_scale;
            dst.curr_end = p.pos - p.vel * p.trail_scale;
        }
        dst.color = p.color;
        dst.prev_alpha = p.prev_alpha;
        dst.curr_alpha = p.alpha;
        dst.prev_size = p.prev_size;
        dst.curr_size = p.size;
        dst.prev_rot = p.prev_rot;
        dst.curr_rot = p.rot;
        dst.material_index = p.material_index;
        dst.flags = p.flags;
        out.push_back(dst);
    }
}

} // namespace

void SimWorld::set_effect_data(const EffectDefaults& defaults, std::span<const EffectAmbientBinding> ambients,
                               std::span<const EffectMaterialBinding> tesla_materials) {
    m_effect_defaults = defaults;
    m_effect_ambients.clear();
    m_effect_ambients.reserve(ambients.size());
    for (const auto& a : ambients) {
        m_effect_ambients[a.entity_id] = a.ambient_rgb;
    }
    m_tesla_materials.clear();
    m_tesla_materials.reserve(tesla_materials.size());
    for (const auto& m : tesla_materials) {
        m_tesla_materials[m.entity_id] = m.material_index;
    }
}

void SimWorld::set_particle_detail(uint8_t level) noexcept {
    m_particle_detail = std::min<uint8_t>(level, 2u);
}

uint32_t SimWorld::effective_particle_cap() const noexcept {
    switch (m_particle_detail) {
    case 0u:
        return 2048u;
    case 1u:
        return 4096u;
    default:
        return k_max_snapshot_particles;
    }
}

float SimWorld::effective_particle_rate_scale() const noexcept {
    switch (m_particle_detail) {
    case 0u:
        return 0.35f;
    case 1u:
        return 0.70f;
    default:
        return 1.0f;
    }
}

glm::vec3 SimWorld::lookup_effect_ambient(uint32_t entity_id) const noexcept {
    const auto it = m_effect_ambients.find(entity_id);
    if (it != m_effect_ambients.end()) {
        return it->second;
    }
    return glm::vec3(1.0f);
}

uint32_t SimWorld::lookup_tesla_material(uint32_t entity_id) const noexcept {
    const auto it = m_tesla_materials.find(entity_id);
    if (it != m_tesla_materials.end() && it->second != UINT32_MAX) {
        return it->second;
    }
    return m_effect_defaults.tesla_mat;
}

float SimWorld::next_random_unit() noexcept {
    return static_cast<float>(next_random()) * (1.0f / 4294967296.0f);
}

void SimWorld::spawn_tesla_burst(uint32_t entity_id, const glm::vec3& origin, PointTeslaComponent& tesla) {
    const int32_t lo = std::max<int32_t>(1, tesla.beam_count_min);
    const int32_t hi = std::max<int32_t>(lo, tesla.beam_count_max);
    const int32_t raw_count = lo + static_cast<int32_t>(next_random() % static_cast<uint32_t>(hi - lo + 1));
    const int32_t count =
        std::max<int32_t>(1, static_cast<int32_t>(std::round(static_cast<float>(raw_count) * effective_particle_rate_scale())));

    for (int32_t b = 0; b < count; ++b) {
        if (tesla.bolts.size() >= k_max_bolts_per_tesla) break;

        // Pick a uniform random 3D direction.
        const float z = next_random_unit() * 2.0f - 1.0f;
        const float phi = next_random_unit() * k_two_pi;
        const float r_xy = std::sqrt(std::max(0.0f, 1.0f - z * z));
        const glm::vec3 dir(r_xy * std::cos(phi), r_xy * std::sin(phi), z);

        glm::vec3 target = origin + dir * (tesla.radius * (0.35f + 0.60f * next_random_unit()));
        if (!m_collision_bvh.empty()) {
            const glm::vec3 probe_end = origin + dir * tesla.radius;
            if (const auto hit = m_collision_bvh.trace_segment(origin, probe_end); hit.has_value() && hit->t > 0.05f) {
                target = hit->point;
            }
        }

        const glm::vec3 delta = target - origin;
        const float dist = glm::length(delta);
        if (dist < 1e-3f) continue;

        glm::vec3 u_axis{};
        glm::vec3 v_axis{};
        build_orthonormal_basis(delta / dist, u_axis, v_axis);

        TeslaBolt bolt{};
        bolt.point_count = static_cast<uint8_t>(7u + (next_random() % 3u)); // 7..9 points
        bolt.thickness = glm::mix(tesla.thick_min, tesla.thick_max, next_random_unit());
        bolt.lifetime = std::max(0.05f, glm::mix(tesla.lifetime_min, tesla.lifetime_max, next_random_unit()));
        bolt.age = 0.0f;

        const float jitter_amp = std::clamp(dist * 0.14f, 4.0f, 28.0f);
        for (uint8_t k = 0; k < bolt.point_count; ++k) {
            const float frac = static_cast<float>(k) / static_cast<float>(bolt.point_count - 1u);
            glm::vec3 pt = glm::mix(origin, target, frac);
            if (k > 0u && k + 1u < bolt.point_count) {
                const float envelope = std::sin(frac * 3.14159265f);
                const float ju = (next_random_unit() * 2.0f - 1.0f) * jitter_amp * envelope;
                const float jv = (next_random_unit() * 2.0f - 1.0f) * jitter_amp * envelope;
                pt += u_axis * ju + v_axis * jv;
            }
            bolt.points[k] = pt;
        }
        tesla.bolts.push_back(bolt);
    }

    if (!tesla.sound_name.empty() && !util::equals_ignore_case(tesla.sound_name, "hev_vox/_comma.wav")) {
        SimSoundEvent ev{};
        ev.entity_id = entity_id;
        ev.category = AudioCategory::NpcSfx;
        ev.pos = origin;
        ev.volume = 0.8f;
        ev.soundlevel_db = 78.0f;
        const size_t n = std::min(tesla.sound_name.size(), ev.sound_name.size() - 1u);
        std::memcpy(ev.sound_name.data(), tesla.sound_name.data(), n);
        ev.sound_name[n] = '\0';
        emit_sound_event(ev);
    }
}

void SimWorld::spawn_spark_burst(uint32_t entity_id, const glm::vec3& origin, EnvSparkComponent& spark) {
    const int32_t base_count = std::clamp(4 + spark.magnitude * 2, 6, 20);
    const int32_t count =
        std::max<int32_t>(2, static_cast<int32_t>(std::round(static_cast<float>(base_count) * effective_particle_rate_scale())));
    const float speed_scale = 90.0f + static_cast<float>(std::clamp(spark.magnitude, 1, 8)) * 28.0f;
    const float trail = std::clamp(spark.trail_length, 1.0f, 3.0f);

    for (int32_t i = 0; i < count; ++i) {
        if (spark.particles.size() >= k_max_particles_per_emitter) break;
        const float theta = next_random_unit() * k_two_pi;
        const float z = -0.15f + 1.15f * next_random_unit();
        const float r_xy = std::sqrt(std::max(0.0f, 1.0f - std::clamp(z, -1.0f, 1.0f) * std::clamp(z, -1.0f, 1.0f)));
        const glm::vec3 dir = glm::normalize(glm::vec3(r_xy * std::cos(theta), r_xy * std::sin(theta), z));
        const float spd = speed_scale * (0.45f + 0.85f * next_random_unit());

        EffectParticle p{};
        p.prev_pos = origin;
        p.pos = origin;
        p.prev_vel = dir * spd;
        p.vel = dir * spd;
        p.color = glm::vec3(4.5f, 3.0f, 1.1f);
        p.base_alpha = 1.0f;
        p.prev_alpha = 1.0f;
        p.alpha = 1.0f;
        p.start_size = 1.2f + 0.35f * static_cast<float>(std::clamp(spark.magnitude, 1, 8));
        p.end_size = 0.4f;
        p.prev_size = p.start_size;
        p.size = p.start_size;
        p.gravity = k_spark_gravity;
        p.drag = 0.35f;
        p.trail_scale = 0.018f * trail;
        p.lifetime = 0.25f + 0.35f * next_random_unit();
        p.material_index = m_effect_defaults.spark_mat;
        p.flags = k_particle_flag_additive | k_particle_flag_ribbon;
        spark.particles.push_back(p);
    }

    // Bit 128 = Glow: brief additive flash at spark origin
    if ((spark.spawn_flags & 128) != 0 && spark.particles.size() < k_max_particles_per_emitter) {
        EffectParticle flash{};
        flash.prev_pos = origin;
        flash.pos = origin;
        flash.color = glm::vec3(3.5f, 2.4f, 1.0f);
        flash.base_alpha = 0.9f;
        flash.prev_alpha = 0.9f;
        flash.alpha = 0.9f;
        flash.start_size = 12.0f + 2.0f * static_cast<float>(std::clamp(spark.magnitude, 1, 8));
        flash.end_size = 2.0f;
        flash.prev_size = flash.start_size;
        flash.size = flash.start_size;
        flash.lifetime = 0.12f;
        flash.material_index = m_effect_defaults.spark_mat;
        flash.flags = k_particle_flag_additive;
        spark.particles.push_back(flash);
    }

    // Bit 256 = Silent
    if ((spark.spawn_flags & 256) == 0) {
        SimSoundEvent ev{};
        ev.entity_id = entity_id;
        ev.category = AudioCategory::NpcSfx;
        ev.pos = origin;
        ev.volume = 0.75f;
        ev.soundlevel_db = 75.0f;
        constexpr std::string_view k_spark_sound = "DoSpark";
        std::memcpy(ev.sound_name.data(), k_spark_sound.data(), k_spark_sound.size());
        ev.sound_name[k_spark_sound.size()] = '\0';
        emit_sound_event(ev);
    }
}

void SimWorld::run_effects_system(float fdt) {
    const uint32_t cap = effective_particle_cap();
    const float rate_scale = effective_particle_rate_scale();
    const float t = static_cast<float>(m_sim_time);

    m_effect_particles.clear();
    m_effect_particles.reserve(std::min<uint32_t>(cap, 1024u));

    // 1. point_tesla
    {
        auto view =
            m_registry
                ->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, PointTeslaComponent>();
        for (auto [h, id, wt, vis, tesla] : view.each()) {
            if (!vis.alive) {
                tesla.bolts.clear();
                tesla.pending_sparks = 0u;
                continue;
            }

            if (tesla.active && m_sim_time >= tesla.next_spark_time) {
                tesla.pending_sparks += 1u;
                const float lo = std::max(0.05f, tesla.interval_min);
                const float hi = std::max(lo, tesla.interval_max);
                tesla.next_spark_time = m_sim_time + static_cast<double>(glm::mix(lo, hi, next_random_unit()));
            }

            const uint32_t bursts = std::min<uint32_t>(tesla.pending_sparks, 4u);
            tesla.pending_sparks = 0u;
            for (uint32_t b = 0; b < bursts; ++b) {
                spawn_tesla_burst(id.value, wt.pos, tesla);
            }

            const uint32_t mat_idx = lookup_tesla_material(id.value);
            const glm::vec3 hdr_color = tesla.linear_color * 3.5f;

            size_t write = 0u;
            for (size_t i = 0; i < tesla.bolts.size(); ++i) {
                TeslaBolt& bolt = tesla.bolts[i];
                const float prev_u = std::clamp(bolt.age / std::max(bolt.lifetime, 1e-4f), 0.0f, 1.0f);
                bolt.age += fdt;
                if (bolt.age >= bolt.lifetime) {
                    continue;
                }
                const float curr_u = std::clamp(bolt.age / std::max(bolt.lifetime, 1e-4f), 0.0f, 1.0f);
                const float prev_alpha = std::max(0.0f, 1.0f - prev_u);
                const float curr_alpha = std::max(0.0f, 1.0f - curr_u);

                if (bolt.point_count >= 2u) {
                    const uint8_t segs = static_cast<uint8_t>(bolt.point_count - 1u);
                    for (uint8_t s = 0; s < segs; ++s) {
                        if (m_effect_particles.size() >= cap) break;
                        const float taper = 1.0f - 0.55f * (static_cast<float>(s) / static_cast<float>(segs));
                        const float width = std::max(0.5f, bolt.thickness * taper);
                        ParticleInstanceSnapshot dst{};
                        dst.prev_pos = bolt.points[s];
                        dst.curr_pos = bolt.points[s];
                        dst.prev_end = bolt.points[s + 1u];
                        dst.curr_end = bolt.points[s + 1u];
                        dst.color = hdr_color;
                        dst.prev_alpha = prev_alpha;
                        dst.curr_alpha = curr_alpha;
                        dst.prev_size = width;
                        dst.curr_size = width;
                        dst.material_index = mat_idx;
                        dst.flags = k_particle_flag_additive | k_particle_flag_ribbon;
                        m_effect_particles.push_back(dst);
                    }
                }

                if (write != i) {
                    tesla.bolts[write] = bolt;
                }
                ++write;
            }
            tesla.bolts.resize(write);
        }
    }

    // 2. env_fire
    {
        auto view =
            m_registry->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, EnvFireComponent>();
        for (auto [h, id, wt, vis, fire] : view.each()) {
            fire.prev_light_intensity = fire.curr_light_intensity;

            if (!vis.alive) {
                fire.active = false;
                fire.growth_t = 0.0f;
                fire.curr_light_intensity = 0.0f;
                fire.particles.clear();
                continue;
            }

            const bool infinite = (fire.spawn_flags & 1) != 0;
            const bool smokeless = (fire.spawn_flags & 2) != 0;
            const bool has_glow = (fire.spawn_flags & 32) == 0;

            if (fire.active && vis.enabled) {
                if (!infinite) {
                    fire.remaining_health -= fdt;
                    if (fire.remaining_health <= 0.0f) {
                        fire.remaining_health = 0.0f;
                        fire.active = false;
                    }
                }
                if (fire.active) {
                    if (fire.fire_attack <= 1e-3f) {
                        fire.growth_t = 1.0f;
                    } else {
                        fire.growth_t = std::min(1.0f, fire.growth_t + fdt / fire.fire_attack);
                    }
                }
            } else {
                fire.growth_t = 0.0f;
            }

            if (fire.active && vis.enabled && fire.growth_t > 0.01f) {
                const float scale = std::max(0.25f, fire.fire_size / 64.0f) * fire.growth_t;
                const float flicker = 0.84f + 0.10f * std::sin(t * 11.3f + fire.flicker_phase) +
                                      0.06f * std::sin(t * 23.7f + fire.flicker_phase * 1.7f);
                fire.curr_light_intensity = 2200.0f * scale * flicker;

                // Flame billboards
                fire.flame_accum += (16.0f * rate_scale) * fdt;
                while (fire.flame_accum >= 1.0f && fire.particles.size() < k_max_particles_per_emitter) {
                    fire.flame_accum -= 1.0f;
                    const float angle = next_random_unit() * k_two_pi;
                    const float r = fire.fire_size * 0.22f * fire.growth_t * std::sqrt(next_random_unit());
                    const glm::vec3 spawn_pos = wt.pos + glm::vec3(std::cos(angle) * r, std::sin(angle) * r, 4.0f);

                    EffectParticle p{};
                    p.prev_pos = spawn_pos;
                    p.pos = spawn_pos;
                    p.vel = glm::vec3((next_random_unit() * 2.0f - 1.0f) * 12.0f,
                                      (next_random_unit() * 2.0f - 1.0f) * 12.0f,
                                      (38.0f + 28.0f * next_random_unit()) * std::max(0.5f, scale));
                    p.prev_vel = p.vel;
                    p.color = glm::vec3(2.8f, 1.15f + 0.45f * next_random_unit(), 0.20f);
                    p.base_alpha = 0.85f;
                    p.start_size = fire.fire_size * (0.28f + 0.14f * next_random_unit()) * fire.growth_t;
                    p.end_size = p.start_size * 0.35f;
                    p.prev_size = p.start_size;
                    p.size = p.start_size;
                    p.rot = next_random_unit() * k_two_pi;
                    p.prev_rot = p.rot;
                    p.rot_speed = (next_random_unit() * 2.0f - 1.0f) * 1.4f;
                    p.lifetime = 0.45f + 0.35f * next_random_unit();
                    p.material_index = m_effect_defaults.fire_mat;
                    p.flags = k_particle_flag_additive;
                    fire.particles.push_back(p);
                }

                // Glowing rising embers
                fire.ember_accum += (6.0f * rate_scale) * fdt;
                while (fire.ember_accum >= 1.0f && fire.particles.size() < k_max_particles_per_emitter) {
                    fire.ember_accum -= 1.0f;
                    const float angle = next_random_unit() * k_two_pi;
                    const float r = fire.fire_size * 0.25f * fire.growth_t * next_random_unit();
                    const glm::vec3 spawn_pos =
                        wt.pos + glm::vec3(std::cos(angle) * r, std::sin(angle) * r, fire.fire_size * 0.25f);

                    EffectParticle p{};
                    p.prev_pos = spawn_pos;
                    p.pos = spawn_pos;
                    p.vel = glm::vec3((next_random_unit() * 2.0f - 1.0f) * 24.0f,
                                      (next_random_unit() * 2.0f - 1.0f) * 24.0f, 65.0f + 45.0f * next_random_unit());
                    p.prev_vel = p.vel;
                    p.color = glm::vec3(4.0f, 1.8f, 0.35f);
                    p.base_alpha = 1.0f;
                    p.start_size = 1.8f + 1.2f * next_random_unit();
                    p.end_size = 0.6f;
                    p.prev_size = p.start_size;
                    p.size = p.start_size;
                    p.drag = 0.6f;
                    p.lifetime = 0.7f + 0.6f * next_random_unit();
                    p.material_index = m_effect_defaults.spark_mat;
                    p.flags = k_particle_flag_additive;
                    fire.particles.push_back(p);
                }

                // Optional smoke wisps unless Smokeless (bit 2)
                if (!smokeless) {
                    fire.smoke_accum += (4.0f * rate_scale) * fdt;
                    const glm::vec3 ambient = lookup_effect_ambient(id.value);
                    while (fire.smoke_accum >= 1.0f && fire.particles.size() < k_max_particles_per_emitter) {
                        fire.smoke_accum -= 1.0f;
                        const glm::vec3 spawn_pos = wt.pos + glm::vec3(0.0f, 0.0f, fire.fire_size * 0.6f * fire.growth_t);
                        EffectParticle p{};
                        p.prev_pos = spawn_pos;
                        p.pos = spawn_pos;
                        p.vel = glm::vec3((next_random_unit() * 2.0f - 1.0f) * 14.0f,
                                          (next_random_unit() * 2.0f - 1.0f) * 14.0f, 34.0f + 16.0f * next_random_unit());
                        p.prev_vel = p.vel;
                        p.color = glm::vec3(0.14f, 0.14f, 0.15f) * ambient;
                        p.base_alpha = 0.38f;
                        p.start_size = fire.fire_size * 0.25f * fire.growth_t;
                        p.end_size = fire.fire_size * 0.75f * fire.growth_t;
                        p.prev_size = p.start_size;
                        p.size = p.start_size;
                        p.rot = next_random_unit() * k_two_pi;
                        p.prev_rot = p.rot;
                        p.rot_speed = (next_random_unit() * 2.0f - 1.0f) * 0.6f;
                        p.lifetime = 1.1f + 0.6f * next_random_unit();
                        p.material_index = m_effect_defaults.steam_mat;
                        p.flags = 0u;
                        fire.particles.push_back(p);
                    }
                }

                // Optional soft glow billboard when Glow flag (bit 32) is set
                if (has_glow && m_effect_particles.size() < cap) {
                    const glm::vec3 glow_pos = wt.pos + glm::vec3(0.0f, 0.0f, fire.fire_size * 0.35f * fire.growth_t);
                    ParticleInstanceSnapshot glow{};
                    glow.prev_pos = glow_pos;
                    glow.curr_pos = glow_pos;
                    glow.color = glm::vec3(2.2f, 0.9f, 0.22f) * flicker;
                    glow.prev_alpha = 0.35f * fire.growth_t;
                    glow.curr_alpha = 0.35f * fire.growth_t;
                    glow.prev_size = fire.fire_size * 0.85f * fire.growth_t;
                    glow.curr_size = fire.fire_size * 0.85f * fire.growth_t;
                    glow.material_index = m_effect_defaults.fire_mat;
                    glow.flags = k_particle_flag_additive;
                    m_effect_particles.push_back(glow);
                }
            } else {
                fire.curr_light_intensity = 0.0f;
            }

            step_effect_particle_list(fire.particles, fdt, 0.15f, 0.45f);
            append_effect_particles(m_effect_particles, fire.particles, cap);
        }
    }

    // 3. env_steam
    {
        auto view =
            m_registry->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, EnvSteamComponent>();
        for (auto [h, id, wt, vis, steam] : view.each()) {
            if (!vis.alive) {
                steam.active = false;
                steam.particles.clear();
                continue;
            }

            if (steam.active && vis.enabled && steam.rate > 0.0f && steam.jet_length > 0.0f) {
                const math::BasisVectors basis = math::qangle_to_basis(wt.angles);
                const glm::vec3 ambient = lookup_effect_ambient(id.value);
                const glm::vec3 tint = steam.linear_color * ambient;
                const float lifetime = std::max(0.05f, steam.jet_length / std::max(steam.speed, 1.0f));
                const float roll_rad = glm::radians(steam.roll_speed);

                steam.emit_accum += (steam.rate * rate_scale) * fdt;
                while (steam.emit_accum >= 1.0f && steam.particles.size() < k_max_particles_per_emitter) {
                    steam.emit_accum -= 1.0f;
                    const float sr = (next_random_unit() * 2.0f - 1.0f) * steam.spread_speed;
                    const float su = (next_random_unit() * 2.0f - 1.0f) * steam.spread_speed;
                    const glm::vec3 vel = basis.forward * steam.speed + basis.left * sr + basis.up * su;

                    EffectParticle p{};
                    p.prev_pos = wt.pos;
                    p.pos = wt.pos;
                    p.prev_vel = vel;
                    p.vel = vel;
                    p.color = tint;
                    p.base_alpha = std::clamp(steam.render_alpha * 0.65f, 0.0f, 1.0f);
                    p.start_size = steam.start_size;
                    p.end_size = steam.end_size;
                    p.prev_size = steam.start_size;
                    p.size = steam.start_size;
                    p.rot = next_random_unit() * k_two_pi;
                    p.prev_rot = p.rot;
                    p.rot_speed = ((next_random() & 1u) != 0u) ? roll_rad : -roll_rad;
                    p.lifetime = lifetime;
                    p.material_index = m_effect_defaults.steam_mat;
                    p.flags = 0u;
                    steam.particles.push_back(p);
                }
            }

            step_effect_particle_list(steam.particles, fdt, 0.20f, 0.35f);
            append_effect_particles(m_effect_particles, steam.particles, cap);
        }
    }

    // 4. env_spark
    {
        auto view =
            m_registry->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, EnvSparkComponent>();
        for (auto [h, id, wt, vis, spark] : view.each()) {
            if (!vis.alive) {
                spark.active = false;
                spark.pending_bursts = 0u;
                spark.particles.clear();
                continue;
            }

            if (spark.active && vis.enabled && m_sim_time >= spark.next_spark_time) {
                spark.pending_bursts += 1u;
                const float delay = std::max(0.05f, spark.max_delay * (0.25f + 0.75f * next_random_unit()));
                spark.next_spark_time = m_sim_time + static_cast<double>(delay);
            }

            const uint32_t bursts = std::min<uint32_t>(spark.pending_bursts, 4u);
            spark.pending_bursts = 0u;
            for (uint32_t b = 0; b < bursts; ++b) {
                spawn_spark_burst(id.value, wt.pos, spark);
            }

            step_effect_particle_list(spark.particles, fdt, 0.02f, 0.40f);
            append_effect_particles(m_effect_particles, spark.particles, cap);
        }
    }
}

} // namespace slw::sim
