#include "sim_world_internal.hpp"

#include "slw/core/math.hpp"
#include "slw/core/string_util.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>

namespace slw::sim {

namespace {

constexpr int32_t k_max_pcf_particles = 4096;
constexpr uint8_t k_max_pcf_child_depth = 8u;
constexpr float k_two_pi = 6.28318530717958647692f;

[[nodiscard]] size_t clamp_cp_index(int32_t idx) noexcept {
    if (idx < 0 || idx > 7) return 0u;
    return static_cast<size_t>(idx);
}

[[nodiscard]] bool has_ancestor(const std::array<uint32_t, 9>& ancestors, uint8_t depth,
                                uint32_t binding_index) noexcept {
    const uint8_t count = std::min<uint8_t>(depth, k_max_pcf_child_depth);
    for (uint8_t i = 0; i <= count; ++i) {
        if (ancestors[i] == binding_index) return true;
    }
    return false;
}

[[nodiscard]] float normalize_alpha_value(float v) noexcept {
    if (!std::isfinite(v)) return 1.0f;
    if (v > 1.0f) return std::clamp(v / 255.0f, 0.0f, 1.0f);
    return std::clamp(v, 0.0f, 1.0f);
}

[[nodiscard]] glm::vec3 srgb_color_to_linear(const glm::vec4& c) noexcept {
    const glm::vec3 rgb = glm::clamp(glm::vec3(c.x, c.y, c.z), glm::vec3(0.0f), glm::vec3(1.0f));
    return math::srgb_to_linear(rgb);
}

[[nodiscard]] float smooth_step01(float edge0, float edge1, float x) noexcept {
    if (edge1 <= edge0 + 1e-5f) return (x >= edge1) ? 1.0f : 0.0f;
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

[[nodiscard]] const formats::VtfSheetSequence* find_sheet_sequence(const PcfSystemBinding& binding,
                                                                   int32_t seq_idx) noexcept {
    if (binding.sheet_sequences.empty()) return nullptr;
    const uint32_t target = (seq_idx >= 0) ? static_cast<uint32_t>(seq_idx) : 0u;
    for (const auto& s : binding.sheet_sequences) {
        if (s.sequence_id == target) return &s;
    }
    return &binding.sheet_sequences.front();
}

void resolve_particle_uv_and_frame(const PcfSystemBinding& binding, const PcfParticle& p, bool has_seq_lifetime,
                                   float anim_rate, glm::vec4& out_uv_rect, uint16_t& out_frame_index) noexcept {
    out_uv_rect = glm::vec4(0.0f, 0.0f, 1.0f, 1.0f);
    out_frame_index = p.frame_index;

    const float u = std::clamp(p.age / std::max(p.lifetime, 1e-4f), 0.0f, 0.9999f);

    if (const auto* seq = find_sheet_sequence(binding, p.sequence_index); seq && !seq->frames.empty()) {
        const size_t n = seq->frames.size();
        size_t idx = 0u;
        if (has_seq_lifetime) {
            idx = std::min(n - 1u, static_cast<size_t>(std::floor(u * static_cast<float>(n))));
        } else if (anim_rate > 1e-4f) {
            const float raw = p.age * anim_rate * static_cast<float>(n);
            if (seq->clamp) {
                idx = std::min(n - 1u, static_cast<size_t>(std::max(0.0f, std::floor(raw))));
            } else {
                idx = static_cast<size_t>(std::max(0.0f, std::floor(raw))) % n;
            }
        }
        out_uv_rect = seq->frames[idx].uv_min_max;
        out_frame_index = static_cast<uint16_t>(std::min<size_t>(idx, 65535u));
        return;
    }

    if (binding.frame_count > 1u) {
        const uint32_t n = binding.frame_count;
        uint32_t idx = 0u;
        if (has_seq_lifetime) {
            idx = std::min(n - 1u, static_cast<uint32_t>(std::floor(u * static_cast<float>(n))));
        } else if (anim_rate > 1e-4f) {
            idx = static_cast<uint32_t>(std::max(0.0f, std::floor(p.age * anim_rate * static_cast<float>(n)))) % n;
        }
        out_frame_index = static_cast<uint16_t>(std::min<uint32_t>(idx, 65535u));
    }
}

} // namespace

void SimWorld::set_pcf_data(std::span<const PcfSystemBinding> systems) {
    m_pcf_systems.assign(systems.begin(), systems.end());
    m_pcf_name_to_index.clear();
    m_pcf_name_to_index.reserve(m_pcf_systems.size());
    for (size_t i = 0; i < m_pcf_systems.size(); ++i) {
        if (m_pcf_systems[i].def.name.empty()) continue;
        m_pcf_name_to_index[util::to_lower_ascii(m_pcf_systems[i].def.name)] = static_cast<uint32_t>(i);
    }

    auto view = m_registry->view<ParticleSystemComponent>();
    for (auto [h, ps] : view.each()) {
        ps.instances.clear();
        ps.pending_children.clear();
        if (ps.active) {
            ps.pending_start = true;
        }
    }
}

uint32_t SimWorld::find_pcf_binding(std::string_view name) const noexcept {
    if (name.empty() || m_pcf_name_to_index.empty()) return UINT32_MAX;
    m_scratch_lower.resize(name.size());
    for (size_t i = 0; i < name.size(); ++i) {
        m_scratch_lower[i] = util::to_lower_ascii_char(name[i]);
    }
    const auto it = m_pcf_name_to_index.find(m_scratch_lower);
    if (it == m_pcf_name_to_index.end()) return UINT32_MAX;
    return it->second;
}

void SimWorld::run_pcf_system(float fdt) {
    if (m_pcf_systems.empty()) return;

    const uint32_t cap = effective_particle_cap();
    const float rate_scale = effective_particle_rate_scale();

    auto rand_range = [&](float lo, float hi) noexcept -> float {
        if (hi < lo) std::swap(lo, hi);
        return lo + (hi - lo) * next_random_unit();
    };

    auto rand_vec3 = [&](const glm::vec3& lo, const glm::vec3& hi) noexcept -> glm::vec3 {
        return glm::vec3(rand_range(lo.x, hi.x), rand_range(lo.y, hi.y), rand_range(lo.z, hi.z));
    };

    auto spawn_one_particle = [&](const PcfSystemBinding& binding, const std::array<glm::vec3, 8>& cp_pos,
                                  const std::array<glm::quat, 8>& cp_rot, PcfRuntimeInstance& inst) {
        const auto& def = binding.def;
        const size_t max_p = static_cast<size_t>(std::clamp(def.max_particles, 1, k_max_pcf_particles));
        if (inst.particles.size() >= max_p) return;

        PcfParticle p{};
        p.pos = cp_pos[0];
        p.vel = glm::vec3(0.0f);
        p.lifetime = 1.0f;
        p.initial_size = std::max(0.1f, def.base_radius);
        p.size = p.initial_size;
        p.initial_color = srgb_color_to_linear(def.base_color);
        p.color = p.initial_color;
        p.initial_alpha = std::clamp(def.base_color.w, 0.0f, 1.0f);
        p.alpha = p.initial_alpha;
        p.rand_seed = next_random_unit();

        for (const auto& init : def.initializers) {
            switch (init.kind) {
            case formats::PcfInitKind::LifetimeRandom:
                p.lifetime = std::max(0.05f, rand_range(init.min_f, init.max_f));
                break;
            case formats::PcfInitKind::RadiusRandom:
                p.initial_size = std::max(0.1f, rand_range(init.min_f, init.max_f));
                p.size = p.initial_size;
                break;
            case formats::PcfInitKind::AlphaRandom: {
                const float a0 = normalize_alpha_value(init.min_f);
                const float a1 = normalize_alpha_value(init.max_f);
                p.initial_alpha = rand_range(a0, a1);
                p.alpha = p.initial_alpha;
                break;
            }
            case formats::PcfInitKind::ColorRandom: {
                const glm::vec3 c1 = srgb_color_to_linear(init.color1);
                const glm::vec3 c2 = srgb_color_to_linear(init.color2);
                p.initial_color = glm::mix(c1, c2, next_random_unit());
                p.color = p.initial_color;
                break;
            }
            case formats::PcfInitKind::RotationRandom:
                p.rot = glm::radians(rand_range(init.min_f, init.max_f));
                break;
            case formats::PcfInitKind::RotationSpeedRandom:
                p.rot_speed = glm::radians(rand_range(init.min_f, init.max_f));
                break;
            case formats::PcfInitKind::PositionWithinSphere: {
                const size_t cp = clamp_cp_index(init.cp_index);
                const float z = next_random_unit() * 2.0f - 1.0f;
                const float phi = next_random_unit() * k_two_pi;
                const float r_xy = std::sqrt(std::max(0.0f, 1.0f - z * z));
                const glm::vec3 dir(r_xy * std::cos(phi), r_xy * std::sin(phi), z);
                const float rad = rand_range(std::max(0.0f, init.min_f), std::max(0.0f, init.max_f));
                p.pos = cp_pos[cp] + dir * rad;
                if (glm::dot(init.min_v, init.min_v) > 1e-6f || glm::dot(init.max_v, init.max_v) > 1e-6f) {
                    p.vel += cp_rot[cp] * rand_vec3(init.min_v, init.max_v);
                }
                break;
            }
            case formats::PcfInitKind::PositionWithinBox: {
                const size_t cp = clamp_cp_index(init.cp_index);
                const glm::vec3 offset = rand_vec3(init.min_v, init.max_v);
                p.pos = cp_pos[cp] + cp_rot[cp] * offset;
                break;
            }
            case formats::PcfInitKind::PositionAlongPath:
                p.pos = glm::mix(cp_pos[clamp_cp_index(init.cp_index)], cp_pos[clamp_cp_index(init.end_cp_index)],
                                 next_random_unit());
                break;
            case formats::PcfInitKind::PositionOffset: {
                glm::vec3 offset = rand_vec3(init.min_v, init.max_v);
                if (init.scale_by_radius) offset *= p.size;
                if (init.local_space) offset = cp_rot[clamp_cp_index(init.cp_index)] * offset;
                p.pos += offset;
                break;
            }
            case formats::PcfInitKind::VelocityRandom: {
                const size_t cp = clamp_cp_index(init.cp_index);
                const glm::vec3 v = rand_vec3(init.min_v, init.max_v);
                p.vel += init.local_space ? cp_rot[cp] * v : v;
                break;
            }
            case formats::PcfInitKind::SequenceRandom: {
                const int32_t lo = std::min(init.int_min, init.int_max);
                const int32_t hi = std::max(init.int_min, init.int_max);
                const uint64_t span = static_cast<uint64_t>(static_cast<int64_t>(hi) - static_cast<int64_t>(lo)) + 1ull;
                p.sequence_index = static_cast<int32_t>(static_cast<int64_t>(lo) + static_cast<int64_t>(next_random() % span));
                break;
            }
            case formats::PcfInitKind::Unknown:
            default:
                break;
            }
        }

        p.prev_pos = p.pos;
        p.prev_vel = p.vel;
        p.prev_alpha = p.alpha;
        p.prev_size = p.size;
        p.prev_rot = p.rot;
        inst.particles.push_back(p);
    };

    constexpr size_t k_max_pcf_instances_per_entity = 64u;
    constexpr size_t k_max_pcf_pending_children = 128u;

    auto activate_instance = [&](auto&& self, ParticleSystemComponent& ps, uint32_t binding_index, uint8_t depth,
                                 const std::array<uint32_t, 9>& parent_ancestors, bool is_root) -> void {
        if (binding_index >= m_pcf_systems.size() || depth > k_max_pcf_child_depth) return;
        if (ps.instances.size() >= k_max_pcf_instances_per_entity) return;
        if (!is_root && has_ancestor(parent_ancestors, static_cast<uint8_t>(depth - 1u), binding_index)) {
            return;
        }

        std::array<uint32_t, 9> ancestors = parent_ancestors;
        ancestors[depth] = binding_index;

        const auto& def = m_pcf_systems[binding_index].def;

        PcfRuntimeInstance inst{};
        inst.binding_index = binding_index;
        inst.depth = depth;
        inst.ancestors = ancestors;
        inst.emitting = true;
        inst.initial_emitted = false;
        inst.elapsed = 0.0f;
        inst.emitter_accum.assign(def.emitters.size(), 0.0f);
        inst.emitter_fired.assign(def.emitters.size(), false);
        ps.instances.push_back(std::move(inst));

        if (depth < k_max_pcf_child_depth) {
            for (const auto& child : def.children) {
                if (child.end_cap) continue;
                const uint32_t child_idx = find_pcf_binding(child.name);
                if (child_idx == UINT32_MAX || has_ancestor(ancestors, depth, child_idx)) continue;
                if (child.delay <= 1e-5f) {
                    self(self, ps, child_idx, static_cast<uint8_t>(depth + 1u), ancestors, false);
                } else {
                    if (ps.pending_children.size() < k_max_pcf_pending_children) {
                        PcfPendingChild pc{};
                        pc.binding_index = child_idx;
                        pc.delay_remaining = child.delay;
                        pc.depth = static_cast<uint8_t>(depth + 1u);
                        pc.end_cap = false;
                        pc.ancestors = ancestors;
                        ps.pending_children.push_back(pc);
                    }
                }
            }
        }
    };

    const formats::PcfRenderer default_renderer{ formats::PcfRendererKind::AnimatedSprites };
    const auto renderers_for = [&](const formats::PcfSystemDef& def) {
        return def.renderers.empty() ? std::span<const formats::PcfRenderer>(&default_renderer, 1u)
                                     : std::span<const formats::PcfRenderer>(def.renderers);
    };
    size_t requested = 0;
    auto view =
        m_registry
            ->view<const ecs::EntityId, const ecs::WorldTransform, const ecs::Visibility, ParticleSystemComponent>();
    for (auto [h, id, wt, vis, ps] : view.each()) {
        if (!vis.alive) {
            ps.active = false;
            ps.pending_start = false;
            ps.pending_end_cap = false;
            ps.instances.clear();
            ps.pending_children.clear();
            continue;
        }

        // Gather control points 0..7
        std::array<glm::vec3, 8> cp_pos{};
        std::array<glm::quat, 8> cp_rot{};
        cp_pos[0] = wt.pos;
        cp_rot[0] = wt.rot;
        for (size_t k = 0; k < 7u; ++k) {
            const entt::entity ch = ps.cpoint_entities[k];
            bool valid_cp = (ch != entt::null && m_registry->valid(ch));
            if (valid_cp) {
                if (const auto* cvis = m_registry->try_get<ecs::Visibility>(ch); cvis && !cvis->alive) {
                    valid_cp = false;
                }
            }
            if (valid_cp) {
                const auto& cwt = m_registry->get<ecs::WorldTransform>(ch);
                cp_pos[k + 1u] = cwt.pos;
                cp_rot[k + 1u] = cwt.rot;
            } else {
                cp_pos[k + 1u] = cp_pos[0];
                cp_rot[k + 1u] = cp_rot[0];
            }
        }

        std::array<glm::vec3, 8> cp_delta{};
        if (ps.has_prev_cp_pos) {
            for (size_t k = 0; k < 8u; ++k) {
                cp_delta[k] = cp_pos[k] - ps.prev_cp_pos[k];
            }
        }
        ps.prev_cp_pos = cp_pos;
        ps.has_prev_cp_pos = true;

        // Handle Start activation
        if (ps.pending_start && vis.enabled) {
            ps.pending_start = false;
            ps.pending_children.clear();
            for (auto& inst : ps.instances) {
                inst.emitting = false;
            }
            const uint32_t root_idx = find_pcf_binding(ps.effect_name);
            if (root_idx != UINT32_MAX) {
                const std::array<uint32_t, 9> empty_ancestors{};
                activate_instance(activate_instance, ps, root_idx, 0u, empty_ancestors, true);
            }
        }

        // Handle Stop end_cap children
        if (ps.pending_end_cap) {
            ps.pending_end_cap = false;
            // Remove non-end_cap pending children since parent stopped
            std::erase_if(ps.pending_children, [](const PcfPendingChild& pc) { return !pc.end_cap; });
            const size_t existing_count = ps.instances.size();
            for (size_t i = 0; i < existing_count; ++i) {
                const uint32_t b_idx = ps.instances[i].binding_index;
                const uint8_t d = ps.instances[i].depth;
                const auto anc = ps.instances[i].ancestors;
                if (b_idx >= m_pcf_systems.size() || d >= k_max_pcf_child_depth) continue;
                for (const auto& child : m_pcf_systems[b_idx].def.children) {
                    if (!child.end_cap) continue;
                    const uint32_t child_idx = find_pcf_binding(child.name);
                    if (child_idx == UINT32_MAX || has_ancestor(anc, d, child_idx)) continue;
                    if (child.delay <= 1e-5f) {
                        activate_instance(activate_instance, ps, child_idx, static_cast<uint8_t>(d + 1u), anc, false);
                    } else {
                        PcfPendingChild pc{};
                        pc.binding_index = child_idx;
                        pc.delay_remaining = child.delay;
                        pc.depth = static_cast<uint8_t>(d + 1u);
                        pc.end_cap = true;
                        pc.ancestors = anc;
                        ps.pending_children.push_back(pc);
                    }
                }
            }
        }

        // Advance delayed pending children
        if (!ps.pending_children.empty()) {
            std::vector<PcfPendingChild> ready;
            size_t write = 0u;
            for (size_t i = 0; i < ps.pending_children.size(); ++i) {
                PcfPendingChild& pc = ps.pending_children[i];
                if (!pc.end_cap && (!ps.active || !vis.enabled)) {
                    continue;
                }
                pc.delay_remaining -= fdt;
                if (pc.delay_remaining <= 1e-5f) {
                    ready.push_back(pc);
                } else {
                    if (write != i) ps.pending_children[write] = pc;
                    ++write;
                }
            }
            ps.pending_children.resize(write);
            for (const auto& pc : ready) {
                activate_instance(activate_instance, ps, pc.binding_index, pc.depth, pc.ancestors, false);
            }
        }

        // Step each runtime instance
        size_t inst_write = 0u;
        for (size_t idx = 0; idx < ps.instances.size(); ++idx) {
            PcfRuntimeInstance& inst = ps.instances[idx];
            if (inst.binding_index >= m_pcf_systems.size()) continue;

            const PcfSystemBinding& binding = m_pcf_systems[inst.binding_index];
            const formats::PcfSystemDef& def = binding.def;
            const size_t max_p = static_cast<size_t>(std::clamp(def.max_particles, 1, k_max_pcf_particles));

            if (inst.emitter_accum.size() != def.emitters.size()) {
                inst.emitter_accum.assign(def.emitters.size(), 0.0f);
            }
            if (inst.emitter_fired.size() != def.emitters.size()) {
                inst.emitter_fired.assign(def.emitters.size(), false);
            }

            // 1. Emitters
            if (inst.emitting && vis.enabled) {
                if (!inst.initial_emitted) {
                    inst.initial_emitted = true;
                    if (def.initial_particles > 0) {
                        const int32_t clamped_init = std::min(def.initial_particles, static_cast<int32_t>(max_p));
                        const int32_t count = std::max<int32_t>(
                            1, static_cast<int32_t>(std::round(static_cast<float>(clamped_init) * rate_scale)));
                        for (int32_t n = 0; n < count && inst.particles.size() < max_p; ++n) {
                            spawn_one_particle(binding, cp_pos, cp_rot, inst);
                        }
                    }
                }

                for (size_t ei = 0; ei < def.emitters.size(); ++ei) {
                    const auto& em = def.emitters[ei];
                    if (em.kind == formats::PcfEmitterKind::Continuously) {
                        const bool started = (inst.elapsed + 1e-5f >= em.start_time);
                        const bool within_dur = (em.duration <= 0.0f) || (inst.elapsed < em.start_time + em.duration);
                        if (started && within_dur && em.emit_rate > 0.0f) {
                            // Carry only the fractional remainder. A full system drops missed emissions.
                            const float due = std::min(inst.emitter_accum[ei] + (em.emit_rate * rate_scale) * fdt,
                                                       static_cast<float>(max_p));
                            inst.emitter_accum[ei] = due - std::floor(due);
                            for (size_t n = 0; n < static_cast<size_t>(due) && inst.particles.size() < max_p; ++n) {
                                spawn_one_particle(binding, cp_pos, cp_rot, inst);
                            }
                        }
                    } else if (em.kind == formats::PcfEmitterKind::Instantaneously) {
                        if (!inst.emitter_fired[ei] && inst.elapsed + 1e-5f >= em.start_time) {
                            inst.emitter_fired[ei] = true;
                            if (em.num_to_emit > 0) {
                                const int32_t clamped_emit = std::min(em.num_to_emit, static_cast<int32_t>(max_p));
                                const int32_t count = std::max<int32_t>(
                                    1, static_cast<int32_t>(std::round(static_cast<float>(clamped_emit) * rate_scale)));
                                for (int32_t n = 0; n < count && inst.particles.size() < max_p; ++n) {
                                    spawn_one_particle(binding, cp_pos, cp_rot, inst);
                                }
                            }
                        }
                    }
                }
            }
            inst.elapsed += fdt;

            // One-shot swarms without an authored lifetime live until Stop or restart.
            // Keep the fallback lifetime for continuous effects and unsupported decay operators.
            const bool persistent =
                inst.emitting && ps.active && vis.enabled &&
                std::none_of(def.emitters.begin(), def.emitters.end(),
                             [](const auto& em) { return em.kind == formats::PcfEmitterKind::Continuously; }) &&
                std::none_of(def.initializers.begin(), def.initializers.end(),
                             [](const auto& init) { return init.kind == formats::PcfInitKind::LifetimeRandom; }) &&
                std::none_of(def.operators.begin(), def.operators.end(),
                             [](const auto& op) { return op.kind == formats::PcfOpKind::SequenceLifetime; });

            // 2. Forces & Operators per live particle
            size_t p_write = 0u;
            for (size_t pi = 0; pi < inst.particles.size(); ++pi) {
                PcfParticle& p = inst.particles[pi];
                p.prev_pos = p.pos;
                p.prev_vel = p.vel;
                p.prev_alpha = p.alpha;
                p.prev_size = p.size;
                p.prev_rot = p.rot;

                p.age += fdt;
                const float inv_life = 1.0f / std::max(p.lifetime, 1e-4f);
                const float u = p.age * inv_life;

                // Accumulate force accelerations
                glm::vec3 accel(0.0f);
                for (const auto& f : def.forces) {
                    switch (f.kind) {
                    case formats::PcfForceKind::RandomForce:
                        accel += rand_vec3(f.min_force, f.max_force);
                        break;
                    case formats::PcfForceKind::TwistAroundAxis: {
                        const glm::vec3 axis =
                            (glm::dot(f.min_force, f.min_force) > 1e-6f) ? glm::normalize(f.min_force)
                                                                         : glm::vec3(0.0f, 0.0f, 1.0f);
                        const glm::vec3 rel = p.pos - cp_pos[0];
                        const glm::vec3 tang = glm::cross(axis, rel);
                        const float tlen = glm::length(tang);
                        if (tlen > 1e-4f) {
                            accel += (tang / tlen) * f.amount;
                        }
                        break;
                    }
                    case formats::PcfForceKind::PullTowardsCp: {
                        const size_t cp = clamp_cp_index(f.cp_index);
                        const glm::vec3 to_cp = cp_pos[cp] - p.pos;
                        const float d = glm::length(to_cp);
                        if (d > 1e-4f) {
                            accel += (to_cp / d) * f.amount;
                        }
                        break;
                    }
                    case formats::PcfForceKind::Unknown:
                    default:
                        break;
                    }
                }

                bool killed = false;
                bool has_explicit_decay = false;
                float alpha_mult = 1.0f;

                for (const auto& op : def.operators) {
                    switch (op.kind) {
                    case formats::PcfOpKind::MovementMaxVelocity: {
                        const float speed = glm::length(p.vel);
                        if (op.max_velocity > 0.0f && speed > op.max_velocity) {
                            p.vel *= op.max_velocity / speed;
                        }
                        break;
                    }
                    case formats::PcfOpKind::MovementBasic: {
                        p.vel += (op.gravity + accel) * fdt;
                        if (op.drag > 0.0f) {
                            p.vel *= std::max(0.0f, 1.0f - op.drag * fdt);
                        }
                        p.pos += p.vel * fdt;
                        break;
                    }
                    case formats::PcfOpKind::AlphaFadeAndDecay: {
                        has_explicit_decay = true;
                        if (u >= 1.0f) {
                            killed = true;
                            break;
                        }
                        const float start_a = normalize_alpha_value(op.start_scale);
                        const float end_a = normalize_alpha_value(op.end_scale);
                        if (op.end_time < 1.0f - 1e-4f) {
                            // Source style: fade in [0, start_time], fade out [end_time, 1.0]
                            float a = start_a;
                            if (op.start_time > 1e-4f && u < op.start_time) {
                                a *= smooth_step01(0.0f, op.start_time, u);
                            }
                            if (u > op.end_time) {
                                const float ft = smooth_step01(op.end_time, 1.0f, u);
                                a = glm::mix(a, end_a, ft);
                            }
                            alpha_mult *= a;
                        } else {
                            // Fade smoothly over [start_time, end_time]
                            const float ft = smooth_step01(op.start_time, op.end_time, u);
                            alpha_mult *= glm::mix(start_a, end_a, ft);
                        }
                        break;
                    }
                    case formats::PcfOpKind::AlphaFadeInSimple:
                    case formats::PcfOpKind::AlphaFadeInRandom: {
                        const float end_t = (op.kind == formats::PcfOpKind::AlphaFadeInRandom)
                                                ? glm::mix(op.start_time, op.end_time, p.rand_seed)
                                                : op.end_time;
                        if (end_t > 1e-4f && u < end_t) {
                            alpha_mult *= std::clamp(u / end_t, 0.0f, 1.0f);
                        }
                        break;
                    }
                    case formats::PcfOpKind::AlphaFadeOutSimple:
                    case formats::PcfOpKind::AlphaFadeOutRandom: {
                        const float start_t = (op.kind == formats::PcfOpKind::AlphaFadeOutRandom)
                                                  ? glm::mix(op.start_time, op.end_time, p.rand_seed)
                                                  : op.start_time;
                        const float clamped_start = std::clamp(start_t, 0.0f, 0.999f);
                        if (u > clamped_start) {
                            const float ft = std::clamp((u - clamped_start) / (1.0f - clamped_start), 0.0f, 1.0f);
                            alpha_mult *= (1.0f - ft);
                        }
                        break;
                    }
                    case formats::PcfOpKind::RadiusScale: {
                        const float st = std::clamp(op.start_time, 0.0f, 1.0f);
                        const float et = std::clamp(op.end_time, st, 1.0f);
                        const float ft = (et > st + 1e-5f) ? std::clamp((u - st) / (et - st), 0.0f, 1.0f)
                                                           : (u >= et ? 1.0f : 0.0f);
                        p.size = std::max(0.05f, p.initial_size * glm::mix(op.start_scale, op.end_scale, ft));
                        break;
                    }
                    case formats::PcfOpKind::ColorFade: {
                        const float st = std::clamp(op.start_time, 0.0f, 1.0f);
                        const float et = std::clamp(op.end_time, st, 1.0f);
                        const float ft = (et > st + 1e-5f) ? std::clamp((u - st) / (et - st), 0.0f, 1.0f)
                                                           : (u >= et ? 1.0f : 0.0f);
                        const glm::vec3 target_c = srgb_color_to_linear(op.color_fade);
                        p.color = glm::mix(p.initial_color, target_c, ft);
                        break;
                    }
                    case formats::PcfOpKind::RotationBasic:
                        p.rot += p.rot_speed * fdt;
                        break;
                    case formats::PcfOpKind::RotationSpinRoll:
                        p.rot += glm::radians(op.spin_rate_deg) * fdt;
                        break;
                    case formats::PcfOpKind::PositionLockToCp: {
                        const size_t cp = clamp_cp_index(op.cp_index);
                        p.pos += cp_delta[cp];
                        break;
                    }
                    case formats::PcfOpKind::LifespanDecay:
                        has_explicit_decay = true;
                        if (p.age >= p.lifetime) {
                            killed = true;
                        }
                        break;
                    case formats::PcfOpKind::SequenceLifetime: {
                        const float clamped_u = std::clamp(u, 0.0f, 0.9999f);
                        uint32_t frame_total = std::max<uint32_t>(1u, binding.frame_count);
                        if (const auto* seq = find_sheet_sequence(binding, p.sequence_index);
                            seq && !seq->frames.empty()) {
                            frame_total = static_cast<uint32_t>(seq->frames.size());
                        }
                        const uint32_t fi =
                            std::min(frame_total - 1u, static_cast<uint32_t>(std::floor(clamped_u * static_cast<float>(frame_total))));
                        p.frame_index = static_cast<uint16_t>(std::min<uint32_t>(fi, 65535u));
                        break;
                    }
                    case formats::PcfOpKind::OscillateScalar: {
                        if (u >= op.start_time && u <= op.end_time) {
                            const float freq = glm::mix(op.freq_min, op.freq_max, p.rand_seed);
                            const float rate = glm::mix(op.rate_min, op.rate_max, p.rand_seed);
                            const float wave = std::sin(p.age * freq * k_two_pi);
                            if (op.field_id == 7 || op.field_id == 1) {
                                alpha_mult = std::clamp(alpha_mult + wave * rate * fdt, 0.0f, 1.0f);
                            } else {
                                p.size = std::max(0.05f, p.size + wave * rate * fdt);
                            }
                        }
                        break;
                    }
                    case formats::PcfOpKind::Unknown:
                    default:
                        break;
                    }
                    if (killed) break;
                }

                if (!killed && !persistent && !has_explicit_decay && p.age >= p.lifetime) {
                    killed = true;
                }
                if (killed) continue;

                p.alpha = std::clamp(p.initial_alpha * alpha_mult, 0.0f, 1.0f);

                if (p_write != pi) {
                    inst.particles[p_write] = p;
                }
                ++p_write;
            }
            inst.particles.resize(p_write);

            if (p_write > 0) {
                for (const auto& r : renderers_for(def)) {
                    requested += r.kind == formats::PcfRendererKind::Rope ? p_write - 1u : p_write;
                }
            }
            // Retain instance while still emitting or while particles remain alive
            if (inst.emitting || !inst.particles.empty()) {
                if (inst_write != idx) {
                    ps.instances[inst_write] = std::move(inst);
                }
                ++inst_write;
            }
        }
        ps.instances.resize(inst_write);
    }

    // Spread the remaining snapshot slots evenly across the live particles. In particular,
    // a large bank of fire emitters must not crowd out the teleporter that follows them.
    if (requested == 0 || m_effect_particles.size() >= cap) return;
    const size_t budget = std::min(requested, cap - m_effect_particles.size());
    size_t carry = requested / 2u;
    std::array<uint16_t, k_max_pcf_particles> indices;
    for (auto [h, id, wt, vis, ps] : view.each()) {
        const glm::vec3 ambient = lookup_effect_ambient(id.value);
        for (const auto& inst : ps.instances) {
            if (!inst.particles.empty() && m_effect_particles.size() < cap) {
                const auto& binding = m_pcf_systems[inst.binding_index];
                const auto& def = binding.def;
                const bool has_seq_lifetime =
                    std::any_of(def.operators.begin(), def.operators.end(),
                                [](const auto& op) { return op.kind == formats::PcfOpKind::SequenceLifetime; });
                const uint16_t base_flags = binding.is_additive ? k_particle_flag_additive : 0u;
                const glm::vec3 color_tint = binding.is_additive ? glm::vec3(1.0f) : ambient;

                for (const auto& r : renderers_for(def)) {
                    if (m_effect_particles.size() >= cap) break;

                    const bool rope = r.kind == formats::PcfRendererKind::Rope;
                    const size_t count = inst.particles.size() - (rope ? 1u : 0u);
                    carry += count * budget;
                    const size_t quota = carry / requested;
                    carry %= requested;
                    if (quota == 0) continue;

                    // Stable priorities keep surviving particles visible as older particles die.
                    // Scramble the seed so selection does not favor one end of the fade range.
                    if (!rope && quota < count) {
                        std::iota(indices.data(), indices.data() + count, uint16_t{ 0 });
                        const auto priority = [&](uint16_t index) {
                            return std::bit_cast<uint32_t>(inst.particles[index].rand_seed) * 0x9e3779b9u;
                        };
                        std::nth_element(indices.data(), indices.data() + quota, indices.data() + count,
                                         [&](uint16_t a, uint16_t b) { return priority(a) < priority(b); });
                    }
                    if (rope) {
                        // Decimate vertices instead of dropping disconnected segments.
                        const float r_scale = std::max(0.01f, r.radius_scale);
                        for (size_t pi = 0; pi < quota; ++pi) {
                            const PcfParticle& p0 = inst.particles[pi * count / quota];
                            const PcfParticle& p1 = inst.particles[(pi + 1u) * count / quota];
                            ParticleInstanceSnapshot dst{};
                            dst.prev_pos = p0.prev_pos;
                            dst.curr_pos = p0.pos;
                            dst.prev_end = p1.prev_pos;
                            dst.curr_end = p1.pos;
                            dst.color = p0.color * color_tint;
                            dst.prev_alpha = p0.prev_alpha;
                            dst.curr_alpha = p0.alpha;
                            dst.prev_size = p0.prev_size * r_scale;
                            dst.curr_size = p0.size * r_scale;
                            resolve_particle_uv_and_frame(binding, p0, has_seq_lifetime, r.animation_rate, dst.uv_rect,
                                                          dst.frame_index);
                            dst.material_index = binding.material_index;
                            dst.flags = static_cast<uint16_t>(base_flags | k_particle_flag_ribbon);
                            m_effect_particles.push_back(dst);
                        }
                    } else if (r.kind == formats::PcfRendererKind::Trail) {
                        const float r_scale = std::max(0.01f, r.radius_scale);
                        const float min_len = std::max(0.0f, r.min_length);
                        const float max_len = (r.max_length > min_len) ? r.max_length : std::max(min_len, 2000.0f);
                        for (size_t pi = 0; pi < quota; ++pi) {
                            const PcfParticle& p = inst.particles[quota == count ? pi : indices[pi]];

                            auto clamp_trail = [&](const glm::vec3& vel) noexcept -> glm::vec3 {
                                glm::vec3 tv = vel * fdt;
                                const float len = glm::length(tv);
                                if (len > 1e-4f) {
                                    const float cl = std::clamp(len, min_len, max_len);
                                    return tv * (cl / len);
                                }
                                return (min_len > 1e-4f) ? glm::vec3(0.0f, 0.0f, min_len) : glm::vec3(0.0f);
                            };

                            ParticleInstanceSnapshot dst{};
                            dst.prev_pos = p.prev_pos;
                            dst.curr_pos = p.pos;
                            dst.prev_end = p.prev_pos - clamp_trail(p.prev_vel);
                            dst.curr_end = p.pos - clamp_trail(p.vel);
                            dst.color = p.color * color_tint;
                            dst.prev_alpha = p.prev_alpha;
                            dst.curr_alpha = p.alpha;
                            dst.prev_size = p.prev_size * r_scale;
                            dst.curr_size = p.size * r_scale;
                            resolve_particle_uv_and_frame(binding, p, has_seq_lifetime, r.animation_rate, dst.uv_rect,
                                                          dst.frame_index);
                            dst.material_index = binding.material_index;
                            dst.flags = static_cast<uint16_t>(base_flags | k_particle_flag_ribbon);
                            m_effect_particles.push_back(dst);
                        }
                    } else {
                        // AnimatedSprites (or Unknown fallback)
                        const bool world_aligned = (r.orientation_type == 2);
                        const uint16_t sprite_flags =
                            world_aligned ? static_cast<uint16_t>(base_flags | k_particle_flag_world_aligned)
                                          : base_flags;
                        const float r_scale = std::max(0.01f, r.radius_scale);
                        for (size_t pi = 0; pi < quota; ++pi) {
                            const PcfParticle& p = inst.particles[quota == count ? pi : indices[pi]];
                            ParticleInstanceSnapshot dst{};
                            dst.prev_pos = p.prev_pos;
                            dst.curr_pos = p.pos;
                            if (world_aligned) {
                                dst.prev_end = glm::vec3(0.0f, 0.0f, 1.0f);
                                dst.curr_end = glm::vec3(0.0f, 0.0f, 1.0f);
                            }
                            dst.color = p.color * color_tint;
                            dst.prev_alpha = p.prev_alpha;
                            dst.curr_alpha = p.alpha;
                            dst.prev_size = p.prev_size * r_scale;
                            dst.curr_size = p.size * r_scale;
                            dst.prev_rot = p.prev_rot;
                            dst.curr_rot = p.rot;
                            resolve_particle_uv_and_frame(binding, p, has_seq_lifetime, r.animation_rate, dst.uv_rect,
                                                          dst.frame_index);
                            dst.material_index = binding.material_index;
                            dst.flags = sprite_flags;
                            m_effect_particles.push_back(dst);
                        }
                    }
                }
            }
        }
    }
}

} // namespace slw::sim
