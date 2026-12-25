#include "slw/sim/entity_io.hpp"

#include "slw/core/log.hpp"
#include "slw/core/string_util.hpp"

#include <algorithm>

namespace slw::sim {

void EntityIoQueue::clear() noexcept {
    m_heap.clear();
    m_heap.shrink_to_fit();
    m_next_seq = 1;
}

void EntityIoQueue::schedule(double fire_time, uint32_t activator_id, uint32_t caller_id, std::string target,
                             std::string input, std::string parameter) {

    if (m_heap.size() >= k_max_pending_events) {
        log::warn("EntityIoQueue reached cap ({}); dropping event '{}' -> '{}'", k_max_pending_events, input, target);
        return;
    }

    SimIoEvent ev{};
    ev.fire_time = fire_time;
    ev.seq = m_next_seq++;
    ev.activator_id = activator_id;
    ev.caller_id = caller_id;
    ev.target = std::move(target);
    ev.input = std::move(input);
    ev.parameter = std::move(parameter);
    m_heap.push_back(std::move(ev));
    std::push_heap(m_heap.begin(), m_heap.end(), SimIoEvent::Greater{});
}

void EntityIoQueue::fire_output_list(double now, uint32_t activator_id, uint32_t caller_id,
                                     std::vector<formats::EntityOutput>& outputs, std::string_view output_name,
                                     std::string_view default_param) {

    for (auto& out : outputs) {
        if (!util::equals_ignore_case(out.output_name, output_name)) continue;
        if (out.times_to_fire == 0) continue;
        if (out.target.empty() || out.input.empty()) continue;

        if (out.times_to_fire > 0) {
            out.times_to_fire -= 1;
        }
        const double delay = (out.delay > 0.0f) ? static_cast<double>(out.delay) : 0.0;
        schedule(now + delay, activator_id, caller_id, out.target, out.input,
                 out.parameter.empty() ? std::string(default_param) : out.parameter);
    }
}

bool EntityIoQueue::has_ready(double now) const noexcept {
    // Allow 1e-6 s slack so float32 EntityOutput delays (e.g. 0.1f -> 0.10000000149) fire on exact 20 Hz ticks.
    return !m_heap.empty() && m_heap.front().fire_time <= now + 1e-6;
}

SimIoEvent EntityIoQueue::pop_ready() {
    if (m_heap.empty()) return SimIoEvent{};
    std::pop_heap(m_heap.begin(), m_heap.end(), SimIoEvent::Greater{});
    SimIoEvent ev = std::move(m_heap.back());
    m_heap.pop_back();
    return ev;
}

bool target_name_matches(std::string_view pattern, std::string_view name) noexcept {
    if (pattern.empty() || name.empty()) return false;
    if (pattern.back() == '*') {
        const std::string_view prefix = pattern.substr(0, pattern.size() - 1);
        return util::starts_with_ignore_case(name, prefix);
    }
    return util::equals_ignore_case(pattern, name);
}

} // namespace slw::sim
