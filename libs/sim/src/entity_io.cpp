#include "slw/sim/entity_io.hpp"

#include <algorithm>
#include <cctype>

namespace slw::sim {

namespace {

bool EqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

} // namespace

void EntityIoQueue::Clear() noexcept {
    m_heap.clear();
    m_nextSeq = 1;
}

void EntityIoQueue::Schedule(
    double fireTime,
    uint32_t activatorId,
    uint32_t callerId,
    std::string target,
    std::string input,
    std::string parameter) {

    SimIoEvent ev{};
    ev.fireTime = fireTime;
    ev.seq = m_nextSeq++;
    ev.activatorId = activatorId;
    ev.callerId = callerId;
    ev.target = std::move(target);
    ev.input = std::move(input);
    ev.parameter = std::move(parameter);
    m_heap.push_back(std::move(ev));
    std::push_heap(m_heap.begin(), m_heap.end(), SimIoEvent::Greater{});
}

void EntityIoQueue::FireOutputList(
    double now,
    uint32_t activatorId,
    uint32_t callerId,
    std::vector<formats::EntityOutput>& outputs,
    std::string_view outputName,
    std::string_view defaultParam) {

    for (auto& out : outputs) {
        if (!EqualsIgnoreCase(out.outputName, outputName)) continue;
        if (out.timesToFire == 0) continue;
        if (out.target.empty() || out.input.empty()) continue;

        if (out.timesToFire > 0) {
            out.timesToFire -= 1;
        }
        const double delay = (out.delay > 0.0f) ? static_cast<double>(out.delay) : 0.0;
        const std::string param = out.parameter.empty() ? std::string(defaultParam) : out.parameter;
        Schedule(now + delay, activatorId, callerId, out.target, out.input, param);
    }
}

bool EntityIoQueue::HasReady(double now) const noexcept {
    // Allow 1e-6 s slack so float32 EntityOutput delays (e.g. 0.1f -> 0.10000000149) fire on exact 20 Hz ticks.
    return !m_heap.empty() && m_heap.front().fireTime <= now + 1e-6;
}

SimIoEvent EntityIoQueue::PopReady() {
    if (m_heap.empty()) return SimIoEvent{};
    std::pop_heap(m_heap.begin(), m_heap.end(), SimIoEvent::Greater{});
    SimIoEvent ev = std::move(m_heap.back());
    m_heap.pop_back();
    return ev;
}

bool TargetNameMatches(std::string_view pattern, std::string_view name) noexcept {
    if (pattern.empty() || name.empty()) return false;
    if (pattern.back() == '*') {
        const std::string_view prefix = pattern.substr(0, pattern.size() - 1);
        if (name.size() < prefix.size()) return false;
        return EqualsIgnoreCase(prefix, name.substr(0, prefix.size()));
    }
    return EqualsIgnoreCase(pattern, name);
}

} // namespace slw::sim
