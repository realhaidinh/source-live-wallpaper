#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace slw {

// Overlapping pause reasons tracked as a bitmask so multiple simultaneous triggers
// (e.g. session lock + battery + fullscreen) never prematurely resume rendering.
enum class PauseReason : uint32_t {
    None                 = 0u,
    Manual               = 1u << 0u,
    OccludedOrFullscreen = 1u << 1u,
    NotificationState    = 1u << 2u,
    SessionLocked        = 1u << 3u,
    SessionInactive      = 1u << 4u,
    DisplayOff           = 1u << 5u,
    SystemSuspended      = 1u << 6u,
    OnBattery            = 1u << 7u,
    DeviceLostLimit      = 1u << 8u,
    FatalError           = 1u << 9u,
};

[[nodiscard]] constexpr uint32_t ToBit(PauseReason r) noexcept {
    return static_cast<uint32_t>(r);
}

[[nodiscard]] inline std::string FormatPauseReasons(uint32_t mask) {
    if (mask == 0u) return "none";
    std::string out;
    auto add = [&](PauseReason r, const char* name) {
        if ((mask & ToBit(r)) != 0u) {
            if (!out.empty()) out += "|";
            out += name;
        }
    };
    add(PauseReason::Manual, "manual");
    add(PauseReason::OccludedOrFullscreen, "occluded/fullscreen");
    add(PauseReason::NotificationState, "d3d/presentation");
    add(PauseReason::SessionLocked, "locked");
    add(PauseReason::SessionInactive, "session-inactive");
    add(PauseReason::DisplayOff, "display-off");
    add(PauseReason::SystemSuspended, "suspended");
    add(PauseReason::OnBattery, "battery");
    add(PauseReason::DeviceLostLimit, "device-lost-limit");
    add(PauseReason::FatalError, "error");
    return out;
}

class PauseState {
public:
    // Returns true if paused/running state toggled.
    bool SetReason(PauseReason reason, bool active) noexcept {
        const uint32_t bit = ToBit(reason);
        const uint32_t prev = active
            ? m_mask.fetch_or(bit, std::memory_order_acq_rel)
            : m_mask.fetch_and(~bit, std::memory_order_acq_rel);
        const uint32_t next = active ? (prev | bit) : (prev & ~bit);
        return (prev != 0u) != (next != 0u);
    }

    bool ToggleReason(PauseReason reason) noexcept {
        const uint32_t bit = ToBit(reason);
        const uint32_t prev = m_mask.fetch_xor(bit, std::memory_order_acq_rel);
        const uint32_t next = prev ^ bit;
        return (prev != 0u) != (next != 0u);
    }

    [[nodiscard]] bool HasReason(PauseReason reason) const noexcept {
        return (m_mask.load(std::memory_order_acquire) & ToBit(reason)) != 0u;
    }

    [[nodiscard]] bool IsPaused() const noexcept {
        return m_mask.load(std::memory_order_acquire) != 0u;
    }

    [[nodiscard]] uint32_t Reasons() const noexcept {
        return m_mask.load(std::memory_order_acquire);
    }

private:
    std::atomic<uint32_t> m_mask{ 0u };
};

} // namespace slw
