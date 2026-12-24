#pragma once

#include <array>
#include <atomic>
#include <cstdint>

namespace slw::sim {

// Lock-free SPSC triple buffer (Spec v3.1 Section 8.2):
// - Sim thread owns m_writeIdx and publishes completed snapshots into m_shared.
// - Render thread owns m_readIdx and acquires the newest published snapshot without blocking.
template <typename T>
class TripleBuffer {
public:
    TripleBuffer() = default;

    TripleBuffer(const TripleBuffer&) = delete;
    TripleBuffer& operator=(const TripleBuffer&) = delete;

    // Sim thread: mutable reference to the private back buffer.
    [[nodiscard]] T& WriteBuffer() noexcept { return m_buffers[m_writeIdx]; }

    // Sim thread: atomically swaps the private back buffer into the shared middle slot and marks dirty.
    void Publish() noexcept {
        const uint8_t desired = static_cast<uint8_t>(m_writeIdx | kDirtyBit);
        const uint8_t prev = m_shared.exchange(desired, std::memory_order_acq_rel);
        m_writeIdx = static_cast<uint8_t>(prev & kIndexMask);
    }

    // Render thread: if a newer snapshot has been published, swaps it into m_readIdx and returns true.
    [[nodiscard]] bool Acquire() noexcept {
        const uint8_t cur = m_shared.load(std::memory_order_relaxed);
        if ((cur & kDirtyBit) == 0u) {
            return false;
        }
        const uint8_t desired = static_cast<uint8_t>(m_readIdx & kIndexMask);
        const uint8_t prev = m_shared.exchange(desired, std::memory_order_acq_rel);
        m_readIdx = static_cast<uint8_t>(prev & kIndexMask);
        return true;
    }

    // Render thread: const reference to the currently owned read slot.
    [[nodiscard]] const T& ReadBuffer() const noexcept { return m_buffers[m_readIdx]; }

private:
    static constexpr uint8_t kIndexMask = 0x03u;
    static constexpr uint8_t kDirtyBit  = 0x04u;

    std::array<T, 3> m_buffers{};
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
    alignas(64) std::atomic<uint8_t> m_shared{ 1u }; // Middle slot index 1, initially clean
    alignas(64) uint8_t m_writeIdx = 0u;             // Owned exclusively by Sim thread
    alignas(64) uint8_t m_readIdx = 2u;              // Owned exclusively by Render thread
#ifdef _MSC_VER
#pragma warning(pop)
#endif
};

} // namespace slw::sim
