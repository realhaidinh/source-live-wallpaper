#pragma once

#include <array>
#include <atomic>
#include <cstdint>

namespace slw::sim {

// Lock-free SPSC triple buffer (Spec v3.1 Section 8.2):
// - Sim thread owns m_write_idx and publishes completed snapshots into m_shared.
// - Render thread owns m_read_idx and acquires the newest published snapshot without blocking.
template <typename T>
class TripleBuffer {
public:
    TripleBuffer() = default;

    TripleBuffer(const TripleBuffer&) = delete;
    TripleBuffer& operator=(const TripleBuffer&) = delete;

    // Sim thread: mutable reference to the private back buffer.
    [[nodiscard]] T& write_buffer() noexcept { return m_buffers[m_write_idx]; }

    // Sim thread: atomically swaps the private back buffer into the shared middle slot and marks dirty.
    void publish() noexcept {
        const uint8_t desired = static_cast<uint8_t>(m_write_idx | k_dirty_bit);
        const uint8_t prev = m_shared.exchange(desired, std::memory_order_acq_rel);
        m_write_idx = static_cast<uint8_t>(prev & k_index_mask);
    }

    // Render thread: if a newer snapshot has been published, swaps it into m_read_idx and returns true.
    [[nodiscard]] bool acquire() noexcept {
        const uint8_t cur = m_shared.load(std::memory_order_relaxed);
        if ((cur & k_dirty_bit) == 0u) {
            return false;
        }
        const uint8_t desired = static_cast<uint8_t>(m_read_idx & k_index_mask);
        const uint8_t prev = m_shared.exchange(desired, std::memory_order_acq_rel);
        m_read_idx = static_cast<uint8_t>(prev & k_index_mask);
        return true;
    }

    // Render thread: const reference to the currently owned read slot.
    [[nodiscard]] const T& read_buffer() const noexcept { return m_buffers[m_read_idx]; }

private:
    static constexpr uint8_t k_index_mask = 0x03u;
    static constexpr uint8_t k_dirty_bit = 0x04u;

    std::array<T, 3> m_buffers{};
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
    alignas(64) std::atomic<uint8_t> m_shared{ 1u }; // Middle slot index 1, initially clean
    alignas(64) uint8_t m_write_idx = 0u;            // Owned exclusively by Sim thread
    alignas(64) uint8_t m_read_idx = 2u;             // Owned exclusively by Render thread
#ifdef _MSC_VER
#pragma warning(pop)
#endif
};

} // namespace slw::sim
