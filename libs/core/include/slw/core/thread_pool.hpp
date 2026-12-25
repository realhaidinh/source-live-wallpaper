#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace slw {

enum class JobPriority : uint8_t {
    High = 0,
    Background = 1,
};

struct JobCounter {
    uint32_t remaining = 0;
    mutable std::mutex mutex;
    std::condition_variable cv;

    void increment(uint32_t delta = 1) noexcept {
        std::scoped_lock lock(mutex);
        remaining += delta;
    }

    void decrement() noexcept {
        std::scoped_lock lock(mutex);
        if (--remaining == 0) {
            cv.notify_all();
        }
    }

    [[nodiscard]] bool is_complete() const noexcept {
        std::scoped_lock lock(mutex);
        return remaining == 0;
    }
};

struct Job {
    using Fn = void (*)(void*);
    Fn fn = nullptr;
    void* data = nullptr;
    JobCounter* counter = nullptr;
};

// Simple priority thread pool per Spec v3.1 Section 8.1:
// - Two queues: High and Background.
// - Worker count defaults to clamp(max(hardware_concurrency, 4) - 2, 2, 8).
// - Jobs MUST NEVER call wait() or parallel_for() (enforced by assert).
// - Non-worker callers waiting on High counters may help execute pending High jobs.
class ThreadPool {
public:
    explicit ThreadPool(uint32_t worker_count = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void submit(Job job, JobPriority priority = JobPriority::Background);

    // Blocks a non-worker thread until counter reaches 0.
    // When counter_priority == JobPriority::High, the caller helps drain High jobs while waiting.
    void wait(JobCounter& counter, JobPriority counter_priority = JobPriority::Background);

    // Splits [0, count) into chunks of size grain_size and waits for completion.
    // Must only be called from non-worker threads (e.g. Loader, Render, Sim).
    template <typename Fn>
    void parallel_for(uint32_t count, uint32_t grain_size, JobPriority priority, Fn&& fn) {
        if (count == 0) {
            return;
        }
        const uint32_t effective_grain = grain_size == 0 ? 1u : grain_size;
        const uint32_t chunk_count = (count + effective_grain - 1u) / effective_grain;

        if (chunk_count == 1u) {
            fn(0u, count);
            return;
        }

        struct ChunkCtx {
            Fn* fn = nullptr;
            uint32_t begin = 0;
            uint32_t end = 0;
        };

        constexpr uint32_t k_inline_chunks = 32u;
        std::array<ChunkCtx, k_inline_chunks> inline_contexts{};
        std::vector<ChunkCtx> heap_contexts;
        ChunkCtx* contexts = inline_contexts.data();
        if (chunk_count > k_inline_chunks) {
            heap_contexts.resize(chunk_count);
            contexts = heap_contexts.data();
        }

        JobCounter counter;
        counter.increment(chunk_count);

        for (uint32_t i = 0; i < chunk_count; ++i) {
            const uint32_t begin = i * effective_grain;
            const uint32_t end = (begin + effective_grain < count) ? (begin + effective_grain) : count;
            contexts[i] = ChunkCtx{ &fn, begin, end };
        }

        for (uint32_t i = 0; i < chunk_count; ++i) {
            Job job{};
            job.fn = [](void* raw) {
                auto* c = static_cast<ChunkCtx*>(raw);
                (*c->fn)(c->begin, c->end);
            };
            job.data = &contexts[i];
            job.counter = &counter;
            submit(job, priority);
        }

        wait(counter, priority);
    }

    [[nodiscard]] uint32_t worker_count() const noexcept { return static_cast<uint32_t>(m_workers.size()); }

    [[nodiscard]] static bool is_current_thread_worker() noexcept;
    [[nodiscard]] static uint32_t compute_default_worker_count() noexcept;

private:
    void worker_loop(std::stop_token stop_token);
    bool try_pop_high_job(Job& out_job);
    static void execute_job(const Job& job) noexcept;

    std::mutex m_queue_mutex;
    std::condition_variable_any m_queue_cv;
    std::deque<Job> m_high_queue;
    std::deque<Job> m_bg_queue;
    std::vector<std::jthread> m_workers;
};

} // namespace slw
