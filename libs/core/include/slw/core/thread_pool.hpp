#pragma once

#include <atomic>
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
    std::atomic<uint32_t> remaining{ 0 };
    std::mutex mutex;
    std::condition_variable cv;

    void Increment(uint32_t delta = 1) noexcept {
        remaining.fetch_add(delta, std::memory_order_relaxed);
    }

    void Decrement() noexcept {
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::scoped_lock lock(mutex);
            cv.notify_all();
        }
    }

    [[nodiscard]] bool IsComplete() const noexcept {
        return remaining.load(std::memory_order_acquire) == 0;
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
// - Jobs MUST NEVER call Wait() or ParallelFor() (enforced by assert).
// - Non-worker callers waiting on High counters may help execute pending High jobs.
class ThreadPool {
public:
    explicit ThreadPool(uint32_t workerCount = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void Submit(Job job, JobPriority priority = JobPriority::Background);

    // Blocks a non-worker thread until counter reaches 0.
    // When counterPriority == JobPriority::High, the caller helps drain High jobs while waiting.
    void Wait(JobCounter& counter, JobPriority counterPriority = JobPriority::Background);

    // Splits [0, count) into chunks of size grainSize and waits for completion.
    // Must only be called from non-worker threads (e.g. Loader, Render, Sim).
    template <typename Fn>
    void ParallelFor(uint32_t count, uint32_t grainSize, JobPriority priority, Fn&& fn) {
        if (count == 0) {
            return;
        }
        const uint32_t effectiveGrain = grainSize == 0 ? 1u : grainSize;
        const uint32_t chunkCount = (count + effectiveGrain - 1u) / effectiveGrain;

        if (chunkCount == 1u) {
            fn(0u, count);
            return;
        }

        struct ChunkCtx {
            Fn* fn;
            uint32_t begin;
            uint32_t end;
        };

        std::vector<ChunkCtx> contexts;
        contexts.reserve(chunkCount);

        JobCounter counter;
        counter.Increment(chunkCount);

        for (uint32_t i = 0; i < chunkCount; ++i) {
            const uint32_t begin = i * effectiveGrain;
            const uint32_t end = (begin + effectiveGrain < count) ? (begin + effectiveGrain) : count;
            contexts.push_back(ChunkCtx{ &fn, begin, end });
        }

        for (auto& ctx : contexts) {
            Job job{};
            job.fn = [](void* raw) {
                auto* c = static_cast<ChunkCtx*>(raw);
                (*c->fn)(c->begin, c->end);
            };
            job.data = &ctx;
            job.counter = &counter;
            Submit(job, priority);
        }

        Wait(counter, priority);
    }

    [[nodiscard]] uint32_t WorkerCount() const noexcept {
        return static_cast<uint32_t>(m_workers.size());
    }

    [[nodiscard]] static bool IsCurrentThreadWorker() noexcept;
    [[nodiscard]] static uint32_t ComputeDefaultWorkerCount() noexcept;

private:
    void WorkerLoop(std::stop_token stopToken);
    bool TryPopHighJob(Job& outJob);
    static void ExecuteJob(const Job& job) noexcept;

    std::mutex m_queueMutex;
    std::condition_variable_any m_queueCv;
    std::deque<Job> m_highQueue;
    std::deque<Job> m_bgQueue;
    std::vector<std::jthread> m_workers;
};

} // namespace slw
