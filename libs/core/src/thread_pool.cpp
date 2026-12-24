#include "slw/core/thread_pool.hpp"

#include <algorithm>
#include <cassert>

namespace slw {

namespace {
thread_local bool t_isWorkerThread = false;
} // namespace

uint32_t ThreadPool::ComputeDefaultWorkerCount() noexcept {
    const uint32_t hw = std::thread::hardware_concurrency();
    const uint32_t base = std::max(hw, 4u);
    return std::clamp(base - 2u, 2u, 8u);
}

bool ThreadPool::IsCurrentThreadWorker() noexcept {
    return t_isWorkerThread;
}

ThreadPool::ThreadPool(uint32_t workerCount) {
    const uint32_t count = (workerCount == 0u) ? ComputeDefaultWorkerCount() : workerCount;
    m_workers.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        m_workers.emplace_back([this](std::stop_token st) { WorkerLoop(st); });
    }
}

ThreadPool::~ThreadPool() {
    for (auto& w : m_workers) {
        w.request_stop();
    }
    m_queueCv.notify_all();
    m_workers.clear();
}

void ThreadPool::Submit(Job job, JobPriority priority) {
    assert(job.fn != nullptr && "Submitted job must have a valid function pointer");
    {
        std::scoped_lock lock(m_queueMutex);
        if (priority == JobPriority::High) {
            m_highQueue.push_back(job);
        } else {
            m_bgQueue.push_back(job);
        }
    }
    m_queueCv.notify_one();
}

bool ThreadPool::TryPopHighJob(Job& outJob) {
    std::scoped_lock lock(m_queueMutex);
    if (m_highQueue.empty()) {
        return false;
    }
    outJob = m_highQueue.front();
    m_highQueue.pop_front();
    return true;
}

void ThreadPool::ExecuteJob(const Job& job) noexcept {
    job.fn(job.data);
    if (job.counter != nullptr) {
        job.counter->Decrement();
    }
}

void ThreadPool::Wait(JobCounter& counter, JobPriority counterPriority) {
    // Spec v3.1 Section 8.1 invariant: workers must never block waiting on counters.
    assert(!t_isWorkerThread && "ThreadPool::Wait() must never be called from inside a worker job!");

    while (!counter.IsComplete()) {
        if (counterPriority == JobPriority::High) {
            Job helpJob{};
            if (TryPopHighJob(helpJob)) {
                ExecuteJob(helpJob);
                continue;
            }
        }

        std::unique_lock lock(counter.mutex);
        counter.cv.wait(lock, [&counter] { return counter.IsComplete(); });
    }
}

void ThreadPool::WorkerLoop(std::stop_token stopToken) {
    t_isWorkerThread = true;

    while (true) {
        Job job{};
        {
            std::unique_lock lock(m_queueMutex);
            m_queueCv.wait(lock, stopToken, [this] {
                return !m_highQueue.empty() || !m_bgQueue.empty();
            });

            if (!m_highQueue.empty()) {
                job = m_highQueue.front();
                m_highQueue.pop_front();
            } else if (!m_bgQueue.empty()) {
                job = m_bgQueue.front();
                m_bgQueue.pop_front();
            } else if (stopToken.stop_requested()) {
                break;
            } else {
                continue;
            }
        }

        ExecuteJob(job);
    }

    t_isWorkerThread = false;
}

} // namespace slw
