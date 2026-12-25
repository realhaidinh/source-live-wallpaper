#include "slw/core/thread_pool.hpp"

#include <algorithm>
#include <cassert>

namespace slw {

namespace {
thread_local bool t_is_worker_thread = false;
} // namespace

uint32_t ThreadPool::compute_default_worker_count() noexcept {
    const uint32_t hw = std::thread::hardware_concurrency();
    const uint32_t base = std::max(hw, 4u);
    return std::clamp(base - 2u, 2u, 16u);
}

bool ThreadPool::is_current_thread_worker() noexcept {
    return t_is_worker_thread;
}

ThreadPool::ThreadPool(uint32_t worker_count) {
    const uint32_t count = (worker_count == 0u) ? compute_default_worker_count() : worker_count;
    m_workers.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        m_workers.emplace_back([this](std::stop_token st) { worker_loop(st); });
    }
}

ThreadPool::~ThreadPool() {
    for (auto& w : m_workers) {
        w.request_stop();
    }
    m_queue_cv.notify_all();
    m_workers.clear();
}

void ThreadPool::submit(Job job, JobPriority priority) {
    assert(job.fn != nullptr && "Submitted job must have a valid function pointer");
    {
        std::scoped_lock lock(m_queue_mutex);
        if (priority == JobPriority::High) {
            m_high_queue.push_back(job);
        } else {
            m_bg_queue.push_back(job);
        }
    }
    m_queue_cv.notify_one();
}

bool ThreadPool::try_pop_high_job(Job& out_job) {
    std::scoped_lock lock(m_queue_mutex);
    if (m_high_queue.empty()) {
        return false;
    }
    out_job = m_high_queue.front();
    m_high_queue.pop_front();
    return true;
}

void ThreadPool::execute_job(const Job& job) noexcept {
    job.fn(job.data);
    if (job.counter != nullptr) {
        job.counter->decrement();
    }
}

void ThreadPool::wait(JobCounter& counter, JobPriority counter_priority) {
    // Spec v3.1 Section 8.1 invariant: workers must never block waiting on counters.
    assert(!t_is_worker_thread && "ThreadPool::wait() must never be called from inside a worker job!");

    if (counter_priority == JobPriority::High) {
        for (;;) {
            if (counter.is_complete()) {
                return;
            }
            Job help_job{};
            if (!try_pop_high_job(help_job)) {
                break;
            }
            execute_job(help_job);
        }
    }

    std::unique_lock lock(counter.mutex);
    counter.cv.wait(lock, [&counter] { return counter.remaining == 0; });
}

void ThreadPool::worker_loop(std::stop_token stop_token) {
    t_is_worker_thread = true;

    while (true) {
        Job job{};
        {
            std::unique_lock lock(m_queue_mutex);
            m_queue_cv.wait(lock, stop_token, [this] { return !m_high_queue.empty() || !m_bg_queue.empty(); });

            if (!m_high_queue.empty()) {
                job = m_high_queue.front();
                m_high_queue.pop_front();
            } else if (!m_bg_queue.empty()) {
                job = m_bg_queue.front();
                m_bg_queue.pop_front();
            } else if (stop_token.stop_requested()) {
                break;
            } else {
                continue;
            }
        }

        execute_job(job);
    }

    t_is_worker_thread = false;
}

} // namespace slw
