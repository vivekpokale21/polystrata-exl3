// fork/ckpt_ring.cpp - see ckpt_ring.hpp.
#include "ckpt_ring.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include <cuda_runtime.h>
#include "strata/poly/cpu_topology.hpp"

namespace strata::poly {

namespace {
constexpr size_t kBatchBytes = CkptRing::kBytes / 8;   // a batch closes once its copies hold this much
void ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("checkpoint copy: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace

CkptRing::~CkptRing() {
    try {
        end(false);
    } catch (...) {
    }
    for (void* e : events_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    if (buf_) cudaFreeHost(buf_);
}

void CkptRing::begin(int device, void* stream) {
    if (on_) return;
    device_ = device;
    stream_ = stream;
    if (!buf_) {
        void* p = nullptr;
        ok(cudaMallocHost(&p, kBytes), "pinned ring");
        buf_ = (uint8_t*) p;
    }
    head_ = tail_ = open_bytes_ = 0;
    stop_ = false;
    error_.clear();
    worker_ = std::thread([this] { run(); });
    on_ = true;
}

void CkptRing::copy(uint8_t* to, const void* from, size_t bytes) {
    const size_t piece_most = kBytes / 4;
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(piece_most, bytes - done);
        size_t at = head_;
        if (at % kBytes + n > kBytes) at += kBytes - at % kBytes;   // (not across the end)
        {
            std::unique_lock<std::mutex> l(m_);
            if (at + n - tail_ > kBytes) {
                l.unlock();
                close();   // (the open copies hold space too)
                l.lock();
                cv_.wait(l, [&] { return at + n - tail_ <= kBytes || !error_.empty(); });
                if (!error_.empty()) throw std::runtime_error("checkpoint copy: " + error_);
            }
        }
        ok(cudaMemcpyAsync(buf_ + at % kBytes, (const uint8_t*) from + done, n, cudaMemcpyDeviceToHost,
                           (cudaStream_t) stream_),
           "save state");
        open_.push_back({to + done, at, n});
        head_ = at + n;
        open_bytes_ += n;
        done += n;
    }
    if (open_bytes_ >= kBatchBytes) close();
}

void CkptRing::close() {
    if (!on_ || open_.empty()) return;
    void* ev = nullptr;
    {
        std::lock_guard<std::mutex> l(m_);
        if (!events_.empty()) ev = events_.back(), events_.pop_back();
    }
    if (!ev) {
        cudaEvent_t e = nullptr;
        ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync), "event");
        ev = e;
    }
    ok(cudaEventRecord((cudaEvent_t) ev, (cudaStream_t) stream_), "event");
    {
        std::lock_guard<std::mutex> l(m_);
        queue_.push_back({std::move(open_), ev, head_});
    }
    open_.clear();
    open_bytes_ = 0;
    cv_.notify_all();
}

void CkptRing::run() {
    lower_background_thread_priority();
    const cudaError_t de = cudaSetDevice(device_);
    for (;;) {
        Batch b;
        {
            std::unique_lock<std::mutex> l(m_);
            cv_.wait(l, [&] { return !queue_.empty() || stop_; });
            if (queue_.empty()) return;
            b = std::move(queue_.front());
            queue_.pop_front();
        }
        const cudaError_t e = de != cudaSuccess ? de : cudaEventSynchronize((cudaEvent_t) b.ev);
        if (e == cudaSuccess)
            for (const Copy& c : b.copies) std::memcpy(c.to, buf_ + c.at % kBytes, c.n);
        {
            std::lock_guard<std::mutex> l(m_);
            if (e != cudaSuccess && error_.empty()) error_ = cudaGetErrorString(e);
            tail_ = b.end;
            events_.push_back(b.ev);
        }
        cv_.notify_all();
    }
}

void CkptRing::end(bool rethrow) {
    if (!on_) return;
    std::string err;
    try {
        close();
    } catch (const std::exception& x) {
        err = x.what();
    }
    {
        std::lock_guard<std::mutex> l(m_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    on_ = false;
    open_.clear();
    open_bytes_ = 0;
    for (const Batch& b : queue_) events_.push_back(b.ev);   // (only after an error)
    queue_.clear();
    if (err.empty()) err = error_;
    if (rethrow && !err.empty()) throw std::runtime_error("checkpoint copy: " + err);
}

}  // namespace strata::poly
