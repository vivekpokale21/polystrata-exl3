// fork/ple_keepalive.hpp - a page of a file read every `period` while rows are asked for often: an NVMe SSD slows
// within milliseconds of no command (its power states), and decode asks for its PLE rows once a token, several ms
// apart.  A page a millisecond while tokens come keeps
// those reads fast; once no rows were asked for within `window` it stops, and the SSD may sleep (PleReader's own
// keep-alive, set_keepalive, has a longer period and window, for between turns).  Reads only: same bits.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

#include "strata/platform/direct_file.hpp"

namespace strata::poly {

class PleKeepAlive {
public:
    PleKeepAlive() = default;
    PleKeepAlive(const PleKeepAlive&) = delete;
    PleKeepAlive& operator=(const PleKeepAlive&) = delete;
    ~PleKeepAlive() { stop(); }

    /// Read pages of [first, first + bytes) of `path`, one every `period_ms` while poke() came within `window_ms`.
    /// False (nothing runs) when the period is 0 or the file does not open unbuffered.
    bool start(const std::string& path, uint64_t first, uint64_t bytes, double period_ms, double window_ms) {
        stop();
        if (period_ms <= 0 || window_ms <= 0) return false;
        const uint64_t P = strata::platform::DirectFile::alignment();
        page0_ = (first + P - 1) / P;
        pages_ = (first + bytes) / P > page0_ ? (first + bytes) / P - page0_ : 0;
        std::string err;
        if (pages_ == 0 || !file_.open(path, err)) return false;
        buf_ = strata::platform::DirectFile::alloc_aligned(P);
        if (buf_ == nullptr) {
            file_.close();
            return false;
        }
        period_us_ = period_ms * 1000.0;
        window_us_ = window_ms * 1000.0;
        last_poke_us_.store(0);
        quit_ = false;
        worker_ = std::thread([this] { run(); });
        return true;
    }

    /// Rows were asked for: keep reading for another window.  Cheap; it takes the lock only to wake a sleeping worker.
    void poke() {
        if (!worker_.joinable()) return;
        const double now = strata::platform::now_us(), last = last_poke_us_.exchange(now);
        if (last <= 0 || now - last > window_us_) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_one();
        }
    }

    void stop() {
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                quit_ = true;
            }
            cv_.notify_one();
            worker_.join();
        }
        file_.close();
        if (buf_ != nullptr) strata::platform::DirectFile::free_aligned(buf_);
        buf_ = nullptr;
    }

    bool running() const { return worker_.joinable(); }
    uint64_t reads() const { return reads_.load(); }

private:
    void run() {
        uint64_t rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) strata::platform::now_us();
        if (rng == 0) rng = 1;
        double last_read = 0;
        std::unique_lock<std::mutex> lk(mu_);
        while (!quit_) {
            const double now = strata::platform::now_us(), poked = last_poke_us_.load();
            if (poked <= 0 || now - poked > window_us_) {   // no rows lately: sleep until poke() wakes us
                cv_.wait(lk);
                continue;
            }
            const double due = last_read + period_us_;
            if (now < due) {
                cv_.wait_for(lk, std::chrono::microseconds((int64_t) (due - now) + 1));
                continue;
            }
            lk.unlock();
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            const uint32_t P = strata::platform::DirectFile::alignment();
            std::string err;
            strata::platform::Completion c;
            bool ok = file_.submit((page0_ + rng % pages_) * P, buf_, P, 1, err);
            while (ok && file_.wait(&c, 1, -1) == 1 && c.tag == strata::platform::DirectFile::WAKE_TAG) {
            }
            last_read = strata::platform::now_us();
            if (ok) reads_.fetch_add(1);
            lk.lock();
            if (!ok) break;   // no more of them: the SSD may sleep as before
        }
    }

    strata::platform::DirectFile file_;
    void* buf_ = nullptr;
    uint64_t page0_ = 0, pages_ = 0;
    double period_us_ = 0, window_us_ = 0;
    std::atomic<double> last_poke_us_{0};
    std::atomic<uint64_t> reads_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false;
    std::thread worker_;
};

}  // namespace strata::poly
