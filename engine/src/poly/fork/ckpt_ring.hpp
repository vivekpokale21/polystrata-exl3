// fork/ckpt_ring.hpp - read()'s checkpoint copies through a small pinned ring.
//
// A copy into pageable memory returns only once the card has done the work queued before it, so a read that copies
// a checkpoint's layers straight to their states stops issuing launches at each of them.  The ring takes those copies
// instead (Engine::save_d2h()): a batch of them behind an event, and a host thread moves each batch to the states
// once its event has passed.  It is the same size for any prompt, where a pinned buffer a checkpoint holds a whole
// state each; a copy that finds the ring full waits for the oldest batch, which the card finished long before.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::poly {

class CkptRing {
public:
    static constexpr size_t kBytes = size_t(64) << 20;

    CkptRing() = default;
    CkptRing(const CkptRing&) = delete;
    CkptRing& operator=(const CkptRing&) = delete;
    ~CkptRing();

    /// Whether the read's copies go through the ring (between begin() and end()).
    bool on() const { return on_; }
    /// The ring for a read on `device`'s copies in `stream` (a cudaStream_t): the buffer made once, the host thread
    /// started.  Throws if the pinned buffer cannot be had.
    void begin(int device, void* stream);
    /// A copy of `bytes` from the card at `from` to the host at `to`, in the stream, by way of the ring.
    void copy(uint8_t* to, const void* from, size_t bytes);
    /// Every copy in its place and the host thread stopped; rethrows a failed copy's error if asked.
    void end(bool rethrow);

    /// begin() for a read that has a checkpoint to save, end(false) on every way out of it.
    struct Scope {
        CkptRing& r;
        Scope(CkptRing& r, bool want, int device, void* stream) : r(r) {
            if (want) r.begin(device, stream);
        }
        ~Scope() {
            try {
                r.end(false);
            } catch (...) {
            }
        }
    };

private:
    struct Copy {
        uint8_t* to;
        size_t at, n;
    };
    struct Batch {
        std::vector<Copy> copies;
        void* ev = nullptr;
        size_t end = 0;
    };
    void close();   // the open copies a batch, behind an event
    void run();

    bool on_ = false;
    int device_ = 0;
    void* stream_ = nullptr;
    uint8_t* buf_ = nullptr;
    size_t head_ = 0, tail_ = 0, open_bytes_ = 0;   // head_, tail_: bytes ever written and drained
    std::vector<Copy> open_;
    std::deque<Batch> queue_;
    std::vector<void*> events_;   // spare
    std::string error_;
    bool stop_ = false;
    std::mutex m_;
    std::condition_variable cv_;
    std::thread worker_;
};

}  // namespace strata::poly
