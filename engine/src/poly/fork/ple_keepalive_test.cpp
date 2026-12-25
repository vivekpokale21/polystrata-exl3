// ple_keepalive_test: PleKeepAlive (ple_keepalive.hpp) reads a page about every period while poked, none once the
// window has passed without a poke, starts again on the next poke, and none after stop().  A scratch file in the
// working directory; 77 (skipped) where it cannot be read unbuffered (tmpfs and the like).
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "ple_keepalive.hpp"

namespace {

int failed = 0;

void expect(bool ok, const char* what, unsigned long long got) {
    std::printf("%s %s (%llu)\n", ok ? "ok  " : "FAIL", what, got);
    if (!ok) ++failed;
}

void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// poke every `every` ms for `total` ms
void poke_for(strata::poly::PleKeepAlive& k, int total, int every) {
    for (int t = 0; t < total; t += every) {
        k.poke();
        sleep_ms(every);
    }
}

}  // namespace

int main() {
    const std::string path = "ple_keepalive_test.bin";
    {
        std::vector<char> page(4096, 7);
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f == nullptr) return 77;
        for (int i = 0; i < 64; ++i) std::fwrite(page.data(), 1, page.size(), f);
        std::fclose(f);
    }
    strata::poly::PleKeepAlive k;
    // a table 100 bytes in, 60 pages long: its whole pages only
    if (!k.start(path, 100, 60 * 4096, 2.0, 40.0)) {
        std::remove(path.c_str());
        std::printf("skipped: no unbuffered reads here\n");
        return 77;
    }
    sleep_ms(30);
    expect(k.reads() == 0, "no reads before the first poke", k.reads());
    poke_for(k, 200, 10);   // 200 ms of rows every 10 ms at a 2 ms period: ~100 reads
    const uint64_t busy = k.reads();
    expect(busy >= 20 && busy <= 110, "a page about every period while poked", busy);   // slow while the disk is busy
    sleep_ms(80);           // the 40 ms window ends
    const uint64_t idle0 = k.reads();
    sleep_ms(100);
    expect(k.reads() == idle0, "no reads once the window has passed", k.reads() - idle0);
    expect(idle0 - busy <= 25, "reads stop within the window", idle0 - busy);
    poke_for(k, 100, 10);   // a poke after the window wakes it
    expect(k.reads() >= idle0 + 5, "reads again on the next poke", k.reads() - idle0);
    k.stop();
    const uint64_t stopped = k.reads();
    k.poke();
    sleep_ms(30);
    expect(!k.running() && k.reads() == stopped, "none after stop()", k.reads() - stopped);
    expect(!k.start(path, 0, 60 * 4096, 0.0, 40.0), "a 0 ms period starts nothing", 0);
    std::remove(path.c_str());
    std::printf("%s\n", failed ? "FAILED" : "PASS");
    return failed ? 1 : 0;
}
