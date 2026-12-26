// Shards with strata.split.files (runtime.hpp): the first file names the others beside it; their own split.*
// keys (a shared file of another model) are not read; a name with a folder in it, or a missing file, is refused.
#include "runtime.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::poly;
using strata::TensorInfo;
namespace fs = std::filesystem;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "split_files_test FAILED: %s\n", what);
        std::exit(1);
    }
}

struct Out {
    std::string b;
    template <class T> void put(T v) { b.append(reinterpret_cast<const char*>(&v), sizeof(T)); }
    void str(const std::string& s) { put<uint64_t>(s.size()); b += s; }
};

// A GGUF v3 file: KVs (string arrays or u16), one F32 tensor of 8 values named `tensor`, filled with `fill`.
static void write_gguf(const fs::path& p, const std::vector<std::string>& files, int split_no, const std::string& tensor,
                       float fill) {
    Out o;
    o.b = "GGUF";
    o.put<uint32_t>(3);
    o.put<uint64_t>(1);
    o.put<uint64_t>((files.empty() ? 0 : 1) + (split_no >= 0 ? 2 : 0));
    if (!files.empty()) {
        o.str("strata.split.files");
        o.put<uint32_t>(9);    // array
        o.put<uint32_t>(8);    // of strings
        o.put<uint64_t>(files.size());
        for (const auto& f : files) o.str(f);
    }
    if (split_no >= 0) {   // another model's split keys: shard split_no of 2
        o.str("split.no");
        o.put<uint32_t>(2);
        o.put<uint16_t>((uint16_t) split_no);
        o.str("split.count");
        o.put<uint32_t>(2);
        o.put<uint16_t>(2);
    }
    o.str(tensor);
    o.put<uint32_t>(1);
    o.put<uint64_t>(8);
    o.put<uint32_t>(0);    // F32
    o.put<uint64_t>(0);
    while (o.b.size() % 32) o.b += '\0';
    for (int i = 0; i < 8; ++i) o.put<float>(fill);
    std::ofstream(p, std::ios::binary).write(o.b.data(), (std::streamsize) o.b.size());
}

static bool throws(const std::string& path) {
    try {
        Shards s(path);
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("split_files_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    write_gguf(dir / "m.gguf", {"m.experts.gguf", "other-00002-of-00002.gguf"}, -1, "a.weight", 1.0f);
    write_gguf(dir / "m.experts.gguf", {}, -1, "b.weight", 2.0f);
    write_gguf(dir / "other-00002-of-00002.gguf", {}, 1, "c.weight", 3.0f);
    {
        Shards s((dir / "m.gguf").string());
        require(s.paths().size() == 3, "three files");
        require(s.paths()[1] == (dir / "m.experts.gguf").string(), "named file opened from the first file's folder");
        for (const auto& [name, v] : std::vector<std::pair<std::string, float>>{{"a.weight", 1}, {"b.weight", 2}, {"c.weight", 3}}) {
            const TensorInfo* t = s.find(name);
            require(t != nullptr, "tensor found in its file");
            require(reinterpret_cast<const float*>(s.data(*t))[7] == v, "tensor bytes from its own file");
        }
    }
    write_gguf(dir / "bad.gguf", {"../m.experts.gguf"}, -1, "a.weight", 1.0f);
    require(throws((dir / "bad.gguf").string()), "a name with a folder is refused");
    write_gguf(dir / "gone.gguf", {"missing.gguf"}, -1, "a.weight", 1.0f);
    require(throws((dir / "gone.gguf").string()), "a missing file is refused");
    write_gguf(dir / "twice.gguf", {"m.experts.gguf", "m.experts.gguf"}, -1, "a.weight", 1.0f);
    require(throws((dir / "twice.gguf").string()), "a tensor in two files is refused");
    fs::remove_all(dir);
    std::printf("split_files_test PASS\n");
    return 0;
}
