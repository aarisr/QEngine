// The QKVA0004 header fields after the archive's expiry: checkpoint positions, then the GPU count. The round trip is
// not enough — the writer that shipped before b284bad wrote the GPU count where the reader expects the positions
// (count, <no positions>, GPU count, sizes...), so every checkpointed archive failed to index at start-up while this
// test's helper round trip passed. These cases pin the on-disk field order the engine's writer and reader share:
// uint32 count, count x int32 positions, uint32 GPU count, GPU count x uint64 section sizes.
#include "archive_header.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct Bytes {
    std::vector<char> b;
    template <typename T>
    void put(const T& v) {
        const char* p = reinterpret_cast<const char*>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void put(const char* p, size_t n) { b.insert(b.end(), p, p + n); }
};

int test_round_trip() {
    int fails = 0;
    for (int ns : {0, 1, 2, 3}) {
        std::vector<int> checkpoints{8222, 8192, 777};
        checkpoints.resize(ns);
        const std::vector<uint64_t> sizes{1000, 2000};
        Bytes h;
        qe_archive_header::append_subs(h.b, checkpoints, static_cast<uint32_t>(sizes.size()));
        for (uint64_t sz : sizes) h.put(sz);
        h.put<uint32_t>(static_cast<uint32_t>(sizes.size() * (1 + checkpoints.size())));
        h.put<uint64_t>(0x1122334455667788ull);  // the rest of the header (checksums, hash) only shifts offsets

        FILE* file = tmpfile();
        if (!file) return 1;
        const bool wrote = fwrite(h.b.data(), 1, h.b.size(), file) == h.b.size();
        rewind(file);
        uint32_t count = 0, workers = 0;
        std::vector<int> restored;
        const bool read = wrote && qe_archive_header::read_subs(file, count, restored, 8) &&
                          fread(&workers, sizeof(workers), 1, file) == 1;
        uint64_t sz[2] = {0, 0};
        const bool sizes_ok = read &&
                              fread(&sz[0], sizeof(sz[0]), 1, file) == 1 && fread(&sz[1], sizeof(sz[1]), 1, file) == 1;
        uint32_t nh = 0;
        const bool nh_ok = sizes_ok && fread(&nh, sizeof(nh), 1, file) == 1;
        uint64_t hash = 0;
        const bool hash_ok = nh_ok && fread(&hash, sizeof(hash), 1, file) == 1;
        fclose(file);
        if (!(read && count == static_cast<uint32_t>(ns) && restored == checkpoints && workers == sizes.size() && sizes_ok &&
              sz[0] == sizes[0] && sz[1] == sizes[1] && nh_ok && nh == 2u * (1u + ns) && hash_ok &&
              hash == 0x1122334455667788ull))
            fails++;
    }
    return fails;
}

// The pre-b284bad writer: count, GPU count, sizes (the positions missing). The reader must reject it, never accept a
// shifted parse: it walks the GPU count out of the first size's upper half, which cannot match the worker count.
int test_missing_positions_rejected() {
    Bytes h;
    h.put<uint32_t>(2);  // checkpoint count the old writer announced
    h.put<uint32_t>(2);  // ...then its GPU count, where the reader expects the positions
    h.put<uint64_t>(1000);
    h.put<uint64_t>(2000);
    FILE* file = tmpfile();
    if (!file) return 1;
    fwrite(h.b.data(), 1, h.b.size(), file);
    rewind(file);
    uint32_t count = 0;
    std::vector<int> restored;
    const bool read = qe_archive_header::read_subs(file, count, restored, 8);
    uint32_t workers = 0;
    const bool workers_ok = fread(&workers, sizeof(workers), 1, file) == 1;
    fclose(file);
    // rejected at the worker count (0 = the high half of size 1000), as the engine's read_archive_file breaks
    return read && count == 2 && workers_ok && workers != 2 ? 0 : 1;
}

}  // namespace

int main() {
    int fails = test_round_trip() + test_missing_positions_rejected();
    if (fails) printf("archive_header_unit: %d failure(s)\n", fails);
    else printf("archive_header_unit: ok\n");
    return fails != 0;
}
