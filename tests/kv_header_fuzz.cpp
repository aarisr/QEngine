// CPU-only KV header fuzz target. Build with libFuzzer, or -DQE_FUZZ_STANDALONE
// for deterministic malformed-count, overflow, truncation and checksum regressions.
#include "flash/kv_disk.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>

namespace {
constexpr size_t kInputLimit = 4096;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); std::abort(); } } while (0)
struct TempFile {
    char dir[64] = "/tmp/qe-kv-header-XXXXXX";
    std::string path;
    TempFile() {
        if (!mkdtemp(dir)) std::abort();
        path = std::string(dir) + "/input.qkv";
    }
    ~TempFile() { unlink(path.c_str()); rmdir(dir); }
};

kvd::Read probe(const std::vector<char>& bytes) {
    static TempFile temp;
    {
        std::ofstream out(temp.path, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), bytes.size());
        if (!out) std::abort();
    }
    kvd::Meta meta;
    const auto result = kvd::read_header(temp.path, "fuzz", meta);
    if (result == kvd::RD_OK) {
        CHECK(meta.data_off <= bytes.size());
        CHECK(meta.total == bytes.size() - meta.data_off);
        CHECK(meta.toks.size() <= bytes.size() / sizeof(int32_t));
        uint64_t total = 0;
        for (const auto& blob : meta.blobs) {
            for (const uint64_t size : blob.size) {
                CHECK(size <= meta.total - total);
                total += size;
            }
        }
        CHECK(total == meta.total);
    }
    return result;
}

// Keep malformed body fields reachable instead of rejecting every mutation at the checksum.
void repair_checksum(std::vector<char>& bytes) {
    if (bytes.size() < 20) return;
    uint32_t len;
    std::memcpy(&len, bytes.data() + 8, 4);
    if (len > bytes.size() - 20) return;
    const uint64_t hash = kvd::hash_bytes(bytes.data() + 12, len);
    std::memcpy(bytes.data() + 12 + len, &hash, 8);
}
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size > kInputLimit) return 0;
    std::vector<char> bytes(data, data + size);
    probe(bytes);
    repair_checksum(bytes);
    probe(bytes);
    return 0;
}

#ifdef QE_FUZZ_STANDALONE
int main() {
    kvd::Meta meta;
    meta.fp = "fuzz";
    meta.steer = "test";
    meta.toks = {1, 2, 3};
    meta.kv_n = 3;
    meta.ng = 1;
    kvd::BlobMeta blob;
    blob.kind = kvd::KV_SEG;
    blob.a = 0;
    blob.b = 3;
    blob.size = {4};
    blob.hash = {kvd::hash_bytes("data", 4)};
    meta.blobs = {blob};
    auto valid = kvd::encode_header(meta);
    valid.insert(valid.end(), {'d', 'a', 't', 'a'});
    CHECK(probe(valid) == kvd::RD_OK);

    const size_t count_offset = 12 + 4 + meta.fp.size() + 4 + meta.steer.size();
    auto invalid_count = valid;
    const int32_t huge = std::numeric_limits<int32_t>::max();
    std::memcpy(invalid_count.data() + count_offset, &huge, 4);
    repair_checksum(invalid_count);
    // A tiny file must reject an enormous token count, not attempt a multi-GB allocation.
    CHECK(probe(invalid_count) == kvd::RD_BAD);

    auto invalid_blobs = valid;
    const uint32_t many = 1u << 16;
    std::memcpy(invalid_blobs.data() + count_offset + 12, &many, 4);
    repair_checksum(invalid_blobs);
    CHECK(probe(invalid_blobs) == kvd::RD_BAD);

    meta.blobs[0].size[0] = std::numeric_limits<uint64_t>::max();
    blob.size[0] = 5;
    meta.blobs.push_back(blob);  // wrapping sum used to masquerade as four payload bytes
    auto overflow = kvd::encode_header(meta);
    overflow.insert(overflow.end(), {'d', 'a', 't', 'a'});
    CHECK(probe(overflow) == kvd::RD_BAD);

    for (size_t size = 0; size < valid.size(); ++size) {
        std::vector<char> truncated(valid.begin(), valid.begin() + size);
        CHECK(probe(truncated) != kvd::RD_OK);
    }
    uint32_t state = 0xdec0326;
    for (unsigned iteration = 0; iteration < 2000; ++iteration) {
        auto bytes = valid;
        for (int j = 0; j < 3; ++j) {
            state = state * 1664525u + 1013904223u;
            const size_t offset = state % bytes.size();
            state = state * 1664525u + 1013904223u;
            bytes[offset] ^= static_cast<char>(state >> 24);
        }
        LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    }
    std::puts("KV header regressions and 2000 seeded checksum-aware mutations passed");
}
#endif
