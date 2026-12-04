#include "snap_policy.h"

#include <cstdio>
#include <vector>

struct Snap {
    int kind;
    unsigned long long used;
    int pos;
    int end;
};

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    std::vector<Snap> snaps = {
        {0, 1, 80'000, 88'000},  // 80K reusable state; older LRU tick
        {0, 2, 40'000, 48'000},  // 40K reusable state
        {1, 3, 90'000, 90'000},
    };
    const size_t victim = snap_victim(snaps, 0, 2, [](const Snap& s) { return snap_value(s.pos, s.end); });
    EXPECT(victim == 1);  // evict 40K; preserve 80K, retaining 40K more reusable prefix
    EXPECT(snap_value(80'000, 88'000) - snap_value(40'000, 48'000) == 40'000);
    EXPECT(snap_value(24'000, 32'000) == 0);   // short contexts do not gain the long-context preference
    EXPECT(snap_value(80'000, 100'000) == 0);  // stale checkpoints remain low-value
    std::printf(fails ? "snap_policy_unit: %d FAILED\n" : "snap_policy_unit: ok\n", fails);
    return fails ? 1 : 0;
}
