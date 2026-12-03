// 27B pool budget arithmetic (src/pool_budget.h), no GPU: the region growth
// caps (round_cap / min_cap), the admission headroom (seq_headroom), the
// seat / request / prefill pool units (seat_rows / units / requested_units /
// prefill_units), and the reply-limit arithmetic (clamp_kv / limit_end).
// Every expected value is computed by hand from the documented formulas
// (the engine's expressions at engine.cpp 1006-1021 / 1696-1701 / 1719 /
// 1734, Engine::units / units_of / clamp_kv, Engine::set_limit).
#include "pool_budget.h"
#include <climits>
#include <cstdio>

#define EXPECT(c)                                                              \
  do {                                                                         \
    if (!(c)) {                                                                \
      printf("FAIL line %d: %s\n", __LINE__, #c);                              \
      fails++;                                                                 \
    }                                                                          \
  } while (0)
static int fails = 0;

int main() {
  using namespace qe_pool_budget;

  // round_cap: want = (need + head + (size_t)(need * frac) + 255) / 256 * 256
  // (frac applied in double, truncated); result = max(need, min(want, max_ctx))
  // 1000 + 4096 + 250 + 255 = 5601 -> 21 * 256 = 5376
  EXPECT(round_cap(1000, 4096, 0.25, 131072) == 5376);
  EXPECT(round_cap(1000, 4096, 0.25, 131072) % 256 == 0);  // 256 alignment
  // the double product is truncated, not rounded: (size_t)(3000 * 0.0241) =
  // (size_t)72.3 = 72, so (3000 + 72 + 255) / 256 * 256 = 3327 -> 3072 (a
  // rounded 73 would give 3328)
  EXPECT(round_cap(3000, 0, 0.0241, 100000) == 3072);
  // need = 0: (0 + 4096 + 0 + 255) = 4351 -> 16 * 256 = 4096
  EXPECT(round_cap(0, 4096, 0.25, 131072) == 4096);
  // need = max_ctx: want = 167936 is capped by max_ctx, and the max with need
  // keeps it there
  EXPECT(round_cap(131072, 4096, 0.25, 131072) == 131072);
  // no headroom, no growth: want = 1024 < need? no, 1024 = need; stays
  EXPECT(round_cap(1024, 0, 0.0, 100000) == 1024);

  // min_cap: want = (need + max(head, need / 16) + 255) / 256 * 256
  // 1000 + 2048 + 255 = 3303 -> 12 * 256 = 3072
  EXPECT(min_cap(1000, 2048, 131072) == 3072);
  EXPECT(min_cap(1000, 2048, 131072) % 256 == 0);
  // the need / 16 floor dominates the head: 32768 + 2048 + 255 = 35071 ->
  // 136 * 256 = 34816
  EXPECT(min_cap(32768, 2048, 100000) == 34816);
  // need = 0: (0 + 2048 + 255) = 2303 -> 8 * 256 = 2048
  EXPECT(min_cap(0, 2048, 131072) == 2048);
  // need = max_ctx: want = 139264 is capped, the max with need keeps it
  EXPECT(min_cap(131072, 2048, 131072) == 131072);

  // seq_headroom: by_limit and end > pos: min(ah, end - pos + 1024); widened
  // subtraction (end <= 0 / end <= pos: no counted growth, not a wrap)
  EXPECT(seq_headroom(8192, 1000, 5000, true) == 5024);    // 4000 + 1024
  EXPECT(seq_headroom(8192, 1000, 20000, true) == 8192);   // 19000 + 1024 caps at ah
  EXPECT(seq_headroom(8192, 1000, 0, true) == 8192);       // end <= 0: always ah
  EXPECT(seq_headroom(8192, 1000, -7, true) == 8192);
  EXPECT(seq_headroom(8192, 5000, 3000, true) == 1024);    // end < pos: margin only
  EXPECT(seq_headroom(8192, 3000, 3000, true) == 1024);    // end == pos
  EXPECT(seq_headroom(8192, 1000, 5000, false) == 8192);   // by_limit off: always ah

  // seat_rows: min(max_ctx, max(0, pos - split) + seq_headroom(...))
  // 4000 + min(8192, 4000 + 1024) = 9024
  EXPECT(seat_rows(4000, 0, 8000, 8192, true, 131072) == 9024);
  // pos < split: the engine's (size_t)pos - split wraps to ~2^64 rows (capped
  // at max_ctx by the later min); the helper clamps the delta to zero:
  // 0 + min(8192, 4900 + 1024) = 5924
  EXPECT(seat_rows(100, 200, 5000, 8192, true, 131072) == 5924);
  // the sum past max_ctx is capped: 131000 + min(8192, 72 + 1024) = 132096 ->
  // 131072
  EXPECT(seat_rows(131000, 0, 131072, 8192, true, 131072) == 131072);
  // by_limit off: own rows + the full headroom: 1000 + 8192 = 9192
  EXPECT(seat_rows(1000, 0, 500, 8192, false, 131072) == 9192);

  // units: rows ? rows + slack : 0
  EXPECT(units(0, 8) == 0);
  EXPECT(units(100, 8) == 108);
  EXPECT(units(100, 0) == 100);

  // requested_units: units(min(n + ah, max_ctx))
  EXPECT(requested_units(1000, 8192, 131072, 0) == 9192);   // 1000 + 8192, slack 0
  EXPECT(requested_units(1000, 8192, 131072, 8) == 9200);   // + slack
  EXPECT(requested_units(131000, 8192, 131072, 8) == 131080);  // min(139192, 131072) + 8
  EXPECT(requested_units(0, 8192, 131072, 0) == 8192);

  // prefill_units (Engine::units_of): units(max(0, max_t - split))
  EXPECT(prefill_units(4096, 1024, 0) == 3072);   // 4096 - 1024
  EXPECT(prefill_units(4096, 1024, 8) == 3080);   // + slack
  EXPECT(prefill_units(0, 1024, 8) == 0);         // zero prefill: no rows, no slack
  EXPECT(prefill_units(512, 512, 8) == 0);        // region not past the prefix
  EXPECT(prefill_units(100, 200, 8) == 0);        // max_t < split: clamped, not wrapped

  // clamp_kv: end > 0: max(0, min(kv, end - base - 1)); else kv (widened,
  // never negative, never above kv)
  EXPECT(clamp_kv(0, 7, 100) == 7);        // no limit: kv
  EXPECT(clamp_kv(-1, 3, 0) == 3);
  EXPECT(clamp_kv(1000, 7, 500) == 7);     // room 499 > kv
  EXPECT(clamp_kv(1000, 5, 996) == 3);     // room = 1000 - 996 - 1 = 3
  EXPECT(clamp_kv(1000, 7, 999) == 0);     // room 0
  EXPECT(clamp_kv(1000, 7, 1001) == 0);    // room negative: 0, not a wrap
  EXPECT(clamp_kv(1000, 0, 500) == 0);
  // widened: end - base - 1 would overflow int in the engine's expression
  EXPECT(clamp_kv(INT_MAX, 9, -100) == 9);

  // limit_end (Engine::set_limit): tokens < 0 -> 0, else pos + tokens
  // saturated at INT_MAX (the engine's q.pos + tokens is signed overflow UB
  // near INT_MAX)
  EXPECT(limit_end(1000, 500) == 1500);
  EXPECT(limit_end(1000, 0) == 1000);
  EXPECT(limit_end(1000, -1) == 0);        // negative tokens: 0
  EXPECT(limit_end(1000, -100000) == 0);
  EXPECT(limit_end(INT_MAX - 500, 500) == INT_MAX);  // exactly at INT_MAX
  EXPECT(limit_end(INT_MAX - 100, 500) == INT_MAX);  // past it: saturated
  EXPECT(limit_end(INT_MAX, 0) == INT_MAX);
  EXPECT(limit_end(INT_MAX, 1) == INT_MAX);

  return fails ? 1 : 0;
}
