// Archive restore metrics count applied request restores once, by archive source
// and configured tier. Discarded attempts have a separate reason counter.
#include "restore_counters.h"
#include <cstdio>

#define CHECK(c)                                                              \
  do {                                                                        \
    if (!(c)) {                                                               \
      printf("FAIL line %d: %s\n", __LINE__, #c);                             \
      fails++;                                                                \
    }                                                                         \
  } while (0)

static int fails = 0;

int main() {
  qe_restore_count::Counters c;
  // These are the requests reported as "from archive". The total must equal
  // the number of applied archive restores, not the number of disk loads.
  const int requests_from_archive = 4;
  c.count_restore("ram", false, 5);
  c.count_restore("nvme", true, 7);
  c.count_restore("ram", true, 3);
  c.count_restore("cold", false, 11);
  c.count_discard("load_failed");
  c.count_discard("capacity");

  long long hits = 0, tokens = 0;
  c.restore_stats(&hits, &tokens);
  CHECK(hits == requests_from_archive);
  CHECK(tokens == 26);

  long long own_hits = 0, own_tokens = 0, sibling_hits = 0, sibling_tokens = 0;
  c.restore_stats_by_source(&own_hits, &own_tokens, &sibling_hits, &sibling_tokens);
  CHECK(own_hits == 2);
  CHECK(own_tokens == 16);
  CHECK(sibling_hits == 2);
  CHECK(sibling_tokens == 10);

  long long cold_own_hits = 0, cold_own_tokens = 0;
  long long cold_sibling_hits = 0, cold_sibling_tokens = 0;
  c.restore_stats_for_tier("cold", &cold_own_hits, &cold_own_tokens,
                           &cold_sibling_hits, &cold_sibling_tokens);
  CHECK(cold_own_hits == 1);
  CHECK(cold_own_tokens == 11);
  CHECK(cold_sibling_hits == 0);
  CHECK(cold_sibling_tokens == 0);

  long long discarded = 0;
  c.restore_discard_stats("load_failed", &discarded);
  CHECK(discarded == 1);
  c.restore_discard_stats("capacity", &discarded);
  CHECK(discarded == 1);
  if (fails) return 1;
  printf("restore_counters_unit: ok\n");
  return 0;
}
