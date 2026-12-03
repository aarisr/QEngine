// Archive restore counters (src/restore_counters.h): the aggregate/by-source
// series count disk->RAM loads only (the old series); the per-tier series
// count every restore, including RAM-resident ones. No GPU.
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
  CHECK(c.count_restore(true, false, 5) == 1);
  CHECK(c.count_restore(true, false, 5) == 2);
  CHECK(c.count_restore(false, false, 3) == 0);
  CHECK(c.count_restore(true, true, 7) == 3);
  CHECK(c.hits.load() == 3);
  CHECK(c.tokens.load() == 17);
  CHECK(c.own_hits.load() == 2);
  CHECK(c.own_tokens.load() == 10);
  CHECK(c.sibling_hits.load() == 1);
  CHECK(c.sibling_tokens.load() == 7);
  CHECK(c.own_disk_hits.load() == 2);
  CHECK(c.own_disk_tokens.load() == 10);
  CHECK(c.own_ram_hits.load() == 1);
  CHECK(c.own_ram_tokens.load() == 3);
  CHECK(c.sibling_disk_hits.load() == 1);
  CHECK(c.sibling_disk_tokens.load() == 7);
  CHECK(c.sibling_ram_hits.load() == 0);
  CHECK(c.sibling_ram_tokens.load() == 0);
  if (fails) return 1;
  printf("restore_counters_unit: ok\n");
  return 0;
}
