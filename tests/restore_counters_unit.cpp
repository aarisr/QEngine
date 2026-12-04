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
  CHECK(c.count_restore(true, false, 5) == 1);   // own disk
  CHECK(c.count_restore(true, true, 7) == 2);    // sibling disk
  CHECK(c.count_restore(false, false, 3) == 0);  // own RAM
  CHECK(c.count_restore(false, true, 11) == 0);  // sibling RAM
  CHECK(c.hits.load() == 2);  // compatibility counters remain disk-load-only
  CHECK(c.tokens.load() == 12);
  CHECK(c.own_hits.load() == 1);
  CHECK(c.own_tokens.load() == 5);
  CHECK(c.sibling_hits.load() == 1);
  CHECK(c.sibling_tokens.load() == 7);
  CHECK(c.own_disk_hits.load() == 1);
  CHECK(c.own_disk_tokens.load() == 5);
  CHECK(c.own_ram_hits.load() == 1);
  CHECK(c.own_ram_tokens.load() == 3);
  CHECK(c.sibling_disk_hits.load() == 1);
  CHECK(c.sibling_disk_tokens.load() == 7);
  CHECK(c.sibling_ram_hits.load() == 1);
  CHECK(c.sibling_ram_tokens.load() == 11);
  if (fails) return 1;
  printf("restore_counters_unit: ok\n");
  return 0;
}
