#pragma once
// Archive restore counters (engine lifetime). The aggregate and by-source
// counters count disk->RAM loads only (the old series meaning); the per-tier
// counters count every restore, including RAM-resident ones.
#include <atomic>
#include <cstddef>

namespace qe_restore_count {

struct Counters {
  std::atomic<size_t> hits{0}, tokens{0};
  std::atomic<size_t> own_hits{0}, own_tokens{0};
  std::atomic<size_t> sibling_hits{0}, sibling_tokens{0};
  std::atomic<size_t> own_ram_hits{0}, own_ram_tokens{0};
  std::atomic<size_t> own_disk_hits{0}, own_disk_tokens{0};
  std::atomic<size_t> sibling_ram_hits{0}, sibling_ram_tokens{0};
  std::atomic<size_t> sibling_disk_hits{0}, sibling_disk_tokens{0};
  size_t count_restore(bool disk, bool sibling, size_t n) {
    size_t h = 0;
    if (disk) {
      h = hits.fetch_add(1, std::memory_order_relaxed) + 1;
      tokens.fetch_add(n, std::memory_order_relaxed);
      if (sibling) {
        sibling_hits.fetch_add(1, std::memory_order_relaxed);
        sibling_tokens.fetch_add(n, std::memory_order_relaxed);
      } else {
        own_hits.fetch_add(1, std::memory_order_relaxed);
        own_tokens.fetch_add(n, std::memory_order_relaxed);
      }
    }
    if (sibling) {
      (disk ? sibling_disk_hits : sibling_ram_hits).fetch_add(1, std::memory_order_relaxed);
      (disk ? sibling_disk_tokens : sibling_ram_tokens).fetch_add(n, std::memory_order_relaxed);
    } else {
      (disk ? own_disk_hits : own_ram_hits).fetch_add(1, std::memory_order_relaxed);
      (disk ? own_disk_tokens : own_ram_tokens).fetch_add(n, std::memory_order_relaxed);
    }
    return h;
  }
};

}  // namespace qe_restore_count
