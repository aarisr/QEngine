#pragma once
// Archive restore counters (engine lifetime), counted when a restore is
// applied to a request. Aggregate and source totals are sums across tiers.
#include <cstddef>
#include <map>
#include <mutex>
#include <string>

namespace qe_restore_count {

struct TierCounts {
  size_t own_hits = 0, own_tokens = 0;
  size_t sibling_hits = 0, sibling_tokens = 0;
};

struct Counters {
  mutable std::mutex mu;
  std::map<std::string, TierCounts, std::less<>> tiers;
  std::map<std::string, size_t, std::less<>> discarded;

  void count_restore(const std::string& tier, bool sibling, size_t n) {
    std::lock_guard<std::mutex> lock(mu);
    auto& c = tiers[tier];
    if (sibling) {
      ++c.sibling_hits;
      c.sibling_tokens += n;
    } else {
      ++c.own_hits;
      c.own_tokens += n;
    }
  }

  void count_discard(const std::string& reason) {
    std::lock_guard<std::mutex> lock(mu);
    ++discarded[reason];
  }

  void restore_stats(long long* hits, long long* tokens) const {
    std::lock_guard<std::mutex> lock(mu);
    *hits = *tokens = 0;
    for (const auto& [_, c] : tiers) {
      *hits += c.own_hits + c.sibling_hits;
      *tokens += c.own_tokens + c.sibling_tokens;
    }
  }

  void restore_stats_by_source(long long* own_hits, long long* own_tokens,
                               long long* sibling_hits, long long* sibling_tokens) const {
    std::lock_guard<std::mutex> lock(mu);
    *own_hits = *own_tokens = *sibling_hits = *sibling_tokens = 0;
    for (const auto& [_, c] : tiers) {
      *own_hits += c.own_hits;
      *own_tokens += c.own_tokens;
      *sibling_hits += c.sibling_hits;
      *sibling_tokens += c.sibling_tokens;
    }
  }

  void restore_stats_for_tier(const std::string& tier, long long* own_hits, long long* own_tokens,
                              long long* sibling_hits, long long* sibling_tokens) const {
    std::lock_guard<std::mutex> lock(mu);
    auto it = tiers.find(tier);
    const TierCounts empty;
    const auto& c = it == tiers.end() ? empty : it->second;
    *own_hits = c.own_hits;
    *own_tokens = c.own_tokens;
    *sibling_hits = c.sibling_hits;
    *sibling_tokens = c.sibling_tokens;
  }

  void restore_discard_stats(const std::string& reason, long long* count) const {
    std::lock_guard<std::mutex> lock(mu);
    auto it = discarded.find(reason);
    *count = it == discarded.end() ? 0 : (long long)it->second;
  }
};

}  // namespace qe_restore_count
