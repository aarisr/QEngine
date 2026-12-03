#pragma once
// Allocation-appropriate pure helpers of the tiered KV archive, extracted from the engine for a plain CPU test (no
// CUDA): the RAM cap of Engine::ram_budget (engine.cpp: the budget against what the host can still give), the
// file-plan rule of Engine::file_plan (the state at the split joins the subs, the oldest own one gives way), and the
// victim scan the engine runs over its archive list (the eligible entry of one tier with the least used).
// Header-only; nothing here depends on the engine.
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace qe_archive_tier {

// the first entry of `tier` for which `eligible` holds and that has the least `used_of` (ties: first in list order);
// `list.end()` when there is none (an empty list, no entry of the tier, or every entry ineligible). Entries must
// carry a `tier` member comparable to `tier`; the list is read only, but passed by reference so that for a mutable
// list the returned iterator is mutable (the engine passes its archive list to the mutating disk_forget/drop_archive).
template <class Seq, class Tier, class Pred, class UsedOf>
auto tier_lru(Seq& list, const Tier& tier, const Pred& eligible, const UsedOf& used_of) {
    auto best = list.end();
    size_t best_used = 0;
    for (auto it = list.begin(); it != list.end(); ++it) {
        if (it->tier != tier || !eligible(*it)) continue;
        const size_t u = used_of(*it);
        if (best == list.end() || u < best_used) best = it, best_used = u;
    }
    return best;
}

// Engine::ram_budget: the archive may hold at most the budget, and no more than what the host can still give
// (used + the pinned pool's free + the headroom above the margin). The sums are plain: a host with more than
// SIZE_MAX bytes of RAM does not exist. Pressure: while `press_on` the cap is clamped to `press_cap` (the held
// level, no growth); the SIZE_MAX sentinel means "not held" and leaves the cap untouched.
inline size_t ram_cap(size_t budget, size_t used, size_t pinned_free, size_t headroom, bool press_on, size_t press_cap) {
    size_t cap = std::min(budget, used + pinned_free + headroom);
    if (press_on && press_cap != SIZE_MAX) cap = std::min(cap, press_cap);  // (pressure: no growth)
    return cap;
}

// Engine::file_plan: `subs` is newest first; the state at `split` (the shared-prefix end) joins only when it is not
// there already (false, the subs stay unchanged). Past the cap the oldest own one gives way (the file format's
// limit), so the newest first `max_subs - 1` entries are kept and `split` is appended last. Precondition:
// max_subs >= 1.
template <class Subs, class T>
bool add_split_sub(Subs& subs, const T& split, size_t max_subs) {
    if (std::find(subs.begin(), subs.end(), split) != subs.end()) return false;
    if (subs.size() > max_subs - 1) subs.resize(max_subs - 1);
    subs.push_back(split);
    return true;
}

}  // namespace qe_archive_tier
