#pragma once
// Both engines: the pool budget arithmetic of the 27B region growth and the
// admission (src/engine.cpp round_cap / min_cap / seq_headroom / pause_for,
// Engine::units / units_of / Engine::clamp_kv, Engine::set_limit), header-only
// so tests/pool_budget_unit.cpp checks it without a GPU.
//
// The helpers are the engine's expressions with the two overflow hazards
// removed; on normal calls (0 <= need, n, pos, max_t <= max_ctx) they return
// exactly what the engine computes:
//  - the unsigned wrap: a position below its split turns the engine's
//    (size_t)q.pos - q.split into ~2^64 rows (the seat expression's min with
//    max_ctx stops it; the units_of path, rows_of's max_t - split, has no
//    such stop); the helpers clamp the delta to zero instead;
//  - the signed overflow: Engine::set_limit's q.pos + tokens (engine.h:285)
//    overflows int for replies near INT_MAX; limit_end saturates at INT_MAX.
// All differences are widened (size_t / long long). No env reads (the caller
// passes the engine's slack_ and the QE_POOL_*/QE_ADMIT_* values it reads),
// no allocation, no Engine / CUDA includes.

#include <algorithm>
#include <climits>
#include <cstddef>

namespace qe_pool_budget {

// Region growth (engine.cpp 1006-1021): the region grows to want, the 256-
// aligned round-up of need plus headroom, never below need and never past
// max_ctx. Invariant: the result is a multiple of 256 unless it is exactly
// need or max_ctx.

// want = need + head + need * frac, the product taken in double and truncated
// (QE_POOL_GROW_FRAC is a double env value; the truncation is part of the
// engine's behavior).
inline int round_cap(int need, std::size_t head, double frac, int max_ctx) {
  const std::size_t g = (std::size_t)((double)need * frac);  // truncated, as in the engine
  const std::size_t want = ((std::size_t)need + head + g + 255) / 256 * 256;
  return (int)std::max<std::size_t>((std::size_t)need,
                                    std::min<std::size_t>(want, (std::size_t)max_ctx));
}

// want = need + max(head, need / 16) (QE_POOL_MIN_HEAD; the need / 16 floor
// for long contexts): growing by exactly need re-places the region on the next
// step (place() rewrites all its rows and drops its CUDA graphs).
inline int min_cap(int need, std::size_t head, int max_ctx) {
  const std::size_t want =
      ((std::size_t)need + std::max<std::size_t>(head, (std::size_t)need / 16) + 255) /
      256 * 256;
  return (int)std::max<std::size_t>((std::size_t)need,
                                    std::min<std::size_t>(want, (std::size_t)max_ctx));
}

// Headroom of a running sequence (engine.cpp 1696-1701): the full admit
// headroom ah, capped by what its reply can still grow (rlim - pos plus a
// 1024-token margin) while the limit is known (by_limit: QE_ADMIT_BY_LIMIT=1)
// and end > 0. The subtraction is widened: end <= 0 or end <= pos leaves no
// counted growth, not a wrap.
inline std::size_t seq_headroom(std::size_t ah, int pos, int end, bool by_limit) {
  if (!by_limit || end <= 0) return ah;
  const std::size_t left = end > pos ? (std::size_t)end - (std::size_t)pos : 0;
  return std::min(ah, left + 1024);
}

// Pool tokens a region occupies (Engine::units): rows + slack (the kv-pos-
// split region slack, 0 without a split); a region with no rows takes no slack.
inline std::size_t units(std::size_t rows, std::size_t slack) {
  return rows ? rows + slack : 0;
}

// Rows an active or paused seat keeps (the pause_for / room_or_pause
// expression at engine.cpp 1719/1786): its own rows (pos - split, clamped to
// zero when pos < split - the 64-bit wrap case the engine's (size_t)pos -
// q.split would leave to the min with max_ctx) plus its headroom, capped at
// max_ctx.
inline std::size_t seat_rows(int pos, int split, int rlim, std::size_t ah, bool by_limit,
                             int max_ctx) {
  const std::size_t own = pos > split ? (std::size_t)pos - (std::size_t)split : 0;
  return std::min<std::size_t>(own + seq_headroom(ah, pos, rlim, by_limit),
                               (std::size_t)max_ctx);
}

// Pool units a new request asks for (pause_for's need, engine.cpp 1734):
// min(n + ah, max_ctx) rows + slack; n >= 0, so the size_t sum is overflow-
// safe.
inline std::size_t requested_units(int n, std::size_t ah, int max_ctx, std::size_t slack) {
  return units(std::min<std::size_t>((std::size_t)n + ah, (std::size_t)max_ctx), slack);
}

// Pool units a prefill region occupies (Engine::units_of): its own rows
// (max_t - split, zero before the region grows past the prefix; widened and
// clamped, so max_t < split is zero rows instead of the negative-int wrap
// units() would take) + slack.
inline std::size_t prefill_units(int max_t, int split, std::size_t slack) {
  const long long rows = max_t > 0 ? (long long)max_t - (long long)split : 0;
  return units(rows < 0 ? 0 : (std::size_t)rows, slack);
}

// Drafts a constrained slot may verify under its limit (Engine::clamp_kv):
// all kv without a limit (end <= 0); with one, at most end - base - 1 (the
// limit is an end position, base the slot's current position). Widened: end -
// base - 1 cannot overflow int; the result never exceeds kv (the int cast is
// exact) and never goes negative.
inline int clamp_kv(int end, int kv, int base) {
  if (end <= 0) return kv;
  const long long room = (long long)end - (long long)base - 1;
  const long long c = room < (long long)kv ? room : (long long)kv;
  return c < 0 ? 0 : (int)c;
}

// End position Engine::set_limit writes (engine.h:285): 0 for a negative
// token count, else pos + tokens - widened so a reply near the context limit
// cannot overflow int (signed overflow UB in the engine), saturated at
// INT_MAX.
inline int limit_end(int pos, int tokens) {
  if (tokens < 0) return 0;
  const long long p = (long long)pos + (long long)tokens;
  return p > INT_MAX ? INT_MAX : (int)p;
}

}  // namespace qe_pool_budget
