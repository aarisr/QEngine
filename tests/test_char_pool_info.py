"""Characterization test of Engine.pool_info (server/engine.py): it pins the exact snapshot dict
a monitoring scrape sees.

The fake is a real Engine without its constructor (no engine library here): the same class, only
the state pool_info reads. The fake library is either a library that exports every optional symbol
the method looks for (qe_slot_info, qe_conv_list, qe_num_tiers/qe_tier_info/qe_tier_name,
qe_archive_info, qe_pool_counters, qe_background_pause_stats, qe_restore_stats,
qe_restore_stats_by_source, qe_sibling_stats), one that exports none of them, or one in between
(slot and conversation rows but no counters). The whole returned dict, key order included, must
match in all three.
"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from engine import Engine

MAX_T, POOL, N_SLOTS = 32768, 24000, 4
SLOT_ROWS = [(100, MAX_T, 512, 1, 4096, 2, 0),    # (off, cap, pos, active, used, prio, paused/vram)
             (0, MAX_T, 0, 0, 0, 1, 2),            # vram: b[6] == 2
             (200, MAX_T, 256, 1, 1024, 1, 1),     # paused but not under VRAM pressure
             (0, MAX_T, 0, 0, 0, 0, 0)]
CONV_ROWS = [(1001, 5000, 0, 12500, 99, 1),        # (id, tokens, slot, idle_ms, unused, generating)
             (1002, 2000, -1, -1, 0, 0),           # archived, no idle time
             (1003, 1234, 2, 1500, 0, 1)]
TIERS = [("ram", 1024.0, 4, 1, 0.5), ("nvme", 4096.0, 8, 2, 2.0)]  # (name, bytes, objects, evictions, cap)
FULL_FNS = ("qe_slot_info", "qe_conv_list", "qe_num_tiers", "qe_tier_info", "qe_tier_name",
            "qe_archive_info", "qe_pool_counters", "qe_background_pause_stats", "qe_restore_stats",
            "qe_restore_stats_by_source", "qe_sibling_stats")


class FakeLib:
    """A stand-in for the ctypes library: each method is one exported symbol; the caller lists in
    fns exactly the symbols the library has (pool_info only calls what fns names)."""

    def __init__(self, slot_rows=SLOT_ROWS, conv_rows=CONV_ROWS, tiers=TIERS, archive=(0,) * 7,
                 counters=(0,) * 6, bg=(0, 0.0), restore=(0, 0), restore_src=(0, 0, 0, 0), sibling=(0, 0)):
        self.slot_rows, self.conv_rows, self.tiers = slot_rows, conv_rows, tiers
        self.archive, self.counters, self.bg = archive, counters, bg
        self.restore, self.restore_src, self.sibling = restore, restore_src, sibling

    def qe_num_tiers(self, h):
        return len(self.tiers)

    def qe_tier_info(self, h, i, buf):
        _, b, o, e, c = self.tiers[i]
        buf[0], buf[1], buf[2], buf[3] = b, o, e, c
        return 1

    def qe_tier_name(self, h, i):
        return self.tiers[i][0].encode()

    def qe_slot_info(self, h, i, b):
        for k, v in enumerate(self.slot_rows[i]):
            b[k] = v

    def qe_conv_list(self, h, cb, m):
        for k, row in enumerate(self.conv_rows):
            for j, v in enumerate(row):
                cb[6 * k + j] = v
        return len(self.conv_rows)

    def qe_archive_info(self, h, a):
        for k, v in enumerate(self.archive):
            a[k] = v

    def qe_pool_counters(self, h, c):
        for k, v in enumerate(self.counters):
            c[k] = v

    def qe_background_pause_stats(self, h, count, seconds):
        count[0], seconds[0] = self.bg

    def qe_restore_stats(self, h, hits, tokens):
        hits[0], tokens[0] = self.restore

    def qe_restore_stats_by_source(self, h, oh, ot, sh, st):
        oh[0], ot[0], sh[0], st[0] = self.restore_src

    def qe_sibling_stats(self, h, indexed, rescans):
        indexed[0], rescans[0] = self.sibling


def make_engine(fns, lib, active=(0, 2)):
    """An Engine without the constructor: only the state pool_info reads."""
    e = Engine.__new__(Engine)
    e.lib, e.h = lib, 7
    e.fns = set(fns)
    e.slots = [MAX_T] * N_SLOTS
    e._active = set(active)
    e.max_t, e.pool_tokens = MAX_T, POOL
    return e


def full_expected(convs):
    return {
        "pool_tokens": POOL, "max_context": MAX_T,
        "slots": [
            {"off": 100, "cap": MAX_T, "pos": 512, "active": True, "used": 4096, "prio": 2, "paused": False, "vram": False},
            {"off": 0, "cap": MAX_T, "pos": 0, "active": False, "used": 0, "prio": 1, "paused": True, "vram": True},
            {"off": 200, "cap": MAX_T, "pos": 256, "active": True, "used": 1024, "prio": 1, "paused": True, "vram": False},
            {"off": 0, "cap": MAX_T, "pos": 0, "active": False, "used": 0, "prio": 0, "paused": False, "vram": False}],
        "conversations": (
            [{"id": 1001, "tokens": 5000, "where": "slot 0", "idle_s": 12.5, "generating": True},
             {"id": 1002, "tokens": 2000, "where": "archive", "idle_s": None, "generating": False},
             {"id": 1003, "tokens": 1234, "where": "slot 2", "idle_s": 1.5, "generating": True}] if convs else []),
        "archives": {
            "ram": 3, "ram_bytes": 1024.0, "disk": 5, "disk_bytes": 2048.0,
            "pinned_bytes": 512.0, "pinned_used": 128.0, "disk_evictions": 7,
            "tiers": [{"tier": "ram", "bytes": 1024.0, "objects": 4, "evictions": 1, "cap": 0.5},
                      {"tier": "nvme", "bytes": 4096.0, "objects": 8, "evictions": 2, "cap": 2.0}],
            "restore_hits": 3, "restore_tokens": 8124,
            "restore_hits_own": 2, "restore_tokens_own": 5000,
            "restore_hits_sibling": 1, "restore_tokens_sibling": 3124,
            "sibling_indexed": 7, "sibling_rescans": 12},
        "events": {"grow": 1, "move": 2, "evict": 3, "pause": 4, "resume": 5},
        "paused": 6,
        "parked_interactive_total": 9,
        "parked_seconds_total": 1.5,
    }


def zero_expected():
    """No optional symbol: fallback slot rows (no vram key), zero counters, no per-source or sibling keys."""
    return {
        "pool_tokens": POOL, "max_context": MAX_T,
        "slots": [{"off": 0, "cap": MAX_T, "pos": 0, "active": i in (0, 2), "used": 0, "prio": 1, "paused": False}
                  for i in range(N_SLOTS)],
        "conversations": [],
        "archives": {"ram": 0, "ram_bytes": 0.0, "disk": 0, "disk_bytes": 0.0,
                     "pinned_bytes": 0.0, "pinned_used": 0.0, "disk_evictions": 0,
                     "tiers": [], "restore_hits": 0, "restore_tokens": 0},
        "events": {"grow": 0, "move": 0, "evict": 0, "pause": 0, "resume": 0},
        "paused": 0,
        "parked_interactive_total": 0,
        "parked_seconds_total": 0.0,
    }


# 1. a library with every optional symbol: the whole snapshot, exactly (and with convs=False: no list)
e = make_engine(FULL_FNS, FakeLib(archive=(3.0, 1024.0, 5.0, 2048.0, 512.0, 128.0, 7.0),
                                  counters=(1, 2, 3, 4, 5, 6), bg=(9, 1.5),
                                  restore=(3, 8124), restore_src=(2, 5000, 1, 3124), sibling=(7, 12)))
got = e.pool_info()
assert got == full_expected(True), got
assert e.pool_info(convs=False) == full_expected(False)
assert list(got) == ["pool_tokens", "max_context", "slots", "conversations", "archives", "events",
                     "paused", "parked_interactive_total", "parked_seconds_total"]
assert list(got["archives"]) == ["ram", "ram_bytes", "disk", "disk_bytes", "pinned_bytes", "pinned_used",
                                 "disk_evictions", "tiers", "restore_hits", "restore_tokens",
                                 "restore_hits_own", "restore_tokens_own", "restore_hits_sibling",
                                 "restore_tokens_sibling", "sibling_indexed", "sibling_rescans"]
assert list(got["slots"][0]) == ["off", "cap", "pos", "active", "used", "prio", "paused", "vram"]
assert list(got["conversations"][0]) == ["id", "tokens", "where", "idle_s", "generating"]

# 2. a library with none of them: the fallback snapshot, exactly
bare = make_engine((), types.SimpleNamespace())
got = bare.pool_info()
assert got == zero_expected(), got
assert list(got["slots"][0]) == ["off", "cap", "pos", "active", "used", "prio", "paused"]
assert list(got["archives"]) == ["ram", "ram_bytes", "disk", "disk_bytes", "pinned_bytes", "pinned_used",
                                 "disk_evictions", "tiers", "restore_hits", "restore_tokens"]

# 3. a library in between: slot and conversation rows (vram key, LRU list) but no counters
mid = make_engine(("qe_slot_info", "qe_conv_list"), FakeLib(archive=(0,) * 7))
got = mid.pool_info()
exp = zero_expected()
exp["slots"] = full_expected(True)["slots"]
exp["conversations"] = full_expected(True)["conversations"]
assert got == exp, got

print("test_char_pool_info ok")
