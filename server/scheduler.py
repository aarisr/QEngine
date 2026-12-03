"""
The server's scheduler, moved out of app.py (W/steward/MIKADO.md leaf 2): admission (Admission, the
QoS / class / pause / park constants and the request-shape helpers it reads: x-request-class, x-session-hash,
x-cache-ttl, QaSplit), the Job a request is driven by, repetition_period, and the request cancel
(Cancelled, Cancel). app.py re-exports every name (facade)."""
import ctypes
import json
import math
import re
import threading
import time

from qe_env import env_int, env_str
import engine_stats
import loop_guard
import tool_choice
from engine import SequenceFault
from grammar import Constraint, TokenLookup
from parsers import (Detok, DsmlParser, LpText, Parser, TOOL_FORMAT, diag, logprob_entry, mark, _pc, unmark)
from steering import DEFAULT as STEER_DEFAULT
from think_budget import ThinkControl, empty_reply


# QE_STEP_PROF=1: per-step host timing of the single-sequence decode loop (ctypes step call, metrics,
# feed = detokenize + parser hand-off, check_done, the rest of the loop iteration), one JSON line per
# request to $QE_STEP_PROF_FILE (default step_prof.jsonl) with the prompt ids, plus a log summary
STEP_PROF = env_str("QE_STEP_PROF", "0") != "0"


class QaSplit:
    """Queue-aware prefill / decode time split (Admission.qa step A). Prefill and decode time over the
    last ~QA_TAU seconds (exponential decay); window() = the decode time after a prefill pass of tc seconds."""

    def __init__(self, smin, smax, short_s=0.0):
        self.smin, self.smax, self.short_s = smin, smax, short_s
        self.acc = [0.0, 0.0]  # decayed seconds of prefill passes / decode steps
        self.t = time.time()

    def add(self, k, dt):
        now = time.time()
        f = math.exp(-(now - self.t) / QA_TAU)
        self.acc = [self.acc[0] * f, self.acc[1] * f]
        self.acc[k] += dt
        self.t = now

    def window(self, tc, adm, inflight, queue, active):
        """Prompts in flight / queued: the next pass serves the one with the least left (shortest first). Short (at most
        --prefill-short rows): no decode window beyond the one step the loop runs anyway; else the decoders' share by head
        count A / (A + W) within [smin, smax]. Either way the decoders' share over the window stays >= smin."""
        e = adm.e
        if self.short_s > 0 and any(j.est is None for j in queue):
            # (shared batches: a request that arrived during the pass has no estimate yet; counted as its whole prompt it
            # made a short turn look long, and the decoders got a head-count window while it waited: 16 in flight TTFT
            # p50 0.61 s vs 0.35 s for the fixed split)
            adm.estimate(time.time())
        lefts = [len(j.ids) - max(0, e.prefill_pos(j.slot)) for j in inflight]
        lefts += [j.est if j.est is not None else len(j.ids) for j in queue]
        A = sum(1 for j in active if not j.finished)
        W = len(inflight) + len(queue)
        s = 0.0
        if lefts and min(lefts) > adm.short and A > 0:
            s = min(self.smax, max(self.smin, A / (A + W)))
        elif self.short_s > 0 and A > 0:
            # shared prefill batches, a short prompt next: a fixed short window after every pass and no catch-up window
            # (arrivals during it join the next shared batch; the catch-up of the floor came in bursts that held the
            # queued prompts: 16 in flight TTFT mean 0.78-0.90 s vs 0.43 s with the fixed 0.10 split)
            return tc * self.short_s / (1 - self.short_s)
        win = tc * s / (1 - s) if 0 < s < 1 else 0.0
        pf, dec = self.acc
        if self.smin > 0 and pf + dec > 0:  # floor: the decoders' share of the recent time
            win = max(win, (self.smin * (pf + dec) - dec) / (1 - self.smin))
        return win


CLS_BG = {"background"}  # x-request-class header values that schedule as background (class 1)


CLS_PRIO = {"priority"}  # x-request-class values that jump the interactive queue ([al0-0040], three classes, bead 01cf)


def request_prio_of(headers_get):
    """[al0-0040] 1 when x-request-class is 'priority' (case-insensitive, stripped), else 0. A priority
    request stays class 0 for the engine (interactive pause/admission rules unchanged); the Python
    scheduler orders it ahead of other interactive work and lets it pause sooner (prio_pause_wait)."""
    v = headers_get("x-request-class")
    return 1 if v and v.strip().lower() in CLS_PRIO else 0


FLUSH_DEADLINE_MAX_S = 3600  # [al0-0043] upper bound of the flush endpoint's deadline_s


def flush_deadline_of(body):
    """[al0-0043] The flush request's optional deadline_s: (seconds, None), 0.0 when absent; (None, error) when it is
    not a number in (0, FLUSH_DEADLINE_MAX_S]."""
    d = body.get("deadline_s")
    if d is None:
        return 0.0, None
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not 0 < d <= FLUSH_DEADLINE_MAX_S:
        return None, f"deadline_s must be a number in (0, {FLUSH_DEADLINE_MAX_S}]"
    return float(d), None


def request_class_of(headers_get):
    """The request's scheduling class from the x-request-class header: 1 (background) for 'background'
    (case-insensitive, stripped), 0 (interactive) for a missing or unknown value."""
    v = headers_get("x-request-class")
    return 1 if v and v.strip().lower() in CLS_BG else 0


SESSION_HASH = re.compile(r"^[0-9a-f]{1,32}$")


def session_hash_of(headers_get):
    """The gpu-scheduler's x-session-hash header (the sha256 prefix of the client's session key, 12 hex):
    the hash when the value is 1-32 lowercase hex characters, else None (the request's log line and
    /api/stats recent[] entry then carry no session, as before the header existed)."""
    v = headers_get("x-session-hash")
    return v if v and SESSION_HASH.match(v) else None


def cache_ttl_of(headers_get):
    """The x-cache-ttl header (class short / default / long, case-insensitive; anything else is "default") as seconds,
    mapped by QE_CACHE_TTL_SHORT_S / QE_CACHE_TTL_DEFAULT_S / QE_CACHE_TTL_LONG_S and capped at QE_CACHE_MAX_AGE_S. The
    engine drops the session's archives once it runs out (TTL expiry)."""
    cls = (headers_get("x-cache-ttl") or "default").strip().lower()
    cap = env_int("QE_CACHE_MAX_AGE_S", 7 * 24 * 3600)
    secs = {"short": env_int("QE_CACHE_TTL_SHORT_S", 3600), "default": env_int("QE_CACHE_TTL_DEFAULT_S", 24 * 3600),
            "long": env_int("QE_CACHE_TTL_LONG_S", 7 * 24 * 3600)}
    return min(secs.get(cls, secs["default"]), cap)


class Admission:
    """Which queued request the scheduler starts next (engine thread; called under gen.cv)."""

    def __init__(self, gen):
        self.g, self.e, a = gen, gen.engine, gen.args
        self.aging, self.pre_min = a.prefill_aging, a.preempt_min
        self.backfill_wait = getattr(a, "backfill_wait", 0)
        # a request pauses others only after waiting this long (a short turn does not pay two full KV transfers of a
        # sequence that would end in seconds; review M1)
        self.pause_wait = getattr(a, "pause_wait", PAUSE_WAIT)
        # [al0-0040] a priority request that does not fit pauses sooner (short completion()/edit calls)
        self.prio_pause_wait = min(self.pause_wait, getattr(a, "prio_pause_wait", PRIO_PAUSE_WAIT))
        self.k = a.mtp_k
        self.last_note = 0.0
        # several prompts in one prefill batch (Flash-Next): every admitted text prompt joins the next batches
        self.multi = gen.engine.can_prefill_multi() if hasattr(gen.engine, "can_prefill_multi") else False
        # passes bound by the PCIe copies of the host-backed experts (2 cards): the large batch also while requests wait
        self.pass_bound = self.multi and gen.engine.prefill_pass_bound()
        # shared batches: cut-ins at any time, the longest prompt in flight keeps this share of the rows (0: the old
        # cut-in rounds with the preempt_min gap). Default (None): 0.5 where passes are copy-bound (measured there,
        #), else 0; an explicit value applies on any Flash-Next server
        ls = getattr(a, "long_share", None)
        if ls is None:
            ls = LONG_SHARE if self.pass_bound else 0.0
        elif not 0.0 <= ls <= 0.95:
            print(f"[sched] --long-share {ls} out of [0, 0.95]: {min(0.95, max(0.0, ls))} used", flush=True)
        self.long_share = min(0.95, max(0.0, ls)) if self.multi else 0.0
        self.long_job, self.credit, self.pos0 = None, 0.0, None
        # --fill-passes 1 (opt-in, with a share): the other prompts in flight take each shared batch first, oldest
        # first; the longest prompt fills the rest of every pass and keeps at least long_share of its rows (it leads
        # capped to that share when the others want more). Default 0: the per-pass credit rule; full
        # passes did not beat it on short appends in the user profile
        # (not in mode B, FLASH_PAR=pp: its stage queues take whole prompts and ignore row caps)
        self.fill = bool(getattr(a, "fill_passes", 0)) and (getattr(gen.engine, "par", None) or {}).get("mode", "tp") != "pp"
        self.caps = {}
        # queue-aware split (--prefill-share-min < --prefill-share; engines that prefill one prompt per pass, time split):
        # short prompts never wait for a decode window, a long one shares the time by head count, the decoders keep a
        # floor share over the last QA_TAU seconds; cut-ins up to --prefill-short rows (step A).
        # Default on for the 27B and Flash-Next in TP mode with passes not bound by expert copies (3 cards; measured
        # there; Flash-Next: the time split only, a fixed 0.10 window after every pass while short prompts are next, its
        # shared batches keep their own cut-in rules); an explicit --prefill-share-min applies to any such engine
        smin = getattr(a, "prefill_share_min", None)
        fam = getattr(getattr(gen, "profile", None), "family", None)
        smax = getattr(a, "prefill_share", 0.5)
        if smin is None:
            # (Flash-Next with passes bound by host-backed expert copies (2 cards) or in mode B: not measured, the fixed split)
            smin = (QA_SHARE_MIN if fam == "qwen38-27b" else
                    QA_SHARE_MIN_MULTI if fam == "qwen38-flash-next" and not self.pass_bound and
                    (getattr(gen.engine, "par", None) or {}).get("mode", "tp") == "tp" else smax)
        self.share_min = min(max(0.0, smin), smax)
        self.short = max(1, int(getattr(a, "prefill_short", 4096)))
        self.qa = (self.share_min < smax and getattr(a, "prefill_chunk", 0) > 0 and
                   getattr(a, "prefill_turns", "time") != "slices")
        # (the cut-in rule between the chunks of a long prompt: engines that prefill one prompt per pass only)
        self.qa_cut = self.qa and not self.multi
        if self.qa:
            short_txt = (f"prompts up to {self.short} rows next: the decoders get {self.share_min:.2f} of the time after every "
                         f"pass" if self.multi else
                         f"prompts up to {self.short} rows run back to back with one decode step between passes")
            print(f"[sched] queue-aware prefill split: {short_txt}; longer ones leave the decoders A / (A + W) of the time within "
                  f"[{self.share_min:.2f}, {smax:.2f}]; decoders' floor {self.share_min:.2f} over {QA_TAU:.0f} s",
                  flush=True)
        # [q27-park-c] park replies beyond the seats: default on for the 27B (measured there), any engine with qe_park when
        # --park 1 is given
        pk = getattr(a, "park", None)
        if pk is None:
            # ([qfn-ttft-park] Flash-Next: measured on 3 cards in TP mode with shared batches; 2 cards (passes bound by
            # expert copies) and mode B keep it off)
            pk = 1 if fam == "qwen38-27b" or (fam == "qwen38-flash-next" and self.multi and not self.pass_bound and
                                              (getattr(gen.engine, "par", None) or {}).get("mode", "tp") == "tp") else 0
        self.seats = len(getattr(self.e, "slots", []) or []) or int(getattr(self.e, "nslots", 0))
        self.bg_reserved = max(0, env_int("QE_BG_RESERVED_SEQS", 0))
        rv = getattr(a, "park_reserve", None)
        if rv is None:  # (Flash-Next: the reserved seats' prompts share prefill batches; 4 measured over 2)
            rv = PARK_RESERVE_MULTI if self.multi else PARK_RESERVE
        self.reserve = max(1, int(rv))
        self.park = bool(pk) and hasattr(self.e, "can_park") and self.e.can_park() and self.seats > self.reserve + 1
        if self.park:
            print(f"[sched] replies beyond {self.seats - self.reserve} decoding sequences are parked in host memory after "
                  f"their first token ({self.reserve} seats kept for prompts) and resume oldest first", flush=True)
        # --preempt-max default: the profile's (Flash-Next 8192) with the shared-batch cut-ins, else the old 1024
        if getattr(a, "preempt_max", None) is None:
            d = getattr(getattr(gen, "profile", None), "defaults", None) or {}
            a.preempt_max = d.get("preempt_max", 1024) if self.long_share > 0 else 1024
        self.pre_max = a.preempt_max
        # pass-bound (a pass costs ~0.65 s of PCIe expert copies whatever its rows): the big batch also while others decode,
        # ~2x the prompt rows per decode stall of +0.13 s (agents + long prompts: short-turn TTFT p90 -41..-58 %,
        #), at most the measured 4096; an explicit --prefill-chunk keeps its value
        busy = min(getattr(a, "prefill_chunk_idle", 0), PASS_BOUND_CHUNK)
        if self.pass_bound and getattr(a, "prefill_chunk_auto", False) and busy > a.prefill_chunk > 0:
            a.prefill_chunk = busy
            print(f"[sched] prefill chunk {a.prefill_chunk} also while sequences decode (passes bound by expert copies)",
                  flush=True)
        if self.long_share > 0:
            print(f"[sched] cut-ins up to {self.pre_max} tokens join the shared prefill batches at once; the longest prompt "
                  f"keeps {self.long_share:.2f} of the rows", flush=True)
        if self.multi:
            print(f"[sched] several queued prompts share prefill batches"
                  f"{' (passes bound by host-backed expert copies: large batches also while requests wait)' if self.pass_bound else ''}",
                  flush=True)

    def note(self, msg):  # scheduler notes that would repeat every loop: at most one per second
        if time.time() - self.last_note > 1.0:
            self.last_note = time.time()
            print(msg, flush=True)

    def estimate(self, now):
        # prefill cost of the queued requests: prompt tokens minus what the caches hold
        # (engine probe, no side effects; refreshed at most twice a second)
        e = self.e
        timer = getattr(getattr(self.g, "metrics", None), "probe_timer", False)
        for j in self.g.queue:
            if j.est is None or now - j.t_est > 0.5:
                e.set_steering(*j.p.get("steering_sel", STEER_DEFAULT))  # (cached states are keyed by it)
                if timer:
                    started = _pc()
                    cached = e.probe_cached(j.ids)
                    self.g.metrics.probe_cached(_pc() - started)
                    j.est = len(j.ids) - cached
                else:
                    j.est = len(j.ids) - e.probe_cached(j.ids)
                j.t_est = now

    def pause_wait_of(self, j, background_active=False):
        """[al0-0040] How long a request that does not fit waits before it pauses decoders.
        [al0-0041] An interactive request pauses at once while background sequences decode: bulk work
        never holds a lane back (the engine pauses background first)."""
        if j.cls != 1 and background_active:
            return 0.0
        return self.prio_pause_wait if getattr(j, "prio", 0) else self.pause_wait

    def background_active(self):
        """[al0-0041] True while a background sequence is admitted (the metrics' class counts)."""
        metrics = getattr(self.g, "metrics", None)
        return bool(metrics and metrics.active_by_class().get("background", 0))

    def pick_next(self, now, prefills):
        """The queued requests that may be prefilled next, best first (empty: keep waiting): the
        least left to compute, aged so that nothing starves (every second of waiting is worth
        `aging` tokens); the interactive class before background (aging still anti-starves within a
        class); every conversation alike (no main-thread rule, user decision 2026-11-12).
        While a long prompt is in progress only a request with at most preempt_max tokens left may
        cut in (this cut-in rule only with --long-share 0; with a share the shared-batch rule below
        applies)."""
        q = self.g.queue
        if not q:
            return []
        self.estimate(now)
        order = sorted(range(len(q)), key=lambda i: (q[i].cls, -getattr(q[i], "prio", 0),
                                                       q[i].est - (now - q[i].t_enq) * self.aging))
        if not prefills:
            return order
        join = []
        if self.multi and len(prefills) < MULTI_MAX and self.long_share <= 0:
            # text prompts join the shared batches of the ones in flight while all of them fit one batch (a long prompt
            # gains nothing from sharing and admitting it early only claims its KV region ahead); else the cut-in rule
            cap = self.join_cap()
            left = sum(len(j.ids) - max(0, self.e.prefill_pos(j.slot)) for j in prefills)
            join = [i for i in order if not getattr(q[i].ids, "mm", None) and left + q[i].est <= cap]
            if join:
                return join
        left_of = lambda j: len(j.ids) - max(0, self.e.prefill_pos(j.slot))
        long_ = max(prefills, key=left_of)
        pos = max(0, self.e.prefill_pos(long_.slot))
        if self.long_share > 0:
            # (this includes the join rule above: a prompt that fits one batch with the ones in flight also joins)
            # shared batches with a guaranteed share for the longest prompt (batch_order): a text prompt with at most
            # preempt_max tokens left joins the next batch at once, whatever the long one has done since the last
            # cut-in. Before, it waited for preempt_min tokens of the long prompt between rounds, and a 1-8K tool result
            # (above preempt_max 1024) waited for the whole long prompt
            if len(prefills) >= MULTI_MAX:
                return []
            cap = self.join_cap()
            left = sum(left_of(j) for j in prefills)
            # (by size and age only, no main-thread rule: user decision 2026-11-12, every conversation alike)
            elig = lambda i: not getattr(q[i].ids, "mm", None) and (q[i].est <= self.pre_max or left + q[i].est <= cap)
            # nothing starves: once the best queued request by the aged order cannot join (too large, images) and has
            # waited backfill_wait, nothing more joins, the prompts in flight drain and it starts next (before: shorts
            # arriving every few seconds kept the batch busy and a 20K prompt or an image turn waited without bound)
            if not elig(order[0]) and now - q[order[0]].t_enq > self.backfill_wait:
                return []
            return [i for i in order if elig(i)]
        if self.pre_max <= 0 or (len(prefills) >= 2 and not self.multi):
            return []
        if self.qa_cut:
            # queue-aware split: a queued text request with at most --prefill-short rows (and fewer than the prompt in
            # flight has left) starts between its chunks, whatever it has left; the long prompt gets at least one pass
            # between two cut-ins (cut_at: its position at the last one): at least a third of the passes with 4K cut-ins (two
            # passes each), half with cut-ins of one pass
            left_long = len(long_.ids) - pos
            if long_.cut_at is not None and pos <= long_.cut_at:
                return []
            return [i for i in order if not getattr(q[i].ids, "mm", None) and q[i].est <= self.short and q[i].est < left_long]
        if len(long_.ids) - pos < self.pre_min:
            return []
        cuts = [j for j in prefills if j is not long_]
        if cuts:
            # a cut-in round (shared batches): more short requests join it while any of its cut-ins is in flight, up to
            # one batch of prompt tokens per round in all (before: one cut-in at a time, the rest of a burst waited
            # preempt_min tokens of the long prompt each). The long prompt still advances preempt_min tokens between
            # rounds, so it keeps a bounded share and finishes in bounded time however many requests keep arriving
            if len(prefills) >= MULTI_MAX:
                return []
            room = self.join_cap() - long_.round_tok
            return [i for i in order if not getattr(q[i].ids, "mm", None) and q[i].est <= min(self.pre_max, room)]
        # fairness: between cut-in rounds the long prompt advances preempt_min tokens per join-cap batch of cut-in tokens
        # in the last round (a full round: preempt_min; a lone 600-token cut-in: ~1K), so cut-ins take at most
        # join_cap / (join_cap + preempt_min) of the prompt rows (~36 % with the defaults) and the long one finishes
        if long_.cut_at is not None and pos - long_.cut_at < min(self.pre_min, long_.round_tok * self.pre_min / self.join_cap()):
            return []
        return [i for i in order if not getattr(q[i].ids, "mm", None) and q[i].est <= self.pre_max]

    def join_cap(self):  # prompt rows in flight that still share one prefill batch (the idle batch + a tail chunk)
        # (the idle batch only where prompts share batches: gpt-oss's idle chunk is one prompt's call, review pfidle M1)
        return max(self.g.args.prefill_chunk, self.g.args.prefill_chunk_idle if self.multi else 0) + 512

    def batch_order(self, now, prefills, budget=None):
        """Prompts in flight in the order they get rows of a shared prefill batch: least left first, aged (as
        pick_next); a long prompt gets what is left of the batch. Prompts that end within one batch (cut-ins) come
        before longer ones: aged by its wait in the queue, a long prompt in progress for ~45 s sorted ahead of a
        cut-in, took the whole batch and the cut-in waited for all of it (KV in RAM, t8 + 262K: TTFT p50 58 s).
        With --long-share the longest prompt is placed explicitly: first while it is owed rows, else last."""
        cap = self.join_cap()
        left = {id(j): len(j.ids) - max(0, self.e.prefill_pos(j.slot)) for j in prefills}
        def key(j):
            return (left[id(j)] > cap, -getattr(j, "prio", 0), left[id(j)] - (now - j.t_enq) * self.aging)
        order = sorted(prefills, key=key)
        self.pos0 = None
        self.caps = {}
        if self.long_share > 0 and self.fill and len(prefills) >= 2:
            # full passes: the others by age (oldest first), the longest prompt last, so it
            # takes whatever rows they leave. When they want more than (1 - long_share) of the batch, it leads instead,
            # capped to long_share of the rows (whole 512-row chunks), and they share the rest: every pass is full and
            # the long prompt gets at least its share of every pass (no pass of its own that the others wait out)
            long_ = max(prefills, key=lambda j: left[id(j)])
            others = sorted((j for j in prefills if j is not long_), key=lambda j: j.t_enq)
            T = min(int(budget), cap - 512) if budget else cap - 512  # (the engine's batch: min(budget, its batch rows))
            keep = max(512, int(self.long_share * T) // 512 * 512)
            self.long_job, self.credit = None, 0.0
            if sum(left[id(j)] for j in others) <= T - keep or left[id(long_)] <= keep:
                return others + [long_]
            self.caps = {id(long_): keep}
            return [long_] + others
        if self.long_share > 0 and len(prefills) >= 2:
            # the longest prompt keeps long_share of the prompt rows: the batch rows it got short of its share since the
            # cut-ins began (credit) put it first in the next batch (the engine then gives it the whole batch), else it
            # goes last and gets what the cut-ins leave (placed last explicitly: by the aged key a long prompt in flight
            # for a while sorted ahead of a 5-8K cut-in, which then waited for all of it)
            long_ = max(prefills, key=lambda j: left[id(j)])
            if long_ is not self.long_job:
                self.long_job, self.credit = long_, 0.0
            order.remove(long_)
            if self.credit > 0:
                order.insert(0, long_)
            else:
                order.append(long_)
            self.pos0 = {id(j): len(j.ids) - left[id(j)] for j in prefills}
        else:
            self.long_job, self.credit = None, 0.0
        return order

    def account(self, prefills, budget):
        """After a batch of batch_order's prompts: the long prompt's credit grows by its share of the batch and shrinks
        by the part of the batch's rows it got, per pass (bounded by one pass either way, so neither side banks a long
        run). Per pass, not per row: a pass costs about the same whatever its rows where passes are copy-bound, and a
        row count let small cut-in batches (a few hundred rows, without the long prompt) take most of the passes (62K
        prompt 28 -> 56 s next to agents)."""
        if self.pos0 is None or self.long_job is None:  # (--fill-passes: no credit to keep)
            return
        if len(prefills) < 2:  # the long prompt ran alone: no cut-in to share with, nothing owed either way
            self.credit, self.pos0 = 0.0, None
            return
        rows = {}
        for j in prefills:
            p0 = self.pos0.get(id(j))
            if p0 is None:
                continue
            p = self.e.prefill_pos(j.slot)
            rows[id(j)] = max(0, (len(j.ids) if p < 0 else min(p, len(j.ids))) - p0)
        tot = sum(rows.values())
        if tot > 0:
            self.credit = min(1.0, max(-1.0, self.credit + self.long_share - rows.get(id(self.long_job), 0) / tot))
        self.pos0 = None
        p = self.e.prefill_pos(self.long_job.slot)
        if p < 0 or p >= len(self.long_job.ids):  # (it ended in this batch: not kept referenced until the next one)
            self.long_job, self.credit = None, 0.0

    def admit_next(self, now, prefills):
        """Index of the queued request to start now, or None. The best candidate that fits the pool
        goes; one that does not fit lets the next ones that fit start before it (backfill) until it
        has waited backfill_wait seconds: then nothing passes it any more.
        A request that does not fit and has waited pause_wait seconds pauses decoding sequences
        (never a prefill) when that makes it fit: the most recently admitted ones first
        (src/pool_order.h), whoever they are. Never while a sequence is paused: it resumes first
        (the engines' pause_for does not count paused rooms, can_admit does: a newcomer would take
        the room the paused one waits for, again for every arrival)."""
        g, e = self.g, self.e
        blocked = None
        for i in self.pick_next(now, prefills):
            j = g.queue[i]
            if blocked is not None and now - blocked.t_enq > self.backfill_wait:
                continue  # starvation guard: nothing passes it any more
            if j.cls != 1:
                allowed = e.class_admission_allowed(j.cls, self.bg_reserved) if hasattr(e, "class_admission_allowed") else None
                if allowed is None:
                    metrics = getattr(g, "metrics", None)
                    active = metrics.active_by_class() if metrics else {"interactive": 0, "background": 0}
                    allowed = active["interactive"] < max(0, self.seats - self.bg_reserved)
                if not allowed:
                    if blocked is None:
                        blocked = j
                    continue
            need = len(j.ids) + self.k + 2
            if e.can_admit(need):
                if blocked is not None:
                    g.sched["backfills"] += 1
                    self.note(f"[sched] backfill: {need} tokens start while {len(blocked.ids)} tokens "
                              f"(waiting {now - blocked.t_enq:.1f} s) do not fit")
                return i
            ps = e.pause_state() if hasattr(e, "pause_state") else None
            if ps is not None and ps[1] == 0 and now - j.t_enq >= self.pause_wait_of(j, self.background_active()):
                if hasattr(e, "protect_ids"):  # [ink-archprot] its archived conversation stays while the copies make room
                    e.protect_ids(j.ids, j)
                ok = e.pause_for(need, j.cls)  # (background callers do not pause interactive decoders)
                ps2 = e.pause_state()  # (also after a False: pause_slot may have failed after pausing some)
                if ps2 is not None and ps2[0] > ps[0]:  # (counted and logged only when something was paused)
                    g.sched["pauses"] += 1
                    g.cur_slot = -1  # a paused slot may have been the current single sequence
                    print(f"[sched] {need} tokens (waited {now - j.t_enq:.1f} s): paused {ps2[0] - ps[0]} of the most "
                          f"recently admitted decoding sequences{' to admit it' if ok else ' (then the pause failed: not admitted)'}",
                          flush=True)
                if ok:
                    return i
            if blocked is None:
                blocked = j
        if blocked is not None:
            self.note(f"[sched] no room for {len(blocked.ids) + self.k + 2} tokens next to the running sequences")
        return None


def repetition_period(ids, max_period=200, min_span=600, min_reps=5):
    """Period p of a degenerate loop at the end of ids (the last max(min_span, min_reps * p)
    tokens repeat with period p), else 0. Real text (even lists, tables, code) does not repeat
    exactly that long."""
    n = len(ids)
    for p in range(1, max_period + 1):
        span = max(min_span, min_reps * p)
        if span + p > n:
            break
        if ids[n - span:] == ids[n - span - p:n - p]:
            return p
    return 0


STOP_ROLLBACK = env_int("QE_STOP_ROLLBACK", 2)
QA_SHARE_MIN = 0.10  # --prefill-share-min default for the 27B (the decoders' floor share; 0.15 measured slower at 16 in flight)
QA_SHARE_MIN_MULTI = 0.10  # Flash-Next (shared prefill batches): fixed 0.10 / 0.15 equal at 4 / 16 in flight (0.10 mean 0.43 vs 0.50 s), 0.25 slower
PARK_RESERVE = 2  # --park-reserve default: seats kept for prompts while replies wait parked ([q27-park-c])
PARK_RESERVE_MULTI = 4  # the same with shared prefill batches (Flash-Next, [qfn-ttft-park]: c32 / c64 p95 0.87 / 0.80 -> 0.64 / 0.65 s)
QA_TAU = 2.0  # s: the window of the decoders' floor share (queue-aware split, --prefill-share-min)
MULTI_MAX = 8  # prompts in flight that share prefill batches (the engine's FLASH_MAX_PREFILLS default)
PRIO_PAUSE_WAIT = 0.5  # [al0-0040] the pause wait of an x-request-class: priority request (s)
PAUSE_WAIT = 3.0  # --pause-wait default (s): how long a request that does not fit waits before it pauses others
LONG_SHARE = 0.5  # --long-share default where passes are copy-bound (the knee for short appends)
PASS_BOUND_CHUNK = 4096  # the prefill chunk while others decode on pass-bound servers (measured)


class Job:
    """One generation request driven by the scheduler thread."""

    text_mk = ""  # the reply with the real tag tokens marked (server/content_markers.py); text_all: the text itself
    eos_end = False  # the model ended the reply itself
    stop_sent = 0  # stop sequences: the length of text_all that went to the client (stop_scan)
    answer_at = 0  # stop sequences match from here; None: a guard-opened thinking turn whose answer has not begun (stop_from)
    answer_max = None  # a guard-opened thinking turn: the client's max_tokens, for the answer alone
    tool_banned = False  # [tool-choice-ban] tool_choice none through the engine's static ban (begin_start)
    tool_hold = False  # tool_choice required / named: client stops wait until the forced call is complete (stop_from)
    cut_think = (False, True)  # tool_choice none, no grammar tier, no ThinkControl: (inside <think>, no answer yet)
    lp = None  # OpenAI logprobs: top_logprobs of each token, None: off (no engine or token work at all)
    lp_row = 0  # logprobs: the row of the token being fed

    def n_out(self):
        """Generated tokens as usage reports them: the reply's tokens plus the end token the model generated (EOS /
        <|im_end|>, as vLLM counts it; DECISIONS 11-14). Not when the reply ended by length, a stop string, a tool call
        cut or the server's own stops: no end token was generated; structured output that ends when its grammar
        completes counts none either (vLLM would sample one more step). self.n stays the reply's text tokens
        (max_tokens, trims, context checks)."""
        return self.n + (1 if self.eos_end and not self.cut else 0)

    def __init__(self, gen, ids, p, on_text, cancelled, affinity, cls=0):
        self.gen, self.ids, self.p, self.on_text, self.cancelled = gen, ids, p, on_text, cancelled
        self.affinity = affinity
        self.cls = cls
        self.prio = 0  # [al0-0040] 1: x-request-class priority (request_prio_of), queued ahead within its class
        self.cache_ttl_s = 0  # the request's x-cache-ttl class in seconds (cache_ttl_of)
        self.session = None  # the request's x-session-hash header (session_hash_of): the [chat] line and /api/stats recent[]
        self.lp = p.get("logprobs")
        self.grammar, self.grammar_s, self.gsteps = None, 0.0, 0  # structured output (begin_start)
        self.glk = None  # TokenLookup of a constrained reply (grammar.py)
        self.done = threading.Event()
        self.error, self.stats, self.slot = None, None, -1
        self.penalty, self.guarded = None, 0  # (presence, frequency) in force; loop guard: repeated turns before
        self.finished = False
        self.t_enq, self.est, self.t_est = time.time(), None, 0.0  # scheduler: prefill-cost estimate
        self.cut_at = None  # prefill position at the last cut-in by a short request (fairness)
        self.round_tok = 0  # prompt tokens of the cut-in round in progress on this (long) prompt
        # the main-thread label (server/agents.py): logs, /api/stats and the CACHE_PARTIAL check only. Neither the
        # scheduler nor the engines order by it (no main-thread priority, user decision 2026-11-12)
        info = getattr(ids, "agent", None)
        self.prio = 2 if (gen.agents.is_main_now(info) if info is not None
                          else getattr(ids, "label", "") == "main agent") else 1
        self.prof, self.prof_detok, self.prof_emit = [], 0.0, 0.0  # QE_STEP_PROF

    def begin_start(self):
        g, e, p = self.gen, self.gen.engine, self.p
        # values the client does not send (Claude Code sends none): the model card's for this reply's mode, or
        # --temperature / --top-p / ... Sampling at temperature 1 without them (top_p 1, top_k 40) lets tail tokens
        # break tool-call syntax.
        d = g.sampling_defaults[bool(p.get("thinking", True))]
        temp = p.get("temperature")
        temp = d["temperature"] if temp is None else temp
        # an explicit 0 is a value, only a missing one takes the default; top_k 0 = no top-k cut (the engine's candidate
        # list: 27B / Flash-Next / DSV4 64, the others the full vocabulary); top_p <= 0 = only the top token: greedy
        # (every engine reads top_p <= 0 as "no top-p cut", so it becomes temperature 0 here)
        top_p, top_k, min_p = (d[k] if p.get(k) is None else p[k] for k in ("top_p", "top_k", "min_p"))
        if float(top_p) <= 0:
            temp = 0
        self.max_new = p.get("max_tokens") or (e.max_t - len(self.ids) - 16)
        self.stops = [s for s in (p.get("stop") or []) if s]
        self.t0 = time.time()
        g.metrics.prefill_start(self)
        e.set_steering(*p.get("steering_sel", STEER_DEFAULT))  # this request's steering (keys the cached prefixes)
        if hasattr(e, "set_session"):  # the archive's identity (x-session-hash) and TTL class: set before the start tags its slot
            e.set_session(self.session, self.cache_ttl_s)
        self.slot = e.start_begin(self.ids, g.args.mtp_k, self.affinity, g.system_end(self.ids),
                                  getattr(self.ids, "mm", None))
        flag = getattr(self.cancelled, "flag", None)
        if flag is not None and hasattr(e, "set_abort_flag"):  # [srv-disconnect] DSV4: the cancel stops a prefill inside its call
            e.set_abort_flag(self.slot, flag)
        if p.get("cache_prompt") is False and hasattr(e, "set_no_cache"):  # [shared-srv] DSV4: no reuse for this request
            e.set_no_cache(self.slot)
        if hasattr(e, "set_trim"):  # DSV4 [dsv4-srv-stop]: no stop trim in thinking mode without tools (the next turn drops
            e.set_trim(self.slot, not (p.get("thinking") and not p.get("has_tools")))  # the reasoning: the snapshot serves it)
        self.pf0 = max(e.prefill_pos(self.slot), 0)  # rows cached at the start (live prefill progress: Generator.pf_progress)
        # after start_begin: the engine applies sampling parameters to its current slot, which
        # is this request's only now (before, they landed on whichever sequence was current)
        # presence / frequency penalty: the request's, else the server default for sampled requests (greedy ones
        # stay greedy: deterministic checks); the loop guard raises presence and seeds it with the repeated reply
        pres, freq = p.get("presence_penalty"), p.get("frequency_penalty")
        explicit = pres is not None or freq is not None
        pres = float(pres if pres is not None else (d["presence_penalty"] if temp > 0 else 0.0))
        freq = float(freq if freq is not None else (getattr(g.args, "frequency_penalty", 0.0) if temp > 0 else 0.0))
        guard = getattr(self.ids, "guard", None)
        seed = []
        if guard is not None:
            pres = max(pres, guard["presence"])
            seed = loop_guard.last_reply_tokens(self.ids, g.im_start, g.asst_ids, g.im_end, g.special_min, g.ws_ids)
        can_pen = not getattr(g.profile, "is_gptoss", False) or "qe_set_penalty" in getattr(e, "fns", ())
        if temp <= 0 and (pres or freq) and (explicit or guard is not None) and can_pen:
            # greedy with a penalty: the penalised argmax ([gptoss-rel1] not on an engine without penalties: the
            # top_k = 1 path would only make the reply slower, filtered sampling takes the full head)
            temp, top_p, top_k, min_p = 1.0, 1.0, 1, 0.0
        # an explicit seed is kept, 0 included (`or` replaced seed 0 with a time seed); the GLM engine takes 0 for "a
        # random seed": an explicit 0 goes there as another fixed value, so seed 0 repeats there too
        seed_v = p.get("seed")
        seed_v = int(time.time() * 1e6) if seed_v is None else int(seed_v)
        if seed_v == 0 and getattr(g.profile, "is_glm", False):
            seed_v = 0x9E3779B97F4A7C15
        e.set_sampling(temp, top_p, top_k, min_p, seed_v)
        self.penalty = (pres, freq) if temp > 0 and (pres or freq) else None
        if self.penalty and not e.set_penalty(pres, freq, seed):
            self.penalty = None
        if guard is not None:
            e.set_no_lookup(self.slot, True)
            self.guarded = guard["turns"]
            g.guard_note(dict(guard, seed=len(seed)))
        e.set_prio(self.slot, self.prio)
        if hasattr(e, "set_class"):  # (the engine's QoS: the scheduler pauses by class, admit pauses only lower)
            e.set_class(self.slot, self.cls)
        self.grammar = self.p.get("grammar")
        tcs = self.p.get("tool_choice")
        self.tool_banned = False
        if self.grammar is None and tcs and not tcs.get("cut") and g.tool_tier is not None:
            if tcs["mode"] == tool_choice.NONE and g.tool_ban and self.lp is None:
                # tool_choice none: the engine never picks <tool_call> for this reply (static ban, set per start after
                # start_begin, which clears it); the slot stays batched, runs ahead and keeps its drafts
                e.ban_tokens(self.slot, g.tool_tier.none_ids())
                self.tool_banned = True
            else:
                # tool_choice none (with logprobs, or no engine ban) / required / named (server/tool_choice.py): a fresh
                # automaton per start, through the grammar path; it knows from the prompt whether the reply opens
                # inside <think>
                opens = g.think_ids.ok and g.think_ids.open_at_end(self.ids, g.im_start)
                self.grammar = Constraint(g.tool_tier.matcher(tcs, opens), sorted(g.eos))
        self.grammar_s = 0.0
        if self.grammar is not None:  # constrained from the first token on (prompt's last chunk)
            tg = time.perf_counter()
            self.grammar.fill(e.mask_buffer(self.slot)[0])
            e.constrain(self.slot, True)
            if self.lp is None and hasattr(e, "set_check"):   # [dsv4-rel8-optgram] DSV4: constrained DSpark passes
                e.set_check(self.slot, self.grammar.legal_prefix)
            self.grammar_s += time.perf_counter() - tg
        if self.lp is not None:  # the raw logits per token: a constrained slot with every token allowed (engine.capture_logits)
            if self.grammar is None:
                e.mask_buffer(self.slot).fill(0xFFFFFFFF)
                e.constrain(self.slot, True)
            e.capture_logits(self.slot)
            self.lp_mode = "reasoning" if p["thinking"] else "content"  # (as Parser)
            self.lp_lead, self.lp_fresh, self.lp_held, self.lp_out = False, True, [], []

    def lp_token(self, t):
        """The entry of a reply token that goes to choices[].logprobs.content, else None: OpenAI has no field for reasoning
        or tool-call tokens. By token ids, as Parser by the marked tags: <think> .. </think> and the newlines after it, a
        real <tool_call> and all that follows."""
        g = self.gen
        ti = g.think_ids
        if getattr(ti, "harmony", False):  # [srv-gptoss-think] entries for the final channel's body tokens only
            if getattr(self, "lp_hs", None) is None:
                self.lp_hs = ti.tracker(self.ids)
            self.lp_hs.feed([t])
            if not self.lp_hs.last_final:
                return None
            x = g.engine.logits_row(self.slot, self.lp_row)
            return logprob_entry(g.tok, x, t, self.lp) if x is not None else None
        if self.lp_mode == "tool":
            return None
        if self.lp_mode == "reasoning":
            if t == ti.end:
                self.lp_mode, self.lp_lead, self.lp_fresh = "content", True, True
            return None
        if self.lp_fresh and t == ti.start:
            self.lp_mode = "reasoning"
            return None
        if t == g.tok.token_to_id("<tool_call>"):
            self.lp_mode = "tool"
            return None
        text = g.tok.decode([t], skip_special_tokens=False)
        if self.lp_lead and not text.strip("\n"):
            return None
        self.lp_lead = False
        if text.strip():
            self.lp_fresh = False
        x = g.engine.logits_row(self.slot, self.lp_row)
        if x is None:
            print(f"WARNING logprobs: no row {self.lp_row} for token {t}: no entry", flush=True)
            return None
        return logprob_entry(g.tok, x, t, self.lp)

    def lp_attach(self, s, entry):
        """Entries go with the text that reached the client: an entry whose token ends past a stop's cut, or in text held
        back for a stop that may still come, waits (and past the cut never goes)."""
        end = len(self.text_all)
        if entry is not None:
            self.lp_held.append((entry, end))
        sent = self.stop_sent if self.stops else end
        while self.lp_held and self.lp_held[0][1] <= sent:
            self.lp_out.append(self.lp_held.pop(0)[0])
        if s and self.lp_out:
            s = LpText(s)
            s.lp, self.lp_out = self.lp_out, []
        return s

    def finish_start(self):
        """The prompt is prefilled: first token, then this job decodes with the others."""
        g, e = self.gen, self.gen.engine
        first, self.reused, self.slot = e.start_finish(self.slot)
        self.ds0 = g.dstats.read(self.slot)  # draft counters of the slot (engine_stats: the per-request stats line)
        # max_tokens in the engine: an MTP step accepting drafts past it would leave tokens in the
        # slot that the reply does not have, and the next turn would miss the live end (resume
        # from the prompt-end checkpoint and recompute the whole reply)
        guard = getattr(self.ids, "guard", None)
        if guard and guard.get("think") and self.p.get("max_tokens") and g.think_ids.ok:
            # the client sized max_tokens for an answer and never asked for reasoning: those tokens come on top (as far
            # as the context has room: ThinkControl plans its close from max_new, not from the slot, so the limit must
            # not pass the slot end, or the reply ends there inside <think>)
            self.answer_max = self.max_new
            room = e.slots[self.slot] - len(self.ids) - 8
            top = self.max_new + self.p["think_budget"] + g.think_ids.wrap_max
            self.max_new = min(top, room) if room > 0 else self.max_new
        e.set_limit(self.slot, self.max_new - 1)
        if self.p.get("ignore_eos") and hasattr(e, "set_ignore_eos"):  # review r25-M2 (GLM: no EOS cut in the steps)
            e.set_ignore_eos(self.slot, True)
        # stop sequences: the reply is cut where its stop starts; the engine undoes the accepted
        # tokens past it (trim) when no step ran since, so the next turn resumes from the cut reply's
        # end. A step is queued ahead only while no stop can start before the step in flight's
        # last token (stop_risk; QE_STOP_ROLLBACK=1: never ahead, 0: off)
        self.keep = None
        if self.stops and STOP_ROLLBACK:
            e.watch_stops(self.slot)
        self.copied = e.last_copied()
        self.src = "archive" if e.last_from_archive() else ("other slot" if self.copied else "")
        n = len(self.ids)
        conv = getattr(getattr(self.ids, "agent", None), "conv", None)
        later = conv is not None and conv.turns >= 2  # a later turn of a known conversation (not a cold start)
        if n >= 16384 and 2 * self.reused < n and (self.src == "archive" or (self.prio >= 2 and later)):
            # a long prompt that came back mostly uncached: a restore that found only an early checkpoint, or
            # the main thread's context lost from the archive (an eviction it should have survived)
            diag("CACHE_PARTIAL", f"slot {self.slot} prompt {n} cached {self.reused} ({100 * self.reused // n} %, "
                 f"src {self.src or 'none'}, {'main thread' if self.prio >= 2 else 'prio %d' % self.prio})")
        g.cur_slot = self.slot
        self.t1 = time.time()
        g.metrics.prefill_done(self)
        if not getattr(self.ids, "mm", None):  # off the scheduler thread: long prompts take ms
            def check():
                try:
                    g.check_reuse(self)
                except Exception as ex:
                    print(f"check_reuse: {ex!r}", flush=True)
            threading.Thread(target=check, daemon=True).start()
        self.det = Detok(g.tok, g.marks.out if getattr(g, "marks", None) is not None else None)  # (tags marked)
        self.n, self.finish, self.text_all, self.cut = 0, "length", "", False
        self.text_mk = ""
        self.loop_checked = 0
        self.tc = None  # thinking state / forced close (server/think_budget.py)
        if g.think_ids.ok and g.think_ids.open_at_end(self.ids, g.im_start):
            self.tc = ThinkControl(self, self.p.get("think_budget"), g.think_ids, g.can_force,
                                   self.p.get("think_budget_src"))
        if guard and guard.get("think") and self.tc is not None:  # (also without a client max_tokens)
            self.answer_at = None
        elif getattr(getattr(g, "profile", None), "is_gptoss", False):  # harmony: client stops match the final channel only (stop_from)
            self.answer_at = None
        elif getattr(getattr(g, "profile", None), "is_inkling", False):  # Inkling: the content messages only (stop_from)
            self.answer_at = None
        elif self.tc is not None and getattr(getattr(g, "profile", None), "is_dsv4", False):
            # DSV4 (dsv4_app's [dsv4-srv-stop] rule): client stops match the answer only, never the reasoning
            self.answer_at = None
        self.cut_think = (False, g.think_ids.ok)  # tool_choice none without the grammar tier and without ThinkControl
        # tool_choice required / named (review L2): a client stop ("\n\n", "\n") must not cut the thinking or the forced
        # call header (the reply would end with no call); stops match from the end of the header on (stop_from)
        # (DSV4: never; its calls are text, dsml_spans keeps stops out of the block, review rel8 L8)
        self.tool_hold = bool(self.stops) and isinstance(getattr(self.grammar, "m", None), tool_choice.ToolMatcher) \
            and (self.p.get("tool_choice") or {}).get("mode") == tool_choice.REQUIRED and TOOL_FORMAT != "dsml"
        self.feed([first])

    def feed(self, pending):
        if self.finished:
            return
        g = self.gen
        stop_now = False
        pending = pending[:max(0, self.max_new - self.n)]  # a step may overshoot max_tokens
        gdone = False
        if self.grammar is not None and pending:  # advance the grammar, then the next step's mask
            tg = time.perf_counter()
            c, ok = self.grammar, []
            for t in pending:
                if t in g.eos:  # only allowed by the mask once the grammar accepts
                    ok.append(t)
                    break
                if not c.consume(t):
                    print(f"structured output: grammar rejected token {t}: {c.error}", flush=True)
                    gdone = True
                    break
                ok.append(t)
                if c.done():  # complete: end the turn without another step
                    gdone = True
                    break
                if getattr(c, "released", None) is not None and c.released():
                    # (optgram review L3) the forced header is complete: the step's later tokens are free text, never
                    # run through the matcher (a mixed trie node would refuse them)
                    ok.extend(pending[len(ok):])
                    break
            pending = ok
            self.gsteps += 1
            if self.glk is None:  # token history for lookup drafts (prompt + emitted so far)
                self.glk = TokenLookup(list(self.ids) + list(self.det.ids), g.image_pad)
            self.glk.append(ok)
            if not gdone and getattr(c, "released", None) is not None and c.released():
                # tool_choice: the forced call header is complete, the arguments decode freely (as after a forced
                # close of <think>: unconstrained, or with logprobs constrained with every token allowed)
                self.grammar_s += time.perf_counter() - tg
                self.release_grammar()
            elif not gdone:
                # drafts for the next step: forced tokens / lookup / the grammar-valid model drafts
                e = g.engine
                c.plan(e.spec_io(self.slot), e.mask_buffer(self.slot), g.args.mtp_k, self.glk)
            if self.grammar is not None:
                self.grammar_s += time.perf_counter() - tg
        cut_call = (self.p.get("tool_choice") or {}).get("cut") and not self.p.get("ignore_eos")
        # (a block the model re-opens: as ThinkControl.track; without one, a reply that starts outside <think>, as Parser)
        think_open, think_fresh = ((self.tc.open, self.tc.fresh) if self.tc is not None else self.cut_think) \
            if cut_call else (False, False)
        for i, t in enumerate(pending):
            if cut_call:  # tool_choice none without the grammar tier: the reply ends at a call in the answer
                if think_open:
                    think_open = t != g.think_ids.end
                elif think_fresh and t == g.think_ids.start:  # re-opened <think> (review L8): a call in it stays reasoning
                    think_open = True
                elif t == g.tool_tier_call:
                    print(f"tool_choice none: the reply ends at the tool call the model began after {self.n + i} "
                          f"tokens (no grammar tier to mask it)", flush=True)
                    self.finish, stop_now = "stop", True
                    pending = pending[:i]
                    break
                elif think_fresh and not g.think_ids.is_space(t):
                    think_fresh = False
            if cut_call and self.tc is None:
                self.cut_think = (think_open, think_fresh)
            if t in g.eos and not self.p.get("ignore_eos"):
                self.finish, stop_now = "stop", True
                self.eos_end = True
                pending = pending[:i]
                break
            if t == g.im_start and not self.p.get("ignore_eos"):
                # <|im_start|> is never valid inside a reply: the model skipped <|im_end|> and began a
                # turn of its own (seen at 130K+ contexts). End the turn here: the client gets the reply
                # so far, cleanly closed, instead of a hallucinated user / tool turn. (Markers quoted in
                # the prompt's content are plain text since issue #7, so the model does not copy this
                # token from there.) The log line shows the turn's first and last 16 tokens.
                turn = list(self.det.ids) + list(pending[:i])
                dec = lambda x: g.tok.decode(x, skip_special_tokens=False)  # noqa: E731
                print(f"stopping at a generated <|im_start|> after {self.n + i} tokens (prompt {len(self.ids)}): "
                      f"turn starts {dec(turn[:16])!r}, ends {dec(turn[-16:]) if len(turn) > 16 else ''!r}",
                      flush=True)
                diag("IM_START_STOP", f"slot {self.slot} prompt {len(self.ids)} after {self.n + i} tokens: "
                     f"head {dec(turn[:16])!r} tail {dec(turn[-16:])!r}")
                self.finish, stop_now = "stop", True
                pending = pending[:i]
                break
        self.n += len(pending)
        entry = self.lp_token(pending[0]) if self.lp is not None and pending else None
        if self.lp is not None and len(pending) > 1 and getattr(self, "lp_hs", None) is not None:
            self.lp_hs.feed(pending[1:])  # (harmony: the channel tracker sees every token of the step, review srv L10)
        if self.tc is not None:
            self.tc.track(pending)
            # (harmony: the reply's first header comes before its analysis opens: not "done" yet; review M5)
            hs = getattr(self.tc, "hs", None)
            first_hdr = hs is not None and hs.state == "hdr" and hs.fresh
            if self.answer_max is not None and not self.tc.open and not first_hdr:  # thinking done: max_tokens for the answer from here
                self.max_new = min(self.max_new, self.tc.n + 1 + self.answer_max)
                self.answer_max = None
                # the engine's limit follows (review 2 L5): a reply that ends by length leaves no verified drafts past
                # its end in the slot, so the next turn resumes from the live end
                g.engine.set_limit(self.slot, max(0, self.max_new - self.n))
        if STEP_PROF:
            q0 = _pc()
        s = self.det.push(pending) if pending else ""  # (parser tags marked: server/content_markers.py)
        if not stop_now and g.args.loop_guard_tokens and not self.p.get("ignore_eos") and self.n - self.loop_checked >= 64:
            self.loop_checked = self.n
            p = repetition_period(self.det.ids, min_span=g.args.loop_guard_tokens)
            if p:  # degenerate loop: end the turn instead of streaming up to max_tokens of it
                print(f"stopping a repetition loop (period {p} tokens) after {self.n} tokens", flush=True)
                self.finish, stop_now = "stop", True
        if stop_now or gdone or self.n >= self.max_new or len(self.ids) + self.n + 8 >= g.engine.slots[self.slot]:
            s += self.det.flush()  # the last text of the reply, whichever step it arrived in
        if STEP_PROF:
            self.prof_detok += _pc() - q0
        if self.stops:
            s, cut = self.stop_scan(s, stop_now or gdone or self.n >= self.max_new or
                                    len(self.ids) + self.n + 8 >= g.engine.slots[self.slot])
            if cut >= 0:
                if STOP_ROLLBACK:
                    self.keep = self.kept_tokens(self.text_all[:cut])
                self.finish, stop_now = "stop", True
                self.cut = True
        elif s:
            self.text_all += unmark(s)  # the text itself (stops); on_text gets the marked text
            self.text_mk += s
        if self.lp is not None:
            s = self.lp_attach(s, entry)
        if s:
            if STEP_PROF:
                q0 = _pc()
            self.on_text(s)
            if STEP_PROF:
                self.prof_emit += _pc() - q0
        if gdone and not stop_now:
            self.finish, stop_now = "stop", True
        c = self.grammar
        if stop_now and c is not None and not self.cut and (c.error is not None or not (
                c.done() or (self.finish == "stop" and c.accepting()))):
            # structured output ended before its grammar was complete (loop guard, rejected token):
            # the JSON is cut off, so say "length" (clients retry / raise) and never "stop"
            why = c.error.splitlines()[0] if c.error else "loop guard" if self.finish == "stop" else self.finish
            what = "tool_choice: the required call was not made" if isinstance(getattr(c, "m", None),
                                                                               tool_choice.ToolMatcher) \
                else "structured output: incomplete"
            print(f"{what} after {self.n} tokens ({why}), finish_reason length", flush=True)
            self.finish = "length"
        if (stop_now or self.n >= self.max_new or
                len(self.ids) + self.n + 8 >= g.engine.slots[self.slot]):
            self.finished = True
        elif self.tc is not None:
            self.tc.after(pending)  # a forced close of <think> in flight, or one due now (budget / answer tail)

    def release_grammar(self):
        """Drop a tool_choice constraint whose forced part is done (Constraint.released): the slot decodes freely again;
        a logprobs reply stays constrained for its logits with every token allowed (as ThinkControl after its close)."""
        e = self.gen.engine
        self.grammar = None
        if self.lp is None:
            e.constrain(self.slot, False)
        else:
            e.mask_buffer(self.slot).fill(0xFFFFFFFF)
            e.constrain(self.slot, True)

    def call_in_block(self):
        """The model ended the reply itself with complete tool calls inside an open <think>: they are its calls. Not after a
        stop string, max_tokens, the context limit or the loop guard: such a cut can land right after a quoted call. The
        call's tokens are then not thinking tokens. Never under tool_choice none."""
        g = self.gen
        if (self.p.get("tool_choice") or {}).get("mode") == tool_choice.NONE:
            return False
        if not self.eos_end or self.cut or mark("<tool_call>") not in self.text_mk or not g.think_ids.ok:
            return False
        p = Parser(g.think_ids.open_at_end(self.ids, g.im_start))
        p.feed(self.text_mk)
        p.feed("", final=True, promote=True)
        if not p.promoted or not re.search(r"<function=[^>\n]+>", p.tool_text):  # (as parse_tool_calls needs)
            return False
        print("WARNING: the reply ended inside <think> with a complete tool call: running the call", flush=True)
        if self.tc is not None:
            tid, left, k = g.tok.token_to_id("<tool_call>"), p.tool_text.count(mark("<tool_call>")), len(self.det.ids)
            while left and k > 0:
                k -= 1
                left -= self.det.ids[k] == tid
            self.tc.n -= min(self.tc.n, len(self.det.ids) - k)
        return True

    def answer_call(self):
        """The reply's answer (marked text: after the real </think>, before the first real tool call) and whether the reply
        made a tool call. Qwen / GLM: a real <tool_call> token, not the text (review L3). DSV4 ([dsv4-rel8-dsml]): the
        calls are plain text, so the reply's own parser decides (a DSML block in the answer, not one quoted in the
        reasoning), as the HTTP side does."""
        ans = self.text_mk
        if TOOL_FORMAT == "inkling":  # [ink-srv-capi] the content messages; a call = a parsed invoke body
            import inkling
            return inkling.answer_of(ans)
        if mark("</think>") in ans:
            ans = ans.split(mark("</think>"), 1)[1]
        if TOOL_FORMAT == "dsml":
            g = self.gen
            p = DsmlParser(bool(g.think_ids.ok and g.think_ids.open_at_end(self.ids, g.im_start)))
            p.feed(self.text_mk)
            p.feed("", final=True)
            call = False
            if p.mode == "tool" and p.tool_text:  # review rel8 L9: a call only if the block parses (as the HTTP side)
                import dsv4_chat
                t = unmark(p.tool_text)
                try:  # (the calls the reply returns: under its tool_choice, rel re-review L3)
                    call = bool(tool_choice.filter_calls(self.p.get("tool_choice"),
                                                         dsv4_chat.parse_calls(t if t.startswith("\n\n") else "\n\n" + t.lstrip())))
                except Exception:
                    call = False
            return (ans.split(DsmlParser.CALL, 1)[0] if call else ans), call
        return ans.split(mark("<tool_call>"), 1)[0], mark("<tool_call>") in self.text_mk

    def stop_from(self):
        """Where client stop sequences may match in text_all, None: not yet. On a guard-opened thinking turn they start at
        the answer's first character: the client asked for no reasoning, and its stops (ReAct "Observation:", "\\n\\n") must
        not end the reply mid-thought or in the blank line after </think>. The real </think> (marked): a block can reopen,
        and the same string in the text is text. tool_choice required / named (tool_hold): not before the forced call is
        complete (thinking, header and arguments: a stop such as "\n" or "\n\n" would cut its arguments, and the client
        would run a call with truncated values), then from the end of its real </tool_call> on."""
        if self.tool_hold:
            i = self.text_mk.find(mark("<tool_call>")) if self.grammar is None else -1  # (the first real one: forced)
            j = self.text_mk.find(mark("</tool_call>"), i) if i >= 0 else -1
            if j < 0:
                return None
            self.tool_hold = False
            self.answer_at = j + len("</tool_call>")
        if self.answer_at is None and getattr(getattr(self.gen, "profile", None), "is_inkling", False):
            import inkling
            self.answer_at = inkling.answer_start(self.text_mk)   # [ink-srv-capi] the body of the latest content message
            return self.answer_at
        if self.answer_at is None and getattr(getattr(self.gen, "profile", None), "is_gptoss", False):
            i = self.text_mk.rfind(mark("<|channel|>") + "final")  # [srv-gptoss] the answer = the final message's body
            j = self.text_mk.find(mark("<|message|>"), i) if i >= 0 else -1
            if j >= 0:
                self.answer_at = j + len("<|message|>")
            return self.answer_at
        if self.answer_at is None and not self.tc.open:
            tag = mark("</think>")
            i = self.text_mk.rfind(tag)
            rest = self.text_all[i + len(tag):]
            if i >= 0 and rest.strip():
                self.answer_at = len(self.text_all) - len(rest.lstrip())
        return self.answer_at

    def stop_scan(self, s, ending):
        """A request with stop sequences: takes new text, returns what may go to the client now and where the reply is cut
        (-1: not cut). Text that could still become a stop waits, so what the client gets does not depend on where steps
        end. The cut is the leftmost stop of the reply: a stop found while an earlier-starting one can still complete waits
        too. `ending`: nothing more comes, the waiting text goes out."""
        self.text_all += unmark(s)  # the text itself (stops); on_text gets the marked text
        self.text_mk += s
        t, sent = self.text_all, self.stop_sent
        a = self.stop_from()
        if a is None:  # nothing to scan yet: all of it goes out (the parser holds its own tags)
            self.stop_sent = len(t)
            return self.text_mk[sent:], -1
        spans, hold, tail = [(a, len(t))], len(t), True
        if TOOL_FORMAT == "dsml":
            spans, hold, tail = self.dsml_spans(t, a, ending)
        elif getattr(getattr(self.gen, "profile", None), "is_inkling", False):
            import inkling  # [ink-srv-review-fix] L5: content bodies only (no later reasoning, no tool-call JSON)
            spans, tail = inkling.stop_spans(self.text_mk)
            spans = [(u, v) for u, v in spans if v > a] or [(a, a)]
        a = max(sent, a)  # (the text in front of the answer goes out with what follows)
        found = [p for u, v in spans for p in (t.find(x, max(u, a), v) for x in self.stops) if p >= 0]
        pos = min(found) if found else -1
        # hold: start of the longest end of the text that begins a stop (inside a DSML block nothing can begin one)
        h0 = hold
        for x in self.stops if tail else ():
            for n in range(min(len(x) - 1, h0 - max(a, spans[-1][0])), 0, -1):
                if x.startswith(t[h0 - n:h0]):
                    hold = min(hold, h0 - n)
                    break
        if pos >= 0 and (ending or hold >= pos):
            self.stop_sent = pos
            return self.text_mk[sent:pos], pos
        end = len(t) if ending else hold
        self.stop_sent = end
        return self.text_mk[sent:end], -1

    def dsml_spans(self, t, a, ending=False):
        """[dsv4-rel8-think] DSV4 (shared_server_review L7): client stops never match inside a DSML call block (the
        blank line before it counts as its start; dsv4_app scanned the content only), as tool_hold waits for the forced
        call's end. Returns the (start, end) spans of t from a on where a stop may match, the end of the text a stop
        may still begin in (an end of the text that can still become a block start waits), and whether that end is
        free text (False: inside an open block)."""
        lead, call, end = DsmlParser.LEAD, DsmlParser.CALL, DsmlParser.END_CALL
        spans, u = [], a
        while True:
            k = t.find(call, u)
            if k < 0:
                break
            b = k
            while b > u and k - b < len(lead) and t[b - 1] == "\n":
                b -= 1
            spans.append((u, b))
            e = t.find(end, k)
            if e < 0:
                return spans, len(t), False
            u = e + len(end)
        head = lead + call
        n = 0 if ending else next((n for n in range(min(len(head) - 1, len(t) - u), 0, -1)
                                   if head.startswith(t[-n:]) or call.startswith(t[-n:])), 0)
        spans.append((u, len(t) - n))
        return spans, len(t) - n, True

    def kept_tokens(self, text):
        """Reply tokens wholly inside the text before the stop (trailing whitespace dropped: the
        reply comes back stripped)."""
        dec, ids = self.gen.tok.decode, self.det.ids
        t = text.rstrip()
        k = len(ids)
        while k > 0 and not t.startswith(dec(ids[:k], skip_special_tokens=False)):
            k -= 1
        return k

    def stop_risk(self):
        """A stop sequence may start at the step in flight's pending token or in its drafts and end
        past them: the step must stay undoable (no step queued after it)."""
        if STOP_ROLLBACK == 1:
            return True
        dec = self.gen.tok.decode
        tail = self.det.ids[-4:]
        d = self.gen.engine.drafts(self.slot)
        t0 = len(dec(tail[:-1], skip_special_tokens=False))
        for j in range(len(d) + 1):
            u = dec(tail + d[:j], skip_special_tokens=False)[t0:]
            for x in self.stops:
                for q in range(len(u)):
                    w = u[q:]
                    if w.startswith(x) or x.startswith(w):
                        return True
        return False

    def parkable(self):
        """[q27-park-c] A reply the engine can park and resume bit-identically: no grammar / logprobs / token ban / images,
        not finished (the engine refuses steering, LSA and the rest itself)."""
        return (not self.finished and self.grammar is None and self.lp is None and not self.tool_banned and
                not getattr(self.ids, "mm", None))

    def check_done(self):
        """Release the slot and wake the caller once finished (or cancelled)."""
        if not self.finished and (self.cancelled() or self.gen.stopping):
            self.shut = self.gen.stopping and not self.cancelled()  # shutdown: run() raises (error event)
            self.finished = True
            if self.cancelled() and getattr(self.cancelled, "why", "client") == "client":
                self.client_gone = True
        if not self.finished:
            return False
        if not self.done.is_set():
            promoted = self.call_in_block()
            ans, call = self.answer_call()
            if self.prio == 1 and self.finish == "stop" and not call:
                self.gen.engine.set_prio(self.slot, 0)  # a subagent that is done (no tool to run)
            if getattr(self, "det", None) is not None:  # its final reply is recognised in a parent's history
                self.gen.agents.finished(getattr(self.ids, "agent", None), unmark(ans), call, split=False)
            ds = engine_stats.delta(getattr(self, "ds0", None), self.gen.dstats.read(self.slot))
            trimmed = None
            if getattr(self, "keep", None) is not None:
                trimmed = self.gen.engine.trim(self.slot, len(self.ids) + self.keep)
                if trimmed:  # (hotfix_1331 review F4: Flash-Next's qe_trim binds this slot: the next single step resumes its own)
                    self.gen.cur_slot = -1
            t2 = time.time()
            self.stats = {"prompt_tokens": len(self.ids), "cached_tokens": self.reused,
                          "cache_src": self.src,
                          "completion_tokens": self.n_out(), "finish": self.finish, "slot": self.slot,
                          "prefill_s": self.t1 - self.t0, "decode_s": t2 - self.t1,
                          "queue_s": max(0.0, self.t0 - self.t_enq),
                          **({"session": self.session} if self.session else {})}
            if self.lp is not None:
                self.stats["logprobs"] = self.lp_out  # (entries no text carried: the HTTP side's last chunk)
            if ds is not None:
                self.stats["drafts"] = ds  # [steps, MTP drafted, accepted, lookup drafted, accepted]
                self.gen.metrics.drafts(ds)  # /metrics qengine_spec_*
            if trimmed is not None:
                self.stats["stop_trim"] = trimmed
            if getattr(self, "client_gone", False):
                self.stats["cancelled"] = True  # (complete(): no empty-reply retry for a client that left)
            if promoted:
                self.stats["promote_call"] = True
            if self.penalty:
                self.stats["penalty"] = self.penalty
            if self.guarded:
                self.stats["loop_guard"] = self.guarded
            tc = getattr(self, "tc", None)
            if tc is not None:
                self.stats["think"] = tc.stats()
                self.gen.metrics.thinking(tc.n)  # /metrics qengine_thinking_tokens_total
                g = self.gen
                g.think_add("requests_with_budget", tc.budget is not None)
                g.think_src(tc.src)
                if tc.forced:
                    g.think_add("forced_" + tc.forced)
                if tc.failed:
                    g.think_add("forced_failed")
            if getattr(self, "det", None) is not None and not self.cancelled() and not getattr(self, "shut", False):
                er = empty_reply(self)  # a turn with no text and no tool call: say why (EOS after think / cut-off)
                if er is not None:
                    g = self.gen
                    g.think_add("empty_replies")
                    g.think_add("empty_" + self.finish)
                    g.think_add("empty_after_forced_close", bool(er["forced"]))
                    self.stats["empty"] = {k: v for k, v in er.items() if k != "line"}
                    print(er["line"], flush=True)
            if self.p.get("tool_choice"):
                self.stats["tool_choice"] = self.p["tool_choice"]["mode"] + (" (cut)" if self.p["tool_choice"].get("cut")
                                                                             else " (ban)" if self.tool_banned else "")
            if self.grammar is not None:
                self.stats["grammar_s"] = self.grammar_s
                self.stats["grammar_steps"] = self.gsteps
                self.stats["grammar_forced"] = self.grammar.n_forced
            self.gen.metrics.finished(self)
            if STEP_PROF and self.prof:
                prof_write(self)
            # [q27-end-drain] the reply is done before the release: release() waits for the speculative step queued
            # ahead (one step, ~21 ms on one 27B card), which the client should not wait for. The slot is still released
            # right here, on this (the generator's) thread, before it takes the next request: the order of slot reuse
            # is unchanged. remember / remember_turn feed encode() of the NEXT request, which runs on the HTTP thread
            # as soon as the client has the reply, so they run before done (review q27_1card3 M1: a fast agent turn
            # inside the release window would otherwise re-tokenize the reply text and miss the prefix cache)
            keep_out = None
            if getattr(self, "det", None) and not getattr(self.ids, "mm", None) and (
                    not self.cut or getattr(self, "keep", None) is not None):
                keep_out = self.det.ids if not self.cut else self.det.ids[:self.keep]
                if not promoted:  # (the next turn renders a </think> the tokens don't have: not a changed reply)
                    self.gen.remember(self.affinity, self.ids, keep_out)
                self.gen.remember_turn(self.ids, keep_out)
            if (not self.cancelled() and not getattr(self, "client_gone", False) and
                    not getattr(self, "shut", False) and
                    "qe_snapshot_reply_end" in getattr(self.gen.engine, "fns", ())):
                t_snap = time.perf_counter()
                if self.gen.engine.snapshot_reply_end(self.slot):
                    self.gen.metrics.reply_end_snapshot(time.perf_counter() - t_snap)
            self.done.set()
            self.gen.engine.release(self.slot)
            if getattr(self, "client_gone", False):
                self.gen.cancel_note(self, f"it generated ({getattr(self, 'n', 0)} tokens out)")
            if keep_out is not None:
                self.gen.engine.add_corpus(keep_out)
        return True

    def fail(self, ex):
        if self.slot >= 0:
            try:
                self.gen.engine.release(self.slot)
            except Exception:
                pass
        self.error = ex
        self.finished = True
        self.gen.metrics.finished(self, None if isinstance(ex, Cancelled) else ex)  # (a client that left: no error)
        self.done.set()


def _pstats(v):
    v = sorted(v)
    return {"mean": sum(v) / len(v), "p50": v[len(v) // 2], "p90": v[len(v) * 9 // 10], "max": v[-1]}


def prof_write(job):
    """QE_STEP_PROF: per-request step profile (seconds) -> JSONL + one summary line."""
    P = job.prof
    keys = ("step", "ntok", "metrics", "feed", "gap", "detok", "emit")
    cols = {k: [r[i] for r in P] for i, k in enumerate(keys)}
    gaps = [g for g in cols["gap"] if g > 0]
    rec = {"prompt_n": len(job.ids), "gen": job.n, "steps": len(P), "decode_s": time.time() - job.t1,
           "prefill_s": job.t1 - job.t0, "ids": list(job.ids), "cols": cols,
           "sum": {k: _pstats(v) for k, v in cols.items() if v}}
    if gaps:
        rec["sum"]["gap"] = _pstats(gaps)
    with open(env_str("QE_STEP_PROF_FILE", "step_prof.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    S = rec["sum"]
    print(f"[prof] {len(P)} steps, {job.n / len(P):.2f} tok/step | step call mean {S['step']['mean'] * 1e3:.3f} ms "
          f"p90 {S['step']['p90'] * 1e3:.3f} | between steps mean {S.get('gap', S['step'])['mean'] * 1e6:.0f} us "
          f"p90 {S.get('gap', S['step'])['p90'] * 1e6:.0f} (metrics {S['metrics']['mean'] * 1e6:.0f}, feed "
          f"{S['feed']['mean'] * 1e6:.0f} = detok {S['detok']['mean'] * 1e6:.0f} + emit {S['emit']['mean'] * 1e6:.0f} + rest)",
          flush=True)


class Cancelled(SequenceFault):
    """[srv-disconnect] the request ended because its client left (queued, prefilling, parked): no engine error (not
    counted as one; the reply, written to nobody, is a 499)"""


class Cancel:
    """[srv-disconnect] A request's cancel. The HTTP side sets it (the client disconnected, or the reply's stream was
    closed); the scheduler reads it (calling it: Job.cancelled) at its safe points: queued, between prefill chunks /
    windows, between decode steps, parked. flag: the same as a C int, for an engine that reads it inside one call (DSV4
    prefills a prompt alone in one dsv4_start: it stops at the next chunk). t: monotonic time of the disconnect (the
    scheduler logs the time until the slot was free); why: 'client' (a disconnect seen) or '' (the reply's end)."""
    __slots__ = ("ev", "flag", "t", "why", "gen")

    def __init__(self, gen=None):
        self.ev = threading.Event()
        self.flag = ctypes.c_int(0)
        self.t, self.why, self.gen = None, "", gen

    def __call__(self):
        return self.ev.is_set()

    is_set = __call__

    def set(self, why=""):
        if self.ev.is_set():
            return
        self.t, self.why = time.monotonic(), why
        self.ev.set()
        self.flag.value = 1
        g = self.gen
        if g is not None and why and g.cv.acquire(blocking=False):  # wake an idle / waiting scheduler (never blocks the
            try:                                                      # event loop: a busy one sees it at its next pass)
                g.cv.notify()
            finally:
                g.cv.release()
