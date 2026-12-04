"""Live monitoring of the QEngine server: throughput, prefill, agents and queue, KV pool, GPUs.

Counters are kept since the server start ("session") and across restarts ("global", saved to a
JSON file every 30 s and at shutdown). Everything is served on a separate fixed port (default
127.0.0.1:9393), independent of the API port, so watching never touches the model server:
  /               live dashboard (server/dashboard.html)
  /api/stats      JSON snapshot            /api/stream   the same as server-sent events (2 Hz)
  /metrics        Prometheus text format
The scheduler thread reports events (cheap host-side bookkeeping); NVML is read on scrape only (QE_NVML_CACHE_S)."""
import collections
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from qe_env import env_int

COUNTERS = ("requests", "errors", "prompt_tokens", "cached_tokens", "prefill_tokens", "prefill_s",
            "gen_tokens", "decode_s", "steps", "seq_steps", "images", "image_tokens", "energy_j",
            "uptime_s", "spec_steps", "spec_drafted", "spec_accepted", "think_tokens",
            "reply_end_snapshots", "reply_end_snapshot_s")


QWAIT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 300)  # [al0-0042] queue wait histogram bounds (s)

class Metrics:
    def __init__(self, path, served_name=""):
        self.lock = threading.Lock()
        self.path = path
        self.name = served_name
        self.bg_reserved_seqs = max(0, env_int("QE_BG_RESERVED_SEQS", 0))
        self.t0 = time.time()
        self.session = dict.fromkeys(COUNTERS, 0)
        self.session["cache_src"] = {}
        self.base = {k: 0 for k in COUNTERS}  # global totals before this run
        self.base["cache_src"] = {}
        self.base_records = {"peak_tok_s": 0.0, "max_agents": 0, "longest_context": 0}
        self.records = dict(self.base_records)  # all time
        self.srec = dict.fromkeys(self.base_records, 0)  # this session (dashboard reset clears it)
        self.runs = 1
        try:
            g = json.load(open(path))
            for k in COUNTERS:
                self.base[k] = g.get(k, 0)
            self.base["cache_src"] = g.get("cache_src", {})
            self.base_records.update(g.get("records", {}))
            self.records = dict(self.base_records)
            self.runs = g.get("runs", 0) + 1
            self.first_start = g.get("first_start", self.t0)
        except Exception:
            self.first_start = self.t0
        self.decode_ev = collections.deque()  # (t, tokens) of decode steps, last 60 s
        self.hist = collections.deque(maxlen=600)  # 1 s buckets, last 10 min
        self.cur = self._bucket(int(self.t0))
        self.jobs = {}  # id -> live info (queued / prefill / decode)
        self.requests_by_class = {"interactive": 0, "background": 0}  # [al0-0044] since this process started
        # [al0-0042] queue wait (enqueue -> prefill start) per class: a Prometheus histogram
        self.qwait = {c: [0] * (len(QWAIT_BUCKETS) + 1) + [0.0] for c in ("interactive", "background")}
        self.last_done = collections.deque(maxlen=12)
        self.ended = collections.deque()  # (t, frozen job view) of requests finished in the last 10 s
        self.engine = {}
        self.probe_timer = bool(env_int("QE_PROBE_TIMER", 0))
        self.probe_cached_calls = self.probe_cached_seconds = 0.0
        self.engine_step_calls = self.engine_step_seconds = 0.0
        self.adapt = None  # engine_stats.AdaptStats: the engine's adaptive verification counters (/metrics)
        self.gpus = []
        self.step_ms = collections.deque(maxlen=200)
        self._energy = {}
        self._nv = None
        self._nvml_lock = threading.Lock()
        self._nvml_last = 0.0
        self._nvml_ttl = env_int("QE_NVML_CACHE_S", 5)
        self._power = 0.0
        self._busy_since = None
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------ events (scheduler thread)
    @staticmethod
    def _bucket(sec):
        return {"t": sec, "dec": 0, "pre": 0, "active": 0, "queued": 0, "power": 0.0}

    def queued(self, job, label, images=0, image_tokens=0, cls=None):
        # x-request-class: job.cls 1 means "background", anything else "interactive"
        if cls is None:
            cls = "background" if getattr(job, "cls", 0) == 1 else "interactive"
        with self.lock:
            self.jobs[id(job)] = {"label": label, "state": "queued", "class": cls,
                                  "prompt": len(job.ids),
                                  "t_q": time.time(), "gen": 0, "cached": 0, "slot": -1,
                                  "ev": collections.deque()}  # (t, tokens) of its steps, last 10 s
            self.session["requests"] += 1
            # [al0-0044] per-class request counter (this process); the power keeper counts interactive only
            k = cls if cls in ("interactive", "background") else "interactive"
            self.requests_by_class[k] = self.requests_by_class.get(k, 0) + 1
            self.session["images"] += images
            self.session["image_tokens"] += image_tokens

    def prefill_start(self, job):
        with self.lock:
            j = self.jobs.get(id(job))
            if j:
                j["state"], j["t_p"] = "prefill", time.time()
                self._observe_qwait(j.get("class", "interactive"), j["t_p"] - j.get("t_q", j["t_p"]))

    def _observe_qwait(self, cls, wait):
        """[al0-0042] One queue wait (s) into the class histogram: cumulative buckets are made in prometheus()."""
        h = self.qwait.setdefault(cls, [0] * (len(QWAIT_BUCKETS) + 1) + [0.0])
        wait = max(0.0, wait)
        i = next((k for k, le in enumerate(QWAIT_BUCKETS) if wait <= le), len(QWAIT_BUCKETS))
        h[i] += 1
        h[-1] += wait

    def prefill_done(self, job):
        now = time.time()
        with self.lock:
            j = self.jobs.get(id(job))
            if not j:
                return
            dt = max(now - j["t_p"], 1e-6)
            comp = max(len(job.ids) - job.reused, 0)
            j.update(state="decode", t_d=now, cached=job.reused, slot=job.slot, src=job.src or
                     ("live" if job.reused else ""), prefill_tok=comp, prefill_tps=comp / dt, prefill_s=dt)
            s = self.session
            s["prompt_tokens"] += len(job.ids)
            s["cached_tokens"] += job.reused
            s["prefill_tokens"] += comp
            s["prefill_s"] += dt
            src = j["src"] or "none"
            s["cache_src"][src] = s["cache_src"].get(src, 0) + 1
            self.records["longest_context"] = max(self.records["longest_context"], len(job.ids))
            self.srec["longest_context"] = max(self.srec["longest_context"], len(job.ids))
            # spread the prefilled tokens over the seconds it took (history chart)
            t0, t1 = int(j["t_p"]), int(now)
            n = t1 - t0 + 1
            for b in list(self.hist) + [self.cur]:
                if t0 <= b["t"] <= t1:
                    b["pre"] += comp / n

    def step(self, jobs, counts, dt):
        """One decode step of the given jobs (counts: tokens each got)."""
        now = time.time()
        tot = sum(counts)
        with self.lock:
            self.decode_ev.append((now, tot))
            self.cur["dec"] += tot
            self.step_ms.append(dt * 1000)
            s = self.session
            s["gen_tokens"] += tot
            s["steps"] += 1
            s["seq_steps"] += len(jobs)
            for job, c in zip(jobs, counts):
                j = self.jobs.get(id(job))
                if j:
                    j["gen"] += c
                    ev = j["ev"]
                    ev.append((now, c))
                    while ev[0][0] < now - 10:
                        ev.popleft()
            self.records["max_agents"] = max(self.records["max_agents"], len(jobs))
            self.srec["max_agents"] = max(self.srec["max_agents"], len(jobs))

    def finished(self, job, error=None):
        with self.lock:
            j = self.jobs.pop(id(job), None)
            if j:  # dashboards keep showing it (greyed, stats frozen) for 10 s
                self.ended.append((time.time(), self._job_view(j, time.time())))
            if error is not None:
                self.session["errors"] += 1
            if j and j["state"] == "decode":
                sess = getattr(job, "session", None)
                d = time.time() - j["t_d"]
                self.last_done.append({"label": j["label"], "prompt": j["prompt"], "cached": j["cached"],
                                       "gen": j["gen"], "tps": j["gen"] / max(d, 1e-6),
                                       "prefill_tps": j.get("prefill_tps", 0), "t": time.time(),
                                       "error": str(error) if error else "",
                                       **({"session": sess} if sess else {})})

    def drafts(self, ds):
        """A finished request's draft counters (engine_stats.delta: [steps, MTP drafted, accepted, lookup drafted,
        accepted]): the SpecDecoding line's numbers, summed for /metrics."""
        if not ds or ds[0] <= 0:
            return
        with self.lock:
            s = self.session
            s["spec_steps"] += ds[0]
            s["spec_drafted"] += ds[1] + ds[3]
            s["spec_accepted"] += ds[2] + ds[4]

    def thinking(self, tokens):
        """A finished request's reasoning tokens (the think-budget controller's count) for /metrics."""
        if tokens:
            with self.lock:
                self.session["think_tokens"] += int(tokens)


    def reply_end_snapshot(self, seconds):
        """Record one successful Qwen3.8-27B reply-end snapshot and its synchronous scheduling time."""
        with self.lock:
            self.session["reply_end_snapshots"] += 1
            self.session["reply_end_snapshot_s"] += max(float(seconds), 0.0)

    def probe_cached(self, seconds):
        if self.probe_timer:
            with self.lock:
                self.probe_cached_calls += 1
                self.probe_cached_seconds += seconds

    def engine_step(self, seconds):
        if self.probe_timer:
            with self.lock:
                self.engine_step_calls += 1
                self.engine_step_seconds += seconds

    def reset_session(self):
        """Dashboard "reset": the session's counters move into the global totals (nothing is lost
        there), then the session, its charts and recent requests start over. Records stay."""
        now = time.time()
        with self.lock:
            for k in COUNTERS:
                self.base[k] += (now - self.t0) if k == "uptime_s" else self.session[k]
            for k, v in self.session["cache_src"].items():
                self.base["cache_src"][k] = self.base["cache_src"].get(k, 0) + v
            self.session = dict.fromkeys(COUNTERS, 0)
            self.session["cache_src"] = {}
            self.t0 = now
            self.decode_ev.clear()
            self.hist.clear()
            self.cur = self._bucket(int(now))
            self.last_done.clear()
            self.step_ms.clear()
            self.srec = dict.fromkeys(self.srec, 0)
            for j in self.jobs.values():  # running requests count from now on
                j["gen"] = 0
                j["ev"].clear()
                j["t_d"] = now if j["state"] == "decode" else j.get("t_d")
        self.save()

    def engine_snapshot(self, info):
        with self.lock:
            self.engine = info

    # ------------------------------------------------------------ NVML on scrape, background buckets
    @staticmethod
    def nvml_due(have, busy, now, last, ttl):
        """[event-poll] read NVML now? The first scrape reads once; an idle engine then serves the cache (no driver traffic on an idle card); a busy one refreshes at
        most every ttl seconds (ttl <= 0: every scrape)."""
        if not have:
            return True
        if not busy:
            return False
        return ttl <= 0 or now - last >= ttl

    def _nvml_open(self):
        if self._nv is None:
            try:
                import warnings
                with warnings.catch_warnings():  # "pynvml is deprecated" (it still works)
                    warnings.simplefilter("ignore")
                    import pynvml
                pynvml.nvmlInit()
                self._nv = pynvml
            except Exception:
                self._nv = False
        return self._nv

    def sample_gpus(self, now=None):
        """The GPU readings for a scrape (/metrics, /api/stats, the stream): cached for QE_NVML_CACHE_S (5), and while no job
        is open the last reading is served without touching NVML."""
        now = time.time() if now is None else now
        with self._nvml_lock:
            with self.lock:
                busy = bool(self.jobs)
                have = self._nvml_last > 0
            if not self.nvml_due(have, busy, now, self._nvml_last, self._nvml_ttl):
                return
            nv = self._nvml_open()
            if not nv:
                return
            self._nvml_last = now
            gpus, power = [], 0.0
            try:
                for i in range(nv.nvmlDeviceGetCount()):
                    h = nv.nvmlDeviceGetHandleByIndex(i)
                    m = nv.nvmlDeviceGetMemoryInfo(h)
                    u = nv.nvmlDeviceGetUtilizationRates(h)
                    p = nv.nvmlDeviceGetPowerUsage(h) / 1000
                    e = nv.nvmlDeviceGetTotalEnergyConsumption(h) / 1000  # J since driver load (a delta over any gap)
                    with self.lock:
                        if i in self._energy:
                            self.session["energy_j"] += max(e - self._energy[i], 0)
                        self._energy[i] = e
                    gpus.append({"i": i, "mem": m.used, "mem_total": m.total, "util": u.gpu,
                                 "power": p, "limit": nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
                                 "temp": nv.nvmlDeviceGetTemperature(h, 0),
                                 "clock": nv.nvmlDeviceGetClockInfo(h, 1)})
                    power += p
            except Exception:
                pass
            with self.lock:
                self.gpus = gpus
                self._power = power

    def _loop(self):
        last_save = time.time()
        while True:
            time.sleep(1.0 - (time.time() % 1.0))
            now = time.time()
            with self.lock:
                c = self.cur
                c["power"] = self._power  # (the last scrape's reading: the loop makes no GPU call)
                c["active"] = sum(1 for j in self.jobs.values() if j["state"] != "queued")
                c["queued"] = sum(1 for j in self.jobs.values() if j["state"] == "queued")
                if c["active"]:
                    self.session["decode_s"] += 1
                self.hist.append(c)
                self.cur = self._bucket(int(now))
                while self.decode_ev and self.decode_ev[0][0] < now - 60:
                    self.decode_ev.popleft()
                tps10 = sum(n for t, n in self.decode_ev if t >= now - 10) / 10
                self.records["peak_tok_s"] = max(self.records["peak_tok_s"], tps10)
                self.srec["peak_tok_s"] = max(self.srec["peak_tok_s"], tps10)
            if now - last_save > 30:
                self.save()
                last_save = now

    # ------------------------------------------------------------ views
    def _rate(self, sec, now):
        return sum(n for t, n in self.decode_ev if t >= now - sec) / sec

    @staticmethod
    def _job_view(j, now):
        x = dict(j)
        ev = x.pop("ev", ())
        x["age_s"] = now - x["t_q"]  # since the request arrived
        if x["state"] == "queued":
            x["wait_s"] = now - x["t_q"]
        elif x["state"] == "prefill":
            x["elapsed_s"] = now - x["t_p"]
        else:
            x["tps"] = x["gen"] / max(now - x["t_d"], 1e-6)  # average since decode start
            win = min(10, max(now - x["t_d"], 1e-6))
            x["tps_now"] = sum(c for t, c in ev if t >= now - win) / win  # last 10 s
        for k in ("t_q", "t_p", "t_d"):
            x.pop(k, None)
        return x

    def active_by_class(self):
        with self.lock:
            active = {"interactive": 0, "background": 0}
            for j in self.jobs.values():
                if j["state"] != "queued":
                    active[j.get("class", "interactive")] += 1
            return active

    def snapshot(self, sample=True):
        if sample:
            self.sample_gpus()
        now = time.time()
        with self.lock:
            s = dict(self.session)
            s["uptime_s"] = now - self.t0
            s["cache_src"] = dict(self.session["cache_src"])
            g = {k: self.base[k] + s[k] for k in COUNTERS}
            g["cache_src"] = {k: self.base["cache_src"].get(k, 0) + s["cache_src"].get(k, 0)
                              for k in set(self.base["cache_src"]) | set(s["cache_src"])}
            jobs = []
            for j in self.jobs.values():
                jobs.append(self._job_view(j, now))
            queued_by_class = {"interactive": 0, "background": 0}
            for j in self.jobs.values():
                if j["state"] == "queued":
                    queued_by_class[j.get("class", "interactive")] += 1
            while self.ended and self.ended[0][0] < now - 10:
                self.ended.popleft()
            sm = sorted(self.step_ms)
            return {
                "name": self.name, "time": now, "runs": self.runs, "first_start": self.first_start,
                "rate": {"tok_s_1": self._rate(1, now), "tok_s_10": self._rate(10, now),
                         "tok_s_60": self._rate(60, now),
                         "step_ms": sm[len(sm) // 2] if sm else 0,
                         "tokens_per_step": s["gen_tokens"] / s["seq_steps"] if s["seq_steps"] else 0},
                "jobs": jobs, "queued_by_class": queued_by_class,
                "active_by_class": {"interactive": sum(1 for j in jobs if j["state"] != "queued" and j.get("class") != "background"),
                                    "background": sum(1 for j in jobs if j["state"] != "queued" and j.get("class") == "background")},
                "bg_reserved_seqs": self.bg_reserved_seqs,
                "ended": [x for _, x in self.ended], "recent": list(self.last_done)[::-1],
                "session": s, "global": g, "records": dict(self.records), "session_records": dict(self.srec),
                "engine": self.engine, "gpus": self.gpus, "history": list(self.hist)[-300:],
            }

    def save(self):
        try:
            snap = self.snapshot(sample=False)
            g = snap["global"]
            g["records"] = snap["records"]
            g["runs"] = self.runs
            g["first_start"] = self.first_start
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump(g, open(tmp, "w"), indent=1)
            os.replace(tmp, self.path)
        except Exception as ex:
            print(f"metrics: cannot save {self.path}: {ex}", flush=True)

    def qwait_prometheus(self):
        """[al0-0042] qengine_queue_wait_seconds{class}: time from enqueue to prefill start."""
        lines = ["# HELP qengine_queue_wait_seconds time a request waited in the queue before its prefill started",
                 "# TYPE qengine_queue_wait_seconds histogram"]
        with self.lock:
            items = {c: list(h) for c, h in self.qwait.items()}
        for c, h in sorted(items.items()):
            acc = 0
            for le, n in zip(QWAIT_BUCKETS, h):
                acc += n
                lines.append(f'qengine_queue_wait_seconds_bucket{{class="{c}",le="{le:g}"}} {acc}')
            acc += h[len(QWAIT_BUCKETS)]
            lines.append(f'qengine_queue_wait_seconds_bucket{{class="{c}",le="+Inf"}} {acc}')
            lines.append(f'qengine_queue_wait_seconds_sum{{class="{c}"}} {round(h[-1], 6)}')
            lines.append(f'qengine_queue_wait_seconds_count{{class="{c}"}} {acc}')
        return "\n".join(lines)

    def prometheus(self):
        s = self.snapshot()
        se, en = s["session"], s["engine"] or {}
        out = []
        out.extend(self._token_counter_lines(se))
        out.extend(self._requests_by_class_lines())
        out.extend(self._thought_counter_lines(se))
        out.append(self.qwait_prometheus())
        out.extend(self._prompt_cache_lines(se))
        out.extend(self._adapt_lines())
        out.extend(self._runtime_lines(s, se, en))
        out.extend(self._archive_lines(en))
        out.extend(self._queued_lines(s))
        out.extend(self._kv_pool_lines(en))
        out.extend(self._gpu_lines(s["gpus"]))
        return "\n".join(out) + "\n"

    @staticmethod
    def _series(name, val, help_, typ="gauge", labels=""):
        return (f"# HELP qengine_{name} {help_}\n# TYPE qengine_{name} {typ}\n"
                f"qengine_{name}{labels} {val}")

    def _token_counter_lines(self, se):
        return [
            self._series("generated_tokens_total", se["gen_tokens"], "tokens generated since start", "counter"),
            self._series("prompt_tokens_total", se["prompt_tokens"], "prompt tokens since start", "counter"),
            self._series("cached_tokens_total", se["cached_tokens"], "prompt tokens served from the cache", "counter"),
            self._series("prefill_tokens_total", se["prefill_tokens"], "prompt tokens computed", "counter"),
            self._series("requests_total", se["requests"], "requests since start", "counter"),
        ]

    def _requests_by_class_lines(self):
        # [al0-0044] the same requests split by x-request-class (priority counts as interactive), since this
        # process started; the persisted total above is unchanged
        out = ["# HELP qengine_requests_by_class_total requests by request class since this process started\n"
               "# TYPE qengine_requests_by_class_total counter"]
        with self.lock:
            byc = dict(self.requests_by_class)
        for c in ("interactive", "background"):
            out.append(f'qengine_requests_by_class_total{{class="{c}"}} {byc.get(c, 0)}')
        return out

    def _thought_counter_lines(self, se):
        count = se["reply_end_snapshots"]
        out = [
            self._series("thinking_tokens_total", se["think_tokens"], "reasoning tokens generated (requests under the think-budget controller)", "counter"),
            self._series("reply_end_snapshots_total", se["reply_end_snapshots"],
                         "Qwen3.8-27B reply-end DeltaNet snapshots saved", "counter"),
            self._series("reply_end_snapshot_seconds_total", round(se["reply_end_snapshot_s"], 6),
                         "Cumulative synchronous time spent scheduling reply-end snapshots", "counter"),
            self._series("reply_end_snapshot_seconds_per_snapshot",
                         round(se["reply_end_snapshot_s"] / count, 6) if count else 0,
                         "Mean synchronous time to schedule one reply-end snapshot"),
            self._series("spec_verify_steps_total", se["spec_steps"], "speculative verify steps (accepted + steps = tokens emitted)", "counter"),
            self._series("spec_drafted_tokens_total", se["spec_drafted"], "draft tokens verified (MTP and lookup)", "counter"),
            self._series("spec_accepted_tokens_total", se["spec_accepted"], "draft tokens the model accepted (MTP and lookup)", "counter"),
        ]
        if self.probe_timer:
            with self.lock:
                probe_calls, probe_seconds = self.probe_cached_calls, self.probe_cached_seconds
                step_calls, step_seconds = self.engine_step_calls, self.engine_step_seconds
            out.extend((
                self._series("probe_cached_calls_total", int(probe_calls), "probe_cached calls since server start", "counter"),
                self._series("probe_cached_seconds_total", round(probe_seconds, 6), "time spent in probe_cached since server start", "counter"),
                self._series("engine_step_calls_total", int(step_calls), "engine step calls since server start", "counter"),
                self._series("engine_step_seconds_total", round(step_seconds, 6), "time spent in engine step calls since server start", "counter"),
            ))
        return out

    def _prompt_cache_lines(self, se):
        out = ["# HELP qengine_prompt_cache_requests_total requests by where their cached prompt prefix came from\n"
               "# TYPE qengine_prompt_cache_requests_total counter"]
        cs = se["cache_src"]
        for name in ("live", "archive", "other slot", "none"):
            out.append(f'qengine_prompt_cache_requests_total{{source="{name.replace(" ", "_")}"}} {cs.get(name, 0)}')
        return out

    def _adapt_lines(self):
        ad = self.adapt.read() if self.adapt is not None else None
        out = []
        if ad:
            for name, val, help_ in (
                    ("dfa_verifications_total", ad[0], "adaptive DFlash2 block verifications"),
                    ("dfa_drafts_verified_total", ad[1], "block drafts those verifications verified"),
                    ("dfa_drafts_accepted_total", ad[2], "block drafts the model accepted"),
                    ("mba_verifications_total", ad[3], "shared batched MTP verifications (sequence-steps)"),
                    ("mba_drafts_verified_total", ad[4], "MTP drafts they verified"),
                    ("mba_drafts_accepted_total", ad[5], "MTP drafts the model accepted"),
                    ("mba_even_split_drafts_total", ad[6], "MTP drafts an even split would have verified"),
                    ("mba_plans_total", ad[7], "batched MTP share plans made")):
                out.append(self._series(name, val, help_ + " (engine lifetime)", "counter"))
        return out

    def _runtime_lines(self, s, se, en):
        out = [
            self._series("energy_joules_total", round(se["energy_j"], 1), "GPU energy since start", "counter"),
            self._series("decode_tokens_per_second", round(s["rate"]["tok_s_10"], 2), "decode rate (10 s)"),
            self._series("active_sequences", sum(1 for j in s["jobs"] if j["state"] != "queued"), "sequences running"),
            self._series("bg_reserved_seqs", s["bg_reserved_seqs"], "sequence slots reserved for background requests"),
            self._series("background_active_sequences", s["active_by_class"]["background"], "active background sequences"),
        ]
        if en:
            out.append(self._series("parked_interactive_total", en.get("parked_interactive_total", 0),
                                     "interactive sequences parked for background admissions", "counter"))
            out.append(self._series("parked_seconds_total", en.get("parked_seconds_total", 0),
                                     "interactive sequence seconds parked for background admissions", "counter"))
        return out

    def _archive_lines(self, en):
        arch = en.get("archives") or {}
        out = []
        if all(key in arch for key in ("restore_hits_own", "restore_hits_sibling",
                                       "restore_tokens_own", "restore_tokens_sibling")):
            out.append("# HELP qengine_archive_restore_hits_total archives applied to requests, by source\n"
                       "# TYPE qengine_archive_restore_hits_total counter")
            out.append(f'qengine_archive_restore_hits_total{{source="own"}} {arch["restore_hits_own"]}')
            out.append(f'qengine_archive_restore_hits_total{{source="sibling"}} {arch["restore_hits_sibling"]}')
            out.append("# HELP qengine_archive_restore_tokens_total tokens restored into requests, by source\n"
                       "# TYPE qengine_archive_restore_tokens_total counter")
            out.append(f'qengine_archive_restore_tokens_total{{source="own"}} {arch["restore_tokens_own"]}')
            out.append(f'qengine_archive_restore_tokens_total{{source="sibling"}} {arch["restore_tokens_sibling"]}')
        tiers = arch.get("restore_tiers") or []
        tier_keys = tuple(f"restore_{kind}_{source}_{tier}" for source in ("own", "sibling")
                          for tier in tiers for kind in ("hits", "tokens"))
        if tiers and all(key in arch for key in tier_keys):
            out.append("# HELP qengine_archive_restore_tier_hits_total applied restores by source and configured tier\n"
                       "# TYPE qengine_archive_restore_tier_hits_total counter")
            out.append("# HELP qengine_archive_restore_tier_tokens_total tokens restored by source and configured tier\n"
                       "# TYPE qengine_archive_restore_tier_tokens_total counter")
            for source in ("own", "sibling"):
                for tier in tiers:
                    labels = f'source="{source}",tier="{tier}"'
                    out.append(f'qengine_archive_restore_tier_hits_total{{{labels}}} {arch[f"restore_hits_{source}_{tier}"]}')
                    out.append(f'qengine_archive_restore_tier_tokens_total{{{labels}}} {arch[f"restore_tokens_{source}_{tier}"]}')
        discard_reasons = ("load_failed", "capacity")
        if all(f"restore_discarded_{reason}" in arch for reason in discard_reasons):
            out.append("# HELP qengine_archive_restore_discarded_total archive restores discarded before application, by reason\n"
                       "# TYPE qengine_archive_restore_discarded_total counter")
            for reason in discard_reasons:
                out.append(f'qengine_archive_restore_discarded_total{{reason="{reason}"}} '
                           f'{arch[f"restore_discarded_{reason}"]}')
        if "sibling_indexed" in arch:
            out.append(self._series("archive_sibling_indexed", arch["sibling_indexed"],
                                     "sibling arms' read-only archive files currently indexed (QE_DISK_CACHE_READ_DIRS)"))
            out.append(self._series("archive_sibling_rescans_total", arch["sibling_rescans"],
                                     "idle rescans of the sibling store directories (engine lifetime)", "counter"))
        out.extend(self._archive_tier_lines(arch))
        return out

    def _archive_tier_lines(self, arch):
        out = []
        tiers = arch.get("tiers") or []
        for name, key, help_, typ in (
                ("archive_tier_bytes", "bytes", "bytes held by the persistent archive tier", "gauge"),
                ("archive_tier_objects", "objects", "archive files held by the persistent tier", "gauge"),
                ("archive_tier_evictions_total", "evictions", "archive files the tier dropped (LRU, TTL, latest-only, cap)", "counter"),
                ("archive_tier_cap_bytes", "cap", "hard byte cap of the persistent archive tier", "gauge")):
            if tiers:
                out.append(f"# HELP qengine_{name} {help_}\n# TYPE qengine_{name} {typ}")
                for t in tiers:
                    out.append(f'qengine_{name}{{tier="{t["tier"]}"}} {t[key]}')
        return out

    def _queued_lines(self, s):
        out = [self._series("queued_requests", sum(1 for j in s["jobs"] if j["state"] == "queued"), "requests waiting")]
        for cls in ("interactive", "background"):
            out.append(self._series("queued_by_class", s["queued_by_class"][cls], f"requests waiting (class {cls})",
                                     labels=f'{{class="{cls}"}}'))
        return out

    def _kv_pool_lines(self, en):
        if not en:
            return []
        return [
            self._series("kv_pool_tokens", en["pool_tokens"], "KV pool capacity (tokens)"),
            self._series("kv_used_tokens", sum(x["pos"] for x in en["slots"]), "tokens held in the KV pool"),
        ]

    def _gpu_lines(self, gpus):
        out = []
        for gpu in gpus:
            lb = f'{{gpu="{gpu["i"]}"}}'
            out.append(f'qengine_gpu_memory_used_bytes{lb} {gpu["mem"]}\nqengine_gpu_power_watts{lb} {gpu["power"]}\n'
                       f'qengine_gpu_temperature_celsius{lb} {gpu["temp"]}\nqengine_gpu_utilization_percent{lb} {gpu["util"]}')
        return out

    # ------------------------------------------------------------ HTTP (separate port)
    def serve(self, host, port):
        me = self
        page = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                b = body.encode() if isinstance(body, str) else body
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                if self.path.split("?")[0] == "/api/reset":
                    me.reset_session()
                    self._send(200, json.dumps({"ok": True}), "application/json")
                else:
                    self._send(404, "not found", "text/plain")

            def do_GET(self):
                p = self.path.split("?")[0]
                if p in ("/", "/dashboard"):
                    self._send(200, open(page, "rb").read(), "text/html; charset=utf-8")
                elif p == "/api/stats":
                    self._send(200, json.dumps(me.snapshot()), "application/json")
                elif p == "/metrics":
                    self._send(200, me.prometheus(), "text/plain; version=0.0.4")
                elif p == "/api/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        while True:
                            self.wfile.write(f"data: {json.dumps(me.snapshot())}\n\n".encode())
                            self.wfile.flush()
                            time.sleep(0.5)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    self._send(404, "not found", "text/plain")

        try:
            srv = ThreadingHTTPServer((host, port), H)
        except OSError as ex:
            print(f"metrics: port {port} unavailable ({ex}); monitoring off", flush=True)
            return
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"monitoring: http://{host}:{port}/  (qetop, /api/stats, /metrics)", flush=True)
