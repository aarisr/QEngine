"""Opt-in admission and step timing without GPU access or process-global patches."""
import sys
import types
from pathlib import Path


class FakeEngine:
    def __init__(self):
        self.probes = 0

    def set_steering(self, *args):
        pass

    def probe_cached(self, ids):
        self.probes += 1
        return 2

    def step(self):
        return [7]


def test_probe_timer(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "server"))
    monkeypatch.setenv("QE_PROBE_TIMER", "1")

    def no_nvml():
        raise RuntimeError("NVML disabled in CPU test")

    monkeypatch.setitem(sys.modules, "pynvml", types.SimpleNamespace(nvmlInit=no_nvml))
    import app
    import metrics

    e = FakeEngine()
    m = metrics.Metrics(str(tmp_path / "stats.json"))
    a = types.SimpleNamespace(prefill_aging=0, preempt_min=0, preempt_max=1024, backfill_wait=0,
                              mtp_k=0, pause_wait=0)
    j = types.SimpleNamespace(ids=app.Ids([1, 2, 3, 4]), est=None, t_est=0, p={})
    g = types.SimpleNamespace(engine=e, args=a, queue=[j], metrics=m)
    app.Admission(g).estimate(1.0)
    assert j.est == 2 and e.probes == 1

    gen = object.__new__(app.Generator)
    gen.engine, gen.metrics, gen.cur_slot = e, m, 0
    gen.beat = lambda *args: None
    gen.count_refills = lambda: None
    gen.faults = lambda jobs: False
    gen.no_progress = lambda job, count: None
    job = types.SimpleNamespace(slot=0, finished=False, feed=lambda tokens: None)
    times = iter((10.0, 10.25))
    monkeypatch.setattr(app.genloop, "_pc", lambda: next(times))
    assert gen.step_logprobs(job, [job], lambda *args: None) == 1
    p = m.prometheus()
    assert "qengine_probe_cached_calls_total 1" in p
    assert "qengine_probe_cached_seconds_total" in p
    assert "qengine_engine_step_calls_total 1" in p
    assert "qengine_engine_step_seconds_total 0.25" in p

    monkeypatch.setenv("QE_PROBE_TIMER", "0")
    off = metrics.Metrics(str(tmp_path / "off.json"))
    off.probe_cached(0.1)
    off.engine_step(0.2)
    assert "qengine_probe_cached_calls_total" not in off.prometheus()
    assert "qengine_engine_step_calls_total" not in off.prometheus()
