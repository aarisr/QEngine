"""CPU test of archive restore counters and tier labels in server/metrics.py.

The tiered scrape sums to the aggregate counters and older libraries keep their series format.
"""
import os, sys, types, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
fake = types.ModuleType("pynvml")
fake.nvmlInit = lambda: None
fake.nvmlDeviceGetCount = lambda: 0
sys.modules.setdefault("pynvml", fake)
from metrics import Metrics

m = Metrics(os.path.join(tempfile.mkdtemp(), "m.json"))
m.engine = {"pool_tokens": 1000, "slots": [], "archives": {
    "tiers": [], "restore_hits": 3, "restore_tokens": 8124,
    "restore_hits_own": 2, "restore_tokens_own": 5000,
    "restore_hits_sibling": 1, "restore_tokens_sibling": 3124,
    "restore_hits_own_ram": 1, "restore_tokens_own_ram": 2048,
    "restore_hits_own_disk": 1, "restore_tokens_own_disk": 2952,
    "restore_hits_sibling_ram": 1, "restore_tokens_sibling_ram": 3124,
    "restore_hits_sibling_disk": 0, "restore_tokens_sibling_disk": 0,
}}
prom = m.prometheus()
assert "# TYPE qengine_archive_restore_hits_total counter" in prom, prom
for source, tier, hits, tokens in (
        ("own", "ram", 1, 2048), ("own", "disk", 1, 2952),
        ("sibling", "ram", 1, 3124), ("sibling", "disk", 0, 0)):
    labels = f'source="{source}",tier="{tier}"'
    assert f'qengine_archive_restore_hits_total{{{labels}}} {hits}' in prom
    assert f'qengine_archive_restore_tokens_total{{{labels}}} {tokens}' in prom
assert sum(int(line.rsplit(" ", 1)[1]) for line in prom.splitlines()
           if line.startswith("qengine_archive_restore_hits_total{")) == m.engine["archives"]["restore_hits"]
assert sum(int(line.rsplit(" ", 1)[1]) for line in prom.splitlines()
           if line.startswith("qengine_archive_restore_tokens_total{")) == m.engine["archives"]["restore_tokens"]

# Older libraries report source totals without tier counters; keep their existing series readable.
m.engine = {"pool_tokens": 1000, "slots": [], "archives": {
    "tiers": [], "restore_hits_own": 2, "restore_tokens_own": 5000,
    "restore_hits_sibling": 1, "restore_tokens_sibling": 3124,
}}
prom = m.prometheus()
assert 'qengine_archive_restore_hits_total{source="own"} 2' in prom
assert 'qengine_archive_restore_hits_total{source="sibling"} 1' in prom
assert 'qengine_archive_restore_tokens_total{source="own"} 5000' in prom
assert 'qengine_archive_restore_tokens_total{source="sibling"} 3124' in prom

# A library without qe_restore_stats_by_source reports no keys: never emit fake zero series.
m.engine = {"pool_tokens": 1000, "slots": [], "archives": {"tiers": []}}
prom = m.prometheus()
assert "qengine_archive_restore_hits_total" not in prom
assert "qengine_archive_restore_tokens_total" not in prom
print("test_metrics_restore_stats ok")
