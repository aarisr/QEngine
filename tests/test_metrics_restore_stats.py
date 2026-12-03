"""CPU test of archive restore counters and tier labels in server/metrics.py.

The by-source series keeps its old names; the per-tier breakdown lives on new
series names, and the tier sums equal the by-source values while ram tiers are zero.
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
    "tiers": [],
    "restore_hits_own": 2, "restore_tokens_own": 5000,
    "restore_hits_sibling": 1, "restore_tokens_sibling": 3124,
    "restore_hits_own_ram": 0, "restore_tokens_own_ram": 0,
    "restore_hits_own_disk": 2, "restore_tokens_own_disk": 5000,
    "restore_hits_sibling_ram": 0, "restore_tokens_sibling_ram": 0,
    "restore_hits_sibling_disk": 1, "restore_tokens_sibling_disk": 3124,
}}
prom = m.prometheus()
# The by-source series keeps the old metric names, labels and values.
assert "qengine_archive_restore_hits_total{source=" in prom
for source, hits, tokens in (("own", 2, 5000), ("sibling", 1, 3124)):
    assert f'qengine_archive_restore_hits_total{{source="{source}"}} {hits}' in prom
    assert f'qengine_archive_restore_tokens_total{{source="{source}"}} {tokens}' in prom
# The per-tier breakdown is emitted under the new names for all four source/tier pairs.
assert "# TYPE qengine_archive_restore_tier_hits_total counter" in prom
assert "# TYPE qengine_archive_restore_tier_tokens_total counter" in prom
for source, tier, hits, tokens in (
        ("own", "ram", 0, 0), ("own", "disk", 2, 5000),
        ("sibling", "ram", 0, 0), ("sibling", "disk", 1, 3124)):
    labels = f'source="{source}",tier="{tier}"'
    assert f'qengine_archive_restore_tier_hits_total{{{labels}}} {hits}' in prom
    assert f'qengine_archive_restore_tier_tokens_total{{{labels}}} {tokens}' in prom
# The two series sets must not mix: no old metric name with a tier= label.
assert not any(line.startswith("qengine_archive_restore_hits_total{") and 'tier="' in line
               for line in prom.splitlines())
assert not any(line.startswith("qengine_archive_restore_tokens_total{") and 'tier="' in line
               for line in prom.splitlines())
# Ram tiers are zero in this fixture, so the tier sums equal the old by-source values.
arch = m.engine["archives"]
for prefix, expected in (
        ("qengine_archive_restore_tier_hits_total{",
         arch["restore_hits_own"] + arch["restore_hits_sibling"]),
        ("qengine_archive_restore_tier_tokens_total{",
         arch["restore_tokens_own"] + arch["restore_tokens_sibling"])):
    assert sum(int(line.rsplit(" ", 1)[1]) for line in prom.splitlines()
               if line.startswith(prefix)) == expected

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
assert "qengine_archive_restore_tier_hits_total" not in prom
assert "qengine_archive_restore_tier_tokens_total" not in prom

# A library without qe_restore_stats_by_source reports no keys: never emit fake zero series.
m.engine = {"pool_tokens": 1000, "slots": [], "archives": {"tiers": []}}
prom = m.prometheus()
assert "qengine_archive_restore_hits_total" not in prom
assert "qengine_archive_restore_tokens_total" not in prom
assert "qengine_archive_restore_tier_hits_total" not in prom
assert "qengine_archive_restore_tier_tokens_total" not in prom
print("test_metrics_restore_stats ok")
