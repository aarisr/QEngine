"""CPU test of archive restore counters and dynamic tier labels in server/metrics.py."""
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
    "restore_tiers": ["ram", "nvme", "cold"],
    "restore_hits_own": 2, "restore_tokens_own": 300,
    "restore_hits_sibling": 1, "restore_tokens_sibling": 300,
    "restore_hits_own_ram": 1, "restore_tokens_own_ram": 100,
    "restore_hits_own_nvme": 1, "restore_tokens_own_nvme": 200,
    "restore_hits_own_cold": 0, "restore_tokens_own_cold": 0,
    "restore_hits_sibling_ram": 0, "restore_tokens_sibling_ram": 0,
    "restore_hits_sibling_nvme": 0, "restore_tokens_sibling_nvme": 0,
    "restore_hits_sibling_cold": 1, "restore_tokens_sibling_cold": 300,
    "restore_discarded_load_failed": 2, "restore_discarded_capacity": 3,
}}
prom = m.prometheus()
for source, hits, tokens in (("own", 2, 300), ("sibling", 1, 300)):
    assert f'qengine_archive_restore_hits_total{{source="{source}"}} {hits}' in prom
    assert f'qengine_archive_restore_tokens_total{{source="{source}"}} {tokens}' in prom
assert "# TYPE qengine_archive_restore_tier_hits_total counter" in prom
assert "# TYPE qengine_archive_restore_tier_tokens_total counter" in prom
for source, tier, hits, tokens in (
        ("own", "ram", 1, 100), ("own", "nvme", 1, 200), ("own", "cold", 0, 0),
        ("sibling", "ram", 0, 0), ("sibling", "nvme", 0, 0), ("sibling", "cold", 1, 300)):
    labels = f'source="{source}",tier="{tier}"'
    assert f'qengine_archive_restore_tier_hits_total{{{labels}}} {hits}' in prom
    assert f'qengine_archive_restore_tier_tokens_total{{{labels}}} {tokens}' in prom
arch = m.engine["archives"]
assert sum(arch[f"restore_hits_{source}_{tier}"] for source in ("own", "sibling")
           for tier in arch["restore_tiers"]) == arch["restore_hits_own"] + arch["restore_hits_sibling"]
assert sum(arch[f"restore_tokens_{source}_{tier}"] for source in ("own", "sibling")
           for tier in arch["restore_tiers"]) == arch["restore_tokens_own"] + arch["restore_tokens_sibling"]
assert 'qengine_archive_restore_discarded_total{reason="load_failed"} 2' in prom
assert 'qengine_archive_restore_discarded_total{reason="capacity"} 3' in prom

# Older libraries report source totals without tier or discard counters.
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
assert "qengine_archive_restore_discarded_total" not in prom

# A library without qe_restore_stats_by_source reports no keys: never emit fake zero series.
m.engine = {"pool_tokens": 1000, "slots": [], "archives": {"tiers": []}}
prom = m.prometheus()
assert "qengine_archive_restore_hits_total" not in prom
assert "qengine_archive_restore_tokens_total" not in prom
assert "qengine_archive_restore_tier_hits_total" not in prom
assert "qengine_archive_restore_discarded_total" not in prom
print("test_metrics_restore_stats ok")
