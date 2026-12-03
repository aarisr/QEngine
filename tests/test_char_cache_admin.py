"""Characterization of the two cache-admin routes: the exact status code and JSON body of
POST /admin/archive/flush and DELETE /api/cache/session/{session_hash}, including every denied
and error branch. A fake engine (no GPU, no archive files) answers the route's engine calls.
Run: python3 tests/test_char_cache_admin.py"""
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
_nv = types.ModuleType("pynvml")
sys.modules.setdefault("pynvml", _nv)
for k in ("QE_ADMIN_TOKEN", "QE_CACHE_RAM_DIR", "QE_CACHE_NVME_DIR", "QE_DISK_CACHE", "QE_DISK_CACHE_GB"):
    os.environ.pop(k, None)

import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

TMP = tempfile.mkdtemp(prefix="qe_char_")
FLASH = os.path.join(TMP, "flash-model")  # a model dir whose config.json marks the Flash-Next family (model_profile.Profile)
BIG = os.path.join(TMP, "big-model")  # (anything else is the Qwen3.8-27B family)
ARCHIVE = os.path.join(TMP, "archive")
os.makedirs(FLASH)
os.makedirs(BIG)
os.makedirs(ARCHIVE)
with open(os.path.join(FLASH, "config.json"), "w") as f:
    f.write('{"model_type": "qwen4_exp_flash", "vocab_size": 155648}')
with open(os.path.join(BIG, "config.json"), "w") as f:
    f.write('{"model_type": "qwen3_moe", "vocab_size": 155648}')


class FakeEngine:
    """Only what the two admin routes call (build_app reads steer_info at build time)."""

    def __init__(self):
        self.calls = []

    def steer_info(self):
        return None

    def tier_index(self, which):
        return {"ram": 0, "nvme": 1}[which]

    def flush_archives(self, max_bytes, tier, deadline_s):
        self.calls.append(("flush", max_bytes, tier, deadline_s))
        return 4321

    def tier_stats(self):
        return [{"tier": "ram", "entries": 1, "bytes": 10}, {"tier": "nvme", "entries": 2, "bytes": 20}]

    def delete_session(self, session_hash):
        self.calls.append(("delete", session_hash))
        return 777


class FakeGen:
    def __init__(self, engine):
        self.engine = engine

    def run_on_engine(self, fn):
        return fn()


def build(is_flash, disk_cache):
    argv = ["--model", FLASH if is_flash else BIG, "--metrics-port", "0"]
    if disk_cache:
        argv += ["--disk-cache", disk_cache]
    args = app.parse_args(argv)
    assert args.profile.is_flash is is_flash, (args.profile.family, is_flash)
    gen = FakeGen(FakeEngine())
    return gen, app.build_app(gen, args)


def eq(r, code, body):
    assert r.status_code == code, (r.status_code, r.text)
    assert r.json() == body, (r.status_code, r.json(), body)


# --- Flash-Next: both routes exist but refuse, Qwen3.8-27B only
gen, web = build(True, None)
c = TestClient(web)
eq(c.post("/admin/archive/flush", json={}), 404, {"error": "archive flush is Qwen3.8-27B only"})
eq(c.delete("/api/cache/session/deadbeef"), 404, {"error": "archive delete is Qwen3.8-27B only"})
assert gen.engine.calls == []

# --- 27B, no persistent archive: the flush is loopback-only; the delete is gated by QE_ADMIN_TOKEN
gen, web = build(False, None)
c = TestClient(web)  # the TestClient connects as "testclient", i.e. not loopback
eq(c.post("/admin/archive/flush", json={"max_bytes": 1000}), 403, {"error": "loopback only"})

eq(c.delete("/api/cache/session/deadbeef"), 403,
   {"error": "QE_ADMIN_TOKEN is not set: session delete is disabled"})
os.environ["QE_ADMIN_TOKEN"] = "sekret"
tok = {"authorization": "Bearer sekret"}
eq(c.delete("/api/cache/session/deadbeef"), 401, {"error": "admin token required"})  # no Authorization header at all
eq(c.delete("/api/cache/session/deadbeef", headers={"authorization": "Bearer wrong"}), 401, {"error": "admin token required"})
for bad in ("XYZ", "a" * 33, "dead-beef"):  # the token is checked first, then the hash shape
    eq(c.delete(f"/api/cache/session/{bad}", headers=tok), 400,
       {"error": "session hash must be 1-32 lowercase hex characters"})
eq(c.delete("/api/cache/session/deadbeef", headers=tok), 503,
   {"error": "no persistent archive directory is configured"})
assert gen.engine.calls == []

# --- 27B with an archive: the flush body validation (loopback client), the success shape
gen, web = build(False, ARCHIVE)
c = TestClient(web)
loop = TestClient(web, client=("127.0.0.1", 12345))  # the flush route is loopback-only
os.environ["QE_ADMIN_TOKEN"] = "sekret"
tok = {"authorization": "Bearer sekret"}

eq(c.post("/admin/archive/flush", json={"max_bytes": 1000}), 403, {"error": "loopback only"})  # the gate still comes first
eq(loop.post("/admin/archive/flush", content=b"not json", headers={"content-type": "application/json"}),
   400, {"error": "expected a JSON body"})
eq(loop.post("/admin/archive/flush", json=[1, 2]), 400, {"error": "expected a JSON object"})
eq(loop.post("/admin/archive/flush", json={"max_bytes": 1000, "directory": "/wrong"}),
   400, {"error": "directory must match the configured --disk-cache path"})
for body in ({}, {"max_bytes": 0}, {"max_bytes": -5}, {"max_bytes": True}, {"max_bytes": 1 << 41}, {"max_bytes": "100"}):
    eq(loop.post("/admin/archive/flush", json=body), 400,
       {"error": "max_bytes must be an integer in 1..1099511627776"})
for tier in ("bogus", "ALL"):
    eq(loop.post("/admin/archive/flush", json={"max_bytes": 1000, "tier": tier}), 400,
       {"error": "tier must be all, ram or nvme"})
for dl in (0, -1, 3601, True, "x"):
    eq(loop.post("/admin/archive/flush", json={"max_bytes": 1000, "deadline_s": dl}), 400,
       {"error": "deadline_s must be a number in (0, 3600]"})

r = loop.post("/admin/archive/flush", json={"max_bytes": 1000, "tier": "ram"})
assert r.status_code == 200, (r.status_code, r.text)
assert r.json() == {"tier": "ram", "written_bytes": 4321,
                    "tiers": [{"tier": "ram", "entries": 1, "bytes": 10}, {"tier": "nvme", "entries": 2, "bytes": 20}]}
assert gen.engine.calls == [("flush", 1000, 0, 0.0)]
loop.post("/admin/archive/flush", json={"max_bytes": 5, "tier": "nvme", "deadline_s": 12.5})
assert gen.engine.calls[-1] == ("flush", 5, 1, 12.5)
loop.post("/admin/archive/flush", json={"max_bytes": 5, "tier": "all"})
assert gen.engine.calls[-1] == ("flush", 5, -1, 0.0)  # all: every tier
r = loop.post("/admin/archive/flush", json={"max_bytes": 1000, "directory": ARCHIVE})  # the matching legacy form passes
assert r.status_code == 200 and r.json()["written_bytes"] == 4321, (r.status_code, r.json())

eq(c.delete("/api/cache/session/deadbeef", headers=tok), 200, {"session": "deadbeef", "freed_bytes": 777})
assert gen.engine.calls[-1] == ("delete", "deadbeef")
eq(c.delete("/api/cache/session/0", headers=tok), 200, {"session": "0", "freed_bytes": 777})  # one hex character is the minimum
eq(c.delete("/api/cache/session/" + "a" * 32, headers=tok), 200, {"session": "a" * 32, "freed_bytes": 777})
print("test_char_cache_admin: ok")
