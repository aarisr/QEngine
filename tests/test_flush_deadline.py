"""[al0-0043] POST /admin/archive/flush deadline_s: optional, a number in (0, FLUSH_DEADLINE_MAX_S]; bad values are
rejected before the engine is called. Run: python3 tests/test_flush_deadline.py"""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the mock test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv

import app  # noqa: E402

f = app.flush_deadline_of
assert app.FLUSH_DEADLINE_MAX_S == 3600
assert f({}) == (0.0, None), "absent: no deadline"
assert f({"deadline_s": None}) == (0.0, None)
assert f({"deadline_s": 540}) == (540.0, None), "the arm pre-stop value (grace 600 - 60)"
assert f({"deadline_s": 0.5}) == (0.5, None)
assert f({"deadline_s": 3600}) == (3600.0, None)
for bad in (0, -1, 3601, True, False, "540", [540], {"s": 1}):
    v, err = f({"deadline_s": bad})
    assert v is None and err and "deadline_s" in err, (bad, v, err)
print("test_flush_deadline ok", flush=True)


def test_flush_deadline():  # pytest: the checks above ran at import
    pass
