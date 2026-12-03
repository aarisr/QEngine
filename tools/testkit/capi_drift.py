"""C API drift check for the QEngine fork.

The server binds an engine library through the ctypes table in server/engine.py (SIGS), the
contract is documented in server/qe_capi.h, and the 27B engine implements it in src/capi.cpp.
The CPU mock (tests/mock_engine.c) and the test simulator (tools/testkit/sim_engine.c) export
subsets of the same API. This check compares those surfaces and fails on drift:

  D1  header symbol missing from the real implementation (src/capi.cpp)
  D2  signature differs:
        header vs real implementation   (return type + argument types, both C)
        header vs mock / simulator       (return type + argument types, both C)
        header vs engine.py SIGS         (argument types only: engine.py restypes are loose
                                           ctypes placeholders - None / POINTER / int markers)
  D3  a mock/simulator symbol that is not in the header (invented symbol)
  D4  a REQUIRED symbol (engine.py) missing from the mock's default build
  D5  an engine.py symbol missing from the header (the contract doc is behind the binding)

The mock is allowed to export a subset (the server's GROUPS fallback), so a header symbol absent
from the mock is fine; a mock symbol with a wrong signature, or a symbol outside the header, is
not. Return types are compared only C-vs-C. engine.py may spell a pointer generically (POINTER)
and it matches any pointer type. Exit 0 = in sync, 1 = drift (each finding printed with its id).

  python3 tools/testkit/capi_drift.py                 # the four canonical surfaces
  python3 tools/testkit/capi_drift.py --mock PATH     # check an extra/alternate mock too
  python3 tools/testkit/capi_drift.py --json
"""
import argparse
import ast
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

HDR = os.path.join(REPO, "server", "qe_capi.h")
SIGS_PY = os.path.join(REPO, "server", "engine.py")
REAL_DIR = os.path.join(REPO, "src")  # the API is implemented per backend: capi.cpp + flash/gptoss/inkling/glm/dsv4 *_capi.cpp
MOCK = os.path.join(REPO, "tests", "mock_engine.c")

POINTERISH = {"vp", "cp", "ip", "fp", "dp", "up", "l64p", "PTR"}


def strip_comments(src):
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def split_args(args):
    """Top-level comma split of a C parameter list."""
    out, depth, cur = [], 0, []
    for ch in args:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return [a for a in out if a]


def balanced(src, start):
    """Given index of an opening paren, return index of its matching close."""
    depth, pos = 0, start
    while True:
        if src[pos] == "(":
            depth += 1
        elif src[pos] == ")":
            depth -= 1
            if depth == 0:
                return pos
        pos += 1


def canon_c_type(t):
    """Canonical token for a C type/parameter (returns '?'-prefixed for unknowns)."""
    t = t.strip()
    t = re.sub(r"\bconst\b", " ", t)
    star = "*" in t
    t = t.replace("*", "").strip()
    t = re.sub(r"\s+", " ", t).strip()
    if re.match(r"^\w[\w ]*\(\s*\*?\s*\w+\s*\)\s*\(", t):
        return "vp"  # T (*f)(args): a function pointer is a pointer for matching purposes
    t = re.sub(r"\s+[A-Za-z_][A-Za-z_0-9]*$", "", t)  # drop a trailing parameter name
    if t == "unsigned long long":
        return "u64"
    if t == "long long":
        return "l64p" if star else "l64"
    if t == "unsigned":
        return "up" if star else "u"
    if t == "void":
        return "vp" if star else "void"
    if t == "char":
        return "cp" if star else "c"
    if t == "int":
        return "ip" if star else "i"
    if t == "float":
        return "fp" if star else "f"
    if t == "double":
        return "dp" if star else "d"
    return "?" + t


RET_PAT = r"(?:unsigned\s+long\s+long|long\s+long|(?:const\s+)?[A-Za-z_][A-Za-z_0-9]*(?:\s*\*)?)"
DEF_RE = re.compile(r"^(?:__attribute__\s*\(\([\w\"(),\s]*\)\)\s*)*(" + RET_PAT + r")\s+(qe_[a-z0-9_]+)\s*\(", re.M)
HDR_RE = re.compile(r"(" + RET_PAT + r")\s+(qe_[a-z0-9_]+)\s*\(")  # the header body is flattened


def parse_header(path):
    """{name: (tier, ret_tok, [arg toks])} from the contract header."""
    raw = open(path).read()
    out = {}
    tiers = re.split(r"=+ TIER ([0-9]+)", raw)  # the tier markers sit in the comment banners
    for i in range(1, len(tiers) - 1, 2):
        tnum = int(tiers[i])
        body = re.sub(r"\s+", " ", strip_comments(tiers[i + 1]))
        for m in HDR_RE.finditer(body):
            name = m.group(2)
            if name in out:
                continue
            close = balanced(body, body.index("(", m.start(2)))
            args = [canon_c_type(a) for a in split_args(body[m.end():close])]
            out[name] = (tnum, canon_c_type(m.group(1)), args)
    return out


def ctypes_tok(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return "POINTER"  # POINTER(c_xxx): treat as a generic pointer
    if isinstance(node, ast.Subscript):
        return "POINTER(" + ctypes_tok(node.slice) + ")"
    if isinstance(node, ast.Constant):
        return "NONE"
    return "?"


CTYPES_ARG = {
    "c_void_p": "vp", "c_char_p": "cp", "c_int": "i", "c_float": "f", "c_double": "d",
    "c_u64": "u64", "c_i64": "l64", "c_longlong": "l64", "c_uint64": "u64",
    "P_int": "ip", "P_i64": "l64p", "P_double": "dp",
    "POINTER": "PTR", "POINTER(c_int)": "ip", "POINTER(c_int32)": "ip",
    "POINTER(c_float)": "fp", "POINTER(c_uint32)": "up", "NONE": "none",
}


def parse_sigs(path):
    """{name: [arg toks]} from the SIGS table of engine.py (restype not compared)."""
    tree = ast.parse(open(path).read())
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SIGS" for t in node.targets):
            for k, v in zip(node.value.keys, node.value.values):
                name = ast.literal_eval(k)
                toks = []
                for a in v.elts[1].elts:
                    t = ctypes_tok(a)
                    toks.append(CTYPES_ARG.get(t, t))
                out[name] = toks
    return out


def parse_defs(path):
    """{name: (ret_tok, [arg toks])} of top-level C definitions (column 0)."""
    src = strip_comments(open(path).read())
    out = {}
    for m in DEF_RE.finditer(src):
        name = m.group(2)
        if name in out:
            continue
        close = balanced(src, src.index("(", m.start(2)))
        out[name] = (canon_c_type(m.group(1)), [canon_c_type(a) for a in split_args(src[m.end():close])])
    return out

def parse_real():
    """Union of {name: (file, ret_tok, [arg toks])} over every C source under src/ (capi.cpp first)."""
    files = [os.path.join(REAL_DIR, "capi.cpp")]
    for root, _dirs, names in os.walk(REAL_DIR):
        for n in sorted(names):
            if n.endswith((".c", ".cpp")) and os.path.join(root, n) != files[0]:
                files.append(os.path.join(root, n))
    out = {}
    for f in files:
        for name, (ret, args) in parse_defs(f).items():
            if name not in out:
                out[name] = (os.path.relpath(f, REPO), ret, args)
    return out

def parse_mock(path):
    """{name: (gate, ret_tok, [arg toks])}; gate = tuple of active #ifdef conditions."""
    stripped = strip_comments(open(path).read())
    lines = stripped.splitlines()
    stack, gate_at = [], {}
    for i, line in enumerate(lines):
        s = line.strip()
        m = re.match(r"#\s*ifdef\s+(\w+)", s)
        if m:
            stack.append(m.group(1))
            continue
        m = re.match(r"#\s*ifndef\s+(\w+)", s)
        if m:
            stack.append("!" + m.group(1))
            continue
        if s.startswith("#endif"):
            if stack:
                stack.pop()
            continue
        gate_at[i] = tuple(stack)
    out = {}
    for m in DEF_RE.finditer(stripped):
        name = m.group(2)
        if name in out:
            continue
        close = balanced(stripped, stripped.index("(", m.start(2)))
        line_no = stripped.count("\n", 0, m.start())
        out[name] = (gate_at.get(line_no, ()), canon_c_type(m.group(1)),
                     [canon_c_type(a) for a in split_args(stripped[m.end():close])])
    return out


def types_match(a, b):
    if a == b:
        return True
    if a == "PTR" or b == "PTR":
        return a in POINTERISH and b in POINTERISH
    return False


def args_match(h, e):
    if len(h) != len(e):
        return False
    return all(types_match(x, y) for x, y in zip(h, e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="append", default=[], help="extra mock/sim file to check (repeatable)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    hdr = parse_header(HDR)
    sigs = parse_sigs(SIGS_PY)
    real = parse_real()
    mocks = {"tests/mock_engine.c": parse_mock(MOCK)}
    for extra in args.mock:
        mocks[os.path.relpath(extra, REPO) if extra.startswith(REPO) else os.path.basename(extra)] = parse_mock(extra)

    findings = []

    def add(cid, where, msg):
        findings.append({"id": cid, "where": where, "msg": msg})

    for name, (tier, hret, hargs) in sorted(hdr.items()):
        if name not in real:
            add("D1", "src/", f"{name} (TIER {tier}): in the header but not defined in any src/ C source")
        else:
            rel, rret, rargs = real[name]
            if rargs != hargs:
                add("D2", rel, f"{name}: args header {hargs} != real {rargs}")
            if rret != hret:
                add("D2", rel, f"{name}: return header {hret} != real {rret}")
        if name in sigs and not args_match(hargs, sigs[name]):
            add("D2", "engine.py", f"{name}: args header {hargs} != engine.py {sigs[name]}")
        for mfile, mdefs in mocks.items():
            if name in mdefs:
                gate, mret, margs = mdefs[name]
                g = f" (gate {'/'.join(gate)})" if gate else ""
                if margs != hargs:
                    add("D2", mfile, f"{name}{g}: args header {hargs} != mock {margs}")
                if mret != hret:
                    add("D2", mfile, f"{name}{g}: return header {hret} != mock {mret}")

    for mfile, mdefs in mocks.items():
        for name, (gate, _, _) in sorted(mdefs.items()):
            if name not in hdr:
                g = f" (gate {'/'.join(gate)})" if gate else ""
                add("D3", mfile, f"{name}{g}: exported by the mock but absent from the header")

    tree = ast.parse(open(SIGS_PY).read())
    required = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "REQUIRED" for t in node.targets):
            required = list(ast.literal_eval(node.value))
    for mfile, mdefs in mocks.items():
        if "mock_engine" not in mfile:
            continue
        for r in required:
            gate = mdefs.get(r, (None,))[0]
            if gate is None:
                add("D4", mfile, f"{r}: REQUIRED but missing from the mock entirely")
            elif gate:
                add("D4", mfile, f"{r}: REQUIRED but only behind {'/'.join(gate)} in the mock")

    for name in sorted(sigs):
        if name not in hdr:
            add("D5", "qe_capi.h", f"{name}: in engine.py SIGS but not documented in the header")

    info = sorted(set(real) - set(hdr) - set(sigs))

    if args.json:
        print(json.dumps({"findings": findings, "out_of_scope_real_exports": info}, indent=1))
    else:
        if findings:
            for f in findings:
                print(f"{f['id']}  {f['where']}: {f['msg']}")
            print(f"\n{len(findings)} drift finding(s)")
        else:
            print("in sync: header, engine.py, capi.cpp and the mocks agree")
        if info:
            print(f"(info: {len(info)} capi.cpp exports outside the documented scope, e.g. "
                  + ", ".join(info[:6]) + (" ..." if len(info) > 6 else ""))
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
