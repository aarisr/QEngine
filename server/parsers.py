"""The server's parsers and request-shape checks, moved out of app.py (W/steward/MIKADO.md leaf 1): the
GPT-2 byte-level detokenizer with logprobs, the reply parsers (Parser / DsmlParser), the tool-call
parsers and the OpenAI/Anthropic message conversion. app.py re-exports every name (facade)."""
import hashlib
import json
import os
import re
import time
from datetime import datetime

import jinja2
import jinja2.ext

import tool_choice
from content_markers import OUT_MARK, escape_out, mark, out_marks, unmark

class _GenerationTag(jinja2.ext.Extension):
    """HF's {% generation %} ... {% endgeneration %} (marks the assistant tokens for training masks): renders its body
    as is. [ink-srv-capi] Inkling 2's template uses it; the other templates never do."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)

# GPT-2 byte-level alphabet of the tokenizers we serve (ByteLevel decoder): token text -> the token's own bytes
_BYTES = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_BYTE_OF = {chr(b): b for b in _BYTES}
_BYTE_OF.update({chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in _BYTES)})

class LpText(str):
    """Reply text that carries the logprobs entries (attribute lp) of its tokens to the HTTP side."""

def token_bytes(tok, t):
    """The UTF-8 bytes of one token (a token may hold part of a character)."""
    s = tok.id_to_token(int(t)) or ""
    return bytes(_BYTE_OF[c] for c in s) if all(c in _BYTE_OF for c in s) else s.encode()

def logprob_entry(tok, logits, t, top):
    """OpenAI logprobs entry of token t: raw logits of the target model through log-softmax over the whole vocabulary,
    before temperature, top-p / top-k / min-p and penalties. -9999.0 (OpenAI's value): a token the head does not reach."""
    import numpy as np
    x = logits.astype(np.float64)
    bad = ~np.isfinite(x)
    if bad.any():  # (the 27B has no guard on the head's input) never NaN in the JSON: those tokens count as unreachable
        print(f"WARNING logprobs: {int(bad.sum())} non-finite logits at token {t}", flush=True)
        x[bad] = -np.inf
    m = x.max()
    lp = x - (m + np.log(np.exp(x - m).sum())) if np.isfinite(m) else np.full_like(x, -np.inf)

    def one(i):
        b = token_bytes(tok, i)
        return {"token": b.decode("utf-8", "replace"), "logprob": max(float(lp[i]), -9999.0), "bytes": list(b)}

    tops = []
    if top > 0:
        ids = np.argpartition(-x, top - 1)[:top]
        tops = [one(i) for i in ids[np.argsort(-x[ids], kind="stable")]]
    return dict(one(t), top_logprobs=tops)

def logprob_params(body):
    """(logprobs, top_logprobs) of a chat request: None without logprobs, else the alternatives per token; a string:
    what is wrong with the fields."""
    lp, top = body.get("logprobs"), body.get("top_logprobs")
    if lp is not None and not isinstance(lp, bool):
        return "logprobs must be a boolean"
    if top is not None:
        if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 20:
            return f"top_logprobs must be an integer between 0 and 20, got {top!r}"
        if top and not lp:
            return "top_logprobs requires logprobs to be true"
    return (top or 0) if lp else None

class Detok:
    """Incremental detokenization that never emits half of a multi-byte character. marks: {token id:
    text} for the reply parser's tags (server/content_markers.py): those tokens come out with their `<`
    replaced by OUT_MARK (same length), so a tag written as plain text is never taken for the token
    (default: the tokenizer's tag tokens; {} = plain decode)."""

    def __init__(self, tok, marks=None):
        self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0
        self.marks = out_marks(tok) if marks is None else marks

    def _dec(self, ids):
        mk = self.marks
        if not mk:  # (marks off: still escaped, parse_tool_calls keys on OUT_MARK, review L10)
            return escape_out(self.tok.decode(ids, skip_special_tokens=False))
        if not any(t in mk for t in ids):  # (a U+FDD1 the model wrote: escaped, only the tag tokens are marked, L5)
            return escape_out(self.tok.decode(ids, skip_special_tokens=False))
        out, run = [], []
        for t in ids:
            if t in mk:
                if run:
                    out.append(escape_out(self.tok.decode(run, skip_special_tokens=False)))
                    run = []
                out.append(mk[t])
            else:
                run.append(t)
        if run:
            out.append(escape_out(self.tok.decode(run, skip_special_tokens=False)))
        return "".join(out)

    def push(self, ids):
        self.ids += ids
        prev = self._dec(self.ids[self.prefix:self.read])
        cur = self._dec(self.ids[self.prefix:])
        if cur.endswith("�"):
            return ""
        out = cur[len(prev):]
        self.prefix, self.read = max(0, len(self.ids) - 6), len(self.ids)
        return out

    def flush(self):
        """The end of the reply: what push still holds back for a character that will not complete now, without that
        partial character (a step can end anywhere, so complete text may sit in front of it)."""
        prev = self._dec(self.ids[self.prefix:self.read])
        cur = self._dec(self.ids[self.prefix:]).rstrip("�")
        self.prefix, self.read = max(0, len(self.ids) - 6), len(self.ids)
        return cur[len(prev):]

class Parser:
    """Splits generated text into reasoning / content / tool calls, holding back partial tags. The tags
    are the real tokens (marked by Detok, see server/content_markers.py); the same strings written as
    plain text are text. tool_text keeps the marks (parse_tool_calls reads them)."""

    THINK, END_THINK, CALL = mark("<think>"), mark("</think>"), mark("<tool_call>")
    TAGS = (THINK, END_THINK, CALL)
    END_CALL = mark("</tool_call>")
    CALL_BODY = "\n<function="  # what follows the tag in a call (the template's form, what parse_tool_calls needs)

    def __init__(self, thinking):
        self.mode = "reasoning" if thinking else "content"
        self.buf = ""
        self.tool_text = ""
        self.lead = False  # right after </think>: newlines before the answer are dropped, also in later chunks
        # no content text yet (the reply's start or right after a </think>): only here a real <think> opens reasoning.
        # Once the answer has begun it is text, as a stray </think> is. Kept as state, because a step can end anywhere
        # in the tokens (draft counts follow measured step times): whitespace waits here until the next thing is known.
        self.fresh = True
        self.promoted = False  # the reply's last calls, inside an open block, went to tool_text

    HOLD = 12  # longest tag

    def _hold(self, s):
        # length of the longest suffix of s that is a prefix of a tag we may still see
        for n in range(min(len(s), self.HOLD), 0, -1):
            if any(t.startswith(s[-n:]) for t in self.TAGS):
                return n
        return 0

    def feed(self, text, final=False, promote=False):
        """Returns list of (kind, text) with kind in reasoning/content. promote (with final): Job.call_in_block said yes."""
        out = []
        self.buf += text
        while True:
            if self.mode == "tool":
                self.tool_text += self.buf
                self.buf = ""
                break
            if self.lead and self.mode == "content":
                self.buf = self.buf.lstrip("\n")
                if not self.buf:
                    break
                self.lead = False
            if self.mode == "content" and self.fresh:
                b = self.buf.lstrip()
                if b.startswith(self.THINK):  # model re-opened a think block
                    self.buf = b[len(self.THINK):]
                    self.mode = "reasoning"
                    continue
                if not final and self.THINK.startswith(b):  # whitespace or part of the tag so far: undecided
                    break
                self.fresh = False
            tag = self.END_THINK if self.mode == "reasoning" else self.CALL
            i = self.buf.find(tag)
            if self.mode == "reasoning" and i < 0 and self.CALL in self.buf:
                # a real <tool_call> inside an open block. Not followed by the call's form it is reasoning text at once.
                # A call waits for what follows: calls that end a reply the model ended itself are its calls (`promote`:
                # Job.call_in_block; the template writes them after the block, but an agent harness would see a stop and no
                # call). More reasoning, a later </think> or any other end means quoted: reasoning text, as before.
                j = self.buf.find(self.CALL)
                if j:
                    out.append((self.mode, self.buf[:j]))
                    self.buf = self.buf[j:]
                p = 0  # end of the complete calls so far
                tag_text = False
                while True:
                    b = self.buf[p:].lstrip()
                    q = len(self.buf) - len(b)
                    if not b.startswith(self.CALL):
                        break
                    r = b[len(self.CALL):]
                    if not r.startswith(self.CALL_BODY):
                        if self.CALL_BODY.startswith(r):
                            b = None  # the form can still come
                        else:
                            tag_text = True
                        break
                    e = self.buf.find(self.END_CALL, q)
                    if e < 0:
                        b = None  # a call in progress
                        break
                    p = e + len(self.END_CALL)
                if tag_text:
                    out.append((self.mode, self.buf[:q + len(self.CALL)]))
                    self.buf = self.buf[q + len(self.CALL):]
                    continue
                if not final:
                    if b is None or self.CALL.startswith(b) or self.END_THINK.startswith(b):
                        break  # undecided (whitespace or part of a tag counts as "startswith")
                    out.append((self.mode, self.buf[:q]))  # other text follows: those calls were quoted
                    self.buf = self.buf[q:]
                    continue
                if promote and p and b == "":
                    self.promoted = True
                    self.mode, self.tool_text, self.buf = "tool", self.buf, ""
                    continue
            if i >= 0:
                if i:
                    out.append((self.mode, self.buf[:i]))
                if self.mode == "reasoning":
                    self.mode = "content"
                    self.buf = self.buf[i + len(tag):].lstrip("\n")
                    self.lead = True
                else:
                    self.mode = "tool"
                    self.tool_text = self.buf[i:]
                    self.buf = ""
                continue
            keep = 0 if final else self._hold(self.buf)
            emit = self.buf[: len(self.buf) - keep]
            if emit:
                out.append((self.mode, emit))
            self.buf = self.buf[len(self.buf) - keep:]
            break
        return [(k, unmark(t)) for k, t in out if t]

class DsmlParser(Parser):
    """[shared-srv] DSV4 (DeepSeek-V4.1): reasoning ends at the real </think> token, a tool-call block starts with the
    text "\n\n<｜DSML｜ calls>" (as dsv4_app's Stream / dsv4_chat.parse_completion)."""
    CALL = "<｜DSML｜ calls>"  # (the blank line before it stays in the content: Parser's lead strip may eat it)
    TAGS = (Parser.THINK, Parser.END_THINK, CALL)
    END_CALL = "</｜DSML｜ calls>"
    CALL_BODY = "\n<｜DSML｜ invoke"
    HOLD = len(CALL)
    LEAD = "\n\n"  # the blank line the format puts before a block: held back, dropped when the block follows (review M3)

    def _hold(self, s):
        n = super()._hold(s)  # a partial tag at the end, and the newlines right before it (or at the very end)
        if self.mode == "content":
            head = s[:len(s) - n]
            n += min(len(head) - len(head.rstrip("\n")), len(self.LEAD))
        return n

    def feed(self, text, final=False, promote=False):
        self.buf += text
        if self.mode == "content" and self.LEAD + self.CALL in self.buf:
            self.buf = self.buf.replace(self.LEAD + self.CALL, self.CALL, 1)
        return super().feed("", final, promote)

PARSER = Parser  # the reply parser of the model's format (resolve_model_args)

GENERIC = re.compile(r"^(you are claude code, anthropic's official cli|you are a claude agent, built on|"
                     r"x-anthropic-billing-header)", re.I)
ROLE = re.compile(r"^\s*you are (?:an? |the )?\*{0,2}([A-Za-z0-9][\w.\-]*(?: [\w.\-]+){0,3}?)\*{0,2}"
                  r"(?=[,.:;!\n]| -| —| the | an? )", re.I)

def agent_label(sys_txt, messages):
    """Short name of the agent behind a request (monitoring): the main Claude Code agent, a
    subagent named in its task ("You are **lumen-pm**, ..."), or the first specific line of the
    system prompt (background tasks such as session titles)."""
    lines = [l.strip() for l in sys_txt.splitlines() if l.strip()]
    specific = [l for l in lines if not GENERIC.match(l)]
    if any(GENERIC.match(l) and "official CLI" in l for l in lines) and any(
            "interactive agent" in l or "software engineering tasks" in l for l in specific[:3]):
        return "main agent"
    first_user = next((m.get("content") for m in messages if m.get("role") == "user"), "")
    if isinstance(first_user, list):
        first_user = " ".join(p.get("text", "") for p in first_user if isinstance(p, dict))
    m = ROLE.match(first_user or "")
    if m and len(m.group(1)) <= 40 and m.group(1).lower() not in ("claude", "a helpful assistant"):
        return m.group(1)
    for l in specific:
        l = re.sub(r"^you are (an? |the )?", "", l, flags=re.I).rstrip(".")
        if l:
            return l[:40] + ("…" if len(l) > 40 else "")
    task = " ".join((first_user or "").split())
    if lines and task:  # a subagent without a name: the start of its task
        return task[:36] + ("…" if len(task) > 36 else "")
    return "chat" if not lines else "agent"

# (not env_str: an empty or blank QE_DIAG_LOG turns the file off, it does not mean unset)
DIAG_PATH = os.path.expanduser(os.environ.get("QE_DIAG_LOG", "~/.local/state/qengine/diag.log").strip())
DIAG_PATH = os.path.abspath(DIAG_PATH) if DIAG_PATH else ""  # [kb-server] a bare file name: in the working directory (was never written)

def diag(kind, msg):
    """Anomalies worth a look (QE_DIAG_LOG, default ~/.local/state/qengine/diag.log; "" = off):
    own reply re-prefilled, reply sent back different from what was generated, tool calls
    without their required arguments. Also printed to the server log."""
    line = f"{datetime.now().isoformat(timespec='seconds')} {kind} {msg}"
    print("diag: " + line, flush=True)
    if DIAG_PATH:
        try:
            os.makedirs(os.path.dirname(DIAG_PATH), exist_ok=True)
            with open(DIAG_PATH, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

def diag_dump(kind, text):
    """Full text of an anomaly next to the diagnostics log; returns its path."""
    if not DIAG_PATH:
        return ""
    d = os.path.join(os.path.dirname(DIAG_PATH), "raw")
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}-{kind}.txt")
        with open(path, "w") as f:
            f.write(text)
        return path
    except OSError:
        return ""

def lcp_len(a, b):
    """Length of the common prefix of two token lists (binary search on C-speed slice compares)."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        m = (lo + hi + 1) // 2
        if a[:m] == b[:m]:
            lo = m
        else:
            hi = m - 1
    return lo

_TOOL_HEAD = {"type": 0, "function": 1, "name": 2, "description": 3, "parameters": 4}

def _canon_json(x, head=False):
    """x with every mapping's keys sorted (head: the stock tool keys first, in the order clients send them)."""
    if isinstance(x, dict):
        keys = sorted(x, key=(lambda k: (_TOOL_HEAD.get(k, 9), str(k))) if head else str)
        return {k: _canon_json(x[k], head and k == "function") for k in keys}
    if isinstance(x, list):
        return [_canon_json(v) for v in x]
    return x

def canonical_tools(tools):
    """The tools in a canonical form, so an equal tool set renders a byte-identical prompt whatever order the client
    sends it in (clients such as omp re-inject MCP tools between turns; the tools block sits at the very start of the
    prompt, so a reordering used to invalidate the whole prompt cache): sorted by function name (stable: equal names
    keep their order), every key of each tool's JSON sorted (the head keys type / function / name / description /
    parameters keep the stock order). Tool-call parsing looks tools up by name, so it does not depend on the order."""
    if not tools or not isinstance(tools, list):
        return tools

    def name(t):
        f = t.get("function", t) if isinstance(t, dict) else None
        n = f.get("name") if isinstance(f, dict) else None
        return n if isinstance(n, str) else ""

    return [_canon_json(t, head=True) for t in sorted(tools, key=name)]

TOOL_FORMAT = "qwen"  # set from the model profile at startup ("glm": <arg_key> / <arg_value> pairs)

def parse_tool_calls_glm(text, tools):
    """GLM-5.3: <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>"""
    schemas = {}
    for t in tools or []:
        f = t.get("function", t)
        props = (f.get("parameters") or {}).get("properties")
        schemas[f.get("name")] = props if isinstance(props, dict) and props else None
    calls = []
    if OUT_MARK in text:  # from Parser (master 99bce1ac): only the real <tool_call> / </tool_call> tokens delimit a call
        blocks = [unmark(b) for b in re.findall(re.escape(mark("<tool_call>")) + "(.*?)(?:" +
                                                re.escape(mark("</tool_call>")) + "|$)", text, re.S)]
    else:
        blocks = re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S)
    for block in blocks:
        name = block.split("<arg_key>", 1)[0].strip()
        # round 17: a name is one identifier (OpenAI's [A-Za-z0-9_-], plus . and :); prose after <tool_call> (the model
        # answering inside the tag) is no call, so tool_calls_or_text returns it as text
        if not re.fullmatch(r"[A-Za-z0-9_.:\-]{1,128}", name):
            continue
        props = schemas.get(name)
        args = {}
        for key, val in re.findall(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)(?:</arg_value>|$)", block, re.S):
            key = key.strip()
            ptype = ((props or {}).get(key) or {}).get("type")
            if ptype != "string":
                try:
                    val = json.loads(val)
                except Exception:
                    pass
            args[key] = val
        calls.append({"name": name, "arguments": args})
    return calls

def tool_calls_or_text(parser, tools, tchoice, no_calls):
    """The calls of a reply's tool text that tool_choice allows, and that tool text as plain content when no call is
    left (nothing parses, tool_choice filters the calls out, or tool_choice is none; raw, marks removed; "" otherwise). A model-emitted <tool_call> whose body is not a
    call (prose, broken markup) then reaches the client as text instead of an empty reply, as vLLM's tool parsers
    return the model output as content when the parse fails."""
    if not parser.tool_text:
        return [], ""
    parsed = [] if no_calls else parse_tool_calls(parser.tool_text, tools)
    calls = tool_choice.filter_calls(tchoice, parsed) if not no_calls else []
    # review r17 L10: calls that parse but tool_choice filters out also leave the reply empty otherwise
    if calls:
        return calls, ""
    if TOOL_FORMAT == "inkling":  # never the control tokens of a call body that did not parse as text (rel160)
        import inkling
        return calls, inkling.plain(parser.tool_text)
    return calls, unmark(parser.tool_text)

def parse_tool_calls_dsml(text, tools):
    """[shared-srv] DSV4: "\n\n<｜DSML｜ calls>" blocks (dsv4_chat.parse_completion); arguments as a dict"""
    import dsv4_chat
    calls = []
    t = unmark(text)
    t = t if t.startswith("\n\n") else "\n\n" + t.lstrip()  # (the parser's tool text starts at the block's tag)
    for c in dsv4_chat.parse_calls(t):  # per parameter: a value that is not JSON stays its raw string (review M4)
        args = {}
        for k, v, is_s in c["params"]:
            if is_s:
                args[k] = v
                continue
            try:
                args[k] = json.loads(v)
            except ValueError:
                diag("TOOL_ARG_RAW", f"{c['name']}.{k}: not JSON, kept as text ({v[:120]!r})")
                args[k] = v
        calls.append({"name": c["name"], "arguments": args})
    return calls

def parse_tool_calls(text, tools):
    if TOOL_FORMAT == "glm":
        return parse_tool_calls_glm(text, tools)
    if TOOL_FORMAT == "dsml":
        return parse_tool_calls_dsml(text, tools)
    if TOOL_FORMAT == "harmony":  # [srv-gptoss]
        import harmony
        return harmony.parse_calls(text, tools)
    if TOOL_FORMAT == "inkling":  # [ink-srv-capi] <|content_invoke_tool_json|>{"name", "args"}<|end_message|>
        import inkling
        return inkling.parse_calls(text, tools)
    schemas = {}  # name -> properties of its parameter schema (None: the schema lists none)
    for t in tools or []:
        f = t.get("function", t)
        props = (f.get("parameters") or {}).get("properties")
        schemas[f.get("name")] = props if isinstance(props, dict) and props else None
    calls = []
    if OUT_MARK in text:  # from Parser: only the real <tool_call> / </tool_call> tokens delimit a call
        blocks = [unmark(b) for b in re.findall(re.escape(mark("<tool_call>")) + "(.*?)(?:" +
                                                re.escape(mark("</tool_call>")) + "|$)", text, re.S)]
    else:
        blocks = [unmark(b) for b in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S)]  # (L5 escapes)
    for block in blocks:
        m = re.search(r"<function=([^>\n]+)>(.*)", block, re.S)
        if not m:
            continue
        # the body ends at the LAST </function> and a value at a </parameter> followed by the next parameter or the
        # end of the body: a value that quotes </parameter> / </function> (a file with a chat template or this
        # server's source) is not cut there (review L6)
        name, body = m.group(1).strip(), m.group(2)
        k = body.rfind("</function>")
        body = body[:k] if k >= 0 else body
        props = schemas.get(name)
        args = {}
        ms = list(re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>(?=\s*(?:<parameter=|$))", body, re.S))
        found = [(pm.group(1).strip(), pm.group(2)) for pm in ms]
        end = ms[-1].end() if ms else 0
        # the last parameter left open (the model went straight to </function>): its value runs
        # to the end of the function body, as in Qwen's own tool parser -- but only for a parameter
        # the tool declares and that is not set yet (an unknown open one, e.g. a stray `section`
        # after a complete Write, would make the client reject the whole call; drop it instead)
        tail = re.search(r"<parameter=([^>\n]+)>\n?(.*)", body[end:], re.S)
        if tail and "</parameter>" not in tail.group(2):
            key, val = tail.group(1).strip(), tail.group(2)
            if (props is None or key in props) and key not in (k for k, _ in found):
                found.append((key, val.rstrip("\n")))
                diag("TOOL_PARAM_UNCLOSED", f"{name}.{key} ({len(val)} chars)")
            else:
                diag("TOOL_PARAM_DROPPED", f"{name}.{key} unclosed, "
                     f"{'duplicate' if props is None or key in props else 'not in schema'} ({len(val)} chars)")
        for key, val in found:
            if props is not None and key not in props:  # the client rejects unknown parameters
                diag("TOOL_PARAM_DROPPED", f"{name}.{key} not in schema ({len(val)} chars)")
                continue
            ptype = ((props or {}).get(key) or {}).get("type")
            if ptype != "string":
                try:
                    val = json.loads(val)
                except Exception:
                    pass
            args[key] = val
        calls.append({"name": name, "arguments": args})
        params = next((t.get("function", t).get("parameters") or {} for t in tools or []
                       if t.get("function", t).get("name") == name), None)
        if params is None:
            diag("TOOL_UNKNOWN", f"{name!r}: {block[:300]!r}")
        else:
            miss = [r for r in params.get("required", []) if r not in args]
            if miss:
                raw = diag_dump('tool', unmark(text))   # "" with the diag file off: no empty "(raw: )"
                diag("TOOL_ARGS_MISSING", f"{name} missing {miss}: {block[:300]!r}" + (f" (raw: {raw})" if raw else ""))
    return calls

WS = re.compile(r"\s+")

# generated ids of recent assistant turns (Generator.remember_turn): 8M tokens = 32 MB
GEN_TURNS_TOKENS = int(os.environ.get("QE_GEN_TURNS_TOKENS", 8_000_000))

def turn_key(text):
    return hashlib.blake2b(WS.sub("", text).encode(), digest_size=16).digest()

class Ids(list):
    """Prompt token ids plus the end of the system part (see Generator.encode) and, for prompts
    with images, mm = (image embeddings, M-RoPE positions, position shift) for the engine."""
    hint = 0
    mm = None
    label = ""
    img = (0, 0)
    agent = None  # agents.Info: main-thread detection of the request (prio, tracker feedback)

class InputError(ValueError):
    """A request input the server cannot use (unreadable image, unsupported content part): HTTP 400."""

UNSUPPORTED_PARTS = {"video_url": "video", "video": "video", "input_video": "video", "input_audio": "audio",
                     "audio_url": "audio", "audio": "audio"}
# documents / files (e.g. a PDF an agent read): a text note instead of an error, so that a conversation that
# carries one in its history goes on
OMITTED_PARTS = {"file", "document", "input_file"}
OMITTED_NOTE = "[document omitted: this server reads only text and images]"

def image_part(p):
    """OpenAI / Anthropic image content part -> {"type": "image", "_src": url or base64} or None."""
    if not isinstance(p, dict):
        return None
    t = p.get("type")
    if t == "image_url":
        u = p.get("image_url")
        return {"type": "image", "_src": u.get("url") if isinstance(u, dict) else u}
    if t == "image":
        s = p.get("source")
        if isinstance(s, dict):  # Anthropic
            return {"type": "image", "_src": s.get("data") if s.get("type") == "base64" else s.get("url")}
        if isinstance(p.get("image"), str):
            return {"type": "image", "_src": p["image"]}
    return None

def content_parts(parts):
    """Content list -> plain string if it has no images, else [text / image parts]."""
    out = []
    for p in parts or []:
        if isinstance(p, dict) and p.get("type") in UNSUPPORTED_PARTS:
            raise InputError(f"{UNSUPPORTED_PARTS[p['type']]} input is not supported (content part type {p['type']!r}); "
                             "only text and images")
        if isinstance(p, dict) and p.get("type") in OMITTED_PARTS:
            out.append({"type": "text", "text": OMITTED_NOTE})
            continue
        im = image_part(p)
        if im and im["_src"]:
            out.append(im)
        elif isinstance(p, dict) and p.get("type") == "text":
            out.append({"type": "text", "text": p.get("text", "")})
    if not any(p["type"] == "image" for p in out):
        return "".join(p["text"] for p in out)
    return out

def _parts_error(where, c, anthropic):
    """The error of a content value (None: fine): a string, or a list of parts whose text fields are strings
    (Anthropic: every block an object; OpenAI also takes null, and skips list items that are no object, as before)."""
    if c is None and not anthropic:
        return None
    if isinstance(c, str):
        return None
    if not isinstance(c, list):
        return f"{where} must be a string or a list of content {'blocks' if anthropic else 'parts'}"
    for k, b in enumerate(c):
        if not isinstance(b, dict):
            if anthropic:
                return f"{where}[{k}] must be an object"
            continue  # (OpenAI parts that are no object are skipped, as before)
        f = {"text": "text", "thinking": "thinking"}.get(b.get("type"))  # (other parts: their text is not read)
        if f and f in b and not isinstance(b[f], str):
            return f"{where}[{k}].{f} must be a string"
        if b.get("type") == "tool_use" and b.get("input") and not isinstance(b["input"], dict):  # (falsy: {} as before)
            return f"{where}[{k}].input must be an object"
        if b.get("type") == "tool_use" and b.get("name") is not None and not isinstance(b["name"], str):
            return f"{where}[{k}].name must be a string"
        if b.get("type") == "tool_result" and b.get("content") is not None:
            e = _parts_error(f"{where}[{k}].content", b["content"], False)
            if e:
                return e
    return None

def request_shape_error(body, anthropic=False):
    """(param, message) for a request whose fields have the wrong JSON types (HTTP 400 invalid_request_error instead of
    an exception in the message conversion or the template: a 500), None: fine. Checks only what the conversion reads;
    values that worked before still do (review PR-500)."""
    if not isinstance(body, dict):
        return None, "the request body must be a JSON object"
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return "messages", "messages is required and must be a list of messages"
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            return "messages", f"messages[{i}] must be an object"
        if not isinstance(m.get("role"), str):
            return "messages", f"messages[{i}].role must be a string"
        if anthropic or "content" in m:
            e = _parts_error(f"messages[{i}].content", m.get("content"), anthropic)
            if e:
                return "messages", e
        tc = m.get("tool_calls")
        if not anthropic and tc is not None:
            if not isinstance(tc, list):
                return "messages", f"messages[{i}].tool_calls must be a list"
            for k, c in enumerate(tc):
                f = c.get("function", {}) if isinstance(c, dict) else None
                if not isinstance(f, dict):
                    return "messages", f"messages[{i}].tool_calls[{k}] must be an object with a function object"
                if f.get("name") is not None and not isinstance(f["name"], str):
                    return "messages", f"messages[{i}].tool_calls[{k}].function.name must be a string"
                if f.get("arguments") is not None and not isinstance(f["arguments"], (str, dict)):
                    return "messages", f"messages[{i}].tool_calls[{k}].function.arguments must be a string or an object"
    tools = body.get("tools")
    if tools is not None and not (isinstance(tools, list) and all(isinstance(t, dict) for t in tools)):
        return "tools", "tools must be a list of objects"
    ck = body.get("chat_template_kwargs")
    if ck is not None and not isinstance(ck, dict):
        return "chat_template_kwargs", "chat_template_kwargs must be an object"
    clash = sorted(set(ck or ()) & {"messages", "tools", "add_generation_prompt"})
    if clash:  # (the server sets these template variables itself)
        return "chat_template_kwargs", f"chat_template_kwargs may not set {', '.join(clash)}"
    if anthropic:
        sy = body.get("system")
        if sy is not None and not isinstance(sy, str):
            e = _parts_error("system", sy, True)
            if e:
                return "system", e
    return None

def openai_messages(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c.get("function", {}))
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"] or "{}")
                    except Exception:
                        pass
                calls.append({**c, "function": f})
            m["tool_calls"] = calls
        if isinstance(m.get("content"), list):  # text and image parts
            m["content"] = content_parts(m["content"])
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out

class ReasoningMemory:
    """Claude Code sends our thinking back empty (display: omitted). Re-inserting the reasoning we
    generated makes the rendered history identical to what the engine processed, so the live
    state is reused instead of rolling back to the previous prompt's snapshot. Replies with tool
    calls are keyed by their unique tool id; others by the message they answered plus their full
    text, so a short or empty reply never picks up another conversation's reasoning."""

    def __init__(self, cap=512):
        self.d, self.cap = {}, cap

    @staticmethod
    def key(prev, text, tool_ids):
        if tool_ids:
            return tool_ids[0]
        c = (prev or {}).get("content")
        if isinstance(c, list):
            c = [p.get("text", p.get("type")) for p in c]
        ctx = json.dumps([(prev or {}).get("role"), (prev or {}).get("tool_call_id"), c], ensure_ascii=False)
        return "t:" + hashlib.sha1((ctx + "\0" + (text or "").strip()).encode()).hexdigest()

    def put(self, prev, text, tool_ids, reasoning):
        if not (reasoning or "").strip():
            return
        if len(self.d) >= self.cap:
            self.d.pop(next(iter(self.d)))
        self.d[self.key(prev, text, tool_ids)] = reasoning

    def get(self, prev, text, tool_ids):
        return self.d.get(self.key(prev, text, tool_ids))

REASONING = ReasoningMemory()
BILLING_RE = re.compile(r"^x-anthropic-billing-header:.*$\n?", re.M)

def anthropic_to_messages(body):
    msgs = []
    sys = body.get("system")
    if isinstance(sys, list):
        sys = "\n".join(b.get("text", "") for b in sys if b.get("type") == "text")
    # Claude Code without CLAUDE_CODE_ATTRIBUTION_HEADER=0 prepends a per-request hash line,
    # which would invalidate the prompt cache from the very first token
    sys = BILLING_RE.sub("", sys or "")
    if sys:
        msgs.append({"role": "system", "content": sys})

    def text_of(c):
        if isinstance(c, str):
            return c
        return "".join(b.get("text", "") for b in c or [] if b.get("type") == "text")

    for m in body.get("messages", []):
        role, content = m["role"], m.get("content")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        if role == "system":  # mid-conversation system messages (same rendering in any form)
            msgs.append({"role": "system", "content": text_of(content)})
            continue
        if role == "user":
            texts = []
            for b in content:
                if b.get("type") == "tool_result":
                    c = b.get("content")
                    res = content_parts(c) if isinstance(c, list) else (c or "")
                    if b.get("is_error"):
                        res = "Error: " + res if isinstance(res, str) else [{"type": "text", "text": "Error: "}] + res
                    msgs.append({"role": "tool", "content": res, "tool_call_id": b.get("tool_use_id")})
                elif b.get("type") == "text":
                    texts.append({"type": "text", "text": b.get("text", "")})
                elif image_part(b):
                    texts.append(image_part(b))
                elif b.get("type") in OMITTED_PARTS:
                    texts.append({"type": "text", "text": OMITTED_NOTE})
                elif b.get("type") in UNSUPPORTED_PARTS:
                    raise InputError(f"{UNSUPPORTED_PARTS[b['type']]} input is not supported (content block type "
                                     f"{b['type']!r}); only text and images")
            if texts:
                if any(t["type"] == "image" for t in texts):  # text blocks joined by newlines
                    parts = []
                    for t in texts:
                        if t["type"] == "text" and parts and parts[-1]["type"] == "text":
                            parts[-1] = {"type": "text", "text": parts[-1]["text"] + "\n" + t["text"]}
                        else:
                            parts.append(t)
                    msgs.append({"role": "user", "content": parts})
                else:
                    msgs.append({"role": "user", "content": "\n".join(t["text"] for t in texts)})
        else:
            a = {"role": "assistant", "content": "", "reasoning_content": ""}
            calls = []
            for b in content:
                t = b.get("type")
                if t == "text":
                    a["content"] += b.get("text", "")
                elif t == "thinking":
                    a["reasoning_content"] += b.get("thinking", "")
                elif t == "tool_use":
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
            if calls:
                a["tool_calls"] = calls
            if not a["reasoning_content"].strip():
                r = REASONING.get(msgs[-1] if msgs else None, a["content"], [c["id"] for c in calls])
                if r:
                    a["reasoning_content"] = r
            msgs.append(a)
    return msgs

def anthropic_tools(tools):
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                               "parameters": t.get("input_schema", {})}}
            for t in tools or [] if "name" in t]


_pc = time.perf_counter  # moved from app.py (W/steward/MIKADO.md leaf 2): the perf-counter the scheduler times with
