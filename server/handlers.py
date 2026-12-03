"""The server's request handlers, moved out of app.py (W/steward/MIKADO.md leaf 3): the HTTP handlers
(watch_disconnect, stream_bridge, complete, the SSE keep-alive helpers) and the request mapping (bad_param,
context_line, reply_thinking, the effort constants, guard_budget, template_kwargs, reasoning_excluded,
structured, tool_choice_of) plus the FastAPI factory build_app. app.py re-exports every name (facade)."""
from __future__ import annotations
import os
import asyncio
import json
import threading
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from qe_env import env_float, env_str
import engine_stats
from cache_admin import register_cache_admin_routes
from engine import SequenceFault, StartRefused
from steering import resolve_steering
from grammar import GrammarError, schema_of
import tool_choice
from think_budget import BudgetError, budget_source, request_budget
from parsers import (DsmlParser, InputError, LpText, PARSER, REASONING, TOOL_FORMAT, _pc,
                     anthropic_to_messages, anthropic_tools, diag_dump, logprob_params, openai_messages,
                     request_shape_error, tool_calls_or_text, unmark)
from scheduler import (SESSION_HASH, Cancel, Cancelled, STEP_PROF, flush_deadline_of, request_class_of)

REQ_PROF = env_str("QE_REQ_PROF", "0") != "0"  # [ink-srv-gap] per streamed request: server-side stamps (chat handler)

# streamed replies: an SSE keep-alive after this many seconds without an event (a reply queued, parked or waiting for its
# turn: GLM / DSV4 time slicing can hold one for 30-40 s), so proxies and clients with read timeouts keep the stream;
# OpenAI streams get the comment ": keep-alive", Anthropic streams a ping event (0 = off)
SSE_KEEPALIVE_S = env_float("QE_SSE_KEEPALIVE", 10.0)
KEEPALIVE = object()  # stream_bridge item: nothing new for SSE_KEEPALIVE_S seconds


def keepalive_due(last):
    """review M1: a keep-alive is due when nothing was written for SSE_KEEPALIVE_S (items that the parser holds back,
    a tool call or hidden reasoning, write nothing); last: [monotonic time of the last write], kept by stamped()"""
    return SSE_KEEPALIVE_S > 0 and time.monotonic() - last[0] >= SSE_KEEPALIVE_S


async def stamped(it, last):
    """the SSE generator's writes, each stamping last[0] (keepalive_due)"""
    async for x in it:
        last[0] = time.monotonic()
        yield x


def bad_param(body, stop_key, keys):
    """(field, message) of a request field that would fail on the scheduler thread, where an error can end other clients'
    replies too (Job.feed: all active jobs) or leave a started prefill behind (Job.begin_start). None: all fine. The
    conversions are the ones the engine call makes, so what worked before still does."""
    stop = body.get(stop_key)
    if stop is not None and not isinstance(stop, str) and not (isinstance(stop, list) and all(isinstance(s, str) for s in stop)):
        return stop_key, f"{stop_key} must be a string or a list of strings"
    conv = {"temperature": None, "max_tokens": None, "max_completion_tokens": None,
            "top_p": float, "min_p": float, "presence_penalty": float, "frequency_penalty": float, "top_k": int, "seed": int}
    for k in keys:
        v = body.get(k)
        if v is None:
            continue
        if k == "temperature" or k.startswith("max_"):
            if isinstance(v, int) or (k == "temperature" and isinstance(v, float)):
                continue
            return k, f"{k} must be {'a number' if k == 'temperature' else 'an integer'}"
        try:
            conv[k](v)
        except (TypeError, ValueError, OverflowError):
            return k, f"{k} must be a number"
    return None


def context_line(asked, e):
    """The start-up line of the context: requested (--max-ctx), the KV pool and the context served per conversation
    (/v1/models max_model_len, /props n_ctx, the request length check). The served one is never above the pool: a
    smaller pool lowers it, the server starts anyway (club-3090 #1966)."""
    ln = f"context: requested {asked} tokens, KV pool {e.pool_tokens} tokens, served {e.max_t} tokens per conversation"
    if e.max_t >= asked:
        return ln
    if getattr(e, "max_t_engine", e.max_t) > e.max_t:
        why = "the engine reported more than its KV pool"
    else:
        why = "by the engine (KV pool, GPU memory or the YaRN factor; see its start-up lines)"
    return f"{ln} (lowered: {why}; longer requests get 400 context_length_exceeded)"


def reply_thinking(gen, ids, kw):
    """The reply starts in reasoning: what the template really rendered (`enable_thinking` null or 0 still opens <think>,
    the template's test is `is false`), as ThinkControl decides it. Without the tag tokens: the request's setting."""
    ti = getattr(gen, "think_ids", None)
    if ti is not None and ti.ok:
        return ti.open_at_end(ids, gen.im_start)
    return kw.get("enable_thinking", True)


async def watch_disconnect(req, cancel):
    """[srv-disconnect] Waits for the client's http.disconnect on the request's receive channel (the body was read
    before): a client that leaves while its request is queued or its prompt is prefilled (nothing is written then, so
    a write never fails) cancels it at the scheduler's next safe point. Non-streamed replies write nothing until the
    end: without this they ran to completion for nobody."""
    try:
        while not cancel():
            msg = await req.receive()
            if msg.get("type") == "http.disconnect":
                cancel.set("client")
                return
            await asyncio.sleep(0.05)  # (another message: a server that repeats empty bodies must not spin)
    except asyncio.CancelledError:
        raise
    except Exception:  # (no receive channel / a closed one: no watch, the write path still notices)
        return


def stream_bridge(gen, ids, params, affinity=0, req=None, keepalive=0.0, cls=0):
    """Run generation in a thread; yields text chunks then the stats dict (async). req: the HTTP request, watched for
    a client disconnect while the generation runs (watch_disconnect). keepalive > 0 (streams only): KEEPALIVE after that
    many seconds without an item."""
    loop = asyncio.get_running_loop()
    q = asyncio.Queue()
    cancel = Cancel(gen)

    def work():
        try:
            st = gen.run(ids, params, lambda s: loop.call_soon_threadsafe(q.put_nowait, s),
                         cancel, affinity, cls, req)
            loop.call_soon_threadsafe(q.put_nowait, st)
        except Exception as ex:  # surface errors to the client
            loop.call_soon_threadsafe(q.put_nowait, ex)

    threading.Thread(target=work, daemon=True).start()

    async def agen():
        watch = asyncio.ensure_future(watch_disconnect(req, cancel)) if req is not None else None
        ended = False
        try:
            while True:
                if keepalive > 0:
                    try:
                        item = await asyncio.wait_for(q.get(), keepalive)
                    except asyncio.TimeoutError:  # (a cancelled Queue.get loses no item)
                        yield KEEPALIVE
                        continue
                else:
                    item = await q.get()
                if isinstance(item, (Exception, dict)):
                    ended = True
                    if watch is not None:  # (review L1: a completed response reads as http.disconnect, never a cancel)
                        watch.cancel()
                if isinstance(item, Exception):
                    raise item
                yield item
                if isinstance(item, dict):
                    return
        except (asyncio.CancelledError, GeneratorExit):
            # the stream was closed before its end (a write to a gone client failed, or the server cancelled the
            # response on a disconnect)
            if not ended:
                cancel.set("client")
            raise
        finally:
            if watch is not None:
                watch.cancel()
            cancel.set()

    return agen()


def bad_input(ex):
    """A final start refusal (bad input, too long for the engine): the client's request is at fault -> 400, not an
    engine error 500 that a client would retry unchanged (review server F5)."""
    return isinstance(ex, StartRefused) and not ex.retry


async def fault_events(it):
    """stream_bridge items, with an engine fault (SequenceFault) as the last item instead of an exception."""
    try:
        async for item in it:
            yield item
    except SequenceFault as ex:
        yield ex


async def complete(gen, ids, params, aff, thinking, tools, tchoice=None, req=None, cls=0):
    """A non-streamed reply: (parser, parts, stats, tool calls), or the SequenceFault of an engine error. A sampled
    reply that ends by itself (finish stop) with no text and no tool call -- reasoning only (EOS inside or right after
    <think>, HF Qwen3.8-Flash-Next #50) or a tool call that does not parse -- is sampled again, up to --empty-retry
    times: agent harnesses (AutomationBench, verifiers, Claude Code) end the task on such a turn, so one bad sample
    costs the whole task. The prompt is cached, so a retry costs only its decode. Off for greedy (temperature 0) and
    seeded requests (a resample would repeat the output or break reproducibility), structured output (single-use
    grammar), ignore_eos and client stop sequences (the stop may have cut the text). Streams are never retried: their
    bytes are already sent. usage.completion_tokens counts the tokens of every try; finish_reason is the last try's.
    tchoice (the request's tool_choice, tool_choice_of): the calls it allows (tool_choice.filter_calls; under none they
    are not parsed: none are left, masked or cut without the grammar tier)."""
    tries = max(0, getattr(gen.args, "empty_retry", 0))
    temp = params.get("temperature")
    temp = gen.sampling_defaults[bool(thinking)]["temperature"] if temp is None else temp
    if (params.get("grammar") is not None or temp <= 0 or params.get("seed") is not None or params.get("ignore_eos")
            or params.get("stop")):
        tries = 0
    spent, spent_s, first = 0, 0.0, None
    for attempt in range(tries + 1):
        parser = PARSER(thinking)
        parts = {"reasoning": "", "content": "", "logprobs": []}
        st = None
        p = dict(params, empty_retry=(attempt, tries)) if tries else params  # the empty-reply WARNING says retry k/N
        async for item in fault_events(stream_bridge(gen, ids, p, aff, req, cls=cls)):
            if isinstance(item, SequenceFault):
                return item
            if isinstance(item, dict):
                st = item
                for kind, t in parser.feed("", final=True, promote=st.get("promote_call", False)):
                    parts[kind] += t
                parts["logprobs"] += st.get("logprobs", ())
            else:
                for kind, t in parser.feed(item):
                    parts[kind] += t
                if type(item) is LpText:
                    parts["logprobs"] += item.lp
        if first is None:
            first = st
        no_calls = tchoice is not None and tchoice["mode"] == tool_choice.NONE
        calls, raw_tool = tool_calls_or_text(parser, tools, tchoice, no_calls)
        empty = not calls and not parts["content"].strip() and st["finish"] == "stop"
        if st.get("cancelled"):  # [srv-disconnect] the client left: no retry
            break
        if not empty:
            if attempt:
                gen.think_add("empty_retry_recovered")
                print(f"empty reply: recovered on retry {attempt}/{tries}: "
                      f"{f'{len(calls)} tool call(s)' if calls else 'text answer' if parts['content'].strip() else st['finish']}",
                      flush=True)
            break
        if attempt == tries:
            if tries:
                gen.think_add("empty_retry_exhausted")
                print(f"empty reply: still empty after {tries}/{tries} retries, returned to the client as is",
                      flush=True)
            break
        spent += st["completion_tokens"]
        spent_s += st.get("decode_s", 0.0)
        gen.think_add("empty_retried")
        if parser.tool_text:  # the empty-reply WARNING skips replies with <tool_call>: this is the line for it
            raw = diag_dump("tool", unmark(parser.tool_text))
            print(f"WARNING empty reply: a tool call that does not parse ({st['completion_tokens']} tokens"
                  f"{', raw: ' + raw if raw else ''}); retry {attempt + 1}/{tries} follows", flush=True)
    if raw_tool:  # the last try's tool text did not parse: returned as text, never an empty reply
        parts["content"] += raw_tool
    if spent:
        # usage over all tries (review server F4): the client's prompt usage and the prefill are the first try's (the
        # retries come from the cache), tokens and decode time the sum, so the logged tok/s stays true
        st = dict(st, completion_tokens=st["completion_tokens"] + spent, empty_retries=attempt,
                  decode_s=st.get("decode_s", 0.0) + spent_s)
        for k in ("cached_tokens", "prefill_s", "cache_src"):
            if k in first:
                st[k] = first[k]
    return parser, parts, st, calls


def think_note(st):
    th = st.get("think")
    if not th or (th["budget"] is None and not th["forced"]):
        return ""
    b = f"/{th['budget']} ({th.get('budget_from') or 'request'})" if th["budget"] is not None else ""
    f = f", forced close ({th['forced']}, {th['forced_tokens']} tokens)" if th["forced"] else ""
    return f" | think {th['tokens']}{b}{f}{' FAILED' if th.get('failed') else ''}"


def timings(st):
    """[dsv4-rel8-timings] llama.cpp's `timings` object of a response (DSV4 only, as dsv4_app returned one; review L9):
    prompt_n = the tokens prefilled (the cached ones in cache_n), prompt_ms its wall time (prompt chunks beside other
    requests' decode included), predicted_* the reply; ttft_s (queue wait + prefill) and tok_s as dsv4_app had them."""
    pn = max(0, st["prompt_tokens"] - st["cached_tokens"])
    pms, dms, dn = 1000.0 * st["prefill_s"], 1000.0 * st["decode_s"], st["completion_tokens"]
    return {"cache_n": st["cached_tokens"], "prompt_n": pn, "prompt_ms": round(pms, 3),
            "prompt_per_token_ms": round(pms / pn, 3) if pn else 0.0,
            "prompt_per_second": round(1000.0 * pn / pms, 2) if pms > 0 else 0.0,
            "predicted_n": dn, "predicted_ms": round(dms, 3), "predicted_per_token_ms": round(dms / dn, 3) if dn else 0.0,
            "predicted_per_second": round(1000.0 * dn / dms, 2) if dms > 0 else 0.0,
            "ttft_s": round(st.get("queue_s", 0.0) + st["prefill_s"], 3),
            "tok_s": round(1000.0 * dn / dms, 2) if dms > 0 else 0.0}


def log_stats(kind, st):
    tps = st["completion_tokens"] / max(st["decode_s"], 1e-6)
    pps = (st["prompt_tokens"] - st["cached_tokens"]) / max(st["prefill_s"], 1e-6)
    src = f" from {st['cache_src']}" if st.get("cache_src") else ""
    gr = (f" | grammar {1e6 * st['grammar_s'] / max(st['completion_tokens'], 1):.0f} us/token, "
          f"{st['completion_tokens'] / max(st['grammar_steps'], 1):.2f} tok/step, "
          f"{st['grammar_forced']} forced drafts" if "grammar_s" in st else "")
    print(f"[{kind}] slot {st['slot']} prompt {st['prompt_tokens']} (cached {st['cached_tokens']}{src}, prefill "
          f"{pps:.0f} tok/s) | gen {st['completion_tokens']} @ {tps:.1f} tok/s | {st['finish']}{gr}"
          f"{' | stop trim ' + ('ok' if st['stop_trim'] else 'missed') if 'stop_trim' in st else ''}{think_note(st)}"
          f"{' | tool_choice ' + st['tool_choice'] if st.get('tool_choice') else ''}"
          f"{' | session ' + st['session'] if st.get('session') else ''}",
          flush=True)
    engine_stats.log(st, st.get("drafts"))  # [stats] lines for benchmark log parsers (QE_STATS_LOG=0: off)


# ----------------------------------------------------------------------------- request mapping


# reasoning efforts qwen38_syssafe.jinja knows: 'high' renders as 'xhigh', 'medium' adds no instruction, and
# any other value (typos) renders as 'medium' (the model's own template raises instead); the server rewrites
# 'max' to 'xhigh' and 'minimal' to 'low' before rendering (think_budget.QWEN_RULES.client), and 'none' (the
# OpenAI "no reasoning" value, any case) to enable_thinking=false before any template sees it (template_kwargs)
KNOWN_EFFORTS = ("xhigh", "high", "medium", "low")
CLIENT_EFFORTS = ("max", "minimal")
NO_EFFORT = "none"


def is_no_effort(e):
    """The effort means "no reasoning" (OpenAI `none`; case and surrounding blanks ignored)."""
    return isinstance(e, str) and e.strip().lower() == NO_EFFORT


EMPTY_THINK = "<think>\n\n</think>\n\n"  # the template's generation prompt with enable_thinking=false


def guard_budget(ids, budget, src):
    """(think budget, source) of a request whose turn the loop guard generates with reasoning on (prompt():
    guard["think"]): at most --loop-guard-think tokens; otherwise the request's own."""
    g = getattr(ids, "guard", None)
    if not g or not g.get("think"):
        return budget, src
    return (g["think"] if budget is None else min(budget, g["think"])), "loop_guard"


def template_kwargs(body, default_think, default_effort=None, anthropic=False):
    """Template variables of a request. Effort: the request's chat_template_kwargs.reasoning_effort, else its
    top-level reasoning_effort (OpenAI field, also read on the Anthropic path), else reasoning.effort (OpenAI
    Responses / OpenRouter object, both paths), else (anthropic: /v1/messages) output_config.effort, else
    --reasoning-effort (default_effort; None = the template's own default, xhigh).
    A null value counts as not sent. enable_thinking: chat_template_kwargs.enable_thinking, else a top-level
    enable_thinking (a real bool only; issue #31), else --think.

    Effort `none` (any case, surrounding blanks ignored): thinking off, i.e. the variables of enable_thinking=false
    (reasoning_effort is dropped, so the prompt is byte for byte that of enable_thinking=false). A `none` the request
    sends (any of the fields above) wins over its own enable_thinking: true, as enable_thinking: false wins over an
    effort (any "off" wins). The server default `none` (--reasoning-effort) only sets the default: a request that
    turns thinking on itself (chat_template_kwargs.enable_thinking: true, thinking.type enabled / adaptive) thinks with
    the template's own default effort, one that names an effort thinks at that effort.

    reasoning.enabled (OpenRouter; true / false only) has the lowest precedence. false (= effort none) applies only when
    the request sends none of the fields above (no effort, no enable_thinking, no thinking.type); true turns thinking on
    over the server default (--think 0, --reasoning-effort none) unless the request turns it off itself, at the effort
    the request names, else the server's, else the template's own default."""
    kw = dict(body.get("chat_template_kwargs") or {})
    if kw.get("enable_thinking") is None:  # [kb-server] a null counts as not sent (server-small N2: it kept the default off)
        kw.pop("enable_thinking", None)
        if isinstance(body.get("enable_thinking"), bool):  # issue #31: the top-level form (only a real bool), was ignored
            kw["enable_thinking"] = body["enable_thinking"]
    th = body.get("thinking")
    th_type = th.get("type") if isinstance(th, dict) else None
    rs = body.get("reasoning")  # OpenAI Responses / OpenRouter: reasoning: {"effort": ..., "enabled": ...}
    rs = rs if isinstance(rs, dict) else {}
    oc = body.get("output_config")
    # OpenRouter reasoning.enabled (a real bool only), the lowest-precedence switch: false only when the request sends no
    # other thinking switch or effort (fields above); true unless the request turns thinking off itself (enable_thinking
    # false, thinking.type disabled, an effort none), with the effort the request names (OpenRouter clients send both)
    en = rs.get("enabled")
    efforts = [kw.get("reasoning_effort"), body.get("reasoning_effort"), rs.get("effort")]
    if anthropic and isinstance(oc, dict):
        efforts.append(oc.get("effort"))
    sent = kw.get("enable_thinking") is not None or th_type is not None or any(x is not None for x in efforts)
    asked_off = kw.get("enable_thinking") is False or th_type == "disabled" or any(is_no_effort(x) for x in efforts)
    en = en if isinstance(en, bool) and not (sent if en is False else asked_off) else None
    if th_type == "disabled":
        kw.setdefault("enable_thinking", False)
    from_request = True
    if kw.get("reasoning_effort") is None:
        kw.pop("reasoning_effort", None)
        eff = body.get("reasoning_effort")
        if eff is None:
            eff = rs.get("effort")
        if eff is None and anthropic and isinstance(oc, dict):
            eff = oc.get("effort")
        if eff is None:
            eff, from_request = default_effort, False
        if eff is not None:
            kw["reasoning_effort"] = eff
    if is_no_effort(kw.get("reasoning_effort")):
        del kw["reasoning_effort"]
        # (only a real bool is a switch: the template tests `is true` / `is false`, so 0 or "false" still think)
        asked_on = kw.get("enable_thinking") is True or th_type in ("enabled", "adaptive")
        if from_request or not asked_on:
            kw["enable_thinking"] = False
    if en is False:  # as effort none: the prompt of enable_thinking=false
        kw.pop("reasoning_effort", None)
        kw["enable_thinking"] = False
    elif en is True:  # on even under --think 0 / --reasoning-effort none (then at the template's own default effort)
        kw["enable_thinking"] = True
    kw.setdefault("enable_thinking", default_think)
    return kw


def reasoning_excluded(body):
    """OpenRouter reasoning.exclude: true: the model reasons as usual (same prompt, same budget, reasoning tokens in
    usage), the reply carries no reasoning_content (/v1/chat/completions; streamed reasoning deltas are dropped)."""
    rs = body.get("reasoning")
    return isinstance(rs, dict) and rs.get("exclude") is True


def structured(gen, body, kw):
    """Grammar of a structured-output request (None if unconstrained). The grammar applies from
    the first generated token, so such requests run without thinking (enable_thinking=false)."""
    schema = schema_of(body)
    if schema is None:
        return None
    if gen.grammars is None:
        why = getattr(gen.engine, "refused", {}).get("grammar")
        raise GrammarError(why or "structured output is not supported by this engine (no grammar C API)")
    kw["enable_thinking"] = False
    c = gen.grammars.matcher(schema)
    if TOOL_FORMAT == "harmony":  # [srv-gptoss] gpt-oss: its analysis first (free), then the final header, then the
        import harmony               # schema's body (forcing the final header at once broke the JSON on the GPU: city " Warsaw\xa0?...")
        c.m = harmony.ReasonFirst(gen.tok, c.m)
    return c


def tool_choice_of(gen, body, tools, grammar):
    """The tool_choice of a request for its job (params["tool_choice"]; None: auto, nothing to enforce). Raises
    tool_choice.ToolChoiceError (HTTP 400). With the grammar tier the job masks the reply (server/tool_choice.py);
    without it `none` ends the reply at its first tool call ("cut") and a required / named choice is not enforced
    (one log line at the first such request). A structured-output request (response_format) cannot also force a call;
    its JSON grammar already allows no tool call, so `none` needs nothing more."""
    spec = tool_choice.parse(body.get("tool_choice"), tools)
    if spec is None:
        return None
    if grammar is not None:
        if spec["mode"] == tool_choice.REQUIRED:
            raise tool_choice.ToolChoiceError("a tool_choice that forces a call cannot be combined with structured "
                                              "output (response_format / output_format)")
        return None
    if gen.tool_tier is not None:
        return spec
    if spec["mode"] == tool_choice.NONE:
        return dict(spec, cut=True)
    gen.tool_choice_noted = True  # (logged once by the feature table: ParamNotes)
    return None


# ----------------------------------------------------------------------------- app


def build_app(gen: Generator, args):
    app = FastAPI()
    model_name = args.served_name
    gen.steer = gen.engine.steer_info()  # activation steering vectors loaded by the engine (server/steering.py)

    @app.get("/v1/steering")
    async def steering():
        return gen.steer

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    register_cache_admin_routes(app, gen, args, SESSION_HASH, flush_deadline_of)  # (server/cache_admin.py): the admin archive routes

    def limits():
        """What a client needs to size its requests (vLLM / llama.cpp field names where they exist)."""
        e = gen.engine
        return {"max_model_len": e.max_t,                   # prompt + reply tokens of one conversation (vLLM)
                "max_num_seqs": len(e.slots),               # conversations served at once: sequence slots (vLLM)
                "max_prompt_tokens": max(e.slots) - gen.args.mtp_k - 2,  # longer prompts: 400 context_length_exceeded
                "max_output_tokens": None,                  # no server cap: a reply may fill the rest of the context
                "kv_pool_tokens": e.pool_tokens,            # KV pool of all slots together
                "kv_cache": "ram" if e.kv_in_ram else "vram"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "qengine",
                                            "input_modalities": ["text", "image"] if gen.vision is not None else ["text"],
                                            **limits()}]}

    @app.get("/props")
    async def props():  # llama.cpp-style server properties (slot count and context for tools that read /props)
        lim = limits()
        return {"model_alias": model_name, "total_slots": lim["max_num_seqs"],
                "default_generation_settings": {"n_ctx": lim["max_model_len"]},
                "modalities": {"vision": gen.vision is not None},
                "metrics_port": args.metrics_port, **lim}   # live monitoring port (/api/stats), 0 = off

    # ---------------- OpenAI chat completions ----------------
    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        cls = request_class_of(req.headers.get)  # x-request-class: background work yields to interactive
        t_in = time.time()  # [ink-srv-gap] QE_REQ_PROF=1: one line of server-side stamps per streamed request
        body = await req.json()
        t_json = time.time()
        bad = request_shape_error(body)
        if bad:
            return JSONResponse({"error": {"message": bad[1], "type": "invalid_request_error", "param": bad[0]}},
                                status_code=400)
        gen.param_notes.check(body)  # [feature-matrix] unsupported parameters: one log line each per process
        bad = bad_param(body, "stop", ("max_completion_tokens", "max_tokens", "temperature", "top_p", "top_k", "min_p", "seed",
                                       "presence_penalty", "frequency_penalty"))
        if bad:
            return JSONResponse({"error": {"message": bad[1], "type": "invalid_request_error", "param": bad[0]}}, status_code=400)
        logprobs = logprob_params(body)
        if isinstance(logprobs, str) or (logprobs is not None and not gen.engine.has("logprobs")):
            msg = logprobs if isinstance(logprobs, str) else "logprobs: this engine library has no logits read-back"
            return JSONResponse({"error": {"message": msg, "type": "invalid_request_error", "param": "top_logprobs"
                                           if "top_logprobs" in msg else "logprobs"}}, status_code=400)
        tools = body.get("tools")
        kw = gen.effort_rules.client_effort(template_kwargs(body, args.think, args.reasoning_effort))
        try:
            budget, budget_src = budget_source(body, kw, gen.budget_map, gen.effort_rules)
        except BudgetError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error",
                                           "param": "thinking_budget"}}, status_code=400)
        try:
            grammar = structured(gen, body, kw)
        except GrammarError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error",
                                           "param": "response_format"}}, status_code=400)
        try:
            tchoice = tool_choice_of(gen, body, tools, grammar)
        except tool_choice.ToolChoiceError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error",
                                           "param": "tool_choice"}}, status_code=400)
        no_calls = tchoice is not None and tchoice["mode"] == tool_choice.NONE
        try:
            steer = resolve_steering(gen.steer, body)
        except ValueError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error",
                                           "param": "steering"}}, status_code=400)
        t_pr0 = time.time()
        try:
            ids, aff = gen.prompt(openai_messages(body["messages"]), tools, kw, body.get("metadata"), track=True,
                                  guard_on=body.get("loop_guard") is not False, guard_think=grammar is None)
        except InputError as ex:
            return JSONResponse({"error": {"message": str(ex), "type": "invalid_request_error", "param": "messages"}},
                                status_code=400)
        t_pr1 = time.time()
        if gen.too_long(ids):
            # OpenAI's wording: harnesses detect an overlong prompt by it (verifiers / AutomationBench end the rollout
            # cleanly and score it instead of aborting it, LiteLLM raises ContextWindowExceededError)
            cap = max(gen.engine.slots) - gen.args.mtp_k - 2
            return JSONResponse({"error": {"message": f"This model's maximum context length is {cap} tokens. However, "
                                                      f"your messages resulted in {len(ids)} tokens ({gen.too_long(ids)}).",
                                           "type": "invalid_request_error",
                                           "code": "context_length_exceeded"}}, status_code=400)
        if body.get("loop_guard") is False:  # per request off-switch of the cross-turn loop guard
            ids.guard = None
        budget, budget_src = guard_budget(ids, budget, budget_src)
        stop = body.get("stop")
        params = {"temperature": body.get("temperature"), "top_p": body.get("top_p"),
                  "top_k": body.get("top_k"), "min_p": body.get("min_p"), "seed": body.get("seed"),
                  "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens"),
                  "stop": [stop] if isinstance(stop, str) else stop,
                  "ignore_eos": bool(body.get("ignore_eos")),  # benchmarks (vllm bench serve --ignore-eos)
                  "grammar": grammar, "tool_choice": tchoice, "steering_sel": steer, "think_budget": budget,
                  "think_budget_src": budget_src,
                  "presence_penalty": body.get("presence_penalty"), "frequency_penalty": body.get("frequency_penalty"),
                  "thinking": reply_thinking(gen, ids, kw),
                  "cache_prompt": body.get("cache_prompt", True) is not False, "has_tools": bool(tools)}
        if logprobs is not None:
            params["logprobs"] = logprobs
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        parser = PARSER(reply_thinking(gen, ids, kw))
        hide_rs = reasoning_excluded(body)  # reasoning.exclude: generated, not returned

        def tool_calls_out(calls):
            return [{"index": i, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                    for i, c in enumerate(calls)]

        dsv4 = getattr(getattr(gen, "profile", None), "is_dsv4", False)  # [dsv4-rel8-timings]

        def usage(st):
            u = {"prompt_tokens": st["prompt_tokens"], "completion_tokens": st["completion_tokens"],
                 "total_tokens": st["prompt_tokens"] + st["completion_tokens"],
                 "prompt_tokens_details": {"cached_tokens": st["cached_tokens"]}}
            if st.get("think"):
                u["completion_tokens_details"] = {"reasoning_tokens": st["think"]["tokens"]}
            return u

        if body.get("stream"):
            async def sse():
                lp_buf = []  # logprobs entries that wait for a content chunk (the parser may hold text back)

                def chunk(delta, finish=None, extra=None):
                    d = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                    if logprobs is not None:
                        d["choices"][0]["logprobs"] = None
                        if lp_buf and ("content" in delta and delta["content"] or finish):
                            d["choices"][0]["logprobs"] = {"content": list(lp_buf)}
                            lp_buf.clear()
                    if extra:
                        d.update(extra)
                    return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"
                started = False
                text_seen, t_role = [False], t_in
                sse_s = [0.0, 0]  # QE_STEP_PROF: event-loop time of parser + chunk JSON, chunks
                async for item in fault_events(stream_bridge(gen, ids, params, aff, req, SSE_KEEPALIVE_S, cls=cls)):
                    if item is KEEPALIVE or (type(item) in (str, LpText) and keepalive_due(last_w)):
                        # (an SSE comment: clients skip it; the role chunk still comes with the first token; also while
                        # the parser holds every item back: a tool call, hidden reasoning)
                        if keepalive_due(last_w):
                            yield ": keep-alive\n\n"
                        if item is KEEPALIVE:
                            continue
                    if isinstance(item, SequenceFault):  # the engine failed this request: an error event, then the end
                        if bad_input(item):
                            yield "data: " + json.dumps({"error": {"message": str(item), "type": "invalid_request_error",
                                                                   "code": 400}}) + "\n\n"
                        else:
                            yield "data: " + json.dumps({"error": {"message": f"engine error: {item}",
                                                                   "type": "server_error", "code": 500}}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    if not started:  # role chunk with the first token: clients measure TTFT on it
                        started = True
                        t_role = time.time()
                        yield chunk({"role": "assistant", "content": ""})
                    if isinstance(item, dict):
                        st = item
                        for kind, t in parser.feed("", final=True, promote=st.get("promote_call", False)):
                            if kind == "reasoning" and hide_rs:
                                continue
                            yield chunk({"reasoning_content" if kind == "reasoning" else "content": t})
                        calls, raw_tool = tool_calls_or_text(parser, tools, tchoice, no_calls)
                        if raw_tool:
                            yield chunk({"content": raw_tool})
                        if calls:
                            yield chunk({"tool_calls": tool_calls_out(calls)})
                        finish = "tool_calls" if calls else st["finish"]
                        lp_buf.extend(st.get("logprobs", ()))
                        yield chunk({}, finish)
                        # usage in its own chunk with empty choices (OpenAI stream_options.include_usage)
                        last = {"id": rid, "object": "chat.completion.chunk", "created": created,
                                "model": model_name, "choices": [], "usage": usage(st)}
                        if dsv4:
                            last["timings"] = timings(st)
                        yield "data: " + json.dumps(last) + "\n\n"
                        yield "data: [DONE]\n\n"
                        log_stats("chat", st)
                        if STEP_PROF and sse_s[1]:
                            print(f"[prof] sse: {sse_s[1]} chunks, parser + JSON {sse_s[0] / sse_s[1] * 1e6:.0f} us/chunk "
                                  f"(event-loop thread)", flush=True)
                        return
                    if STEP_PROF:
                        a0 = _pc()
                    if type(item) is LpText:
                        lp_buf.extend(item.lp)
                    for kind, t in parser.feed(item):
                        if kind == "reasoning" and hide_rs:
                            continue
                        c = chunk({"reasoning_content" if kind == "reasoning" else "content": t})
                        if STEP_PROF:
                            sse_s[0] += _pc() - a0
                            sse_s[1] += 1
                        if REQ_PROF and not text_seen[0]:
                            text_seen[0] = True
                            print(f"[reqprof] t_in {t_in:.6f}: json {1e3 * (t_json - t_in):.1f} ms, prompt (template + "
                                  f"tokenize, {len(ids)} tokens) {1e3 * (t_pr1 - t_pr0):.1f} ms (at +{1e3 * (t_pr0 - t_in):.1f}), "
                                  f"role chunk +{1e3 * (t_role - t_in):.1f} ms, first text chunk +{1e3 * (time.time() - t_in):.1f} ms",
                                  flush=True)
                        yield c
                        if STEP_PROF:
                            a0 = _pc()
            last_w = [time.monotonic()]
            return StreamingResponse(stamped(sse(), last_w), media_type="text/event-stream")

        r = await complete(gen, ids, params, aff, reply_thinking(gen, ids, kw), tools, tchoice, req, cls=cls)
        if isinstance(r, Cancelled):  # [srv-disconnect] the client left (nobody reads it; the access log says 499)
            return JSONResponse({"error": {"message": str(r), "type": "client_closed_request"}}, status_code=499)
        if isinstance(r, SequenceFault):
            if bad_input(r):
                return JSONResponse({"error": {"message": str(r), "type": "invalid_request_error"}}, status_code=400)
            return JSONResponse({"error": {"message": f"engine error: {r}", "type": "server_error"}},
                                status_code=500)
        parser, parts, st, calls = r
        raw = PARSER is DsmlParser  # DSV4 renders the history verbatim: the reply as generated (review M3)
        msg = {"role": "assistant", "content": (parts["content"] if raw else parts["content"].strip()) or (None if calls else "")}
        if logprobs is not None and msg["content"]:  # as streamed: the entries join to exactly this text
            msg["content"] = parts["content"]
        if parts["reasoning"] and not hide_rs:
            msg["reasoning_content"] = parts["reasoning"] if raw else parts["reasoning"].strip()
        if calls:
            msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in tool_calls_out(calls)]
        log_stats("chat", st)
        choice = {"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else st["finish"]}
        if logprobs is not None:
            choice["logprobs"] = {"content": parts["logprobs"]}
        out = {"id": rid, "object": "chat.completion", "created": created, "model": model_name,
               "choices": [choice], "usage": usage(st)}
        if dsv4:
            out["timings"] = timings(st)
        return out

    # ---------------- Anthropic messages ----------------
    @app.post("/v1/messages/count_tokens")
    async def count_tokens(req: Request):
        body = await req.json()
        bad = request_shape_error(body, anthropic=True)
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}},
                                status_code=400)
        try:
            kw = gen.effort_rules.client_effort(template_kwargs(body, args.think, args.reasoning_effort,
                                                                anthropic=True))
            request_budget(body, kw)  # (budget 0: rendered without thinking, as the request would be)
            ids, _ = gen.prompt(anthropic_to_messages(body), anthropic_tools(body.get("tools")), kw)
        except (InputError, BudgetError) as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        return {"input_tokens": len(ids)}

    @app.post("/v1/messages")
    async def messages(req: Request):
        cls = request_class_of(req.headers.get)  # x-request-class: background work yields to interactive
        body = await req.json()
        bad = request_shape_error(body, anthropic=True)
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}},
                                status_code=400)
        gen.param_notes.check(body)  # [feature-matrix]
        bad = bad_param(body, "stop_sequences", ("max_tokens", "temperature", "top_p", "top_k", "presence_penalty", "frequency_penalty"))
        if bad:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": bad[1]}}, status_code=400)
        if env_str("QE_DUMP_PROMPTS"):  # the request as received (prompt() writes the rendered text next to it)
            os.makedirs(env_str("QE_DUMP_PROMPTS"), exist_ok=True)
            with open(os.path.join(env_str("QE_DUMP_PROMPTS"), f"{time.time():.3f}.json"), "w") as f:
                json.dump(body, f, ensure_ascii=False, indent=1)
        tools = anthropic_tools(body.get("tools"))
        kw = gen.effort_rules.client_effort(template_kwargs(body, args.think, args.reasoning_effort, anthropic=True))
        try:
            budget, budget_src = budget_source(body, kw, gen.budget_map, gen.effort_rules)
        except BudgetError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        try:
            grammar = structured(gen, body, kw)
        except GrammarError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        try:
            tchoice = tool_choice_of(gen, body, tools, grammar)
        except tool_choice.ToolChoiceError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        no_calls = tchoice is not None and tchoice["mode"] == tool_choice.NONE
        try:
            steer = resolve_steering(gen.steer, body)
        except ValueError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        try:
            msgs = anthropic_to_messages(body)
            prev = dict(msgs[-1]) if msgs else None  # before prompt() rewrites image parts
            ids, aff = gen.prompt(msgs, tools, kw, body.get("metadata"), track=True,
                                  guard_on=body.get("loop_guard") is not False, guard_think=grammar is None)
        except InputError as ex:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(ex)}},
                                status_code=400)
        if gen.too_long(ids):
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": gen.too_long(ids)}},
                                status_code=400)
        if body.get("loop_guard") is False:  # per request off-switch of the cross-turn loop guard
            ids.guard = None
        budget, budget_src = guard_budget(ids, budget, budget_src)
        stop = body.get("stop_sequences")
        params = {"temperature": body.get("temperature"), "top_p": body.get("top_p"),
                  "top_k": body.get("top_k"), "max_tokens": body.get("max_tokens"),
                  "stop": [stop] if isinstance(stop, str) else stop, "grammar": grammar, "tool_choice": tchoice,
                  "steering_sel": steer, "think_budget": budget,
                  "think_budget_src": budget_src,
                  "presence_penalty": body.get("presence_penalty"), "frequency_penalty": body.get("frequency_penalty"),
                  "thinking": reply_thinking(gen, ids, kw),
                  # [kb-server] as /v1/chat/completions (shared_server review L9; has_tools: DSV4's stop trim with tools)
                  "cache_prompt": body.get("cache_prompt", True) is not False, "has_tools": bool(body.get("tools"))}
        mid = "msg_" + uuid.uuid4().hex[:24]
        parser = PARSER(reply_thinking(gen, ids, kw))
        stop_map = {"stop": "end_turn", "length": "max_tokens"}

        def usage(st):
            return {"input_tokens": st["prompt_tokens"] - st["cached_tokens"],
                    "cache_read_input_tokens": st["cached_tokens"], "cache_creation_input_tokens": 0,
                    "output_tokens": st["completion_tokens"]}

        if body.get("stream"):
            async def sse():
                def ev(name, data):
                    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                yield ev("message_start", {"type": "message_start", "message": {
                    "id": mid, "type": "message", "role": "assistant", "model": model_name, "content": [],
                    "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": len(ids), "output_tokens": 0}}})
                state = {"idx": -1, "kind": None}
                seen = {"reasoning": "", "content": ""}

                def emit(kind, text):
                    seen[kind] += text
                    out = []
                    if state["kind"] != kind:
                        if state["kind"] is not None:
                            if state["kind"] == "reasoning":
                                out.append(ev("content_block_delta", {"type": "content_block_delta", "index": state["idx"],
                                                                      "delta": {"type": "signature_delta", "signature": ""}}))
                            out.append(ev("content_block_stop", {"type": "content_block_stop", "index": state["idx"]}))
                        state["idx"] += 1
                        state["kind"] = kind
                        block = {"type": "thinking", "thinking": "", "signature": ""} if kind == "reasoning" \
                            else {"type": "text", "text": ""}
                        out.append(ev("content_block_start", {"type": "content_block_start", "index": state["idx"],
                                                              "content_block": block}))
                    delta = {"type": "thinking_delta", "thinking": text} if kind == "reasoning" \
                        else {"type": "text_delta", "text": text}
                    out.append(ev("content_block_delta", {"type": "content_block_delta", "index": state["idx"],
                                                          "delta": delta}))
                    return out

                async for item in fault_events(stream_bridge(gen, ids, params, aff, req, SSE_KEEPALIVE_S, cls=cls)):
                    if item is KEEPALIVE or (type(item) in (str, LpText) and keepalive_due(last_w)):
                        if keepalive_due(last_w):  # (Anthropic's own keep-alive event; also while text is held back)
                            yield ev("ping", {"type": "ping"})
                        if item is KEEPALIVE:
                            continue
                    if isinstance(item, SequenceFault):  # the engine failed this request: an error event, then the end
                        yield ev("error", {"type": "error", "error": {
                            "type": "invalid_request_error" if bad_input(item) else "api_error",
                            "message": str(item) if bad_input(item) else f"engine error: {item}"}})
                        return
                    if isinstance(item, dict):
                        st = item
                        for kind, t in parser.feed("", final=True, promote=st.get("promote_call", False)):
                            for x in emit(kind, t):
                                yield x
                        calls, raw_tool = tool_calls_or_text(parser, tools, tchoice, no_calls)
                        if raw_tool:
                            for x in emit("content", raw_tool):
                                yield x
                        if state["kind"] is not None:
                            yield ev("content_block_stop", {"type": "content_block_stop", "index": state["idx"]})
                        ids_out = ["toolu_" + uuid.uuid4().hex[:24] for _ in calls]
                        REASONING.put(prev, seen["content"], ids_out, seen["reasoning"])
                        for c, tid in zip(calls, ids_out):
                            state["idx"] += 1
                            yield ev("content_block_start", {"type": "content_block_start", "index": state["idx"],
                                                             "content_block": {"type": "tool_use", "id": tid,
                                                                               "name": c["name"], "input": {}}})
                            yield ev("content_block_delta", {"type": "content_block_delta", "index": state["idx"],
                                                             "delta": {"type": "input_json_delta",
                                                                       "partial_json": json.dumps(c["arguments"], ensure_ascii=False)}})
                            yield ev("content_block_stop", {"type": "content_block_stop", "index": state["idx"]})
                        reason = "tool_use" if calls else stop_map.get(st["finish"], "end_turn")
                        md = {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                              "usage": usage(st)}
                        if getattr(getattr(gen, "profile", None), "is_dsv4", False):  # [dsv4-rel8-timings] (review L10)
                            md["timings"] = timings(st)
                        yield ev("message_delta", md)
                        yield ev("message_stop", {"type": "message_stop"})
                        log_stats("messages", st)
                        return
                    for kind, t in parser.feed(item):
                        for x in emit(kind, t):
                            yield x
            last_w = [time.monotonic()]
            return StreamingResponse(stamped(sse(), last_w), media_type="text/event-stream")

        r = await complete(gen, ids, params, aff, reply_thinking(gen, ids, kw), tools, tchoice, req, cls=cls)
        if isinstance(r, Cancelled):  # [srv-disconnect] the client left
            return JSONResponse({"type": "error", "error": {"type": "client_closed_request", "message": str(r)}},
                                status_code=499)
        if isinstance(r, SequenceFault):
            if bad_input(r):
                return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(r)}},
                                    status_code=400)
            return JSONResponse({"type": "error", "error": {"type": "api_error",
                                                            "message": f"engine error: {r}"}}, status_code=500)
        parser, parts, st, calls = r
        content = []
        if parts["reasoning"].strip():
            content.append({"type": "thinking", "thinking": parts["reasoning"].strip(), "signature": ""})
        if parts["content"].strip():
            content.append({"type": "text", "text": parts["content"].strip()})
        ids_out = ["toolu_" + uuid.uuid4().hex[:24] for _ in calls]
        REASONING.put(prev, parts["content"].strip(), ids_out, parts["reasoning"])
        for c, tid in zip(calls, ids_out):
            content.append({"type": "tool_use", "id": tid, "name": c["name"], "input": c["arguments"]})
        log_stats("messages", st)
        out = {"id": mid, "type": "message", "role": "assistant", "model": model_name, "content": content,
               "stop_reason": "tool_use" if calls else stop_map.get(st["finish"], "end_turn"),
               "stop_sequence": None, "usage": usage(st)}
        if getattr(getattr(gen, "profile", None), "is_dsv4", False):  # [dsv4-rel8-timings] (review L10)
            out["timings"] = timings(st)
        return out

    return app
