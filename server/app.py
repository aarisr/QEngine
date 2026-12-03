"""OpenAI (/v1/chat/completions) and Anthropic (/v1/messages) compatible server for qengine.

usage:
  CUDA_VISIBLE_DEVICES=0,1,2 python server/app.py --port 8080 [--template FILE] [--max-ctx 262144]

One engine, one request at a time (requests queue up); prompt caching is automatic: every
request is a full prompt and the engine reuses the longest cached prefix.
"""
import os

# First, before anything imports numpy: its OpenBLAS pool (one thread per CPU, the server does no BLAS work) would be alive
# at every later environment write: parse_args below and libqflash's constructor (issue #11). A value set by the user stays.
if not os.environ.get("OPENBLAS_NUM_THREADS", "").strip():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import faulthandler
import re
import signal
import sys
import time

import uvicorn

from qe_env import env_float, env_int, env_str, set_env
import loop_guard
from content_markers import OUT_MARK, SENT, Markers, escape_out, mark, out_marks, unmark
from engine import Engine, EngineRefused, SequenceFault, StartRefused, drain_logs
from think_budget import (BudgetError, BudgetMap, ThinkControl, ThinkIds, budget_banner, budget_source, empty_reply,
                          probe_rules, request_budget)
from model_profile import DroppedTurnLog, ParamNotes, Profile, drop_empty_turns, engine_caps, ignored_settings, merge_leading_system
import parsers
from parsers import (BILLING_RE, Detok, DsmlParser, GENERIC, GEN_TURNS_TOKENS, Ids, InputError, LpText,
                     OMITTED_NOTE, OMITTED_PARTS, PARSER, Parser, REASONING, ROLE, ReasoningMemory, TOOL_FORMAT,
                     UNSUPPORTED_PARTS, WS, _BYTE_OF, _BYTES, _GenerationTag, _TOOL_HEAD, _canon_json, _pc, _parts_error,
                     agent_label, anthropic_to_messages, anthropic_tools, canonical_tools, content_parts, diag,
                     diag_dump, image_part, lcp_len, logprob_entry, logprob_params, openai_messages, parse_tool_calls,
                     parse_tool_calls_dsml, parse_tool_calls_glm, request_shape_error, token_bytes, tool_calls_or_text,
                     turn_key)
import scheduler
from scheduler import (Admission, CLS_BG, CLS_PRIO, Cancel, Cancelled, FLUSH_DEADLINE_MAX_S, Job, LONG_SHARE,
                       MULTI_MAX, PARK_RESERVE, PARK_RESERVE_MULTI, PASS_BOUND_CHUNK, PAUSE_WAIT,
                       PRIO_PAUSE_WAIT, QA_SHARE_MIN, QA_SHARE_MIN_MULTI, QA_TAU, QaSplit, SESSION_HASH,
                       STEP_PROF, STOP_ROLLBACK, _pstats, cache_ttl_of, flush_deadline_of, prof_write,
                       repetition_period, request_class_of, request_prio_of, session_hash_of)
import handlers
from handlers import (CLIENT_EFFORTS, EMPTY_THINK, KEEPALIVE, KNOWN_EFFORTS, NO_EFFORT, REQ_PROF, SSE_KEEPALIVE_S,
                      bad_input, bad_param, build_app, complete, context_line, fault_events, guard_budget,
                      is_no_effort, keepalive_due, log_stats, reasoning_excluded, reply_thinking, stamped,
                      stream_bridge, structured, template_kwargs, think_note, timings, tool_choice_of, watch_disconnect)
import genloop
from genloop import (Generator, HANG_PERSIST_S, HANG_PREFILL_TPS, HANG_S, INK_CTX_MAX, LOOP_PROF, LoopProf,
                     NO_ROOM_S, NOPROG_S, NOPROG_STEPS, PAUSE_TIMEOUT_S, QE_HANG_DIAG_S, ROOT, START_RETRY_S,
                     _c_atoi, _hash7, _NoProf, _tree_hash, _version_info, bg_rearm_after_reply, hard_exit,
                     hard_exit_guard, ink_dense8_lines, inkling_devices, model_ctx_limit, native_stacks,
                     run_bounded, task_states, Template, version_info)

# the detokenizer and the reply parser (LpText, token_bytes, logprob_entry, logprob_params, Detok, Parser,
# DsmlParser, PARSER, agent_label, diag/diag_dump, lcp_len, canonical_tools, TOOL_FORMAT, the tool-call
# parsers, WS, GEN_TURNS_TOKENS, turn_key, Ids; _GenerationTag) moved to server/parsers.py (re-exported at the top)

DISK_FLUSH_S = env_float("QE_DISK_FLUSH_S", 600.0)  # Flash-Next --disk-cache: how long the exit waits for the queued files


def resolve_model_args(args):
    """Fill the per-model defaults (None on the command line) from the model profile."""
    if args.model in ("glm", "glm53-flash"):  # the GLM engine's default checkpoint (model_profile.py default_dir)
        from model_profile import FAMILIES
        args.model = os.environ.get("QE_GLM_MODEL") or FAMILIES["glm53-flash"]["default_dir"]
        if not os.path.isdir(args.model):  # [glm-rel-host] a clear message instead of a load error
            sys.exit(f"GLM-5.3-Flash checkpoint not found at {args.model}. Download the QEngine quant "
                     f"({FAMILIES['glm53-flash']['hf_repo']}, e.g. `hf download {FAMILIES['glm53-flash']['hf_repo']} "
                     f"--local-dir <dir>`) and start with --model <dir> (or set QE_GLM_MODEL=<dir>).")
    prof = args.profile = Profile(args.model)
    d = prof.defaults
    if prof.family == "dsv4":  # [shared-srv] the DSV4 server's own defaults (dsv4_app): context, chunk, library, stats
        if not getattr(args, "max_ctx_given", True):
            if d["max_ctx"] == "auto":  # [dsv4-rel8-ctxdef] 262144 with the lazy and the static reservation (user 11-19): the engine knows at load
                args.max_ctx, args.ctx_static = d["max_ctx_lazy"], d["max_ctx_static"]
            else:
                args.max_ctx = d["max_ctx"]
        if args.prefill_chunk is None:
            args.prefill_chunk = d["prefill_chunk"]
        if not args.engine_lib:
            args.engine_lib = os.environ.get("QE_DSV4_LIB") or os.path.join(ROOT, d["lib"])
        if args.stats_file == STATS_DEFAULT:
            args.stats_file = d["stats_file"]
    args.ink_lines = []
    if d.get("max_ctx") == "model":  # [ink-ctx-cap] Inkling: the model's limit (capped at the KV pool)
        mx = model_ctx_limit(prof.max_position)
        if not getattr(args, "max_ctx_given", True):
            args.max_ctx = mx or args.max_ctx
            args.max_ctx_model = True  # (review L1: the start-up context line says nothing is "lowered")
        elif mx and args.max_ctx > mx:  # (review L2)
            args.ink_lines.append(f"[settings] --max-ctx {args.max_ctx} is above what Inkling-2-Mini serves: "
                                  f"capped at its {mx:,} tokens (and the KV pool)")
            args.max_ctx = mx
    if getattr(args, "prefill_turns", "auto") == "auto":
        args.prefill_turns = d.get("prefill_turns", "time")
    if args.served_name is None:
        args.served_name = d["served_name"]
    if args.mtp_k is None:
        args.mtp_k = d["mtp_k"]
    if prof.family == "inkling":  # [ink-ctx-dev] review H1 / M1 / M2 / L4 / L5
        try:
            args.devices, lines = inkling_devices(args.devices if "devices" in getattr(args, "given", {}) else None, os.environ)
        except ValueError as ex:
            sys.exit(f"Inkling-2-Mini: {ex}")
        args.ink_lines += lines
        # [ink-pf8] --dense-weights (any card count): the flag wins over INK_DENSE8
        dw = getattr(args, "dense_weights", None)
        if dw:
            os.environ["INK_DENSE8"] = "1" if dw == "int8" else "0"
        for ln in ink_dense8_lines(args.model, os.environ):
            args.ink_lines.append(ln)
    if args.devices is None:
        vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        args.devices = ",".join(str(i) for i in range(len(vis))) if vis else "0,1,2"
    if args.split is None:
        # the profile's split is per GPU (Flash-Next: 3 values); another GPU count uses the engine's default
        sp = d["split"] or ""
        args.split = sp if len([x for x in sp.split(",") if x]) in (0, len(args.devices.split(","))) else ""
    if args.prefill_chunk_idle is None:
        args.prefill_chunk_idle = d.get("prefill_chunk_idle", 0)
    args.prefill_chunk_auto = args.prefill_chunk is None
    if args.prefill_chunk is None:
        args.prefill_chunk = 2048
    for k in ("drop_empty_turns", "merge_system"):
        v = getattr(args, k)
        setattr(args, k, bool(d[k]) if v is None else bool(v))
    if not args.engine_lib and not env_str("QE_LIB"):
        lib = os.path.join(ROOT, d["lib"])
        if not os.path.exists(lib) and prof.family == "inkling":
            sys.exit(f"Inkling engine library not built: {lib} is missing (run OUT={os.path.normpath(os.path.dirname(lib))} "
                     f"{os.path.normpath(os.path.join(ROOT, 'src', 'inkling', 'build.sh'))})")
        if not os.path.exists(lib) and prof.family == "gptoss":
            # [gptoss-rel1-lib] the 27B library cannot run this model: stop with the reason instead of a later failure
            sys.exit(f"gpt-oss engine library not built: {lib} is missing (run src/gptoss/build.sh)")
        args.engine_lib = lib if os.path.exists(lib) else os.path.join(ROOT, "build", "libqengine.so")
    if d.get("own_template"):  # GLM: the model's own template unless one was given explicitly
        own = os.path.join(args.model, "chat_template.jinja")
        if os.path.exists(own) and (args.template is None or os.path.basename(args.template) == "qwen38_syssafe.jinja"):
            args.template = own
    global TOOL_FORMAT, PARSER
    TOOL_FORMAT = d.get("tool_format", "qwen")
    if TOOL_FORMAT == "harmony":
        from harmony import HarmonyParser
        PARSER = HarmonyParser
    elif TOOL_FORMAT == "inkling":
        from inkling import InklingParser
        PARSER = InklingParser
    else:
        PARSER = DsmlParser if TOOL_FORMAT == "dsml" else Parser
    parsers.TOOL_FORMAT = TOOL_FORMAT  # the tool-call parsers read it from server/parsers.py
    genloop.TOOL_FORMAT = TOOL_FORMAT  # the generator reads it from server/genloop.py
    if args.vision and not d["vision"]:  # (logged by the feature table: ignored_settings)
        args.vision = 0
    return args


STATS_DEFAULT = "~/.cache/qengine/stats.json"


def dsv4_flags(ap):
    """[shared-srv] the DSV4 engine's flags (dsv4_app's, same names and defaults); other models ignore them"""
    g = ap.add_argument_group("DSV4 (DeepSeek-V4.1-Flash GGUF)")
    g.add_argument("--engine-args", default="", help="DSV4: extra engine flags (--dspark-dir, --profile, --cpu-threads ...)")
    g.add_argument("--cache-dir", default=None, help="DSV4: the engine's cache directory")
    g.add_argument("--no-dspark", action="store_true", help="DSV4 off-switch: plain decode without the DSpark drafter")
    g.add_argument("--archive-gib", type=float, default=32.0,
                   help="DSV4: host RAM for idle conversations (their KV state, LRU; it shrinks when MemAvailable runs low); "
                        "0 = off: a different conversation drops the held one")
    g.add_argument("--kv-pool-mib", type=int, default=0,
                   help="DSV4: VRAM per card for the compressed K/V of idle conversations beyond one --max-ctx sequence "
                        "(default 0: idle ones use what the active conversation does not)")
    g.add_argument("--tier-reset", action="store_true",
                   help="DSV4: greedy text independent of earlier unrelated requests: the expert tier back to its post-load "
                        "state after each request (in the background; -2..-10 %% tok/s); requests then one at a time")
    g.add_argument("--route-margin", type=float, default=None,
                   help="DSV4 opt-in, default off. APPROXIMATES the routing: a cold expert choice whose router score is within "
                        "this margin of a VRAM-resident expert is replaced by that expert (measured 11-17: NLL 1.623 -> 1.641 "
                        "at 0.05, +6..+11 %% speed at 256 tokens); <= 0 = off (also over DSV4_ROUTE_MARGIN)")
    g.add_argument("--drop-w", type=float, default=None,
                   help="DSV4: adaptive top-k at decode (lossy); default 0 = exact routing; also DSV4_DROP_W")
    g.add_argument("--slice-passes", type=int, default=16,
                   help="DSV4: decode passes of one request before the next one in service takes its turn")
    g.add_argument("--no-prefix-share", action="store_true",
                   help="DSV4 off-switch: no shared prompt-prefix entries (by default the system message of a second "
                        "prompt that shares it is kept once and reused by later prompts)")
    g.add_argument("--serial", action="store_true",
                   help="DSV4 off-switch: one request at a time to its end (also with --tier-reset or --archive-gib 0)")
    g.add_argument("--prefill-turns", choices=("auto", "time", "slices"), default="auto",
                   help="prompt chunks beside decoding requests: slices = every decoder gets one --slice-passes slice "
                        "between two chunks (DSV4's default, as its old server); time = --prefill-share of the time; auto = "
                        "the model profile's (other models: time)")
    g.add_argument("--max-active", type=int, default=8,
                   help="DSV4: requests in service at once (time-sliced; more wait in the queue)")


def given_flags(ap, argv=None):
    """{dest: value} of the flags given on the command line (argparse's own parse with every default suppressed, so
    abbreviations and --x=v count as argparse reads them)."""
    saved = [(a, a.default) for a in ap._actions]
    try:
        for a, _ in saved:
            a.default = argparse.SUPPRESS
        ns, _ = ap.parse_known_args(argv)
    except SystemExit:
        return {}
    finally:
        for a, d in saved:
            a.default = d
    return {k: v for k, v in vars(ns).items() if k != "help"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    dsv4_flags(ap)
    ap.add_argument("--model", default=os.path.join(ROOT, "models/Qwen3.8-27B-INT4"))
    default_tmpl = os.path.join(ROOT, "server/templates/qwen38_syssafe.jinja")
    ap.add_argument("--template", default=default_tmpl if os.path.exists(default_tmpl) else None,
                    help="chat template (default: server/templates/qwen38_syssafe.jinja, else the model's own)")
    ap.add_argument("--devices", default=None,
                    help="GPU indices within CUDA_VISIBLE_DEVICES (default: every visible GPU, else 0,1,2); "
                         "Flash-Next: 2 or 3 cards: tp; 4 cards: tp with peer access between all of them, else pp; "
                         "5+ cards: pp (pipeline stages; see the README)")
    def ctx_arg(v):  # 262144, 256K, 1M (K = 1024 tokens)
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*", v)
        if not m:
            raise argparse.ArgumentTypeError("a token count (262144, 512K, 1M)")
        return int(float(m.group(1)) * {"": 1, "k": 1024, "m": 1024 * 1024}[m.group(2).lower()])
    ap.add_argument("--max-ctx", type=ctx_arg, default=262144,
                    help="context per conversation (default 262144; Inkling-2-Mini: the model's 1,048,576); above 262144 (up to 1M) turns on YaRN RoPE "
                         "scaling, factor context / 262144 (27B: QE_YARN, Flash-Next: FLASH_YARN, and needs FLASH_KV=ram). "
                         "Never above the KV pool: a smaller pool lowers it and the server starts anyway (start-up line "
                         "'context: requested ..., KV pool ..., served ...')")
    ap.add_argument("--dense-weights", choices=("int8", "g15"), default=None,
                    help="Inkling-2-Mini: form of the dense attention weights, on any card count. "
                         "g15 = original weights (lossless, bit-exact to the checkpoint; set-2 KL vs the FP32 reference "
                         "0.00495); int8 = GPTQ INT8 g128 from dense8.safetensors next to the checkpoint: faster decode, "
                         "small quality loss (set-2 KL 0.00539 decode form, 0.00544 prefill form on 2 cards; one card "
                         "0.00538 / 0.00558); without that file int8 is RTN INT8 at load (lower quality, KL 0.00589; logged "
                         "at start). Default: int8 on any card count when dense8.safetensors is present, else g15. "
                         "Env: INK_DENSE8=1 (int8) / 0 (g15); the flag wins")
    ap.add_argument("--mtp-k", type=int, default=None,
                    help="max MTP drafts per step (adaptive; default per model: 27B 7, Flash-Next 3)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="default when request has none, both modes (model card: thinking 1.0, non-thinking 0.7)")
    ap.add_argument("--top-p", type=float, default=None, help="default when request has none, both modes (model card: thinking 0.95, non-thinking 0.80)")
    ap.add_argument("--top-k", type=int, default=None, help="default when request has none, both modes (model card: 20)")
    ap.add_argument("--min-p", type=float, default=None, help="default when request has none, both modes (model card: 0)")
    ap.add_argument("--mtp-file", default=None,
                    help="MTP head weights for the engine (sets $QE_MTP_FILE; default: the engine's own choice, "
                         "for 27B model_mtp_ft.safetensors when present, else downloaded once from the latest "
                         "release into ~/.cache/qengine/assets; QE_FETCH_ASSETS=0: no download)")
    ap.add_argument("--lsa", nargs="?", const="auto", default=None, metavar="MAP",
                    help="27B: Latent Sparse Attention for long contexts (opt-in, lossy). --lsa (or QE_LSA=auto): "
                         "the released D-LSA index map, downloaded once (pinned URL + sha256), converted and "
                         "cached in $QE_LSA_DIR / $QE_DISK_CACHE/lsa / ~/.cache/qengine/lsa; offline without a cached "
                         "map the server starts with full attention. --lsa MAP (or QE_LSA=MAP): a safetensors map, or "
                         "the released .pt (converted into the cache). Sets $QE_LSA ($QE_LSA_MODE block / dlsa: default block below "
                         "--max-ctx 1M, dlsa from 1M on). Rows at positions >= $QE_LSA_PF_MIN (prefill) / "
                         "$QE_LSA_DEC_MIN (decode) attend sparsely")
    ap.add_argument("--think", type=int, default=1, help="default enable_thinking")
    ap.add_argument("--reasoning-effort", default=env_str("QE_REASONING_EFFORT"),
                    help="default reasoning effort for requests that send none (xhigh, high = xhigh, max = xhigh, "
                         "medium, low, minimal = low, none = thinking off unless a request turns it on or names an "
                         "effort; "
                         "a request's reasoning_effort, chat_template_kwargs.reasoning_effort or reasoning.effort "
                         "wins, and a "
                         "request's none turns thinking off (as enable_thinking=false, also over its own "
                         "enable_thinking=true); OpenRouter reasoning.enabled false / true is read last; other values "
                         "render as medium); env QE_REASONING_EFFORT; default: unset = the template's own (xhigh)")
    ap.add_argument("--thinking-budget", default=env_str("QE_THINKING_BUDGET"),
                    help="default thinking budget in tokens for requests that send none (0 = off): at the budget the "
                         "server closes <think> with a short wrap-up and the model answers. One number for every "
                         "request, or a budget per reasoning effort, e.g. low:4096,medium:16384,xhigh:32768 with an "
                         "optional default:N (or *:N) for the rest; the effort is the one the prompt is rendered with "
                         "(Qwen3.8: high / max = xhigh, minimal = low, unknown = medium; none = thinking off, no "
                         "server budget; an entry < 0 = no budget for that effort). A malformed value stops the start-up. A request's thinking.budget_tokens (Anthropic) / "
                         "thinking_budget (OpenAI, also in chat_template_kwargs; aliases thinking_token_budget, "
                         "max_thinking_tokens, custom_params.thinking_budget, reasoning.max_tokens) wins, a negative "
                         "one turns it off; env QE_THINKING_BUDGET")
    ap.add_argument("--served-name", default=None,
                    help="model id in the API (default per model: qwen3.8-27b-qengine / qwen3.8-flash-next-qengine)")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer.json to use as is (default: the model's, Flash-Next pre-tokenizer patched in)")
    ap.add_argument("--engine-lib", default=None,
                    help="engine shared library (default: $QE_LIB, else build/libqengine.so for 27B, "
                         "build/libqflash.so for Flash-Next if present)")
    ap.add_argument("--split", default=None,
                    help="per-GPU weight split passed to qe_create (Flash-Next default 176,160,176 expert groups)")
    ap.add_argument("--drop-empty-turns", type=int, default=None,
                    help="1: drop earlier assistant turns with only reasoning from the history "
                         "(default per model: Flash-Next 1, 27B 0)")
    ap.add_argument("--merge-system", type=int, default=None,
                    help="1: merge several leading system messages into one before the template "
                         "(default per model: Flash-Next 1, 27B 0; qwen38_syssafe.jinja merges them anyway)")
    ap.add_argument("--vision", type=int, default=0,
                    help="1: load the vision encoder (images in prompts; 27B: ~1.3 GB on one GPU, less KV cache; "
                         "Flash-Next: ~0.6 GB, weights streamed from host RAM)")
    ap.add_argument("--vision-device", default="", help="torch device of the encoder (default: last GPU)")
    ap.add_argument("--max-image-pixels", type=int, default=4 * 1024 * 1024,
                    help="larger images are downscaled (1 token per 32x32 pixels)")
    ap.add_argument("--prefill-chunk", type=int, default=None,
                    help="prompt chunk (tokens) between decode bursts of the running sequences "
                         "(0: a prompt is prefilled at once, the others wait; default 2048, Flash-Next with passes bound "
                         "by host-backed expert copies: --prefill-chunk-idle, its big batch)")
    ap.add_argument("--prefill-chunk-idle", type=int, default=None,
                    help="prompt chunk (tokens) while no other sequence decodes or waits (default per "
                         "model: Flash-Next 4096 = its big prefill batch, gpt-oss 10240 = its engine chunk, 27B 0 = --prefill-chunk)")
    ap.add_argument("--prefill-share", type=float, default=0.5,
                    help="share of the GPU time the running sequences keep while another prompt "
                         "is prefilled (0.5: they decode at ~half their speed, the prefill takes "
                         "~2x longer; with the INT8 prefill, 8 agents + a 30K prompt: TTFT 11.5 s "
                         "as with 0.3 before it, at 69 instead of 41 tok/s per agent)")
    ap.add_argument("--prefill-share-min", type=float, default=None,
                    help="queue-aware split (engines without shared prefill batches: 27B, gpt-oss, GLM): while the "
                         "prompt to prefill next has at most --prefill-short rows, passes run back to back with one decode "
                         "step between them; a longer one leaves the decoders A / (A + W) of the time (A decoding, W waiting), "
                         "within [this, --prefill-share]; over the last ~2 s the decoders never get less than this share "
                         "(default 0.10 for the 27B, = --prefill-share elsewhere; = --prefill-share: the fixed split of earlier releases)")
    ap.add_argument("--park", type=int, default=None,
                    help="requests beyond the decode seats (27B, Flash-Next on 3+ cards in TP): prefill on one of --park-reserve seats kept for prompts, "
                         "send the first token, park the reply in host memory (its KV rows and state, bit-identical resume) "
                         "and resume it, oldest first, when a decode seat frees (default 1 for those; 0: such requests "
                         "wait for a seat before their prefill, as before)")
    ap.add_argument("--park-reserve", type=int, default=None,
                    help=f"seats kept for prompts while replies are parked (--park; default {PARK_RESERVE}, Flash-Next "
                         f"{PARK_RESERVE_MULTI})")
    ap.add_argument("--prefill-short", type=int, default=4096,
                    help="rows to prefill that count as short for --prefill-share-min (also the cut-in limit of the "
                         "queue-aware split)")
    ap.add_argument("--bg-archive", type=int, default=64,
                    help="MB per GPU per step of archiving idle conversations to host memory while "
                         "the server is idle (0 = off: a conversation is archived only when its slot "
                         "is taken, on that request's path)")
    ap.add_argument("--prefill-aging", type=float, default=4000,
                    help="queue order: least prefill work first, every second of waiting counts "
                         "as this many tokens (0 = pure shortest-first)")
    ap.add_argument("--burst-wait", type=float, default=5.0,
                    help="ms: on an idle server, the first request of a burst waits until none has arrived for this long "
                         "(at most 30 ms) so the burst shares one prefill batch (0 = start at once)")
    ap.add_argument("--preempt-max", type=int, default=None,
                    help="a queued request with at most this many tokens to prefill (a tool turn "
                         "of a cached conversation) is started between the chunks of a long "
                         "prefill in progress (0 = off; default 1024, Flash-Next with --long-share > 0: 8192)")
    ap.add_argument("--preempt-min", type=int, default=8192,
                    help="only a prefill with at least this many tokens left is cut in on, and "
                         "at most once per this many tokens of its progress (27B; Flash-Next with --long-share 0)")
    ap.add_argument("--long-share", type=float, default=None,
                    help="Flash-Next shared prefill batches: a request up to --preempt-max tokens joins the next batch "
                         "at once and the longest prompt in flight keeps this share of the batch rows (default 0.5 where "
                         "passes are bound by host-backed expert copies, else 0; 0 = the old rule: cut-ins up to 1024 "
                         "tokens at most once per --preempt-min tokens of the long prompt)")
    ap.add_argument("--fill-passes", type=int, default=0,
                    help="Flash-Next shared prefill batches with --long-share > 0: 1 = the other prompts in flight take "
                         "each batch first, oldest first, and the longest prompt fills the rest of every pass, keeping at "
                         "least --long-share of its rows; 0 (default) = the per-pass credit rule (the long prompt leads "
                         "whole batches while it is owed passes)")
    ap.add_argument("--main-bonus", type=float, default=None, help=argparse.SUPPRESS)  # removed 11-12: accepted, ignored
    ap.add_argument("--pause-wait", type=float, default=PAUSE_WAIT,
                    help="a request that does not fit the KV pool pauses the most recently admitted decoding "
                         "sequences only after waiting this many seconds (and never while one is paused already)")
    ap.add_argument("--backfill-wait", type=float, default=30,
                    help="a queued request that does not fit the KV pool lets smaller ones that fit start "
                         "first until it has waited this many seconds (0 = strict order: it blocks the queue)")
    ap.add_argument("--main-agent-re", default=None,
                    help="regex for the main agent thread, searched in the system prompt and the tool names "
                         "(overrides the automatic detection; env QE_MAIN_AGENT_RE)")
    ap.add_argument("--sort-tools", type=int, default=1,
                    help="render the tools sorted by name with sorted JSON keys, so a client that reorders the same "
                         "tools between turns keeps the prompt cache (0 = the client's order)")
    ap.add_argument("--empty-retry", type=int, default=env_int("QE_EMPTY_RETRY", 2),
                    help="a non-streamed sampled reply that ends (EOS) with no text and no tool call (reasoning only, "
                         "or a tool call that does not parse) is sampled again up to N times: agent harnesses end the "
                         "task on such a turn. Never for streams, greedy (temperature 0) or seeded requests, "
                         "structured output or client stop sequences (0 = off); env QE_EMPTY_RETRY")
    ap.add_argument("--loop-guard-tokens", type=int, default=600,
                    help="end a reply whose last N+ tokens are one short fragment repeated (0 = off)")
    ap.add_argument("--presence-penalty", type=float, default=env_float("QE_PRESENCE_PENALTY", None),
                    help="presence penalty of sampled requests that send none (Claude Code's Anthropic API never "
                         "does), both modes (model card: thinking 0, non-thinking 1.5); env QE_PRESENCE_PENALTY")
    ap.add_argument("--frequency-penalty", type=float, default=env_float("QE_FREQUENCY_PENALTY", 0.0),
                    help="frequency penalty of sampled requests that send none; env QE_FREQUENCY_PENALTY")
    ap.add_argument("--loop-guard-turns", type=int, default=env_int("QE_LOOP_GUARD_TURNS", 3),
                    help="cross-turn loop guard: after N turns that repeat earlier (reply, tool result) turns of a "
                         "conversation the next turn runs with --loop-guard-penalty on the repeated reply's tokens "
                         "and no lookup drafts, again at 2N and 4N turns, then every 24 turns (0 = off, else 2 to 24); "
                         "env QE_LOOP_GUARD_TURNS")
    ap.add_argument("--loop-guard-penalty", type=float,
                    default=env_float("QE_LOOP_GUARD_PENALTY", 1.5),
                    help="presence penalty of a guarded turn (2.0 from 2N repeated turns); env QE_LOOP_GUARD_PENALTY")
    ap.add_argument("--loop-guard-think", type=int, default=env_int("QE_LOOP_GUARD_THINK", 2048),
                    help="a guarded turn of a request without reasoning is generated with reasoning on, at most this "
                         "many reasoning tokens, on top of the client's max_tokens (0 = off); env QE_LOOP_GUARD_THINK")
    ap.add_argument("--loop-guard-note", type=int, default=env_int("QE_LOOP_GUARD_NOTE", 1),
                    help="guarded turn: append a server note to the latest tool result (the same call returned the "
                         "same result N times, change the approach); 0 = off; env QE_LOOP_GUARD_NOTE")
    ap.add_argument("--metrics-port", type=int, default=9393,
                    help="live monitoring (dashboard, qetop, /metrics) on this port; 0 = off")
    ap.add_argument("--metrics-host", default="127.0.0.1")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--disk-cache", default="",
                    help="directory of a persistent prompt cache surviving restarts (default off: "
                         "conversations live in GPU slots and host memory only)")
    ap.add_argument("--stats-file", default=STATS_DEFAULT,
                    help="all-time monitoring totals (dashboard)")
    ap.add_argument("--disk-cache-gb", type=float, default=200)
    ap.add_argument("--persist-idle", type=float, default=120,
                    help="Flash-Next only: seconds idle before live conversations are saved to its disk cache; "
                         "Qwen3.8-27B writes on explicit flush or shutdown")
    ap.add_argument("--disk-eager", action="store_true",
                    help="Flash-Next: write each conversation after every reply instead of only at --persist-idle and shutdown; "
                         "Qwen3.8-27B ignores this flag and writes only on explicit flush or shutdown")
    ap.add_argument("--log-file", default=env_str("QE_LOG_FILE", "auto"),
                    help="persistent log: the server's whole output (also the engine's) is appended to this file with "
                         "a timestamp per line and survives crashes and restarts (auto: "
                         "~/.cache/qengine/logs/<served-name>.log; '' or 0: off); env QE_LOG_FILE (0: off, empty: unset)")
    ap.add_argument("--log-mb", type=float, default=env_float("QE_LOG_MB", 64.0),
                    help="size of the persistent log before it is rotated (3 old files are kept); env QE_LOG_MB")
    env0 = dict(os.environ)  # [feature-matrix] the environment as started (before the server sets its own variables)
    args = ap.parse_args(argv)
    args.given = given_flags(ap, argv)
    # (argparse also takes an unambiguous abbreviation: --max-c, --max-ct; review shared_server L9)
    args.max_ctx_given = any((lambda k: k.startswith("--max-c") and "--max-ctx".startswith(k))(x.split("=", 1)[0])
                             for x in (argv or sys.argv[1:]))
    if args.loop_guard_turns > 0 and not 2 <= args.loop_guard_turns <= loop_guard.WINDOW:
        # 1 flags every reply with a call (a reply that repeats nothing is a stretch of one), above the window nothing
        # ever fires (review 2 L7). The flag is refused; the env value warns and keeps the default (as qe_env does)
        if any(x == "--loop-guard-turns" or x.startswith("--loop-guard-turns=") for x in (argv or sys.argv[1:])):
            ap.error(f"--loop-guard-turns {args.loop_guard_turns}: 0 (off) or 2 to {loop_guard.WINDOW}")
        print(f"[env] warning: QE_LOOP_GUARD_TURNS={args.loop_guard_turns} is not 0 (off) or 2 to {loop_guard.WINDOW}, "
              f"using the default 3", file=sys.stderr, flush=True)
        args.loop_guard_turns = 3
    if args.main_bonus is not None:  # (review M2: old command lines keep starting)
        print("[sched] --main-bonus is ignored: no main-thread priority since 2026-11-12 (every conversation alike)", flush=True)
    resolve_model_args(args)
    # [feature-matrix] flags / variables that have no effect for this model: logged by main() after the log starts
    args.ignored_start = ignored_settings(args.profile.family, args.given, env0, args=args) + getattr(args, "ink_lines", [])
    args.env0 = env0
    if not args.template:
        args.template = os.path.join(args.model, "chat_template.jinja")
    args.think = bool(args.think)
    try:
        args.thinking_budget = BudgetMap.parse(args.thinking_budget)
    except ValueError as ex:
        ap.error(f"--thinking-budget / QE_THINKING_BUDGET: {ex}")
    if args.reasoning_effort is not None:
        args.reasoning_effort = args.reasoning_effort.strip().lower() or None  # '' = unset, like the env var
    if args.reasoning_effort is not None and args.reasoning_effort not in KNOWN_EFFORTS + CLIENT_EFFORTS + (NO_EFFORT,):
        print(f"[server] warning: --reasoning-effort {args.reasoning_effort!r} is not one of "
              f"{', '.join(KNOWN_EFFORTS + CLIENT_EFFORTS + (NO_EFFORT,))}: the template renders it as medium",
              flush=True)
    # the MTP head fine-tuned on the engine's own answers: +8% accepted drafts
    ft = os.path.join(args.model, "model_mtp_ft.safetensors")
    # --lsa wins over $QE_LSA (the engine reads $QE_LSA as the map path); auto / a .pt resolve in main() (lsa_map.py)
    from_env = args.lsa is None
    if from_env:
        args.lsa = os.environ.get("QE_LSA")
    if args.lsa is not None:
        import lsa_map
        spec = args.lsa.strip()
        if spec.lower() in lsa_map.OFF:
            os.environ.pop("QE_LSA", None)
            args.lsa = None
        elif spec.lower() in lsa_map.AUTO:
            os.environ.pop("QE_LSA", None)
            args.lsa = "auto"
        elif args.profile.is_flash:  # (Flash-Next ignores the map; an explicit missing / wrong file stops as before)
            if not from_env and not os.path.isfile(spec):
                sys.exit(f"--lsa: no such file {spec}")
            if not from_env and not lsa_map.is_safetensors(spec):
                sys.exit(f"--lsa: {spec} is not a safetensors file")
            os.environ["QE_LSA"] = os.path.abspath(spec)
        elif from_env and not lsa_map.is_pt(spec):
            pass  # $QE_LSA=<path> as before: the engine checks it (a bad map: `LSA off: map ...`, full attention)
        else:
            try:  # --lsa PATH: checked now, SystemExit as before; a released .pt is converted into the cache
                args.lsa = lsa_map.resolve(spec, args.model)
            except SystemExit as ex:
                if not from_env:
                    raise
                print(f"[server] LSA: off: $QE_LSA {ex}; the server starts with full attention", flush=True)
                args.lsa = None
                os.environ.pop("QE_LSA", None)
            else:
                os.environ["QE_LSA"] = args.lsa
    if args.mtp_file:
        os.environ["QE_MTP_FILE"] = args.mtp_file
    elif env_str("QE_MTP_FILE") is None and os.path.exists(ft):
        import assets  # 27B INT8 checkpoints keep their own head unless QE_INT8_MTP_FT=1 (Flash-Next's D2 has INT8 groups too: unchanged)
        if args.profile.is_flash or assets.use_mtp_ft(args.model):
            os.environ["QE_MTP_FILE"] = ft
    if not args.disk_cache and not args.profile.is_flash:  # tiered store (QE_CACHE_RAM_DIR / QE_CACHE_NVME_DIR) alone enables it
        args.disk_cache = env_str("QE_CACHE_RAM_DIR") or env_str("QE_CACHE_NVME_DIR") or ""
    if args.disk_cache:  # (also the directory of the start-up cache, comm_cache.h: on Flash-Next too)
        os.environ["QE_DISK_CACHE"] = args.disk_cache
        os.environ["QE_DISK_CACHE_GB"] = str(args.disk_cache_gb)
    # Flash-Next: its disk tier has its own variables. QE_DISK_CACHE alone only moves the start-up cache there (documented),
    # so setting it never turns the tier on; without the flag it is off
    os.environ.pop("FLASH_DISK_CACHE", None)
    os.environ.pop("FLASH_DISK_EAGER", None)
    os.environ.pop("QE_DISK_EAGER", None)
    if args.disk_cache and args.disk_eager and not args.profile.is_flash:
        print("[settings] --disk-eager is ignored for Qwen3.8-27B; its archive writes are event-triggered", flush=True)
    if args.disk_cache and args.profile.is_flash:
        os.environ["FLASH_DISK_CACHE"] = args.disk_cache
        os.environ["FLASH_DISK_CACHE_GB"] = str(args.disk_cache_gb)
        if args.disk_eager:
            os.environ["FLASH_DISK_EAGER"] = "1"
    if args.disk_eager and not args.disk_cache:
        print("[settings] --disk-eager has no effect without --disk-cache DIR", flush=True)
    elif args.disk_eager and not args.bg_archive:  # (review L3: the copy after a reply is the idle archiver's)
        print("[settings] --disk-eager has no effect with --bg-archive 0 (the idle archiver makes the copy it writes)", flush=True)
    return args


def start_log(args):
    """The persistent log (server/logtee.py), before the engine loads; a header with the build and settings."""
    lf = args.log_file
    if not lf or lf in ("0", "off", "none"):
        return
    import logtee
    import sys
    path = logtee.default_path(args.served_name or "qengine") if lf == "auto" else os.path.expanduser(lf)
    version, build = version_info(args.engine_lib or env_str("QE_LIB"))
    env = " ".join(f"{k}={v}" for k, v in sorted(os.environ.items())
                   if k.startswith(("QE_", "FLASH_", "CUDA_VISIBLE", "CUDA_MODULE")))
    header = (f"==== qengine server start: QEngine {version}, pid {os.getpid()}, build {build} ({os.path.realpath(ROOT)}), log {path}\n"
              f"argv: {' '.join(sys.argv)}\nenv: {env}")
    try:
        if env_str("FLASH_PAR_FALLBACK"):  # (the engine restarted itself in pp: the first start's tee is still running)
            logtee.reattach(header)
        else:
            logtee.install(path, args.log_mb, 3, header)
    except Exception as ex:  # never keep the server from starting
        print(f"persistent log off: {ex}", flush=True)


def main():
    # DSV4 (DeepSeek-V4.1-Flash from a GGUF split set, e.g. Maya-S): its own server module (one sequence, DeepSeek
    # prompt format); the 27B / Flash-Next path below is unchanged
    # [shared-srv] since 2026-11-18 DSV4 runs in this server (model profile "dsv4", server/dsv4_engine.py);
    # QE_DSV4_LEGACY=1 = the off-switch: the old module as before
    if "--model" in sys.argv[1:-1] and env_str("QE_DSV4_LEGACY", "0") not in ("", "0"):
        md = sys.argv[sys.argv.index("--model") + 1]
        try:   # (the DSV4 modules are not in the public export: without them this path is skipped)
            import dsv4_gguf
        except ImportError:
            dsv4_gguf = None
        if dsv4_gguf is not None and dsv4_gguf.is_dsv4_dir(md):
            import dsv4_app
            return dsv4_app.main(sys.argv[1:], version_info)   # (version + build for qetop's header: [dsv4-qetop])
    args = parse_args()
    start_log(args)
    print("QEngine %s (build %s)" % version_info(args.engine_lib or env_str("QE_LIB")), flush=True)
    if not env_str("FLASH_PAR_FALLBACK"):  # (the pp restart: the first start logged them)
        for line in args.ignored_start:
            print(line, flush=True)
    if args.profile.is_glm:  # GLM (round 18 fix of the master merge): only the assets step it had on its branch; the
        import assets          # 27B checkpoint-format check refused GLM's sharded checkpoint, DFlash2 / LSA are 27B-only
        assets.ensure(args.model)
    elif getattr(args.profile, "is_dsv4", False):  # DSV4: GGUF weights, no assets
        pass
    elif getattr(args.profile, "is_inkling", False):  # [ink-srv-capi] Inkling 2: its own checkpoint (+ mtp.safetensors), no assets
        pass
    elif args.profile.is_gptoss:  # [srv-gptoss] gpt-oss: its own MXFP4 checkpoint (the engine checks it), no assets
        # [gptoss-rel1] features the gpt-oss engine does not offer in the server (1.5): said at the start, never a stop
        if env_str("GPTOSS_DFLASH"):  # (blocker 18) the server never drafts with it: loading it would only cost pool rows
            print(f"[server] gpt-oss: GPTOSS_DFLASH={env_str('GPTOSS_DFLASH')} ignored: the server does not use the DFlash "
                  "drafter yet (engine tool only); lookup drafts stay on", flush=True)
            os.environ.pop("GPTOSS_DFLASH", None)
        if getattr(args, "disk_cache", ""):
            print(f"[server] gpt-oss: --disk-cache {args.disk_cache} ignored: the gpt-oss engine keeps its prompt cache in "
                  "VRAM and host RAM only (lost at a restart)", flush=True)
            args.disk_cache = ""
    elif not args.profile.is_flash:  # 27B: tuned MTP head + draft vocabulary from the latest release if missing
        import assets
        why = assets.check_27b_format(args.model)
        if why:
            sys.exit(print(f"[server] {why}", flush=True) or 3)
        assets.ensure(args.model)
        import dflash_fetch  # DFlash2 drafter checkpoint: found or fetched once (pinned revision + sha256); never a stop
        dflash_fetch.resolve(args.model)
        if args.lsa == "auto":  # find / fetch / convert the released map; any failure: full attention, never a stop
            import lsa_map
            path = lsa_map.resolve("auto", args.model)
            if path:
                set_env("QE_LSA", path)  # (a fetch thread may still run: ENV_LOCK, review FX11-L1)
    try:  # kill -USR1 <pid>: Python stacks of every thread (the native ones: gdb -p <pid>)
        faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
    except Exception:
        pass
    try:
        gen = Generator(args)
    except EngineRefused as ex:  # (exit 3 = a refused start, as the engine's own load-time stops; review Flash-Next M7)
        print(f"qengine: {ex}", file=sys.stderr, flush=True)
        hard_exit(3)
    class Server(uvicorn.Server):  # SIGTERM / SIGINT: end the requests first, then uvicorn's wait for the streams
        def handle_exit(self, sig, frame):
            if not gen.stopping:
                gen.stop_requests()
            super().handle_exit(sig, frame)

    # uvicorn (>= 0.29) re-raises the SIGTERM / SIGINT it caught once its run() ends, against the handlers that were
    # in place before it: with the default ones the process died right there, so the conversations were never saved
    # to --disk-cache at shutdown (docker stop) and the stats were not written. A no-op handler takes that re-raise;
    # a signal during the save below ends the process at once (a second docker stop / Ctrl-C).
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: None)
    Server(uvicorn.Config(build_app(gen, args), host=args.host, port=args.port, log_level="warning")).run()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda n, f: hard_exit(128 + n))
    gen.metrics.save()
    # uvicorn returns after SIGTERM / SIGINT: save the live conversations before exiting
    if args.disk_cache:
        t0 = time.time()
        gen.run_on_engine(gen.engine.persist)
        # Flash-Next queues its files: wait for them (bounded: a hung disk must not hold the exit), then what a full archive
        # could not take before those writes let go of their memory
        flushed = gen.engine.disk_flush(DISK_FLUSH_S)
        if flushed and "qe_disk_flush" in gen.engine.fns:
            gen.run_on_engine(gen.engine.persist)
            flushed = gen.engine.disk_flush(DISK_FLUSH_S)
        if not flushed:
            print(f"shutdown: disk cache writes still running after {DISK_FLUSH_S:.0f}s, not waiting (the unfinished file is dropped at the next start)", flush=True)
        print(f"shutdown: slots saved in {time.time() - t0:.1f}s", flush=True)
    gen.engine.set_exit_hook(None)
    # end here, as the re-raised signal did before: no interpreter / CUDA teardown while engine threads still run
    sys.stdout.flush()
    sys.stderr.flush()
    hard_exit(0)


if __name__ == "__main__":
    main()
