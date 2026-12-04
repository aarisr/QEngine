// C API that server/engine.py binds (ctypes). libqengine (Qwen3.8-27B) exports all of it; another
// engine (Qwen3.8-Flash-Next: build/libqflash.so or a model switch inside libqengine) needs TIER 0
// and may add the optional groups one by one: the server checks which symbols exist at load time
// and falls back when a group is incomplete (prints "engine: optional C API not provided ...").
// All functions are called from ONE host thread (the server's scheduler). Token ids are int32.
// "slot" = a sequence slot (KV region + recurrent state); a one-slot engine uses slot 0.
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

// ======================================================= TIER 0: required (one sequence at a time)
// devices: CUDA ordinals "0,1,2"; max_t: requested max tokens per sequence (the engine may cap it,
// see qe_max_context); split: per-GPU weights "176,160,176" or "" (engine default). NULL on error.
void* qe_create(const char* model_dir, const char* devices, int max_t, const char* split);
void qe_destroy(void* e);
int qe_max_context(void* e);  // max prompt + reply tokens of one sequence
// Sampling of the current sequence (temperature <= 0: greedy). The server calls it right AFTER
// qe_start_begin (tier 2) or right BEFORE qe_start3 (tier 0): the parameters in force when a prompt
// starts (or set between start_begin and its first chunk) must apply to its first token and to
// every later step of that slot.
void qe_set_sampling(void* e, float temperature, float top_p, int top_k, float min_p, unsigned long long seed);
// Optional (both engines): presence / frequency penalty of the current sequence, called right after
// qe_set_sampling (which turns it off). Sampled rows only (temperature > 0): logit -= frequency * c +
// presence * (c > 0), c = occurrences of the token in the reply so far (+ the earlier verify rows of the
// step); the counts restart here with the n distinct seed tokens (each counts once; the server's loop
// guard passes the repeated reply). qe_set_no_lookup: no lookup drafts for the slot's reply (until its next start).
void qe_set_penalty(void* e, float presence, float frequency, const int* seed, int n);
void qe_set_no_lookup(void* e, int slot, int off);
// Prefill the prompt ids[0, n) and return the FIRST generated token (< 0: no room). The server
// re-sends the whole conversation every turn: reuse the longest cached prefix (at least the live
// sequence of the slot: previous prompt + the reply generated in it). k: max MTP drafts per step
// (0 = no MTP; the server passes --mtp-k). affinity: 64-bit conversation key (hash of the system
// prompt; a slot that served it before is preferred), hint: position of the end of the system part
// (a good snapshot point); both may be ignored.
int qe_start3(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint);
// One decode step of the current sequence: writes 1..k+1 tokens (out has room for 64) and returns
// how many. The first follows the token returned by start / the previous step. The engine does not
// have to stop at an end token: the server stops calling and releases the slot.
int qe_spec_step(void* e, int* out);
int qe_last_reused(void* e);  // prompt tokens taken from cache by the last start
int qe_last_slot(void* e);    // slot of the last start / start_finish
void qe_release(void* e, int slot);  // generation over; its tokens stay cached for the next turn
void qe_prefill_cancel(void* e, int slot);  // optional: the client of the slot's prompt in flight left; qe_release follows

// ======================================================= TIER 1: single functions (each optional)
int qe_vocab(void* e);                       // logits width (248320); else config.json vocab_size
int qe_num_slots(void* e);                   // default 1; > 1 requires tiers 2 + 3
long long qe_pool_tokens(
    void *e); // KV pool size in tokens, all slots together; default max_context
long long
qe_live_prefix_positions(void* e);           // KV pool size in tokens, all slots together; default max_context
int qe_kv_in_ram(void* e);                   // 1: the KV cache lives in host RAM (Flash-Next FLASH_KV=ram); default 0 (VRAM)
int qe_host_mem_info(void* e, char* buf, int n);  // the host-RAM plan at boot as JSON (/api/stats host_memory); -1: too small
int qe_can_admit(void* e, int n);            // a new n-token sequence fits now; default: a free slot and n <= max_context
int qe_pause_for(void* e, int n, int cls);  // pause decoding sequences of lower cls (lowest first, never a prefill; a
                                             // background caller cannot pause an interactive decoder) until a new n-token
                                             // sequence fits; 1: it fits now (nothing paused if it cannot)
int qe_class_admission_allowed(void* e, int cls, int reserved); // 1 if class may use another sequence seat
void qe_protect_ids(void* e, const int* ids, int n);  // [ink-archprot] the prompt the next qe_pause_for / qe_park makes room
                                             // for: its host-store source is kept if the copies fit without it (Inkling); optional
// park a decoding sequence (KV rows + recurrent state to a held host archive, slot released): handle >= 0, -1 refused;
// unpark it into any free slot bit-identically (no prefill): slot >= 0, -1 not now (retry), -2 unknown handle; *extra a
// token only when the held state could not serve (its row was prefilled); park_drop: a parked request ended (optional)
int qe_park(void* e, int slot);
int qe_unpark(void* e, int h, int k, int* extra);
void qe_park_drop(void* e, int h);
int qe_num_parked(void* e);
void qe_set_limit(void* e, int slot, int tokens);  // reply ends after `tokens` more tokens: verify only drafts that fit
double qe_warmup(void* e, int modes);        // pre-build graphs (bit0 greedy, bit1 sampling); seconds
void qe_reset(void* e);                      // forget all cached prefixes
void qe_set_lookahead(void* e, int on);      // 0 while another prompt's chunks interleave (no step queued ahead)
// the server's vision encoder launches between engine jobs (1 take, 0 give back the driver gate; Flash-Next, 27B): with
// --vision CUDA module loading is LAZY and a first launch can synchronize the context while collectives spin
int qe_drv_gate(int on);
// ignore_eos (benchmarks): steps of the slot accept rows past an EOS (GLM; the engine resets it when the slot is released)
void qe_set_ignore_eos(void* e, int slot, int on);
// a finished answer (token ids) into the global lookup corpus (FLASH_CORPUS; drafts across requests)
void qe_lookup_corpus(void* e, const int* ids, int n);
// fn(reason) runs on an engine thread (at most QE_EXIT_HOOK_S seconds) right before the engine ends the process on a fatal
// error (a stall, a CUDA error) so the server can fail its open requests; it must not call into the engine
void qe_set_exit_hook(void (*f)(const char*));

// ======================================================= TIER 2 "chunked": prefill in chunks (all or none)
// start_begin returns the slot (< 0: no room); then prefill_more[_slot] until it returns 1, then
// start_finish[_slot] returns the first token (qe_last_reused / qe_last_slot updated). Up to 2
// prompts in flight; the _slot variants address one of them, the plain ones the newest.
// img/img_rows/rope3/delta: image rows (vision), NULL/0 for text.
int qe_start_begin(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint,
                   const void* img, int img_rows, const int* rope3, int delta);
int qe_prefill_more(void* e, int budget);
int qe_start_finish(void* e);
int qe_prefill_more_slot(void* e, int slot, int budget);
int qe_start_finish_slot(void* e, int slot);
int qe_num_prefills(void* e);
int qe_prefill_pos(void* e, int slot);  // prompt rows prefilled so far, -1 if none in flight
// several prompts in flight in one batch (batched prefill; Flash-Next): rows of the prompts on slots[] (priority order)
// up to budget rows; done[i] = 1: prompt i complete (start_finish_slot next). Returns the prompts that got rows, 0: no
// shared batch (the caller prefills them one by one)
int qe_prefill_multi(void* e, const int* slots, int n, int budget, int* done);
int qe_prefill_multi_caps(void* e, const int* slots, int nslots, int budget, int* done, const int* caps);  // caps[i] > 0: at most that many rows of prompt i (whole 512-row chunks)
int qe_conv_list(void* e, long long* out, int max);  // known conversations, LRU first: id, tokens, slot (-1 archive), idle ms, tick, generating
int qe_prefill_pass_bound(void* e);  // 1: a prefill pass costs the PCIe copy of the host-backed experts (big batches pay)
int qe_prefill_chunk(void* e);  // gpt-oss: rows of one engine prefill pass (a longer call runs as equal passes of <= this)

// ======================================================= TIER 3 "batch": concurrent sequences (all or none)
void qe_set_concurrent(void* e, int on);  // 1: starts do not release the other slots
void qe_resume(void* e, int slot);        // make slot current for qe_spec_step
// one step of n active slots together: out[i * 64 ..] gets cnt[i] tokens of slots[i] (n <= 32)
void qe_step_batch(void* e, const int* slots, int n, int* out, int* cnt);

// ======================================================= TIER 4 "cache": prompt cache bookkeeping (all or none)
int qe_probe_cached(void* e, const int* ids, int n);  // tokens a start would reuse, no side effects
void qe_set_prio(void* e, int slot, int prio);        // eviction value 0 finished, 1 normal, 2 main agent
void qe_set_class(void* e, int slot, int cls);      // request class 0 interactive, 1 background; separate from prio
int qe_num_pinned(void* e);
int qe_last_copied(void* e);        // prompt tokens of the last start copied from another slot
int qe_last_from_archive(void* e);  // last start restored from the host archive
int qe_snapshot_reply_end(void* e, int slot);  // save the DeltaNet state at this completed reply's end (Qwen3.8-27B); 1 = saved

// ======================================================= TIER 5 "archive": host / disk archive (all or none)
int qe_archive_more(void* e, long long budget);  // archive idle slots, ~budget bytes/GPU; 1 = nothing left
void qe_mem_guard(void* e);  // host memory pressure: the archive gives memory back below MemAvailable - margin (call ~1/s)
void qe_mem_pressure(void* e);  // only the host-memory part of qe_mem_guard (the server's idle persist wait)
void qe_persist(void* e);
int qe_num_archives(void* e);
int qe_num_disk_archives(void* e);
int qe_disk_flush(void* e, double seconds);  // optional (Flash-Next): wait for the queued disk cache files; 1 = all written
long long qe_archive_flush(void* e, long long max_bytes);  // persist the hottest archived checkpoints up to max_bytes; the bytes written
long long qe_archive_flush_tier(void* e, long long max_bytes, int tier);  // the same to only that tier (tier < 0: RAM first, then NVMe)
long long qe_archive_flush_until(void* e, long long max_bytes, int tier, double deadline_s);  // the same, no file starts that would not finish by the deadline
void qe_set_session(void* e, unsigned long long session, long long ttl_s);  // tag the next start's conversation with session (0: none) and a TTL (seconds; <= 0: no expiry)
long long qe_archive_delete_session(void* e, unsigned long long session);  // drop the session's archives (memory copies and files); the bytes freed
int qe_archive_gc(void* e);  // drop the archives whose TTL ran out; the archives dropped
int qe_num_tiers(void* e);  // writable archive tiers (0: this engine has no store)
const char* qe_tier_name(void* e, int i);  // name of tier i ("ram", "nvme")
int qe_tier_info(void* e, int i, double* out);  // out[4] = {bytes, objects, evictions, cap} of tier i; 1 = valid, 0 = out of range

// ======================================================= TIER 6 "monitor" (all or none; dashboard)
void qe_slot_info(void* e, int i, long long* out);  // {offset, capacity, cached tokens, active, last use, prio}
void qe_archive_info(void* e, double* out);         // {ram n, ram bytes, disk n, disk bytes, pinned bytes, pinned used}
void qe_pool_counters(void* e, long long* out);     // {grow, move, evict}
void qe_background_pause_stats(void* e, long long* count, double* seconds);
int qe_par_info(void* e, char* buf, int n);  // the parallel mode of the run (FLASH_PAR) as JSON (mode, probe, model estimates; mode B adds its prompt counters); bytes written, -1 too small
int qe_graph_info(void* e, char* buf, int n);  // the cached CUDA graphs per card as JSON (estimated / peak MB, budget FLASH_GRAPH_MB, destroyed, OOMs, eager fallbacks); safe while running
long long qe_fault_count(void* e);  // NaN guard faults so far (each failed one request)
int qe_slot_fault(void* e, int slot, char* buf, int n);  // the slot's NaN guard message (at most n bytes); 1 = read (cleared on read), 0: none

// ======================================================= TIER 7 "stops": exact stop-sequence cut (all or none)
void qe_watch_stops(void* e, int slot, int on);  // keep next-step drafts (qe_drafts) and the undo of the last step
void qe_set_no_ahead(void* e, int slot, int on); // no step queued ahead of the one in flight
int qe_drafts(void* e, int slot, int* out);      // drafts the next step verifies (<= 64)
int qe_trim(void* e, int slot, int pos);         // end the slot's tokens at pos (within its last step): 1 = done

// ======================================================= TIER 8 "grammar": structured output (all or none + qe_vocab)
unsigned* qe_mask_buffer(void* e, int slot);  // pinned [8][(vocab + 31) / 32] allowed-token bitmasks
int* qe_spec_io(void* e, int slot);           // pinned int[32]: [0] model drafts n, [1..] drafts; [16] n to verify, [17..]
void qe_constrain(void* e, int slot, int on);
int qe_constrained(void* e, int slot);
// Optional (both Qwen engines; [tool-choice-ban], the server's tool_choice none): a static token ban of a slot, called
// after qe_start_begin. ids[0, n) are never chosen for the slot's reply by the target head (greedy argmax, sampling with
// the banned tokens' probability 0 and the rest renormalised, draft acceptance: a draft with a banned token is rejected
// like any mismatch), on the slot's normal decode path (batched, queued ahead, lookup / MTP / block drafts; not a
// constrained slot). n = 0 clears it; the next qe_start_begin and qe_release clear it too. Without any ban the engines
// run exactly as without this function. At most 7 ids (Flash-Next keeps 7 per card; more are refused with a log line).
void qe_ban_tokens(void* e, int slot, const int* ids, int n);

// ======================================================= TIER "logprobs" (both, + the grammar tier): OpenAI logprobs
// A constrained slot (qe_constrain first; off with it) keeps the target head's raw logits, before the mask, in a per-slot
// host buffer. qe_logits_read: row of the slot's last step in token order (row i: what emitted token i was chosen from;
// after a start: row 0, the prompt end); returns the vocabulary size, 0: bad row.
void qe_logits_capture(void* e, int slot, int on);
int qe_logits_read(void* e, int slot, int row, float* out);

// ======================================================= TIER 9 "vision" (+ qe_start_begin)
int qe_start_mm(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint,
                const void* img, int img_rows, const int* rope3, int delta);

// ======================================================= TIER 10 "steering": activation steering (each optional)
// Vectors are loaded at qe_create (QE_STEER=<file.gguf>, QE_STEER_DIR=<dir>, QE_STEER_DEFAULT=<name>).
// qe_set_steering: the next start's vector (index in qe_steer_info, -1 off, -2 the server default) and scale
// (multiplies the sidecar scale); sticky; the engine keys its prefix reuse / checkpoints / archive by the selection.
int qe_set_steering(void* e, int vec, float scale);  // 0, or -1 for a bad index / scale
// the same with a per-request mode (-1 the vector's default, 0 add, 1 project) and layer range (lo, hi; -1, -1: the
// mode's default, else inside the vector's file_layers); the key is (vector, mode, layers, scale). 0, or -1 (unchanged)
int qe_set_steering_ex(void* e, int vec, float scale, int mode, int lo, int hi);
// JSON {"default": name|null, "vectors": [{name, mode, layers, scale (the defaults), file_layers, modes: {add|project:
// {layers, scale}}, description, intended, file}]}
const char* qe_steer_info(void* e);
// mean layer-output residual over positions [r0, n) of an unsteered scratch prefill -> out[layers][hidden]
int qe_capture(void* e, const int* ids, int n, int r0, float* out);

// ======================================================= TIER 11 "stats": per-request statistics (optional)
// draft statistics of a slot since its creation: out[5] = {verify steps, MTP drafted, MTP accepted, lookup drafted,
// lookup accepted}; the server prints their difference over a request (server/engine_stats.py, QE_STATS_LOG)
void qe_draft_stats(void* e, int slot, long long* out);
// engine-wide adaptive verification counters since the engine started: out[8] = {block verifications, block drafts
// verified, block drafts accepted, shared MTP verifications, MTP drafts verified, MTP drafts accepted, MTP drafts an even
// split would have verified, plans}; the server's /metrics exports them (27B only; absent in other engine libraries)
void qe_adapt_stats(void* e, long long* out);
void qe_restore_stats(void* e, long long* hits, long long* tokens);  // archive restore counters since the start: total hits and tokens
void qe_restore_stats_by_source(void* e, long long* own_hits, long long* own_tokens, long long* sib_hits, long long* sib_tokens);  // the same split own vs sibling arm
void qe_restore_stats_for_tier(void* e, const char* tier, long long* own_hits, long long* own_tokens,
                               long long* sib_hits, long long* sib_tokens);  // source split for any configured tier
void qe_restore_discard_stats(void* e, const char* reason, long long* count);  // selected restore attempts discarded
void qe_restore_stats_by_source_tier(void* e, long long* own_ram_hits, long long* own_ram_tokens,
                                     long long* own_disk_hits, long long* own_disk_tokens,
                                     long long* sib_ram_hits, long long* sib_ram_tokens,
                                     long long* sib_disk_hits, long long* sib_disk_tokens);  // legacy fixed-tier split
void qe_sibling_stats(void* e, long long* indexed, long long* rescans);  // the sibling (read-only) store: archives indexed, idle rescans done

#ifdef __cplusplus
}
#endif
