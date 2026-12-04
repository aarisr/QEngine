// CPU mock of the engine C API (server/qe_capi.h, TIER 0, plus TIER 1 unless -DMOCK_TIER0) for the
// server's end-to-end HTTP test (tests/test_server_mock.py). No GPU. Replies are scripted:
//   QE_MOCK_SCRIPT  file, one reply per line as comma-separated token ids (used in turn, cyclic)
//   QE_MOCK_LOG     file: every start appends "P <n> <reused> <ids...>", every set_sampling "S t p k"
// Prefix reuse is modelled like the engine's live sequence: reused = common prefix with the
// previous prompt + its generated tokens (at most n - 1).
//   gcc -O2 -shared -fPIC -o mock.so tests/mock_engine.c [-DMOCK_TIER0] [-DMOCK_GRAMMAR]
// -DMOCK_GRAMMAR adds the grammar tier (TIER 8) the forced close of <think> uses (tests/test_think_budget.py): a
// constrained step emits, per row, the one token its mask allows (else the script's), verifying the caller's drafts;
// after an emitted </think> (248069) the script goes on after its own </think> (the model moves on to its answer).
// QE_MOCK_MASK=<end token id> (tests/test_tool_choice.py) makes the constrained steps mask-aware: a forced token equal to
// the script's next one moves the script on, and a script token outside its row's mask ends the reply with that end
// token (or, if the mask does not allow it either, emits the row's lowest allowed token).
// -DMOCK_BAN (with -DMOCK_GRAMMAR) adds qe_ban_tokens ([tool-choice-ban]): an unconstrained step (and the first token)
// that reaches a banned script token emits QE_MOCK_MASK (the end token) in its place and ends there; the log gets
// "B <n>" for every call (n banned ids, 0: cleared).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>


// TIER 4 / 5 / 6 / 11 additions for the server's scheduler tests: priority classes (qe_set_class ...
// qe_pool_counters), the fake archive store under QE_MOCK_ARCHIVE_DIR (archives.log = persisted archives,
// next = a non-empty file while qe_archive_more has more to archive; QE_MOCK_RESTORE_N / QE_MOCK_RESTORE_TIER:
// the next N starts are archive restores, tier ram/disk) and admission slots (QE_MOCK_SLOTS, default 1:
// qe_can_admit is also gated on the active starts below it). Log lines, on the same QE_MOCK_LOG file:
// "S <seq>" at a start3 (seq = start number of the engine), "R <seq>" at release, "RESTORE <n>" at a start
// that restored from the archive (n tokens), "C <cls>", "CA <cls>", "P <n> <cls>", "RES", "CANCEL",
// "PERSIST", "FLUSH".
typedef struct {
    int max_t, k, reused, nseq, cap;
    int* seq;
    int** replies;
    int* rlen;
    int nrep, next, cur, rpos, limit, starts, cls, arch, max_slots;
    FILE* log;
#ifdef MOCK_GRAMMAR
    unsigned* mask;
    int io[32];
    int con, ncon, stepc;
#endif
#ifdef MOCK_BAN
    int ban[8], nban;
#endif
} Mock;
static void push(Mock* m, int t) {
    if (m->nseq == m->cap) {
        m->cap = m->cap ? m->cap * 2 : 4096;
        m->seq = realloc(m->seq, sizeof(int) * m->cap);
    }
    m->seq[m->nseq++] = t;
}
#ifdef MOCK_BAN
static int banned(const Mock* m, int t) {
    for (int i = 0; i < m->nban; i++)
        if (m->ban[i] == t) return 1;
    return 0;
}
#endif

static int n_active;     // (active sequences: start3 admits one, release frees it; qe_can_admit counts them)
static int restore_used; // (QE_MOCK_RESTORE_N: starts already marked as archive restores)
static long long rs_hits, rs_tokens, rs_own_hits, rs_own_tokens, rs_or_h, rs_or_t, rs_od_h, rs_od_t;

static int archive_dir(char* buf, int n) {
    const char* d = getenv("QE_MOCK_ARCHIVE_DIR");
    if (!d || !*d) return 0;
    snprintf(buf, n, "%s", d);
    return 1;
}

static int file_lines(const char* path) {  // lines of a file (0 when absent)
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    int c = 0;
    char buf[4096];
    while (fgets(buf, sizeof buf, f)) c++;
    fclose(f);
    return c;
}

static int file_nonempty(const char* path) {
    struct stat st;
    return !stat(path, &st) && st.st_size > 0;
}

void* qe_create(const char* model_dir, const char* devices, int max_t, const char* split) {
    (void)model_dir, (void)devices, (void)split;
    Mock* m = calloc(1, sizeof(Mock));
    m->max_t = max_t > 0 ? max_t : 262144;
    const char* sp = getenv("QE_MOCK_SCRIPT");
    const char* sl = getenv("QE_MOCK_SLOTS");
    m->max_slots = sl && *sl ? atoi(sl) : 1;
    FILE* f = sp ? fopen(sp, "r") : NULL;
    if (!f) return NULL;
    char* line = NULL;
    size_t sz = 0;
    while (getline(&line, &sz, f) > 0) {
        int n = 0, cap = 64, *r = malloc(sizeof(int) * cap);
        for (char* p = strtok(line, ",\n"); p; p = strtok(NULL, ",\n")) {
            if (n == cap) r = realloc(r, sizeof(int) * (cap *= 2));
            r[n++] = atoi(p);
        }
        if (!n) { free(r); continue; }
        m->replies = realloc(m->replies, sizeof(int*) * (m->nrep + 1));
        m->rlen = realloc(m->rlen, sizeof(int) * (m->nrep + 1));
        m->replies[m->nrep] = r;
        m->rlen[m->nrep++] = n;
    }
    free(line);
    fclose(f);
    const char* lp = getenv("QE_MOCK_LOG");
    m->log = lp ? fopen(lp, "a") : NULL;
    return m->nrep ? m : NULL;
}
void qe_destroy(void* e) { free(e); }
int qe_max_context(void* e) { return ((Mock*)e)->max_t; }
void qe_set_sampling(void* e, float t, float p, int k, float mp, unsigned long long seed) {
    Mock* m = e;
    (void)mp, (void)seed;
    if (m->log) fprintf(m->log, "S %.3f %.3f %d\n", t, p, k), fflush(m->log);
}
#ifdef MOCK_GRAMMAR
static int mask_pick(Mock* m, int row);
#endif
int qe_start3(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint) {
    Mock* m = e;
    (void)affinity, (void)hint;
    if (n <= 0 || n > m->max_t) return -1;
    n_active++;
    m->starts++;
    m->arch = 0;
    const char* rn = getenv("QE_MOCK_RESTORE_N");
    if (rn && *rn) {  // (QE_MOCK_RESTORE_N: the next N starts restore from the archive)
        const int budget = atoi(rn);
        if (restore_used < budget) {
            restore_used++;
            const char* rt = getenv("QE_MOCK_RESTORE_TIER");
            int tier = rt && *rt ? atoi(rt) : 0;
            if (tier < 0 || tier > 1) tier = 0;
            rs_hits++, rs_tokens += n, rs_own_hits++, rs_own_tokens += n;
            if (tier) rs_od_h++, rs_od_t += n;
            else rs_or_h++, rs_or_t += n;
            m->arch = 1;
        }
    }
    if (m->log) {
        fprintf(m->log, "ST %d\n", m->starts);
        if (m->arch) fprintf(m->log, "RESTORE %d\n", n);
        fflush(m->log);
    }
    int l = 0;
    while (l < m->nseq && l < n && m->seq[l] == ids[l]) l++;
    m->reused = l < n ? l : n - 1;
    m->nseq = 0;
    for (int i = 0; i < n; i++) push(m, ids[i]);
    if (m->log) {
        fprintf(m->log, "P %d %d", n, m->reused);
        for (int i = 0; i < n; i++) fprintf(m->log, " %d", ids[i]);
        fprintf(m->log, "\n");
        fflush(m->log);
    }
    m->k = k;
    m->limit = 0;
    m->cur = m->next++ % m->nrep;
#ifdef MOCK_GRAMMAR
    m->stepc = 1;
    if (m->con && getenv("QE_MOCK_MASK") && *getenv("QE_MOCK_MASK")) {  // (constrained before the start: row 0 applies)
        m->rpos = 0;
        int t = mask_pick(m, 0);
        push(m, t);
        return t;
    }
#endif
    m->rpos = 1;
#ifdef MOCK_BAN
    if (m->nban && banned(m, m->replies[m->cur][0])) {
        const int t = atoi(getenv("QE_MOCK_MASK"));
        push(m, t);
        return t;
    }
#endif
    push(m, m->replies[m->cur][0]);
    return m->replies[m->cur][0];
}
#ifdef MOCK_GRAMMAR
#define MOCK_WORDS ((248320 + 31) / 32)
static int one_bit(const unsigned* row) {  // the only allowed token of a mask row, else -1
    int t = -1;
    for (int w = 0; w < MOCK_WORDS; w++)
        if (row[w]) {
            if (t >= 0 || (row[w] & (row[w] - 1))) return -1;
            t = w * 32 + __builtin_ctz(row[w]);
        }
    return t;
}
static int allowed_bit(const unsigned* row, int t) { return t >= 0 && t < 32 * MOCK_WORDS && ((row[t >> 5] >> (t & 31)) & 1); }
static int mask_pick(Mock* m, int row) {  // the token a constrained row emits (see QE_MOCK_MASK above)
    const int* r = m->replies[m->cur];
    const char* mk = getenv("QE_MOCK_MASK");
    const int mask_eos = mk && *mk ? atoi(mk) : -1;
    const unsigned* mrow = m->mask + (size_t)row * MOCK_WORDS;
    int t = one_bit(mrow);
    if (t >= 0 && mask_eos >= 0 && m->rpos < m->rlen[m->cur] && r[m->rpos] == t) m->rpos++;
    if (t < 0) {
        t = m->rpos < m->rlen[m->cur] ? r[m->rpos++] : r[m->rlen[m->cur] - 1];
        if (mask_eos >= 0 && !allowed_bit(mrow, t)) {
            if (allowed_bit(mrow, mask_eos)) t = mask_eos;
            else for (t = 0; t < 32 * MOCK_WORDS && !allowed_bit(mrow, t); t++) {}
        }
    }
    return t;
}
static int think_end_token(void) {
    const char* value = getenv("QE_MOCK_THINK_END");
    return value && *value ? atoi(value) : 248069;
}
static int con_step(Mock* m, int* out) {
    const int* r = m->replies[m->cur];
    int end = think_end_token();
    int kv = m->io[16] < 0 ? 0 : m->io[16] > 7 ? 7 : m->io[16];
    if (m->k <= 0) kv = 0;
    if (m->limit > 0 && kv + 1 > m->limit) kv = m->limit - 1;
    int c = 0;
    for (int row = 0; row <= kv; row++) {
        int t = mask_pick(m, row);
        out[c++] = t;
        push(m, t);
        if (t == end)  // forced </think>: the scripted reply continues after its own
            for (int i = m->rpos; i < m->rlen[m->cur]; i++)
                if (r[i] == end) { m->rpos = i + 1; break; }
        if (row < kv && t != m->io[17 + row]) break;  // a draft the row did not confirm
    }
    m->io[0] = 0;
    m->ncon++;
    m->stepc = c;
    if (m->limit > 0) m->limit -= c;
    return c;
}
#endif
int qe_spec_step(void* e, int* out) {
    Mock* m = e;
    const char* step_ms = getenv("QE_MOCK_STEP_MS");  // (a reply that takes time, for tests of what waits behind it)
    if (step_ms) usleep(atoi(step_ms) * 1000);
#ifdef MOCK_GRAMMAR
    if (m->con) return con_step(m, out);
#endif
    const int* r = m->replies[m->cur];
    int want = m->k > 0 ? 3 : 1;  // multi-token steps like accepted MTP drafts
    if (m->limit > 0 && want > m->limit) want = m->limit;
    int c = 0;
    for (; c < want; c++) {
        int t = m->rpos < m->rlen[m->cur] ? r[m->rpos++] : r[m->rlen[m->cur] - 1];
#ifdef MOCK_BAN
        if (m->nban && banned(m, t)) {  // the banned token never comes: the reply ends with the end token there
            t = atoi(getenv("QE_MOCK_MASK"));
            out[c++] = t;
            push(m, t);
            break;
        }
#endif
        out[c] = t;
        push(m, t);
    }
    if (m->limit > 0) m->limit -= c;
    return c;
}
int qe_last_reused(void* e) { return ((Mock*)e)->reused; }
int qe_last_slot(void* e) { (void)e; return 0; }
void qe_release(void* e, int slot) {
    (void)slot;
    Mock* m = e;
    if (n_active > 0) n_active--;
    if (m->log) fprintf(m->log, "R %d\n", m->starts), fflush(m->log);
#ifdef MOCK_BAN
    m->nban = 0;  // (the engines: qe_release and the next qe_start_begin clear it)
#endif
#ifdef MOCK_GRAMMAR
    m->con = 0;
    if (m->log && m->ncon) fprintf(m->log, "C %d\n", m->ncon), fflush(m->log);
    m->ncon = 0;
#endif
}

#ifndef MOCK_TIER0
int qe_vocab(void* e) { (void)e; return 248320; }
int qe_num_slots(void* e) { return ((Mock*)e)->max_slots; }
long long qe_pool_tokens(void* e) { const char* v = getenv("QE_MOCK_POOL_NOW"); return v ? atoll(v) : ((Mock*)e)->max_t; }  // (QE_MOCK_POOL_NOW: the pool has shrunk to this)
int qe_kv_in_ram(void* e) { (void)e; const char* v = getenv("QE_MOCK_KV_RAM"); return v && *v == '1'; }
int qe_can_admit(void* e, int n) { return n <= ((Mock*)e)->max_t && !getenv("QE_MOCK_NO_ADMIT") && n_active < ((Mock*)e)->max_slots; }
void qe_set_limit(void* e, int slot, int tokens) { (void)slot; ((Mock*)e)->limit = tokens; }
double qe_warmup(void* e, int modes) { (void)e, (void)modes; return 0.0; }
void qe_reset(void* e) { ((Mock*)e)->nseq = 0; }
#endif

#ifdef MOCK_GRAMMAR
unsigned* qe_mask_buffer(void* e, int slot) {
    Mock* m = e;
    (void)slot;
    if (!m->mask) m->mask = calloc((size_t)8 * MOCK_WORDS, 4);
    return m->mask;
}
int* qe_spec_io(void* e, int slot) { (void)slot; return ((Mock*)e)->io; }
void qe_constrain(void* e, int slot, int on) {
    Mock* m = e;
    (void)slot;
    m->con = on != 0;
    if (on) m->io[0] = m->io[16] = 0;
    if (m->log) fprintf(m->log, "K %d\n", on), fflush(m->log);
}
int qe_constrained(void* e, int slot) { (void)slot; return ((Mock*)e)->con; }
#ifdef MOCK_BAN
void qe_ban_tokens(void* e, int slot, const int* ids, int n) {
    Mock* m = e;
    (void)slot;
    m->nban = 0;
    for (int i = 0; i < n && m->nban < 8; i++) m->ban[m->nban++] = ids[i];
    if (m->log) fprintf(m->log, "B %d\n", n), fflush(m->log);
}
#endif
// logprobs: raw logits of a row, fixed pattern around the token the row emitted (tests/test_server_mock.py check_logprobs)
void qe_logits_capture(void* e, int slot, int on) {
    Mock* m = e;
    (void)slot;
    if (m->log) fprintf(m->log, "L %d\n", on), fflush(m->log);
}
int qe_logits_read(void* e, int slot, int row, float* out) {
    Mock* m = e;
    (void)slot;
    if (row < 0 || row >= m->stepc) return 0;
    const int t = m->seq[m->nseq - m->stepc + row];
    for (int i = 0; i < 248320; i++) out[i] = -50.f;
    for (int i = 0; i < 30; i++) out[(t + i) % 248320] = 3.f - 0.5f * i;
    const char* lp = getenv("QE_MOCK_LP");  // nan: one NaN logit; allnan: no finite logit; norow: the read fails
    if (lp && !strcmp(lp, "norow")) return 0;
    if (lp && !strcmp(lp, "nan")) out[(t + 40) % 248320] = 0.f / 0.f;
    if (lp && !strcmp(lp, "allnan")) for (int i = 0; i < 248320; i++) out[i] = 0.f / 0.f;
    return 248320;
}
#endif

// TIER 4 / 5 / 6 / 11 for the server's scheduler tests: priority classes, the pause / resume pair and the
// fake archive store (see the header comment for the environment and the log lines).
void qe_set_class(void* e, int slot, int cls) {
    Mock* m = e;
    (void)slot;
    m->cls = cls;
    if (m->log) fprintf(m->log, "CL %d\n", cls), fflush(m->log);
}
int qe_class_admission_allowed(void* e, int cls, int reserved) {
    (void)reserved;
    Mock* m = e;
    if (m->log) fprintf(m->log, "CA %d\n", cls), fflush(m->log);
    return 1;
}
int qe_pause_for(void* e, int n, int cls) {
    Mock* m = e;
    if (m->log) fprintf(m->log, "PA %d %d\n", n, cls), fflush(m->log);  // the mock pauses nothing; it just records the pause
    return 0;
}
void qe_resume(void* e, int slot) {
    (void)slot;
    Mock* m = e;
    if (m->log) fprintf(m->log, "RES\n"), fflush(m->log);
}
void qe_prefill_cancel(void* e, int slot) {
    (void)slot;
    Mock* m = e;
    if (m->log) fprintf(m->log, "CANCEL\n"), fflush(m->log);
}
int qe_num_archives(void* e) {
    (void)e;
    char d[1024], p[1200];
    if (!archive_dir(d, sizeof d)) return 0;
    snprintf(p, sizeof p, "%s/archives.log", d);
    return file_lines(p);
}
int qe_num_disk_archives(void* e) {  // the mock writes its archives to the same file
    (void)e;
    char d[1024], p[1200];
    if (!archive_dir(d, sizeof d)) return 0;
    snprintf(p, sizeof p, "%s/archives.log", d);
    return file_lines(p);
}
int qe_archive_more(void* e, long long budget) {  // 1: nothing left (the test toggles $QE_MOCK_ARCHIVE_DIR/next)
    (void)budget;
    char d[1024], p[1200];
    if (!archive_dir(d, sizeof d)) return 0;
    snprintf(p, sizeof p, "%s/next", d);
    return file_nonempty(p);
}
void qe_persist(void* e) {
    char d[1024], p[1200];
    if (archive_dir(d, sizeof d)) {  // one archive entry per persist call
        snprintf(p, sizeof p, "%s/archives.log", d);
        FILE* f = fopen(p, "a");
        if (f) fprintf(f, "1\n"), fclose(f);
    }
    Mock* m = e;
    if (m->log) fprintf(m->log, "PERSIST\n"), fflush(m->log);
}
int qe_disk_flush(void* e, double seconds) {
    (void)seconds;
    Mock* m = e;
    if (m->log) fprintf(m->log, "FLUSH\n"), fflush(m->log);
    return 1;
}
int qe_num_tiers(void* e) {  // 0: this engine has no store (QE_MOCK_ARCHIVE_DIR unset)
    (void)e;
    char d[1024];
    return archive_dir(d, sizeof d) ? 2 : 0;
}
const char* qe_tier_name(void* e, int i) {
    (void)e;
    if (i == 0) return "ram";
    if (i == 1) return "disk";
    return NULL;
}
int qe_tier_info(void* e, int i, double* out) {  // out[4] = {bytes, objects, evictions, cap}
    (void)e;
    if (i < 0 || i > 1) return 0;
    char d[1024], p[1200];
    int n = 0;
    if (archive_dir(d, sizeof d)) {
        snprintf(p, sizeof p, "%s/archives.log", d);
        n = file_lines(p);
    }
    out[0] = (double)(n * 1048576);
    out[1] = (double)n;
    out[2] = 0.0;
    out[3] = 1e9;
    return 1;
}
int qe_last_from_archive(void* e) { return ((Mock*)e)->arch; }
void qe_archive_info(void* e, double* out) {  // {ram n, ram bytes, disk n, disk bytes, pinned bytes, pinned used}
    (void)e;
    const int ram = qe_num_archives(NULL), disk = qe_num_disk_archives(NULL);
    out[0] = (double)ram;
    out[1] = (double)(ram * 1048576);
    out[2] = (double)disk;
    out[3] = (double)(disk * 1048576);
    out[4] = 0.0;
    out[5] = 0.0;
}
void qe_pool_counters(void* e, long long* out) {  // {grow, move, evict, pause, resume, paused now}: the mock pauses nothing
    (void)e;
    for (int i = 0; i < 6; i++) out[i] = 0;
}
void qe_restore_stats(void* e, long long* hits, long long* tokens) {
    (void)e;
    *hits = rs_hits;
    *tokens = rs_tokens;
}
void qe_restore_stats_by_source(void* e, long long* own_hits, long long* own_tokens, long long* sib_hits, long long* sib_tokens) {
    (void)e;
    *own_hits = rs_own_hits;
    *own_tokens = rs_own_tokens;
    *sib_hits = 0;
    *sib_tokens = 0;
}
void qe_restore_stats_by_source_tier(void* e, long long* own_ram_hits, long long* own_ram_tokens, long long* own_disk_hits,
                                      long long* own_disk_tokens, long long* sib_ram_hits, long long* sib_ram_tokens,
                                      long long* sib_disk_hits, long long* sib_disk_tokens) {
    (void)e;
    *own_ram_hits = rs_or_h;
    *own_ram_tokens = rs_or_t;
    *own_disk_hits = rs_od_h;
    *own_disk_tokens = rs_od_t;
    *sib_ram_hits = 0;
    *sib_ram_tokens = 0;
    *sib_disk_hits = 0;
    *sib_disk_tokens = 0;
}
void qe_restore_stats_for_tier(void* e, const char* tier, long long* own_hits, long long* own_tokens,
                               long long* sib_hits, long long* sib_tokens) {
    (void)e;
    const int ram = tier && tier[0] == 'r' && tier[1] == 'a' && tier[2] == 'm' && tier[3] == '\0';
    *own_hits = ram ? rs_or_h : rs_od_h;
    *own_tokens = ram ? rs_or_t : rs_od_t;
    *sib_hits = *sib_tokens = 0;
}
void qe_restore_discard_stats(void* e, const char* reason, long long* count) {
    (void)e;
    (void)reason;
    *count = 0;
}
