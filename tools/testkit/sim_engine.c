// CPU simulator engine behind the C API of server/qe_capi.h (TIER 0, part of TIER 1, TIER 2, TIER 3),
// with a virtual-clock step-time model, for scheduler tests without a GPU. It exports only symbols of
// the header (the server's GROUPS fallback covers the rest) and invents none: the drift check
// (tools/testkit/capi_drift.py) applies to it as to any engine library.
//
//   gcc -O2 -shared -fPIC -o sim_engine.so tools/testkit/sim_engine.c
//
// Step-time model (virtual ms; the wall clock is never read, so runs are bit-reproducible):
//   one decode step over a set of slots  t = C0 + C1 * sum(kv of the stepped slots)
//   a prefill of n rows                  t = CP * n
// C0 is the fixed per-step cost (device sync, output staging: stepcost inventory finding 1);
// it is paid once per step call, so the scheduler's batching of slots is what the model discriminates.
//   QE_SIM_POOL (default 65536)  KV pool, tokens        QE_SIM_SLOTS (default 16)  sequence slots
//   QE_SIM_C0_MS (50.0)  C0      QE_SIM_C1_MS (0.02)  C1 (ms per kv token of the stepped set)
//   QE_SIM_CP_MS (0.05)  CP      QE_SIM_MAX_T (8192)  max context per sequence
//
// Observation (QE_MOCK_LOG idiom): when QE_SIM_LOG is set, one line per engine call, clock first:
//   C <pool> <slots> <max_t> <c0> <c1> <cp>   on qe_create
//   A <t> <slot> <n>                          start (prefill cost paid here; t is after the cost)
//   F <t> <slot> <tok>                        start_finish: first token (chunked path)
//   S <t> <slot> <kv>                         qe_spec_step: one token emitted, kv after
//   B <t> <n> <sumkv>                          qe_step_batch
//   LIM <slot> <tokens>                       qe_set_limit
//   L <t> <slot> <kv>                         qe_release (kv at release: prompt + reply)

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_SLOTS 512

typedef struct {
    int used;
    int paused;
    int kv;
    int left;   // tokens the reply may still emit (qe_set_limit); 0 = the reply is over
    int admit;  // admission order (most recent = largest)
} Slot;

typedef struct {
    int nslots;
    int max_t;
    long long pool;
    double c0, c1, cp;
    double t;
    int admit_seq;
    int cur;
    Slot sl[MAX_SLOTS];
} Sim;

static double env_double(const char* n, double d) {
    const char* v = getenv(n);
    return v && *v ? atof(v) : d;
}
static long long env_ll(const char* n, long long d) {
    const char* v = getenv(n);
    return v && *v ? atoll(v) : d;
}

static FILE* g_log = NULL;

static void slog(const char* f, ...) {
    if (!g_log)
        return;
    va_list a;
    va_start(a, f);
    vfprintf(g_log, f, a);
    fputc('\n', g_log);
    va_end(a);
    fflush(g_log);  // the driver reads the file while the engine is still open
}

static long long used(const Sim* m) {
    long long u = 0;
    for (int i = 0; i < m->nslots; i++)
        if (m->sl[i].used)
            u += m->sl[i].kv;
    return u;
}

static int free_slot(const Sim* m) {
    for (int i = 0; i < m->nslots; i++)
        if (!m->sl[i].used)
            return i;
    return -1;
}

void* qe_create(const char* model_dir, const char* devices, int max_t, const char* split) {
    (void)model_dir;
    (void)devices;
    (void)split;
    const double c0 = env_double("QE_SIM_C0_MS", 50.0);
    const double c1 = env_double("QE_SIM_C1_MS", 0.02);
    const double cp = env_double("QE_SIM_CP_MS", 0.05);
    const long long pool = env_ll("QE_SIM_POOL", 65536);
    const long long nslots_ll = env_ll("QE_SIM_SLOTS", 16);
    const long long mt = env_ll("QE_SIM_MAX_T", 8192);
    if (nslots_ll <= 0 || nslots_ll > MAX_SLOTS || mt <= 0)
        return NULL;
    Sim* m = calloc(1, sizeof(Sim));
    if (!m)
        return NULL;
    m->nslots = (int)nslots_ll;
    m->max_t = (int)mt;
    m->pool = pool;
    m->c0 = c0;
    m->c1 = c1;
    m->cp = cp;
    m->cur = -1;
    const char* lf = getenv("QE_SIM_LOG");
    if (lf && *lf) {
        g_log = fopen(lf, "a");
        slog("C %lld %d %d %.6g %.6g %.6g", pool, m->nslots, m->max_t, c0, c1, cp);
    }
    return m;
}

void qe_destroy(void* e) {
    Sim* m = e;
    if (m) {
        if (g_log) {
            fclose(g_log);
            g_log = NULL;
        }
        free(m);
    }
}

int qe_max_context(void* e) {
    return ((Sim*)e)->max_t;
}

void qe_set_sampling(void* e, float temperature, float top_p, int top_k, float min_p, unsigned long long seed) {
    (void)e;
    (void)temperature;
    (void)top_p;
    (void)top_k;
    (void)min_p;
    (void)seed;
}

static int qe_start3_impl(Sim* m, const int* ids, int n, int k, unsigned long long affinity, int hint) {
    (void)ids;
    (void)k;
    (void)affinity;
    (void)hint;
    if (n <= 0 || n > m->max_t || n > m->pool)
        return -1;
    int s = free_slot(m);
    if (s < 0 || used(m) + n > m->pool)
        return -1;
    m->t += m->cp * n;  // prefill cost: linear in rows
    m->sl[s].used = 1;
    m->sl[s].paused = 0;
    m->sl[s].kv = n;
    m->sl[s].left = 0;  // the server sets the limit (qe_set_limit) or steps until its own stop
    m->sl[s].admit = ++m->admit_seq;
    m->cur = s;
    slog("A %.6g %d %d", m->t, s, n);
    return 0;  // the first token (the simulator emits synthetic ids)
}

int qe_start3(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint) {
    return qe_start3_impl((Sim*)e, ids, n, k, affinity, hint);
}

int qe_last_reused(void* e) {
    (void)e;
    return 0;  // the simulator has no prefix cache
}

int qe_last_slot(void* e) {
    return ((Sim*)e)->cur;
}

static int emit(Sim* m, int s) {
    if (!m->sl[s].used || m->sl[s].paused || m->sl[s].left == 0)
        return 0;
    m->sl[s].kv++;
    m->sl[s].left--;
    return 1;
}

int qe_spec_step(void* e, int* out) {
    Sim* m = (Sim*)e;
    const int s = m->cur;
    if (s < 0 || !m->sl[s].used || m->sl[s].paused || m->sl[s].left == 0)
        return 0;
    m->t += m->c0 + m->c1 * m->sl[s].kv;
    out[0] = emit(m, s);
    slog("S %.6g %d %d", m->t, s, m->sl[s].kv);
    return out[0];
}

void qe_release(void* e, int slot) {
    Sim* m = (Sim*)e;
    if (slot < 0 || slot >= m->nslots || !m->sl[slot].used)
        return;
    const int kv = m->sl[slot].kv;
    m->sl[slot].used = 0;
    m->sl[slot].paused = 0;
    m->sl[slot].kv = 0;
    m->sl[slot].left = 0;
    if (m->cur == slot)
        m->cur = -1;
    slog("L %.6g %d %d", m->t, slot, kv);
}

void qe_prefill_cancel(void* e, int slot) {
    (void)e;
    (void)slot;
}

// ---------------- TIER 1 ----------------

int qe_vocab(void* e) {
    (void)e;
    return 248320;
}

int qe_num_slots(void* e) {
    return ((Sim*)e)->nslots;
}

long long qe_pool_tokens(void* e) {
    return ((Sim*)e)->pool;
}

int qe_kv_in_ram(void* e) {
    (void)e;
    return 1;
}

int qe_can_admit(void* e, int n) {
    const Sim* m = (Sim*)e;
    return n > 0 && n <= m->max_t && n <= m->pool && free_slot(m) >= 0 && used(m) + n <= m->pool;
}

// pause the most recently admitted decoding sequences (never a prefill: prefills are instant here)
// until a new n-token sequence fits; 1: it fits now (nothing paused if it cannot)
int qe_pause_for(void* e, int n, int cls) {
    Sim* m = (Sim*)e;
    (void)cls;
    if (n > m->max_t || n > m->pool)
        return 0;
    if (used(m) + n <= m->pool && free_slot(m) >= 0)
        return 1;
    // candidates, newest admission first (the pool order: the most recently admitted is paused first)
    int order[MAX_SLOTS];
    int no = 0;
    for (int i = 0; i < m->nslots; i++)
        if (m->sl[i].used && !m->sl[i].paused)
            order[no++] = i;
    for (int i = 0; i < no; i++)
        for (int r = 0; r < no - 1 - i; r++)
            if (m->sl[order[r]].admit < m->sl[order[r + 1]].admit) {
                const int t = order[r];
                order[r] = order[r + 1];
                order[r + 1] = t;
            }
    for (int i = 0; i < no; i++) {
        m->sl[order[i]].paused = 1;
        if (used(m) + n <= m->pool && free_slot(m) >= 0)
            return 1;
    }
    for (int i = 0; i < no; i++)  // it cannot fit: undo, pause nothing
        m->sl[order[i]].paused = 0;
    return 0;
}

void qe_set_limit(void* e, int slot, int tokens) {
    Sim* m = (Sim*)e;
    if (slot < 0 || slot >= m->nslots)
        return;
    m->sl[slot].left = tokens < 0 ? 0 : tokens;
    slog("LIM %d %d", slot, m->sl[slot].left);
}

double qe_warmup(void* e, int modes) {
    (void)e;
    (void)modes;
    return 0.0;
}

void qe_reset(void* e) {
    Sim* m = (Sim*)e;
    memset(m->sl, 0, sizeof(m->sl));
    m->admit_seq = 0;
    m->cur = -1;
}

// ---------------- TIER 2 "chunked" (the prefill is instant: every prompt completes in one pass) ----------------

int qe_start_begin(void* e, const int* ids, int n, int k, unsigned long long affinity, int hint,
                   const void* img, int img_rows, const int* rope3, int delta) {
    (void)img;
    (void)img_rows;
    (void)rope3;
    (void)delta;
    return qe_start3_impl((Sim*)e, ids, n, k, affinity, hint);
}

int qe_prefill_more(void* e, int budget) {
    (void)e;
    (void)budget;
    return 1;
}

int qe_start_finish(void* e) {
    Sim* m = (Sim*)e;
    slog("F %.6g %d 1", m->t, m->cur);
    return 1;
}

int qe_prefill_more_slot(void* e, int slot, int budget) {
    (void)e;
    (void)slot;
    (void)budget;
    return 1;
}

int qe_start_finish_slot(void* e, int slot) {
    Sim* m = (Sim*)e;
    m->cur = slot;
    slog("F %.6g %d 1", m->t, slot);
    return 1;
}

int qe_num_prefills(void* e) {
    (void)e;
    return 0;
}

int qe_prefill_pos(void* e, int slot) {
    (void)e;
    return slot < 0 ? -1 : ((Sim*)e)->max_t;  // any in-flight prompt is complete
}

// ---------------- TIER 3 "batch" ----------------

void qe_set_concurrent(void* e, int on) {
    (void)e;
    (void)on;
}

void qe_resume(void* e, int slot) {
    Sim* m = (Sim*)e;
    if (slot >= 0 && slot < m->nslots && m->sl[slot].used)
        m->cur = slot;
}

void qe_step_batch(void* e, const int* slots, int n, int* out, int* cnt) {
    Sim* m = (Sim*)e;
    long long kvsum = 0;
    int active = 0;
    for (int i = 0; i < n; i++) {
        const int s = slots[i];
        if (s >= 0 && s < m->nslots && m->sl[s].used && !m->sl[s].paused && m->sl[s].left > 0) {
            kvsum += m->sl[s].kv;
            active++;
        }
    }
    if (!active)
        return;
    m->t += m->c0 + m->c1 * (double)kvsum;  // one fixed cost per step call, batch-wide
    for (int i = 0; i < n; i++) {
        const int s = slots[i];
        cnt[i] = 0;
        if (s >= 0 && s < m->nslots && m->sl[s].used && !m->sl[s].paused && m->sl[s].left > 0) {
            emit(m, s);
            cnt[i] = 1;
            out[i * 64] = 1;
        }
    }
    slog("B %.6g %d %lld", m->t, n, kvsum);
}
