/* fastmotifs.c: OpenMP core for graph_motifs (connected induced k-node subgraphs).
 *
 * Graph in CSR: undirected neighbours (sorted, unique, no self) for ESU, and directed
 * out-neighbours (sorted) with int8 edge labels. Node labels uint16.
 * A "raw key" of a node set U is: nodes ordered by (label, node id); bytes =
 * k x uint16 labels (little endian) followed by k*k int8 adjacency (row-major, i->j).
 * Raw keys are canonicalised in Python (exact, same canonical() as graph_motifs).
 *
 * Built by setup.py into autoseed_graph/_fastlib (loaded with ctypes); OpenMP when available.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#else  /* built without OpenMP: serial, identical results */
static int omp_get_max_threads(void) { return 1; }
static int omp_get_thread_num(void) { return 0; }
#endif

#define KMAX 10

typedef struct {
    int n;
    const int64_t *nptr; const int32_t *nidx;          /* undirected neighbours */
    const int64_t *optr; const int32_t *oidx; const int8_t *olab; /* out edges */
    const uint16_t *lab;
} graph_t;

/* ---------------------------------------------------------------- hash table */
typedef struct {
    int kl; int64_t cap, size;
    uint8_t *keys; int64_t *cnt; uint8_t *used;
} table_t;

static uint64_t hash_bytes(const uint8_t *p, int len) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < len; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static void table_init(table_t *t, int kl, int64_t cap) {
    t->kl = kl; t->cap = cap; t->size = 0;
    t->keys = malloc((size_t)cap * kl); t->cnt = calloc(cap, sizeof(int64_t)); t->used = calloc(cap, 1);
}

static void table_free(table_t *t) { free(t->keys); free(t->cnt); free(t->used); }

static void table_add(table_t *t, const uint8_t *key, int64_t c);

static void table_grow(table_t *t) {
    table_t nt; table_init(&nt, t->kl, t->cap * 2);
    for (int64_t i = 0; i < t->cap; i++)
        if (t->used[i]) table_add(&nt, t->keys + i * t->kl, t->cnt[i]);
    table_free(t); *t = nt;
}

static void table_add(table_t *t, const uint8_t *key, int64_t c) {
    if (2 * (t->size + 1) > t->cap) table_grow(t);
    uint64_t i = hash_bytes(key, t->kl) & (uint64_t)(t->cap - 1);
    while (t->used[i]) {
        if (memcmp(t->keys + i * t->kl, key, t->kl) == 0) { t->cnt[i] += c; return; }
        i = (i + 1) & (uint64_t)(t->cap - 1);
    }
    t->used[i] = 1; memcpy(t->keys + i * t->kl, key, t->kl); t->cnt[i] = c; t->size++;
}

/* ---------------------------------------------------------------- raw key */
static int8_t edge_label(const graph_t *g, int a, int b) {
    int64_t lo = g->optr[a], hi = g->optr[a + 1] - 1;
    while (lo <= hi) {
        int64_t m = (lo + hi) / 2;
        if (g->oidx[m] == b) return g->olab[m];
        if (g->oidx[m] < b) lo = m + 1; else hi = m - 1;
    }
    return 0;
}

static void canon(int k, const uint16_t *labels, const int8_t *A, uint8_t *out);

/* canonical key of the induced subgraph on node set U */
static void raw_key(const graph_t *g, const int32_t *U, int k, uint8_t *key) {
    uint16_t L[KMAX]; int8_t A[KMAX * KMAX];
    for (int i = 0; i < k; i++) L[i] = g->lab[U[i]];
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) A[i * k + j] = (i == j) ? 0 : edge_label(g, U[i], U[j]);
    canon(k, L, A, key);
}

/* ---------------------------------------------------------------- canonical form
 * Exact replica of graph_motifs.canonical (Python): colour refinement with the same
 * signature order as Python tuple comparison, then min over orders permuting only within
 * equal-colour cells (cells in colour order); key compared as (labels, adjacency). */
typedef struct { int col; int nout, nin; int out[2 * KMAX], in[2 * KMAX]; } sig_t;

static int cmp_pairs(const int *a, int na, const int *b, int nb) {   /* tuple-of-pairs order */
    int n = na < nb ? na : nb;
    for (int i = 0; i < n; i++) {
        if (a[2 * i] != b[2 * i]) return a[2 * i] < b[2 * i] ? -1 : 1;
        if (a[2 * i + 1] != b[2 * i + 1]) return a[2 * i + 1] < b[2 * i + 1] ? -1 : 1;
    }
    return na == nb ? 0 : (na < nb ? -1 : 1);
}

static int cmp_sig(const sig_t *a, const sig_t *b) {
    if (a->col != b->col) return a->col < b->col ? -1 : 1;
    int c = cmp_pairs(a->out, a->nout, b->out, b->nout);
    if (c) return c;
    return cmp_pairs(a->in, a->nin, b->in, b->nin);
}

static void sort_pairs(int *p, int n) {
    for (int i = 1; i < n; i++) {
        int x0 = p[2 * i], x1 = p[2 * i + 1], j = i - 1;
        while (j >= 0 && (p[2 * j] > x0 || (p[2 * j] == x0 && p[2 * j + 1] > x1))) { p[2 * j + 2] = p[2 * j]; p[2 * j + 3] = p[2 * j + 1]; j--; }
        p[2 * j + 2] = x0; p[2 * j + 3] = x1;
    }
}

static int n_distinct(const int *c, int k) {
    int n = 0;
    for (int i = 0; i < k; i++) { int seen = 0; for (int j = 0; j < i; j++) if (c[j] == c[i]) { seen = 1; break; } n += !seen; }
    return n;
}

typedef struct {
    int k; const int8_t *A; int order[KMAX]; int used[KMAX]; int cellof[KMAX]; int poscell[KMAX];
    int8_t best[KMAX * KMAX]; int has_best;
} perm_t;

static void perm_rec(perm_t *s, int pos) {
    int k = s->k;
    if (pos == k) {
        int8_t cur[KMAX * KMAX];
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) cur[i * k + j] = s->A[s->order[i] * k + s->order[j]];
        int better = !s->has_best;
        if (!better) for (int t = 0; t < k * k; t++) if (cur[t] != s->best[t]) { better = cur[t] < s->best[t]; break; }
        if (better) { memcpy(s->best, cur, k * k); s->has_best = 1; }
        return;
    }
    for (int v = 0; v < k; v++)
        if (!s->used[v] && s->cellof[v] == s->poscell[pos]) {
            s->used[v] = 1; s->order[pos] = v;
            perm_rec(s, pos + 1);
            s->used[v] = 0;
        }
}

/* labels/A in any node order -> canonical key bytes (k uint16 labels LE, k*k int8). */
static void canon(int k, const uint16_t *labels, const int8_t *A, uint8_t *out) {
    int col[KMAX], nw[KMAX];
    for (int i = 0; i < k; i++) { int r = 0; for (int j = 0; j < k; j++) if (labels[j] < labels[i]) { int dup = 0; for (int q = 0; q < j; q++) if (labels[q] == labels[j]) { dup = 1; break; } r += !dup; } col[i] = r; }
    sig_t sg[KMAX];
    while (1) {
        for (int i = 0; i < k; i++) {
            sg[i].col = col[i]; sg[i].nout = sg[i].nin = 0;
            for (int j = 0; j < k; j++) {
                if (A[i * k + j]) { sg[i].out[2 * sg[i].nout] = A[i * k + j]; sg[i].out[2 * sg[i].nout + 1] = col[j]; sg[i].nout++; }
                if (A[j * k + i]) { sg[i].in[2 * sg[i].nin] = A[j * k + i]; sg[i].in[2 * sg[i].nin + 1] = col[j]; sg[i].nin++; }
            }
            sort_pairs(sg[i].out, sg[i].nout); sort_pairs(sg[i].in, sg[i].nin);
        }
        for (int i = 0; i < k; i++) {             /* rank among distinct signatures */
            int r = 0;
            for (int j = 0; j < k; j++) if (cmp_sig(&sg[j], &sg[i]) < 0) {
                int dup = 0; for (int q = 0; q < j; q++) if (cmp_sig(&sg[q], &sg[j]) == 0) { dup = 1; break; }
                r += !dup;
            }
            nw[i] = r;
        }
        if (n_distinct(nw, k) == n_distinct(col, k)) break;
        memcpy(col, nw, sizeof(int) * k);
    }
    perm_t s; memset(&s, 0, sizeof(s)); s.k = k; s.A = A;
    int pos = 0, ncol = 0, sorted_cols[KMAX];
    for (int c = 0; c < k; c++) { int present = 0; for (int i = 0; i < k; i++) if (col[i] == c) present = 1; if (present) sorted_cols[ncol++] = c; }
    for (int ci = 0; ci < ncol; ci++) for (int i = 0; i < k; i++) if (col[i] == sorted_cols[ci]) s.poscell[pos++] = sorted_cols[ci];
    for (int i = 0; i < k; i++) s.cellof[i] = col[i];
    perm_rec(&s, 0);
    /* labels in canonical order: equal within a cell, so take cell order */
    int p = 0;
    for (int ci = 0; ci < ncol; ci++) for (int i = 0; i < k; i++) if (col[i] == sorted_cols[ci]) { uint16_t l = labels[i]; out[2 * p] = l & 0xff; out[2 * p + 1] = l >> 8; p++; }
    memcpy(out + 2 * k, s.best, k * k);
}

/* exported for testing: canonical keys of n patterns (labels n x k, A n x k*k) */
void canon_many(int n, int k, const uint16_t *labels, const int8_t *A, uint8_t *out) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n; i++) canon(k, labels + (int64_t)i * k, A + (int64_t)i * k * k, out + (int64_t)i * (2 * k + k * k));
}

/* ---------------------------------------------------------------- ESU */
typedef struct {
    const graph_t *g; int k; int32_t root;
    int32_t sub[KMAX]; int32_t *ext[KMAX]; int32_t *mark; /* mark[u] = #sub nodes with u in closed nbhd */
    uint8_t key[2 * KMAX + KMAX * KMAX];
    /* sink */
    int mode; table_t *tab;                              /* mode 0: count raw keys */
    const uint8_t *allowed; int64_t n_allowed;           /* only keys in allowed (if set) */
    int part, n_parts;                                   /* only keys with hash % n_parts == part */
    int32_t *rows; int64_t nrows, caprows;
} esu_t;

static int key_allowed(const esu_t *e) {
    int kl = 2 * e->k + e->k * e->k;
    int64_t lo = 0, hi = e->n_allowed - 1;
    while (lo <= hi) {
        int64_t m = (lo + hi) / 2;
        int c = memcmp(e->allowed + m * kl, e->key, kl);
        if (c == 0) return 1;
        if (c < 0) lo = m + 1; else hi = m - 1;
    }
    return 0;
}

/* Pass (0..n_parts-1) of a node set from an isomorphism invariant: sorted per-node
   (label, out-degree, in-degree, out label sum, in label sum) within the subgraph.
   Isomorphic sets get the same pass, so partitioned counting stays exact. */
static int inv_part(const esu_t *e) {
    int k = e->k; int32_t t[KMAX][5];
    for (int i = 0; i < k; i++) { t[i][0] = e->g->lab[e->sub[i]]; t[i][1] = t[i][2] = t[i][3] = t[i][4] = 0; }
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) if (i != j) {
            int8_t a = edge_label(e->g, e->sub[i], e->sub[j]);
            if (a) { t[i][1]++; t[i][3] += a; t[j][2]++; t[j][4] += a; }
        }
    for (int i = 1; i < k; i++) {
        int32_t x[5]; memcpy(x, t[i], sizeof x); int j = i - 1;
        while (j >= 0 && memcmp(t[j], x, sizeof x) > 0) { memcpy(t[j + 1], t[j], sizeof x); j--; }
        memcpy(t[j + 1], x, sizeof x);
    }
    return (int)(hash_bytes((const uint8_t *)t, k * 5 * sizeof(int32_t)) % (uint64_t)e->n_parts);
}

static void emit(esu_t *e) {
    if (e->n_parts > 1 && inv_part(e) != e->part) return;
    raw_key(e->g, e->sub, e->k, e->key);
    if (e->allowed && !key_allowed(e)) return;
    if (e->mode == 0) { table_add(e->tab, e->key, 1); return; }
    if (e->nrows == e->caprows) { e->caprows = e->caprows * 2 + 1024; e->rows = realloc(e->rows, (size_t)e->caprows * e->k * sizeof(int32_t)); }
    memcpy(e->rows + e->nrows * e->k, e->sub, e->k * sizeof(int32_t)); e->nrows++;
}

static void mark_add(esu_t *e, int32_t w, int d) {
    const graph_t *g = e->g;
    e->mark[w] += d;
    for (int64_t p = g->nptr[w]; p < g->nptr[w + 1]; p++) e->mark[g->nidx[p]] += d;
}

static void extend(esu_t *e, int depth, int32_t *ext, int64_t next) {
    if (depth == e->k) { emit(e); return; }
    const graph_t *g = e->g;
    while (next > 0) {
        int32_t w = ext[--next];
        int32_t *ext2 = e->ext[depth];
        int64_t n2 = next;
        memcpy(ext2, ext, next * sizeof(int32_t));
        for (int64_t p = g->nptr[w]; p < g->nptr[w + 1]; p++) {
            int32_t u = g->nidx[p];
            if (u > e->root && e->mark[u] == 0) ext2[n2++] = u;
        }
        e->sub[depth] = w;
        mark_add(e, w, 1);
        extend(e, depth + 1, ext2, n2);
        mark_add(e, w, -1);
    }
}

static void esu_run(const graph_t *g, int k, int nthreads, int mode, const uint8_t *allowed, int64_t n_allowed,
                    int part, int n_parts, table_t *out_tab, int32_t **out_rows, int64_t *out_nrows) {
    int kl = 2 * k + k * k;
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    table_t *tabs = calloc(nt, sizeof(table_t));
    esu_t *es = calloc(nt, sizeof(esu_t));
    #pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num();
        esu_t *e = &es[t];
        e->g = g; e->k = k; e->mode = mode; e->allowed = allowed; e->n_allowed = n_allowed;
        e->part = part; e->n_parts = n_parts;
        e->mark = calloc(g->n, sizeof(int32_t));
        for (int d = 0; d <= k; d++) e->ext[d] = malloc((size_t)(g->n + 1) * sizeof(int32_t));
        if (mode == 0) { table_init(&tabs[t], kl, 1024); e->tab = &tabs[t]; }
        #pragma omp for schedule(dynamic, 16)
        for (int32_t v = 0; v < g->n; v++) {
            e->root = v; e->sub[0] = v;
            int64_t n0 = 0;
            for (int64_t p = g->nptr[v]; p < g->nptr[v + 1]; p++)
                if (g->nidx[p] > v) e->ext[k][n0++] = g->nidx[p];
            if (k == 1) { emit(e); continue; }
            mark_add(e, v, 1);
            extend(e, 1, e->ext[k], n0);
            mark_add(e, v, -1);
        }
        free(e->mark);
        for (int d = 0; d <= k; d++) free(e->ext[d]);
    }
    if (mode == 0) {
        table_init(out_tab, kl, 1024);
        for (int t = 0; t < nt; t++) {
            for (int64_t i = 0; i < tabs[t].cap; i++) if (tabs[t].used[i]) table_add(out_tab, tabs[t].keys + i * kl, tabs[t].cnt[i]);
            table_free(&tabs[t]);
        }
    } else {
        int64_t tot = 0;
        for (int t = 0; t < nt; t++) tot += es[t].nrows;
        int32_t *rows = malloc((size_t)(tot > 0 ? tot : 1) * k * sizeof(int32_t));
        int64_t off = 0;
        for (int t = 0; t < nt; t++) {
            if (es[t].nrows) memcpy(rows + off * k, es[t].rows, (size_t)es[t].nrows * k * sizeof(int32_t));
            off += es[t].nrows; free(es[t].rows);
        }
        *out_rows = rows; *out_nrows = tot;
    }
    free(tabs); free(es);
}

/* ---------------------------------------------------------------- exported API */
typedef struct { int64_t m; int kl; uint8_t *keys; int64_t *counts; int32_t *rows; int k; } result_t;

static void set_graph(graph_t *g, int n, const int64_t *nptr, const int32_t *nidx, const int64_t *optr,
                      const int32_t *oidx, const int8_t *olab, const uint16_t *lab) {
    g->n = n; g->nptr = nptr; g->nidx = nidx; g->optr = optr; g->oidx = oidx; g->olab = olab; g->lab = lab;
}

/* Count canonical keys of all connected induced k-node sets.
   allowed (sorted by memcmp, n_allowed keys) or NULL: count only these keys.
   Only keys with count >= min_count are returned. n_parts > 1: enumerate n_parts times,
   each pass keeping keys with hash % n_parts == pass (exact; memory / n_parts). */
result_t *esu_count(int n, const int64_t *nptr, const int32_t *nidx, const int64_t *optr, const int32_t *oidx,
                    const int8_t *olab, const uint16_t *lab, int k, const uint8_t *allowed, int64_t n_allowed,
                    int64_t min_count, int n_parts, int nthreads) {
    graph_t g; set_graph(&g, n, nptr, nidx, optr, oidx, olab, lab);
    int kl = 2 * k + k * k;
    result_t *r = calloc(1, sizeof(result_t));
    r->kl = kl; r->k = k; r->m = 0;
    int64_t cap = 1024;
    r->keys = malloc((size_t)cap * kl); r->counts = malloc((size_t)cap * sizeof(int64_t));
    if (n_parts < 1) n_parts = 1;
    for (int part = 0; part < n_parts; part++) {
        table_t tab;
        esu_run(&g, k, nthreads, 0, n_allowed > 0 ? allowed : NULL, n_allowed, part, n_parts, &tab, NULL, NULL);
        for (int64_t i = 0; i < tab.cap; i++)
            if (tab.used[i] && tab.cnt[i] >= min_count) {
                if (r->m == cap) { cap *= 2; r->keys = realloc(r->keys, (size_t)cap * kl); r->counts = realloc(r->counts, (size_t)cap * sizeof(int64_t)); }
                memcpy(r->keys + r->m * kl, tab.keys + i * kl, kl); r->counts[r->m] = tab.cnt[i]; r->m++;
            }
        table_free(&tab);
    }
    return r;
}

/* Node sets (rows) whose raw key is in allowed (sorted, memcmp order). */
result_t *esu_collect(int n, const int64_t *nptr, const int32_t *nidx, const int64_t *optr, const int32_t *oidx,
                      const int8_t *olab, const uint16_t *lab, int k, const uint8_t *allowed, int64_t n_allowed,
                      int nthreads) {
    graph_t g; set_graph(&g, n, nptr, nidx, optr, oidx, olab, lab);
    result_t *r = calloc(1, sizeof(result_t));
    r->k = k;
    esu_run(&g, k, nthreads, 1, allowed, n_allowed, 0, 1, NULL, &r->rows, &r->m);
    return r;
}

/* For each row U (k nodes): all U + {w}, w an undirected neighbour of U not in U.
   Output rows are sorted ascending; duplicates are possible (deduplicate in caller). */
result_t *extend_rows(int n, const int64_t *nptr, const int32_t *nidx, const int32_t *rows, int64_t nrows, int k,
                      int nthreads) {
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    int32_t **buf = calloc(nt, sizeof(int32_t *)); int64_t *nb = calloc(nt, sizeof(int64_t)), *cb = calloc(nt, sizeof(int64_t));
    int k2 = k + 1;
    #pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num();
        #pragma omp for schedule(dynamic, 64)
        for (int64_t r = 0; r < nrows; r++) {
            const int32_t *U = rows + r * k;
            for (int a = 0; a < k; a++)
                for (int64_t p = nptr[U[a]]; p < nptr[U[a] + 1]; p++) {
                    int32_t w = nidx[p], in = 0;
                    for (int b = 0; b < k; b++) if (U[b] == w) { in = 1; break; }
                    if (in) continue;
                    if (nb[t] == cb[t]) { cb[t] = cb[t] * 2 + 4096; buf[t] = realloc(buf[t], (size_t)cb[t] * k2 * sizeof(int32_t)); }
                    int32_t *o = buf[t] + nb[t] * k2;
                    memcpy(o, U, k * sizeof(int32_t)); o[k] = w;
                    for (int i = 1; i < k2; i++) { int32_t x = o[i]; int j = i - 1; while (j >= 0 && o[j] > x) { o[j + 1] = o[j]; j--; } o[j + 1] = x; }
                    nb[t]++;
                }
        }
    }
    int64_t tot = 0;
    for (int t = 0; t < nt; t++) tot += nb[t];
    result_t *res = calloc(1, sizeof(result_t));
    res->k = k2; res->m = tot;
    res->rows = malloc((size_t)(tot > 0 ? tot : 1) * k2 * sizeof(int32_t));
    int64_t off = 0;
    for (int t = 0; t < nt; t++) {
        if (nb[t]) memcpy(res->rows + off * k2, buf[t], (size_t)nb[t] * k2 * sizeof(int32_t));
        off += nb[t]; free(buf[t]);
    }
    free(buf); free(nb); free(cb);
    return res;
}

/* Raw keys of given rows into out (nrows x kl bytes, caller-allocated). */
void raw_keys(int n, const int64_t *optr, const int32_t *oidx, const int8_t *olab, const uint16_t *lab,
              const int32_t *rows, int64_t nrows, int k, uint8_t *out, int nthreads) {
    graph_t g; set_graph(&g, n, NULL, NULL, optr, oidx, olab, lab);
    int kl = 2 * k + k * k;
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int64_t r = 0; r < nrows; r++) raw_key(&g, rows + r * k, k, out + r * kl);
}

void free_result(result_t *r) {
    if (!r) return;
    free(r->keys); free(r->counts); free(r->rows); free(r);
}
