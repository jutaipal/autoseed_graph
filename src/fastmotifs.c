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

#define KMAX 16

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

/* keep the minimum count per key */
static void table_min(table_t *t, const uint8_t *key, int64_t c) {
    if (2 * (t->size + 1) > t->cap) table_grow(t);
    uint64_t i = hash_bytes(key, t->kl) & (uint64_t)(t->cap - 1);
    while (t->used[i]) {
        if (memcmp(t->keys + i * t->kl, key, t->kl) == 0) { if (c < t->cnt[i]) t->cnt[i] = c; return; }
        i = (i + 1) & (uint64_t)(t->cap - 1);
    }
    t->used[i] = 1; memcpy(t->keys + i * t->kl, key, t->kl); t->cnt[i] = c; t->size++;
}

/* Minimum-image support: trip holds distinct (key, orbit byte, node int32) triples (key length kl);
   out gets, per key, the minimum over orbits of the number of distinct nodes. */
static void mni_reduce(table_t *trip, int kl, table_t *out) {
    table_t ko; table_init(&ko, kl + 1, 1024);
    for (int64_t i = 0; i < trip->cap; i++) if (trip->used[i]) table_add(&ko, trip->keys + i * trip->kl, 1);
    table_init(out, kl, 1024);
    for (int64_t i = 0; i < ko.cap; i++) if (ko.used[i]) table_min(out, ko.keys + i * ko.kl, ko.cnt[i]);
    table_free(&ko);
}

static void add_triples(table_t *t, const uint8_t *key, int kl, const int32_t *U, const int *orb, int k) {
    uint8_t buf[2 * (KMAX + 1) + (KMAX + 1) * (KMAX + 1) + 5];
    memcpy(buf, key, kl);
    for (int i = 0; i < k; i++) { buf[kl] = (uint8_t)orb[i]; memcpy(buf + kl + 1, &U[i], 4); table_add(t, buf, 1); }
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

static void canon(int k, const uint16_t *labels, const int8_t *A, uint8_t *out, int *orb);

/* canonical key of the induced subgraph on node set U; orb (optional): orbit of each node of U */
static void raw_key_orb(const graph_t *g, const int32_t *U, int k, uint8_t *key, int *orb) {
    uint16_t L[KMAX]; int8_t A[KMAX * KMAX];
    for (int i = 0; i < k; i++) L[i] = g->lab[U[i]];
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) A[i * k + j] = (i == j) ? 0 : edge_label(g, U[i], U[j]);
    canon(k, L, A, key, orb);
}

static void raw_key(const graph_t *g, const int32_t *U, int k, uint8_t *key) { raw_key_orb(g, U, k, key, NULL); }

/* ---------------------------------------------------------------- canonical form
 * Exact replica of graph_motifs.canonical (Python): colour refinement with the same
 * signature order as Python tuple comparison, then min over orders permuting only within
 * equal-colour cells (cells in colour order); key compared as (labels, adjacency). */
typedef struct { int col; int nout, nin; int out[2 * KMAX], in[2 * KMAX]; } node_sig_t;

static int cmp_pairs(const int *a, int na, const int *b, int nb) {   /* tuple-of-pairs order */
    int n = na < nb ? na : nb;
    for (int i = 0; i < n; i++) {
        if (a[2 * i] != b[2 * i]) return a[2 * i] < b[2 * i] ? -1 : 1;
        if (a[2 * i + 1] != b[2 * i + 1]) return a[2 * i + 1] < b[2 * i + 1] ? -1 : 1;
    }
    return na == nb ? 0 : (na < nb ? -1 : 1);
}

static int cmp_sig(const node_sig_t *a, const node_sig_t *b) {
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
    int twin_id[KMAX];
    int8_t best[KMAX * KMAX]; int has_best;
    uint32_t posmask[KMAX];  /* per node: canonical positions it takes in optimal orders (orbits) */
} perm_t;

static void perm_rec(perm_t *s, int pos) {
    int k = s->k;
    if (pos == k) {
        int8_t cur[KMAX * KMAX];
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) cur[i * k + j] = s->A[s->order[i] * k + s->order[j]];
        int c = s->has_best ? 0 : -1;
        if (s->has_best) for (int t = 0; t < k * k; t++) if (cur[t] != s->best[t]) { c = cur[t] < s->best[t] ? -1 : 1; break; }
        if (c < 0) { memcpy(s->best, cur, k * k); s->has_best = 1; for (int i = 0; i < k; i++) s->posmask[s->order[i]] = (uint32_t)(1u << i); }
        else if (c == 0) for (int i = 0; i < k; i++) s->posmask[s->order[i]] |= (uint32_t)(1u << i);
        return;
    }
    /* Exact dynamic sub-cell minimum pruning + exact structural-twin quotient:
       within cell poscell[pos], any optimal order must choose an unused v minimising
       (A[order[0], v], ..., A[order[pos-1], v]), and only one unused node per structural-twin
       equivalence class needs to be branched (orbits are restored across twin classes at the end). */
    int cell = s->poscell[pos];
    int cands[KMAX], nc = 0;
    uint32_t seen_twin = 0u;
    for (int v = 0; v < k; v++) {
        if (s->used[v] || s->cellof[v] != cell) continue;
        if (nc == 0) {
            cands[0] = v; nc = 1; seen_twin = (1u << s->twin_id[v]);
        } else {
            int ref = cands[0], cmp = 0;
            for (int r = 0; r < pos; r++) {
                int8_t a = s->A[s->order[r] * k + v];
                int8_t b = s->A[s->order[r] * k + ref];
                if (a != b) { cmp = a < b ? -1 : 1; break; }
            }
            if (cmp < 0) {
                cands[0] = v; nc = 1; seen_twin = (1u << s->twin_id[v]);
            } else if (cmp == 0) {
                uint32_t tb = (1u << s->twin_id[v]);
                if (!(seen_twin & tb)) { cands[nc++] = v; seen_twin |= tb; }
            }
        }
    }
    for (int ci = 0; ci < nc; ci++) {
        int v = cands[ci];
        s->used[v] = 1; s->order[pos] = v;
        int prune = 0;
        if (s->has_best) {
            /* Exact row-by-row sub-cell-refined lower-bound pruning across rows r = 0..pos:
               if rows 0..r-1 can at best tie s->best, then unused nodes are already partitioned
               into sub-cells by (cellof[u], A[order[0], u], ..., A[order[r-1], u]), and within
               each sub-cell, sorting A[order[r], u] ascending gives the exact sharp lower bound. */
            int rem[KMAX], sub[KMAX], nr = 0;
            int j0 = pos + 1;
            while (j0 < k) {
                int cl = s->poscell[j0];
                int jend = j0 + 1;
                while (jend < k && s->poscell[jend] == cl) jend++;
                for (int u = 0; u < k; u++) if (!s->used[u] && s->cellof[u] == cl) { rem[nr] = u; sub[nr] = j0; nr++; }
                j0 = jend;
            }
            for (int r = 0; r <= pos; r++) {
                int ur = s->order[r];
                int rcmp = 0;
                for (int j = 0; j <= pos; j++) {
                    int8_t e = s->A[ur * k + s->order[j]];
                    int8_t b = s->best[r * k + j];
                    if (e != b) { rcmp = e < b ? -1 : 1; break; }
                }
                if (rcmp < 0) break;             /* row r strictly beats best -> keep */
                if (rcmp > 0) { prune = 1; break; }
                /* Prefix of row r ties best: refine each sub-cell by A[ur, u] ascending */
                int a = 0, new_sub[KMAX], sid = 0;
                while (a < nr) {
                    int s0 = sub[a], aend = a + 1;
                    while (aend < nr && sub[aend] == s0) aend++;
                    for (int p = a + 1; p < aend; p++) {
                        int u = rem[p]; int8_t xu = s->A[ur * k + u]; int q = p - 1;
                        while (q >= a && s->A[ur * k + rem[q]] > xu) { rem[q + 1] = rem[q]; q--; }
                        rem[q + 1] = u;
                    }
                    for (int p = a; p < aend; p++) {
                        int8_t e = s->A[ur * k + rem[p]];
                        int8_t b = s->best[r * k + pos + 1 + p];
                        if (e != b) { rcmp = e < b ? -1 : 1; break; }
                        if (p > a && e != s->A[ur * k + rem[p - 1]]) sid++;
                        new_sub[p] = sid;
                    }
                    if (rcmp != 0) break;
                    sid++;
                    a = aend;
                }
                if (rcmp < 0) break;
                if (rcmp > 0) { prune = 1; break; }
                memcpy(sub, new_sub, nr * sizeof(int));
            }
        }
        if (!prune) perm_rec(s, pos + 1);
        s->used[v] = 0;
    }
}

/* labels/A in any node order -> canonical key bytes (k uint16 labels LE, k*k int8). orb (optional):
   per input node, its orbit = smallest canonical position it takes over all optimal orders (the optimal
   orders differ by automorphisms of the canonical pattern). */
static void canon(int k, const uint16_t *labels, const int8_t *A, uint8_t *out, int *orb) {
    int col[KMAX], nw[KMAX];
    for (int i = 0; i < k; i++) { int r = 0; for (int j = 0; j < k; j++) if (labels[j] < labels[i]) { int dup = 0; for (int q = 0; q < j; q++) if (labels[q] == labels[j]) { dup = 1; break; } r += !dup; } col[i] = r; }
    node_sig_t sg[KMAX];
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
    /* Structural-twin equivalence classes (swapping u, v is an exact automorphism) */
    for (int i = 0; i < k; i++) {
        s.twin_id[i] = i;
        for (int j = 0; j < i; j++) {
            if (col[i] != col[j] || A[i * k + j] != A[j * k + i]) continue;
            int eq = 1;
            for (int w = 0; w < k; w++) {
                if (w == i || w == j) continue;
                if (A[i * k + w] != A[j * k + w] || A[w * k + i] != A[w * k + j]) { eq = 0; break; }
            }
            if (eq) { s.twin_id[i] = s.twin_id[j]; break; }
        }
    }
    perm_rec(&s, 0);
    /* labels in canonical order: equal within a cell, so take cell order */
    int p = 0;
    for (int ci = 0; ci < ncol; ci++) for (int i = 0; i < k; i++) if (col[i] == sorted_cols[ci]) { uint16_t l = labels[i]; out[2 * p] = l & 0xff; out[2 * p + 1] = l >> 8; p++; }
    memcpy(out + 2 * k, s.best, k * k);
    if (orb) {
        uint32_t tmask[KMAX] = {0};
        for (int i = 0; i < k; i++) tmask[s.twin_id[i]] |= s.posmask[i];
        for (int i = 0; i < k; i++) {
            uint32_t m = tmask[s.twin_id[i]];
            int b = 0; while (!(m >> b & 1u)) b++;
            orb[i] = b;
        }
    }
}

/* exported for testing: canonical keys of n patterns (labels n x k, A n x k*k) */
void canon_many(int n, int k, const uint16_t *labels, const int8_t *A, uint8_t *out) {
    #pragma omp parallel for if(n >= 32) schedule(dynamic, 64)
    for (int i = 0; i < n; i++) canon(k, labels + (int64_t)i * k, A + (int64_t)i * k * k, out + (int64_t)i * (2 * k + k * k), NULL);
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
    int mni;                                             /* count (key, orbit, node) triples */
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
    int orb[KMAX];
    raw_key_orb(e->g, e->sub, e->k, e->key, e->mni ? orb : NULL);
    if (e->allowed && !key_allowed(e)) return;
    if (e->mode == 0) {
        if (e->mni) add_triples(e->tab, e->key, 2 * e->k + e->k * e->k, e->sub, orb, e->k);
        else table_add(e->tab, e->key, 1);
        return;
    }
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
                    int part, int n_parts, int mni, table_t *out_tab, int32_t **out_rows, int64_t *out_nrows) {
    int kl = 2 * k + k * k + (mni ? 5 : 0);  /* table key length (triples with mni) */
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    table_t *tabs = calloc(nt, sizeof(table_t));
    esu_t *es = calloc(nt, sizeof(esu_t));
    #pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num();
        esu_t *e = &es[t];
        e->g = g; e->k = k; e->mode = mode; e->allowed = allowed; e->n_allowed = n_allowed;
        e->part = part; e->n_parts = n_parts; e->mni = mni;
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
   Only keys with count >= min_count are returned (support 0: number of node sets; 1: minimum-image
   support, the minimum over orbits of the number of distinct nodes). n_parts > 1: enumerate n_parts times,
   each pass keeping keys with hash % n_parts == pass (exact; memory / n_parts). */
result_t *esu_count(int n, const int64_t *nptr, const int32_t *nidx, const int64_t *optr, const int32_t *oidx,
                    const int8_t *olab, const uint16_t *lab, int k, const uint8_t *allowed, int64_t n_allowed,
                    int64_t min_count, int n_parts, int support, int nthreads) {
    graph_t g; set_graph(&g, n, nptr, nidx, optr, oidx, olab, lab);
    int kl = 2 * k + k * k;
    result_t *r = calloc(1, sizeof(result_t));
    r->kl = kl; r->k = k; r->m = 0;
    int64_t cap = 1024;
    r->keys = malloc((size_t)cap * kl); r->counts = malloc((size_t)cap * sizeof(int64_t));
    if (n_parts < 1) n_parts = 1;
    for (int part = 0; part < n_parts; part++) {
        table_t tab;
        esu_run(&g, k, nthreads, 0, n_allowed > 0 ? allowed : NULL, n_allowed, part, n_parts, support, &tab, NULL, NULL);
        if (support) { table_t red; mni_reduce(&tab, kl, &red); table_free(&tab); tab = red; }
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
    esu_run(&g, k, nthreads, 1, allowed, n_allowed, 0, 1, 0, NULL, &r->rows, &r->m);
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

/* Canonical key and orbit of each node for given rows: keys into out (nrows x kl), orbit of row r's
   node i (smallest canonical position of its orbit) into orb[r * k + i]. */
void row_orbits(int n, const int64_t *optr, const int32_t *oidx, const int8_t *olab, const uint16_t *lab,
                const int32_t *rows, int64_t nrows, int k, uint8_t *out, int32_t *orb, int nthreads) {
    graph_t g; set_graph(&g, n, NULL, NULL, optr, oidx, olab, lab);
    int kl = 2 * k + k * k;
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int64_t r = 0; r < nrows; r++) {
        int o[KMAX];
        raw_key_orb(&g, rows + r * k, k, out + r * kl, o);
        for (int i = 0; i < k; i++) orb[r * k + i] = o[i];
    }
}

/* Repeated-unit (twin) family counts. rows/orb: occurrences of a fragment and the orbit id of each node.
   The core of an occurrence = its nodes whose orbit is not role_orbit. For every distinct core (node set),
   m = number of nodes w with label role_label, not in the core, whose edges to every core node c equal
   (att_out[orbit(c)], att_in[orbit(c)]) (edge c->w, edge w->c; 0 = no edge). Writes m for each distinct
   core into m_out (first *ncores entries). In-edges: iptr/iidx/ilab (CSR by target). */
static void sort_small(int32_t *v, int k);

static int8_t in_label(const int64_t *iptr, const int32_t *iidx, const int8_t *ilab, int b, int a) {
    int64_t lo = iptr[b], hi = iptr[b + 1] - 1;      /* edge a -> b, searched among b's in-edges */
    while (lo <= hi) { int64_t m = (lo + hi) / 2; if (iidx[m] == a) return ilab[m]; if (iidx[m] < a) lo = m + 1; else hi = m - 1; }
    return 0;
}

void twin_counts(int n, const int64_t *optr, const int32_t *oidx, const int8_t *olab,
                 const int64_t *iptr, const int32_t *iidx, const int8_t *ilab, const uint16_t *lab,
                 const int32_t *rows, const int32_t *orb, int64_t nrows, int k, int role_orbit,
                 const int8_t *att_out, const int8_t *att_in, int role_label, int64_t *m_out, int64_t *ncores,
                 int nthreads) {
    graph_t g; set_graph(&g, n, NULL, NULL, optr, oidx, olab, lab);
    int kc = 0;
    for (int i = 0; i < k; i++) if (orb[i] != role_orbit) kc++;   /* core size (same for every row) */
    /* distinct cores: hash on sorted core node ids */
    table_t t; table_init(&t, 4 * KMAX, 1024);
    int64_t *first = malloc((size_t)(nrows > 0 ? nrows : 1) * sizeof(int64_t)); int64_t nc = 0;
    for (int64_t r = 0; r < nrows; r++) {
        int32_t c[KMAX]; int m = 0;
        for (int i = 0; i < k; i++) if (orb[r * k + i] != role_orbit) c[m++] = rows[r * k + i];
        sort_small(c, m);
        uint8_t key[4 * KMAX]; memset(key, 0, sizeof key); memcpy(key, c, 4 * m);
        int64_t before = t.size;
        table_add(&t, key, 1);
        if (t.size > before) first[nc++] = r;
    }
    table_free(&t);
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
    for (int64_t q = 0; q < nc; q++) {
        int64_t r = first[q];
        int32_t cn[KMAX]; int co[KMAX]; int m = 0;
        for (int i = 0; i < k; i++) if (orb[r * k + i] != role_orbit) { cn[m] = rows[r * k + i]; co[m] = orb[r * k + i]; m++; }
        int s = -1;
        for (int i = 0; i < m; i++) if (att_out[co[i]] || att_in[co[i]]) { s = i; break; }
        int64_t cnt = 0;
        if (s >= 0) {
            int use_out = att_out[co[s]] != 0;
            int64_t lo = use_out ? optr[cn[s]] : iptr[cn[s]], hi = use_out ? optr[cn[s] + 1] : iptr[cn[s] + 1];
            for (int64_t p = lo; p < hi; p++) {
                int32_t w = use_out ? oidx[p] : iidx[p];
                int8_t l = use_out ? olab[p] : ilab[p];
                if (l != (use_out ? att_out[co[s]] : att_in[co[s]]) || lab[w] != role_label) continue;
                int ok = 1;
                for (int i = 0; i < m && ok; i++) {
                    if (cn[i] == w) { ok = 0; break; }
                    if (edge_label(&g, cn[i], w) != att_out[co[i]] || in_label(iptr, iidx, ilab, cn[i], w) != att_in[co[i]]) ok = 0;
                }
                cnt += ok;
            }
        }
        m_out[q] = cnt;
    }
    (void)kc;
    *ncores = nc;
    free(first);
}

/* Neighbour-group keys for local maxima (same groups as graph_motifs.local_maxima). For fragment i (labels
   lab[i*k..], adjacency A[i*k*k..]) and node v: sub_out = canonical key with v's label replaced by the
   wildcard 65535 (substitution group); del_out = canonical key of the fragment without v, del_ok = 1 if that
   remainder is weakly connected (node-swap group). Key lengths: kl = 2k + k*k, kl1 = 2(k-1) + (k-1)^2. */
void neighbour_keys(int nkeys, int k, const uint16_t *lab, const int8_t *A, uint8_t *sub_out, uint8_t *del_out,
                    uint8_t *del_ok, int nthreads) {
    int kl = 2 * k + k * k, k1 = k - 1, kl1 = 2 * k1 + k1 * k1;
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 64)
    for (int i = 0; i < nkeys; i++) {
        const uint16_t *L = lab + (int64_t)i * k; const int8_t *M = A + (int64_t)i * k * k;
        for (int v = 0; v < k; v++) {
            uint16_t L2[KMAX]; memcpy(L2, L, k * sizeof(uint16_t)); L2[v] = 65535;
            canon(k, L2, M, sub_out + ((int64_t)i * k + v) * kl, NULL);
            uint8_t *dk = del_out + ((int64_t)i * k + v) * (kl1 > 0 ? kl1 : 1);
            del_ok[(int64_t)i * k + v] = 0;
            if (k1 < 1) continue;
            int rest[KMAX], m = 0;
            for (int u = 0; u < k; u++) if (u != v) rest[m++] = u;
            int seen[KMAX] = {0}, stack[KMAX], sp = 0, cnt = 1;     /* weak connectivity of the rest */
            seen[0] = 1; stack[sp++] = 0;
            while (sp) {
                int a = stack[--sp];
                for (int b = 0; b < m; b++)
                    if (!seen[b] && (M[rest[a] * k + rest[b]] || M[rest[b] * k + rest[a]])) { seen[b] = 1; stack[sp++] = b; cnt++; }
            }
            if (cnt != m) continue;
            uint16_t L3[KMAX]; int8_t M3[KMAX * KMAX];
            for (int a = 0; a < m; a++) { L3[a] = L[rest[a]]; for (int b = 0; b < m; b++) M3[a * m + b] = M[rest[a] * k + rest[b]]; }
            canon(m, L3, M3, dk, NULL);
            del_ok[(int64_t)i * k + v] = 1;
        }
    }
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

/* ---------------------------------------------------------------- memory-bounded extension
 * Extensions U + {w} (w an undirected neighbour of U, w not in U) of seed occurrences U (rows, k nodes
 * each, any order). Each (k+1)-set is handled once, from its lexicographically smallest k-subset that is
 * a seed occurrence (a k-subset whose canonical key is in seed_keys), so no list of extended sets is
 * stored. mode 0: count canonical keys (only keys in allowed if n_allowed > 0; keys with count >=
 * min_count returned). mode 1: return the (k+1)-node sets (sorted ascending) whose key is in allowed. */
static int key_in(const uint8_t *keys, int64_t n, int kl, const uint8_t *key) {
    int64_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        int64_t m = (lo + hi) / 2;
        int c = memcmp(keys + m * kl, key, kl);
        if (c == 0) return 1;
        if (c < 0) lo = m + 1; else hi = m - 1;
    }
    return 0;
}

static int cmp_rows(const int32_t *a, const int32_t *b, int k) {
    for (int i = 0; i < k; i++) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

static void sort_small(int32_t *v, int k) {
    for (int i = 1; i < k; i++) { int32_t x = v[i]; int j = i - 1; while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; } v[j + 1] = x; }
}

static int is_weak_conn(const graph_t *g, const int32_t *S, int k);
static int labels_in_keys(const graph_t *g, const int32_t *S, int k, const uint8_t *keys, int64_t n_keys, int kl);

static result_t *extend_run(const graph_t *g, const int32_t *rows, int64_t nrows, int k, const uint8_t *seed_keys,
                            int64_t n_seed, const uint8_t *allowed, int64_t n_allowed, int64_t min_count, int mode,
                            int support, int nthreads) {
    int k2 = k + 1, kl = 2 * k + k * k, kl2 = 2 * k2 + k2 * k2, klt = kl2 + (support ? 5 : 0);
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    table_t *tabs = calloc(nt, sizeof(table_t));
    int32_t **buf = calloc(nt, sizeof(int32_t *)); int64_t *nb = calloc(nt, sizeof(int64_t)), *cb = calloc(nt, sizeof(int64_t));
    #pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num();
        int64_t *stamp = malloc((size_t)g->n * sizeof(int64_t));
        for (int64_t i = 0; i < g->n; i++) stamp[i] = -1;
        uint8_t key[2 * KMAX + KMAX * KMAX], skey[2 * KMAX + KMAX * KMAX];
        int orb[KMAX + 1];
        if (mode == 0) table_init(&tabs[t], klt, 1024);
        #pragma omp for schedule(dynamic, 64)
        for (int64_t r = 0; r < nrows; r++) {
            int32_t U[KMAX];
            memcpy(U, rows + r * k, k * sizeof(int32_t)); sort_small(U, k);
            for (int a = 0; a < k; a++) stamp[U[a]] = r;
            for (int a = 0; a < k; a++)
                for (int64_t p = g->nptr[U[a]]; p < g->nptr[U[a] + 1]; p++) {
                    int32_t w = g->nidx[p];
                    if (stamp[w] == r) continue;          /* in U or already tried for this U */
                    stamp[w] = r;
                    int32_t U2[KMAX + 1];
                    memcpy(U2, U, k * sizeof(int32_t)); U2[k] = w; sort_small(U2, k2);
                    int skip = 0;                          /* is there a smaller seed occurrence in U2? */
                    for (int j = 0; j < k2 && !skip; j++) {
                        int32_t S[KMAX]; int m = 0;
                        for (int i = 0; i < k2; i++) if (i != j) S[m++] = U2[i];
                        if (cmp_rows(S, U, k) >= 0) continue;
                        if (!labels_in_keys(g, S, k, seed_keys, n_seed, kl)) continue;
                        if (!is_weak_conn(g, S, k)) continue;
                        raw_key(g, S, k, skey);
                        if (key_in(seed_keys, n_seed, kl, skey)) skip = 1;
                    }
                    if (skip) continue;
                    if (n_allowed > 0 && !labels_in_keys(g, U2, k2, allowed, n_allowed, kl2)) continue;
                    raw_key_orb(g, U2, k2, key, (mode == 0 && support) ? orb : NULL);
                    if (n_allowed > 0 && !key_in(allowed, n_allowed, kl2, key)) continue;
                    if (mode == 0) {
                        if (support) add_triples(&tabs[t], key, kl2, U2, orb, k2);
                        else table_add(&tabs[t], key, 1);
                        continue;
                    }
                    if (nb[t] == cb[t]) { cb[t] = cb[t] * 2 + 4096; buf[t] = realloc(buf[t], (size_t)cb[t] * k2 * sizeof(int32_t)); }
                    memcpy(buf[t] + nb[t] * k2, U2, k2 * sizeof(int32_t)); nb[t]++;
                }
        }
        free(stamp);
    }
    result_t *res = calloc(1, sizeof(result_t));
    res->k = k2; res->kl = kl2;
    if (mode == 0) {
        table_t tab; table_init(&tab, klt, 1024);
        for (int t = 0; t < nt; t++) {
            for (int64_t i = 0; i < tabs[t].cap; i++) if (tabs[t].used[i]) table_add(&tab, tabs[t].keys + i * klt, tabs[t].cnt[i]);
            table_free(&tabs[t]);
        }
        if (support) { table_t red; mni_reduce(&tab, kl2, &red); table_free(&tab); tab = red; }
        int64_t m = 0;
        for (int64_t i = 0; i < tab.cap; i++) if (tab.used[i] && tab.cnt[i] >= min_count) m++;
        res->m = m;
        res->keys = malloc((size_t)(m > 0 ? m : 1) * kl2); res->counts = malloc((size_t)(m > 0 ? m : 1) * sizeof(int64_t));
        int64_t j = 0;
        for (int64_t i = 0; i < tab.cap; i++)
            if (tab.used[i] && tab.cnt[i] >= min_count) { memcpy(res->keys + j * kl2, tab.keys + i * kl2, kl2); res->counts[j] = tab.cnt[i]; j++; }
        table_free(&tab);
    } else {
        int64_t tot = 0;
        for (int t = 0; t < nt; t++) tot += nb[t];
        res->m = tot;
        res->rows = malloc((size_t)(tot > 0 ? tot : 1) * k2 * sizeof(int32_t));
        int64_t off = 0;
        for (int t = 0; t < nt; t++) {
            if (nb[t]) memcpy(res->rows + off * k2, buf[t], (size_t)nb[t] * k2 * sizeof(int32_t));
            off += nb[t]; free(buf[t]);
        }
    }
    free(tabs); free(buf); free(nb); free(cb);
    return res;
}

result_t *extend_count(int n, const int64_t *nptr, const int32_t *nidx, const int64_t *optr, const int32_t *oidx,
                       const int8_t *olab, const uint16_t *lab, const int32_t *rows, int64_t nrows, int k,
                       const uint8_t *seed_keys, int64_t n_seed, const uint8_t *allowed, int64_t n_allowed,
                       int64_t min_count, int support, int nthreads) {
    graph_t g; set_graph(&g, n, nptr, nidx, optr, oidx, olab, lab);
    return extend_run(&g, rows, nrows, k, seed_keys, n_seed, allowed, n_allowed, min_count, 0, support, nthreads);
}

result_t *extend_collect(int n, const int64_t *nptr, const int32_t *nidx, const int64_t *optr, const int32_t *oidx,
                         const int8_t *olab, const uint16_t *lab, const int32_t *rows, int64_t nrows, int k,
                         const uint8_t *seed_keys, int64_t n_seed, const uint8_t *allowed, int64_t n_allowed,
                         int nthreads) {
    graph_t g; set_graph(&g, n, nptr, nidx, optr, oidx, olab, lab);
    return extend_run(&g, rows, nrows, k, seed_keys, n_seed, allowed, n_allowed, 1, 1, 0, nthreads);
}

static int is_weak_conn(const graph_t *g, const int32_t *S, int k) {
    if (k <= 1) return 1;
    uint32_t seen = 1u;
    int stack[KMAX], sp = 0, cnt = 1;
    stack[sp++] = 0;
    while (sp) {
        int i = stack[--sp];
        for (int j = 0; j < k; j++) {
            if (!(seen & (1u << j)) && (edge_label(g, S[i], S[j]) || edge_label(g, S[j], S[i]))) {
                seen |= (1u << j); stack[sp++] = j; cnt++;
            }
        }
    }
    return cnt == k;
}

/* Exact O(log n_seed) sorted-label prefilter: first 2*k bytes of every canonical key are the
   sorted uint16 labels LE, and keys is sorted lexicographically. Skips canon() when no target
   key has the same node-label multiset. */
static int labels_in_keys(const graph_t *g, const int32_t *S, int k, const uint8_t *keys, int64_t n_keys, int kl) {
    uint16_t L[KMAX];
    for (int i = 0; i < k; i++) {
        uint16_t x = g->lab[S[i]];
        int j = i - 1;
        while (j >= 0 && L[j] > x) { L[j + 1] = L[j]; j--; }
        L[j + 1] = x;
    }
    uint8_t lb[2 * KMAX];
    for (int i = 0; i < k; i++) { lb[2 * i] = L[i] & 0xff; lb[2 * i + 1] = L[i] >> 8; }
    int64_t lo = 0, hi = n_keys - 1;
    int ll = 2 * k;
    while (lo <= hi) {
        int64_t m = (lo + hi) / 2;
        int c = memcmp(keys + m * kl, lb, ll);
        if (c == 0) return 1;
        if (c < 0) lo = m + 1; else hi = m - 1;
    }
    return 0;
}

/* Combined exact 1-node (from size kt-1) + 2-node (from size kt-2) connected extension.
   Pass 1 emits every kt-node set containing a seed in seed1 (once, from its smallest seed1).
   Pass 2 emits every kt-node set containing a seed in seed2 and NO seed in seed1 (once, from
   its smallest seed2). Pass 1 and Pass 2 are disjoint and feed one shared table so both "sets"
   and "mni" support are exact without storing intermediate node sets. */
static result_t *extend_multi_run(const graph_t *g, int kt,
                                  const int32_t *rows1, int64_t nrows1, const uint8_t *seed1, int64_t n_seed1,
                                  const int32_t *rows2, int64_t nrows2, const uint8_t *seed2, int64_t n_seed2,
                                  const uint8_t *allowed, int64_t n_allowed, int64_t min_count, int mode,
                                  int support, int nthreads) {
    int k1 = kt - 1, k2 = kt - 2;
    int kl = 2 * kt + kt * kt, kl1 = 2 * k1 + k1 * k1, kl2 = k2 > 0 ? (2 * k2 + k2 * k2) : 0;
    int klt = kl + (support ? 5 : 0);
    int nt = nthreads > 0 ? nthreads : omp_get_max_threads();
    table_t *tabs = calloc(nt, sizeof(table_t));
    int32_t **buf = calloc(nt, sizeof(int32_t *));
    int64_t *nb = calloc(nt, sizeof(int64_t)), *cb = calloc(nt, sizeof(int64_t));
    #pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num();
        int64_t *stamp = calloc((size_t)g->n, sizeof(int64_t));
        uint8_t key[2 * KMAX + KMAX * KMAX], skey[2 * KMAX + KMAX * KMAX];
        int orb[KMAX];
        if (mode == 0) table_init(&tabs[t], klt, 1024);

        /* Pass 1: 1-node extensions from size kt-1 */
        if (nrows1 > 0 && n_seed1 > 0) {
            #pragma omp for schedule(dynamic, 64)
            for (int64_t r = 0; r < nrows1; r++) {
                int64_t mk = r + 1;
                int32_t U[KMAX];
                memcpy(U, rows1 + r * k1, k1 * sizeof(int32_t)); sort_small(U, k1);
                for (int a = 0; a < k1; a++) stamp[U[a]] = mk;
                for (int a = 0; a < k1; a++)
                    for (int64_t p = g->nptr[U[a]]; p < g->nptr[U[a] + 1]; p++) {
                        int32_t w = g->nidx[p];
                        if (stamp[w] == mk) continue;
                        stamp[w] = mk;
                        int32_t U2[KMAX];
                        memcpy(U2, U, k1 * sizeof(int32_t)); U2[k1] = w; sort_small(U2, kt);
                        int skip = 0;
                        for (int j = 0; j < kt && !skip; j++) {
                            int32_t S[KMAX]; int m = 0;
                            for (int i = 0; i < kt; i++) if (i != j) S[m++] = U2[i];
                            if (cmp_rows(S, U, k1) >= 0) continue;
                            if (!labels_in_keys(g, S, k1, seed1, n_seed1, kl1)) continue;
                            if (!is_weak_conn(g, S, k1)) continue;
                            raw_key(g, S, k1, skey);
                            if (key_in(seed1, n_seed1, kl1, skey)) skip = 1;
                        }
                        if (skip) continue;
                        if (n_allowed > 0 && !labels_in_keys(g, U2, kt, allowed, n_allowed, kl)) continue;
                        raw_key_orb(g, U2, kt, key, (mode == 0 && support) ? orb : NULL);
                        if (n_allowed > 0 && !key_in(allowed, n_allowed, kl, key)) continue;
                        if (mode == 0) {
                            if (support) add_triples(&tabs[t], key, kl, U2, orb, kt);
                            else table_add(&tabs[t], key, 1);
                        } else {
                            if (nb[t] == cb[t]) { cb[t] = cb[t] * 2 + 4096; buf[t] = realloc(buf[t], (size_t)cb[t] * kt * sizeof(int32_t)); }
                            memcpy(buf[t] + nb[t] * kt, U2, kt * sizeof(int32_t)); nb[t]++;
                        }
                    }
            }
        }

        /* Pass 2: 2-node extensions from size kt-2, excluding any kt-set containing a seed1 */
        if (nrows2 > 0 && n_seed2 > 0 && k2 >= 1) {
            int64_t base_mk = nrows1 + 2;
            int32_t *n1_buf = NULL;
            int64_t n1_cap = 0;
            #pragma omp for schedule(dynamic, 32)
            for (int64_t r = 0; r < nrows2; r++) {
                int64_t mk_u = base_mk + 2 * r;
                int64_t mk_n1 = mk_u + 1;
                int32_t U[KMAX];
                memcpy(U, rows2 + r * k2, k2 * sizeof(int32_t)); sort_small(U, k2);
                for (int a = 0; a < k2; a++) stamp[U[a]] = mk_u;
                int64_t n1_len = 0;
                for (int a = 0; a < k2; a++)
                    for (int64_t p = g->nptr[U[a]]; p < g->nptr[U[a] + 1]; p++) {
                        int32_t w = g->nidx[p];
                        if (stamp[w] >= mk_u) continue;
                        stamp[w] = mk_n1;
                        if (n1_len == n1_cap) { n1_cap = n1_cap * 2 + 256; n1_buf = realloc(n1_buf, (size_t)n1_cap * sizeof(int32_t)); }
                        n1_buf[n1_len++] = w;
                    }
                /* Emit helper macro/loop for candidate pair (w1, w2) */
                for (int64_t i = 0; i < n1_len; i++) {
                    int32_t w1 = n1_buf[i];
                    /* Case 2a: second direct neighbour w2 = n1_buf[j], j > i */
                    for (int64_t j = i + 1; j < n1_len; j++) {
                        int32_t U2[KMAX];
                        memcpy(U2, U, k2 * sizeof(int32_t)); U2[k2] = w1; U2[k2 + 1] = n1_buf[j]; sort_small(U2, kt);
                        int skip = 0;
                        if (n_seed1 > 0) {
                            for (int q = 0; q < kt && !skip; q++) {
                                int32_t S[KMAX]; int m = 0;
                                for (int idx = 0; idx < kt; idx++) if (idx != q) S[m++] = U2[idx];
                                if (!labels_in_keys(g, S, k1, seed1, n_seed1, kl1)) continue;
                                if (!is_weak_conn(g, S, k1)) continue;
                                raw_key(g, S, k1, skey);
                                if (key_in(seed1, n_seed1, kl1, skey)) skip = 1;
                            }
                        }
                        for (int q1 = 0; q1 < kt && !skip; q1++)
                            for (int q2 = q1 + 1; q2 < kt && !skip; q2++) {
                                int32_t T[KMAX]; int m = 0;
                                for (int idx = 0; idx < kt; idx++) if (idx != q1 && idx != q2) T[m++] = U2[idx];
                                if (cmp_rows(T, U, k2) >= 0) continue;
                                if (!labels_in_keys(g, T, k2, seed2, n_seed2, kl2)) continue;
                                if (!is_weak_conn(g, T, k2)) continue;
                                raw_key(g, T, k2, skey);
                                if (key_in(seed2, n_seed2, kl2, skey)) skip = 1;
                            }
                        if (skip) continue;
                        if (n_allowed > 0 && !labels_in_keys(g, U2, kt, allowed, n_allowed, kl)) continue;
                        raw_key_orb(g, U2, kt, key, (mode == 0 && support) ? orb : NULL);
                        if (n_allowed > 0 && !key_in(allowed, n_allowed, kl, key)) continue;
                        if (mode == 0) {
                            if (support) add_triples(&tabs[t], key, kl, U2, orb, kt);
                            else table_add(&tabs[t], key, 1);
                        } else {
                            if (nb[t] == cb[t]) { cb[t] = cb[t] * 2 + 4096; buf[t] = realloc(buf[t], (size_t)cb[t] * kt * sizeof(int32_t)); }
                            memcpy(buf[t] + nb[t] * kt, U2, kt * sizeof(int32_t)); nb[t]++;
                        }
                    }
                    /* Case 2b: 2-hop chain w2 in N(w1) \ (U union N1) */
                    for (int64_t p = g->nptr[w1]; p < g->nptr[w1 + 1]; p++) {
                        int32_t w2 = g->nidx[p];
                        if (stamp[w2] >= mk_u) continue;
                        int32_t U2[KMAX];
                        memcpy(U2, U, k2 * sizeof(int32_t)); U2[k2] = w1; U2[k2 + 1] = w2; sort_small(U2, kt);
                        int skip = 0;
                        if (n_seed1 > 0) {
                            for (int q = 0; q < kt && !skip; q++) {
                                int32_t S[KMAX]; int m = 0;
                                for (int idx = 0; idx < kt; idx++) if (idx != q) S[m++] = U2[idx];
                                if (!labels_in_keys(g, S, k1, seed1, n_seed1, kl1)) continue;
                                if (!is_weak_conn(g, S, k1)) continue;
                                raw_key(g, S, k1, skey);
                                if (key_in(seed1, n_seed1, kl1, skey)) skip = 1;
                            }
                        }
                        for (int q1 = 0; q1 < kt && !skip; q1++)
                            for (int q2 = q1 + 1; q2 < kt && !skip; q2++) {
                                int32_t T[KMAX]; int m = 0;
                                for (int idx = 0; idx < kt; idx++) if (idx != q1 && idx != q2) T[m++] = U2[idx];
                                if (cmp_rows(T, U, k2) >= 0) continue;
                                if (!labels_in_keys(g, T, k2, seed2, n_seed2, kl2)) continue;
                                if (!is_weak_conn(g, T, k2)) continue;
                                raw_key(g, T, k2, skey);
                                if (key_in(seed2, n_seed2, kl2, skey)) skip = 1;
                            }
                        if (skip) continue;
                        if (n_allowed > 0 && !labels_in_keys(g, U2, kt, allowed, n_allowed, kl)) continue;
                        raw_key_orb(g, U2, kt, key, (mode == 0 && support) ? orb : NULL);
                        if (n_allowed > 0 && !key_in(allowed, n_allowed, kl, key)) continue;
                        if (mode == 0) {
                            if (support) add_triples(&tabs[t], key, kl, U2, orb, kt);
                            else table_add(&tabs[t], key, 1);
                        } else {
                            if (nb[t] == cb[t]) { cb[t] = cb[t] * 2 + 4096; buf[t] = realloc(buf[t], (size_t)cb[t] * kt * sizeof(int32_t)); }
                            memcpy(buf[t] + nb[t] * kt, U2, kt * sizeof(int32_t)); nb[t]++;
                        }
                    }
                }
            }
            free(n1_buf);
        }
        free(stamp);
    }
    result_t *res = calloc(1, sizeof(result_t));
    res->k = kt; res->kl = kl;
    if (mode == 0) {
        table_t tab; table_init(&tab, klt, 1024);
        for (int t = 0; t < nt; t++) {
            for (int64_t i = 0; i < tabs[t].cap; i++) if (tabs[t].used[i]) table_add(&tab, tabs[t].keys + i * klt, tabs[t].cnt[i]);
            table_free(&tabs[t]);
        }
        if (support) { table_t red; mni_reduce(&tab, kl, &red); table_free(&tab); tab = red; }
        int64_t m = 0;
        for (int64_t i = 0; i < tab.cap; i++) if (tab.used[i] && tab.cnt[i] >= min_count) m++;
        res->m = m;
        res->keys = malloc((size_t)(m > 0 ? m : 1) * kl); res->counts = malloc((size_t)(m > 0 ? m : 1) * sizeof(int64_t));
        int64_t j = 0;
        for (int64_t i = 0; i < tab.cap; i++)
            if (tab.used[i] && tab.cnt[i] >= min_count) { memcpy(res->keys + j * kl, tab.keys + i * kl, kl); res->counts[j] = tab.cnt[i]; j++; }
        table_free(&tab);
    } else {
        int64_t tot = 0;
        for (int t = 0; t < nt; t++) tot += nb[t];
        res->m = tot;
        res->rows = malloc((size_t)(tot > 0 ? tot : 1) * kt * sizeof(int32_t));
        int64_t off = 0;
        for (int t = 0; t < nt; t++) {
            if (nb[t]) memcpy(res->rows + off * kt, buf[t], (size_t)nb[t] * kt * sizeof(int32_t));
            off += nb[t]; free(buf[t]);
        }
    }
    free(tabs); free(buf); free(nb); free(cb);
    return res;
}

result_t *extend_multi_count(int n, const int64_t *nptr, const int32_t *nidx, const int64_t *optr, const int32_t *oidx,
                             const int8_t *olab, const uint16_t *lab, int kt,
                             const int32_t *rows1, int64_t nrows1, const uint8_t *seed1, int64_t n_seed1,
                             const int32_t *rows2, int64_t nrows2, const uint8_t *seed2, int64_t n_seed2,
                             const uint8_t *allowed, int64_t n_allowed, int64_t min_count, int support, int nthreads) {
    graph_t g; set_graph(&g, n, nptr, nidx, optr, oidx, olab, lab);
    return extend_multi_run(&g, kt, rows1, nrows1, seed1, n_seed1, rows2, nrows2, seed2, n_seed2,
                            allowed, n_allowed, min_count, 0, support, nthreads);
}

result_t *extend_multi_collect(int n, const int64_t *nptr, const int32_t *nidx, const int64_t *optr, const int32_t *oidx,
                               const int8_t *olab, const uint16_t *lab, int kt,
                               const int32_t *rows1, int64_t nrows1, const uint8_t *seed1, int64_t n_seed1,
                               const int32_t *rows2, int64_t nrows2, const uint8_t *seed2, int64_t n_seed2,
                               const uint8_t *allowed, int64_t n_allowed, int nthreads) {
    graph_t g; set_graph(&g, n, nptr, nidx, optr, oidx, olab, lab);
    return extend_multi_run(&g, kt, rows1, nrows1, seed1, n_seed1, rows2, nrows2, seed2, n_seed2,
                            allowed, n_allowed, 1, 1, 0, nthreads);
}

/* ---------------------------------------------------------------- null graphs
 * Degree-preserving swaps, same rules as graph_motifs.randomized / randomized_undirected /
 * randomized_reciprocal (Python), with xoshiro256** random numbers (different streams from numpy).
 * Edge set: open-addressing hash set of 64-bit keys with backward-shift deletion. */
typedef struct { uint64_t s[4]; } rng_t;
static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t splitmix(uint64_t *x) { uint64_t z = (*x += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
static void rng_seed(rng_t *r, uint64_t seed) { for (int i = 0; i < 4; i++) r->s[i] = splitmix(&seed); }
static uint64_t rng_next(rng_t *r) {
    uint64_t *s = r->s, res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return res;
}
static uint64_t rng_below(rng_t *r, uint64_t n) { return (uint64_t)(((unsigned __int128)rng_next(r) * n) >> 64); }

typedef struct { uint64_t *k; uint8_t *u; uint64_t cap; } eset_t;
static uint64_t mix64(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; return x ^ (x >> 33); }
static void es_init(eset_t *e, int64_t m) { e->cap = 1024; while (e->cap < (uint64_t)(4 * m + 16)) e->cap <<= 1; e->k = malloc(e->cap * 8); e->u = calloc(e->cap, 1); }
static void es_free(eset_t *e) { free(e->k); free(e->u); }
static int es_has(const eset_t *e, uint64_t key) {
    uint64_t i = mix64(key) & (e->cap - 1);
    while (e->u[i]) { if (e->k[i] == key) return 1; i = (i + 1) & (e->cap - 1); }
    return 0;
}
static void es_add(eset_t *e, uint64_t key) {
    uint64_t i = mix64(key) & (e->cap - 1);
    while (e->u[i]) { if (e->k[i] == key) return; i = (i + 1) & (e->cap - 1); }
    e->u[i] = 1; e->k[i] = key;
}
static void es_del(eset_t *e, uint64_t key) {
    uint64_t i = mix64(key) & (e->cap - 1), mask = e->cap - 1;
    while (e->u[i] && e->k[i] != key) i = (i + 1) & mask;
    if (!e->u[i]) return;
    uint64_t j = i;
    for (;;) {                                  /* backward-shift deletion */
        j = (j + 1) & mask;
        if (!e->u[j]) break;
        uint64_t h = mix64(e->k[j]) & mask;
        if ((j > i && (h <= i || h > j)) || (j < i && (h <= i && h > j))) { e->k[i] = e->k[j]; i = j; }
    }
    e->u[i] = 0;
}
#define DKEY(a, b) (((uint64_t)(uint32_t)(a) << 32) | (uint32_t)(b))
#define UKEY(a, b) ((a) < (b) ? DKEY(a, b) : DKEY(b, a))

/* group arrays: gof[i] = group of edge i (-1: frozen), gorder = edge indices by group, gstart = offsets */
static void pick_partner(rng_t *r, const int32_t *gof, const int64_t *gorder, const int64_t *gstart, int64_t i, int64_t *j) {
    int32_t g = gof[i];
    int64_t lo = gstart[g], sz = gstart[g + 1] - lo;
    *j = gorder[lo + (int64_t)rng_below(r, (uint64_t)sz)];
}

/* directed: edge i = src[i] -> dst[i]; swaps targets (a->b, c->d => a->d, c->b) within groups */
int64_t null_directed(int64_t m, const int32_t *src, int32_t *dst, const int32_t *gof, const int64_t *gorder,
                      const int64_t *gstart, int64_t nswaps, uint64_t seed) {
    rng_t r; rng_seed(&r, seed);
    eset_t e; es_init(&e, m);
    for (int64_t i = 0; i < m; i++) es_add(&e, DKEY(src[i], dst[i]));
    int64_t acc = 0;
    for (int64_t t = 0; t < nswaps; t++) {
        int64_t i = (int64_t)rng_below(&r, (uint64_t)m), j;
        if (gof[i] < 0) continue;               /* frozen */
        pick_partner(&r, gof, gorder, gstart, i, &j);
        int32_t a = src[i], b = dst[i], c = src[j], d = dst[j];
        if (a == d || c == b || es_has(&e, DKEY(a, d)) || es_has(&e, DKEY(c, b))) continue;
        es_del(&e, DKEY(a, b)); es_del(&e, DKEY(c, d)); es_add(&e, DKEY(a, d)); es_add(&e, DKEY(c, b));
        dst[i] = d; dst[j] = b; acc++;
    }
    es_free(&e);
    return acc;
}

/* undirected: edge i = {ua[i], ub[i]}; double edge swaps {a,b},{c,d} => {a,d},{c,b} (random pairing) */
int64_t null_undirected(int64_t m, int32_t *ua, int32_t *ub, const int32_t *gof, const int64_t *gorder,
                        const int64_t *gstart, int64_t nswaps, uint64_t seed) {
    rng_t r; rng_seed(&r, seed);
    eset_t e; es_init(&e, m);
    for (int64_t i = 0; i < m; i++) es_add(&e, UKEY(ua[i], ub[i]));
    int64_t acc = 0;
    for (int64_t t = 0; t < nswaps; t++) {
        int64_t i = (int64_t)rng_below(&r, (uint64_t)m), j;
        if (gof[i] < 0) continue;
        pick_partner(&r, gof, gorder, gstart, i, &j);
        int32_t a = ua[i], b = ub[i], c = ua[j], d = ub[j];
        if (rng_next(&r) >> 63) { int32_t x = c; c = d; d = x; }
        if (a == b || a == c || a == d || b == c || b == d || c == d) continue;
        if (es_has(&e, UKEY(a, d)) || es_has(&e, UKEY(c, b))) continue;
        es_del(&e, UKEY(a, b)); es_del(&e, UKEY(ua[j], ub[j])); es_add(&e, UKEY(a, d)); es_add(&e, UKEY(c, b));
        ua[i] = a; ub[i] = d; ua[j] = c; ub[j] = b; acc++;
    }
    es_free(&e);
    return acc;
}

/* reciprocal: single edges (sa->sb) swapped as directed edges, rejecting any swap that creates a
   duplicate or a new mutual pair; mutual pairs {pa,pb} swapped as undirected edges (both directions
   must be free). Keeps each node's single in/out degree and number of mutual partners. */
int64_t null_reciprocal(int64_t ms, int32_t *sa, int32_t *sb, int64_t mp, int32_t *pa, int32_t *pb,
                        int64_t swaps_per_edge, uint64_t seed) {
    rng_t r; rng_seed(&r, seed);
    eset_t e; es_init(&e, ms + 2 * mp);
    for (int64_t i = 0; i < ms; i++) es_add(&e, DKEY(sa[i], sb[i]));
    for (int64_t i = 0; i < mp; i++) { es_add(&e, DKEY(pa[i], pb[i])); es_add(&e, DKEY(pb[i], pa[i])); }
    int64_t acc = 0;
    for (int64_t t = 0; ms > 0 && t < swaps_per_edge * ms; t++) {
        int64_t i = (int64_t)rng_below(&r, (uint64_t)ms), j = (int64_t)rng_below(&r, (uint64_t)ms);
        int32_t a = sa[i], b = sb[i], c = sa[j], d = sb[j];
        if (a == d || c == b || es_has(&e, DKEY(a, d)) || es_has(&e, DKEY(d, a)) || es_has(&e, DKEY(c, b)) || es_has(&e, DKEY(b, c))) continue;
        es_del(&e, DKEY(a, b)); es_del(&e, DKEY(c, d)); es_add(&e, DKEY(a, d)); es_add(&e, DKEY(c, b));
        sb[i] = d; sb[j] = b; acc++;
    }
    for (int64_t t = 0; mp > 0 && t < swaps_per_edge * mp; t++) {
        int64_t i = (int64_t)rng_below(&r, (uint64_t)mp), j = (int64_t)rng_below(&r, (uint64_t)mp);
        int32_t a = pa[i], b = pb[i], c = pa[j], d = pb[j];
        if (rng_next(&r) >> 63) { int32_t x = c; c = d; d = x; }
        if (a == d || c == b || es_has(&e, DKEY(a, d)) || es_has(&e, DKEY(d, a)) || es_has(&e, DKEY(c, b)) || es_has(&e, DKEY(b, c))) continue;
        es_del(&e, DKEY(a, b)); es_del(&e, DKEY(b, a)); es_del(&e, DKEY(pa[j], pb[j])); es_del(&e, DKEY(pb[j], pa[j]));
        es_add(&e, DKEY(a, d)); es_add(&e, DKEY(d, a)); es_add(&e, DKEY(c, b)); es_add(&e, DKEY(b, c));
        pa[i] = a; pb[i] = d; pa[j] = c; pb[j] = b; acc++;
    }
    es_free(&e);
    return acc;
}

/* grouped reciprocal: preserves per-group single in/out degrees and per-group mutual partner counts.
   Mutual pairs (pa[i], pb[i]) are canonically oriented by group rank; psym[i]=1 allows random flips
   within symmetric mutual groups (e.g. same node label), psym[i]=0 keeps endpoint orientation
   (e.g. asymmetric type pair A <-> B). */
int64_t null_reciprocal_grouped(int64_t ms, int32_t *sa, int32_t *sb,
                                const int32_t *sgof, const int64_t *sgorder, const int64_t *sgstart,
                                int64_t mp, int32_t *pa, int32_t *pb,
                                const int32_t *pgof, const int64_t *pgorder, const int64_t *pgstart,
                                const uint8_t *psym, int64_t swaps_per_edge, uint64_t seed) {
    rng_t r; rng_seed(&r, seed);
    eset_t e; es_init(&e, ms + 2 * mp);
    for (int64_t i = 0; i < ms; i++) es_add(&e, DKEY(sa[i], sb[i]));
    for (int64_t i = 0; i < mp; i++) { es_add(&e, DKEY(pa[i], pb[i])); es_add(&e, DKEY(pb[i], pa[i])); }
    int64_t acc = 0;
    for (int64_t t = 0; ms > 0 && t < swaps_per_edge * ms; t++) {
        int64_t i = (int64_t)rng_below(&r, (uint64_t)ms), j;
        if (sgof[i] < 0) continue;
        pick_partner(&r, sgof, sgorder, sgstart, i, &j);
        int32_t a = sa[i], b = sb[i], c = sa[j], d = sb[j];
        if (a == d || c == b || es_has(&e, DKEY(a, d)) || es_has(&e, DKEY(d, a)) || es_has(&e, DKEY(c, b)) || es_has(&e, DKEY(b, c))) continue;
        es_del(&e, DKEY(a, b)); es_del(&e, DKEY(c, d)); es_add(&e, DKEY(a, d)); es_add(&e, DKEY(c, b));
        sb[i] = d; sb[j] = b; acc++;
    }
    for (int64_t t = 0; mp > 0 && t < swaps_per_edge * mp; t++) {
        int64_t i = (int64_t)rng_below(&r, (uint64_t)mp), j;
        if (pgof[i] < 0) continue;
        pick_partner(&r, pgof, pgorder, pgstart, i, &j);
        int32_t a = pa[i], b = pb[i], c = pa[j], d = pb[j];
        if (psym[i] && (rng_next(&r) >> 63)) { int32_t x = c; c = d; d = x; }
        if (a == c || b == d || a == d || c == b) continue;
        if (es_has(&e, DKEY(a, d)) || es_has(&e, DKEY(d, a)) || es_has(&e, DKEY(c, b)) || es_has(&e, DKEY(b, c))) continue;
        es_del(&e, DKEY(a, b)); es_del(&e, DKEY(b, a)); es_del(&e, DKEY(pa[j], pb[j])); es_del(&e, DKEY(pb[j], pa[j]));
        es_add(&e, DKEY(a, d)); es_add(&e, DKEY(d, a)); es_add(&e, DKEY(c, b)); es_add(&e, DKEY(b, c));
        pa[i] = a; pb[i] = d; pa[j] = c; pb[j] = b; acc++;
    }
    es_free(&e);
    return acc;
}

void free_result(result_t *r) {
    if (!r) return;
    free(r->keys); free(r->counts); free(r->rows); free(r);
}
