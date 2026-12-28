/* Standalone AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer harness
 * exercising every exported C function in src/fastmotifs.c across normal and boundary cases
 * (empty graph, k=1..6, k=16 canonicalisation, negative edge labels, frozen edges, grouped
 * reciprocal-dyad swaps).
 *
 * Build & run:
 *   gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
 *       tests/asan_fastmotifs.c src/fastmotifs.c -o /tmp/asan_fastmotifs && /tmp/asan_fastmotifs
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int64_t m;
    int kl;
    uint8_t *keys;
    int64_t *counts;
    int32_t *rows;
    int k;
} result_t;

extern result_t *esu_count(int n, const int64_t *nptr, const int32_t *nidx,
                           const int64_t *optr, const int32_t *oidx, const int8_t *olab,
                           const uint16_t *lab, int k, const uint8_t *keep, int64_t nkeep,
                           int64_t lim, int canonical, int mni, int nthreads);
extern result_t *esu_collect(int n, const int64_t *nptr, const int32_t *nidx,
                             const int64_t *optr, const int32_t *oidx, const int8_t *olab,
                             const uint16_t *lab, int k, const uint8_t *keep, int64_t nkeep,
                             int nthreads);
extern result_t *extend_rows(int n, const int64_t *nptr, const int32_t *nidx,
                             const int32_t *rows, int64_t nrows, int k, int nthreads);
extern void raw_keys(int n, const int64_t *optr, const int32_t *oidx, const int8_t *olab,
                     const uint16_t *lab, const int32_t *rows, int64_t nrows, int k,
                     uint8_t *out, int nthreads);
extern void canon_many(int n, int k, const uint16_t *labs, const int8_t *As, uint8_t *out);
extern void neighbour_keys(int n, int k, const uint16_t *labs, const int8_t *As,
                           uint8_t *sub_out, uint8_t *del_out, uint8_t *ok_out, int nthreads);
extern void free_result(result_t *r);
extern int64_t null_directed(int64_t m, int32_t *src, int32_t *dst, const int32_t *gof,
                             const int64_t *order, const int64_t *start, int64_t tries, uint64_t seed);
extern int64_t null_undirected(int64_t m, int32_t *a, int32_t *b, const int32_t *gof,
                               const int64_t *order, const int64_t *start, int64_t tries, uint64_t seed);
extern int64_t null_reciprocal(int64_t ms, int32_t *sa, int32_t *sb,
                               int64_t mp, int32_t *pa, int32_t *pb, int64_t swaps, uint64_t seed);
extern int64_t null_reciprocal_grouped(
    int64_t ms, int32_t *sa, int32_t *sb, const int32_t *sgof, const int64_t *sorder, const int64_t *sstart,
    int64_t mp, int32_t *pa, int32_t *pb, const int32_t *pgof, const int64_t *porder, const int64_t *pstart,
    const uint8_t *psym, int64_t swaps, uint64_t seed);

static void test_graph_ops(void) {
    /* Small 6-node directed graph with mutual pairs & signed edges (-1, +1) */
    int n = 6;
    /* Edges: 0->1 (+1), 1->0 (-1), 1->2 (+1), 2->3 (+1), 0->2 (+1), 3->4 (-1), 4->5 (+1), 3->5 (+1), 2->4 (+1) */
    int64_t optr[7] = {0, 2, 4, 6, 8, 9, 9};
    int32_t oidx[9] = {1, 2, 0, 2, 3, 4, 4, 5, 5};
    int8_t  olab[9] = {1, 1, -1, 1, 1, 1, -1, 1, 1};
    /* Undirected neighbours (sorted, unique) */
    int64_t nptr2[7] = {0, 2, 4, 8, 11, 14, 16};
    int32_t nidx2[16] = {
        1, 2,
        0, 2,
        0, 1, 3, 4,
        2, 4, 5,
        2, 3, 5,
        3, 4
    };
    uint16_t lab[6] = {0, 1, 1, 2, 0, 2};
    uint8_t dummy = 0;

    for (int k = 1; k <= 5; k++) {
        result_t *r1 = esu_count(n, nptr2, nidx2, optr, oidx, olab, lab, k, &dummy, 0, 0, 1, 0, 1);
        assert(r1 && r1->m > 0);
        result_t *r2 = esu_count(n, nptr2, nidx2, optr, oidx, olab, lab, k, &dummy, 0, 0, 1, 1, 1);
        assert(r2 && r2->m == r1->m);
        result_t *rc = esu_collect(n, nptr2, nidx2, optr, oidx, olab, lab, k, r1->keys, r1->m, 1);
        assert(rc && rc->m > 0);
        if (k < 5) {
            result_t *re = extend_rows(n, nptr2, nidx2, rc->rows, rc->m, k, 1);
            assert(re && re->m > 0);
            int kl = 2 * (k + 1) + (k + 1) * (k + 1);
            uint8_t *rk = calloc((size_t)re->m, kl);
            raw_keys(n, optr, oidx, olab, lab, re->rows, re->m, k + 1, rk, 1);
            free(rk);
            free_result(re);
        }
        free_result(r1);
        free_result(r2);
        free_result(rc);
    }

    /* KMAX=16 canonicalisation + neighbour_keys stress test */
    uint16_t lab16[16];
    int8_t A16[256];
    memset(A16, 0, sizeof(A16));
    for (int i = 0; i < 16; i++) {
        lab16[i] = (uint16_t)(i % 4);
        if (i + 1 < 16) A16[i * 16 + (i + 1)] = 1;
        if (i + 2 < 16) A16[i * 16 + (i + 2)] = -1;
    }
    int kl16 = 2 * 16 + 256;
    uint8_t *out16 = calloc(1, kl16);
    canon_many(1, 16, lab16, A16, out16);
    free(out16);

    /* neighbour_keys on k=4 */
    uint16_t lab4[4] = {0, 1, 1, 2};
    int8_t A4[16] = {0, 1, 1, 0,  0, 0, 1, 0,  0, 0, 0, 1,  0, 0, 0, 0};
    int kl4 = 2 * 4 + 16;
    int kl3 = 2 * 3 + 9;
    uint8_t *sub4 = calloc(4, kl4);
    uint8_t *del4 = calloc(4, kl3);
    uint8_t *ok4 = calloc(4, 1);
    neighbour_keys(1, 4, lab4, A4, sub4, del4, ok4, 1);
    free(sub4); free(del4); free(ok4);

    /* Empty graph boundary */
    int64_t eptr[1] = {0};
    int32_t eidx[1] = {0};
    int8_t elab[1] = {1};
    uint16_t ulab[1] = {0};
    result_t *re0 = esu_count(0, eptr, eidx, eptr, eidx, elab, ulab, 3, &dummy, 0, 0, 1, 1, 1);
    assert(re0 && re0->m == 0);
    free_result(re0);
}

static void test_null_swaps(void) {
    /* Directed swaps with 2 groups + frozen edges */
    int32_t src[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    int32_t dst[8] = {1, 2, 3, 4, 5, 6, 7, 0};
    int32_t gof[8] = {0, 0, 0, 0, 1, 1, 1, -1};
    int64_t order[7] = {0, 1, 2, 3, 4, 5, 6};
    int64_t start[3] = {0, 4, 7};
    (void)null_directed(8, src, dst, gof, order, start, 80, 12345ULL);
    assert(src[7] == 7 && dst[7] == 0); /* frozen edge untouched */

    /* Undirected swaps */
    int32_t ua[6] = {0, 1, 2, 3, 4, 5};
    int32_t ub[6] = {1, 2, 3, 4, 5, 6};
    int32_t ugof[6] = {0, 0, 0, 0, 0, -1};
    int64_t uord[5] = {0, 1, 2, 3, 4};
    int64_t ust[2] = {0, 5};
    (void)null_undirected(6, ua, ub, ugof, uord, ust, 60, 54321ULL);
    assert(ua[5] == 5 && ub[5] == 6);

    /* Reciprocal ungrouped & grouped with both symmetric and asymmetric mutual groups + frozen */
    int32_t sa[6] = {0, 2, 4, 6, 8, 10};
    int32_t sb[6] = {1, 3, 5, 7, 9, 11};
    int32_t pa[6] = {0, 2, 4, 6, 8, 10};
    int32_t pb[6] = {5, 7, 9, 11, 1, 3};
    (void)null_reciprocal(6, sa, sb, 6, pa, pb, 10, 999ULL);

    int32_t sgof[6] = {0, 0, 0, 0, 0, -1};
    int64_t sord[5] = {0, 1, 2, 3, 4};
    int64_t sst[2] = {0, 5};
    int32_t pgof[6] = {0, 0, 0, 1, 1, -1};
    int64_t pord[5] = {0, 1, 2, 3, 4};
    int64_t pst[3] = {0, 3, 5};
    uint8_t psym[6] = {1, 1, 1, 0, 0, 1};
    int32_t pf_a = pa[5], pf_b = pb[5];
    (void)null_reciprocal_grouped(6, sa, sb, sgof, sord, sst,
                                  6, pa, pb, pgof, pord, pst, psym, 10, 777ULL);
    assert(pa[5] == pf_a && pb[5] == pf_b);
}

int main(void) {
    test_graph_ops();
    test_null_swaps();
    printf("[PASS] ASan + UBSan + LSan fastmotifs.c check clean!\n");
    return 0;
}
