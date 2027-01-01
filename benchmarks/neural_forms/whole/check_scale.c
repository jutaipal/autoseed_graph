/* Exploratory check. Use the same inputs as the primary C scanner.
   After equalising row and column norms, S=2(ad+bc) up to common
   determinant scaling. The test is invariant to all positive row/column gains. */
#include "blocks.c"

void check_scale(int64_t n, const Block *restrict q, const int32_t *restrict w,
                 int64_t *restrict totals) {
    int64_t normalized=0, near=0, exact=0;
    for (int64_t k=0;k<n;k++) {
        int a=w[q[k].a], b=w[q[k].b], c=w[q[k].c], d=w[q[k].d];
        int64_t D=a*d-b*c, T=a*d+b*c, S=a*a+b*b+c*c+d*d;
        normalized += (10000*D*D <= 396*T*T);
        near += (10000*D*D <= 99*S*S);
        exact += (D==0);
    }
    totals[0]=near; totals[1]=exact; totals[2]=normalized;
}
