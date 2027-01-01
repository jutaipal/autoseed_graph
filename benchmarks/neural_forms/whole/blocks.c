/* All rectangles in sorted, loop-free CSR, with indices into its value vector.
   The caller supplies valid CSR and a separately calculated rectangle count. */
#include <stdint.h>
#include <stdlib.h>

typedef struct { int32_t a, b, c, d; } Block;

int64_t enumerate(int n, const int32_t *p, const int32_t *col,
                  Block *out, int64_t capacity) {
    int32_t *u = malloc((size_t)n*2*sizeof(*u));
    if (!u) return -1;
    int32_t *v=u+n;
    int64_t count=0;
    for (int i=0;i<n;i++) {
        if (p[i+1]-p[i]<2) continue;
        for (int j=i+1;j<n;j++) {
            if (p[j+1]-p[j]<2) continue;
            int m=0, a=p[i], c=p[j];
            while (a<p[i+1] && c<p[j+1]) {
                if (col[a]<col[c]) a++;
                else if (col[a]>col[c]) c++;
                else {u[m]=a++; v[m++]=c++;}
            }
            for (int k=0;k<m;k++) for (int l=k+1;l<m;l++) {
                if (count >= capacity) {free(u); return -2;}
                out[count++]=(Block){u[k],u[l],v[k],v[l]};
            }
        }
    }
    free(u);
    return count;
}

/* Uniform within-group Fisher-Yates. Each supplied pick is independent
   and uniform from the first index of the current group up to i inclusive. */
void shuffle(int m, const int32_t *ord, const int32_t *pick, int32_t *w) {
    for (int i=m-1;i>=0;i--) {
        int a=ord[i], b=ord[pick[i]], t=w[a];
        w[a]=w[b]; w[b]=t;
    }
}

/* For positive counts <=255, all intermediate values fit signed int64.
   The squared Frobenius norm S = s1^2 + s2^2, determinant D = +/-s1*s2.
   For t=s2^2/S in [0,1/2], t(1-t)=D^2/S^2 increases monotonically.
   t<=.01 iff 10000*D^2 <= 99*S^2. No floating-point threshold choices. */
void scan(int64_t n, const Block *restrict q, const int32_t *restrict w,
          int64_t *restrict totals) {
    int64_t near=0, exact=0;
    for (int64_t k=0;k<n;k++) {
        int a=w[q[k].a], b=w[q[k].b], c=w[q[k].c], d=w[q[k].d];
        int64_t D=a*d-b*c, S=a*a+b*b+c*c+d*d;
        near += (10000*D*D <= 99*S*S);
        exact += (D==0);
    }
    totals[0]=near; totals[1]=exact;
}

void patterns(int64_t n, const Block *q, const int32_t *w, uint32_t *codes) {
    for (int64_t k=0;k<n;k++)
        codes[k]=((uint32_t)w[q[k].a]<<24) | ((uint32_t)w[q[k].b]<<16)
                | ((uint32_t)w[q[k].c]<<8) | (uint32_t)w[q[k].d];
}
