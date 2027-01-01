#include <stdint.h>
#include <stddef.h>
typedef int32_t I;
/* A sign can be chosen once per readout. For weights x <= y <= z > 0
   the smallest adjacent-level gap is x+y-z. */
static inline unsigned criteria(int a,int b,int c) {
    if (a<0) {a=-a;b=-b;c=-c;}
    return (unsigned)(a>0 && a==b && a==c) |
       (unsigned)((a+b>c && a+c>b && b+c>a)<<1);
}
void levels(I n,const I *ids,const double *w,I *counts,uint8_t *save) {
    for (int k=0;k<4;k++) counts[k]=0;
    for (I r=0;r<n;r++,ids+=9) {
        unsigned flags=0;
        for (int j=0;j<3;j++) {
            int k=(j+1)%3;
            int a=w[ids[j]],b=w[ids[3+j]],c=w[ids[6+j]];
            flags|=criteria(a,b,c);
            flags|=criteria(a-w[ids[k]],b-w[ids[3+k]],c-w[ids[6+k]])<<2;
        }
        for (int k=0;k<4;k++) counts[k]+=(flags>>k)&1u;
        if(save!=NULL) save[r]=flags;
    }
}
