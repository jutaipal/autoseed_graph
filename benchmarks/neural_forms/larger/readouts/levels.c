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
/* Whole-fan-in null. At most 255 synapses on an edge.
   Stop on first adjacent overlap. */
void receivers(I n, const I *start, const I *ord, const double *w, I *levels_out) {
    for (int i=0;i<n;i++) {
        int lo=1,hi=255,hist[256]={0};
        int d=start[i+1]-start[i];
        int top=0,bottom=0,k=0;
        for (int j=start[i];j<start[i+1];j++) hist[(int)w[ord[j]]]++;
        int low_used=0,high_used=0;
        for (;k<d;k++) {
            while (hist[lo]==low_used) {lo++;low_used=0;}
            bottom+=lo; low_used++;
            if (bottom<=top) break;
            while (hist[hi]==high_used) {hi--;high_used=0;}
            top+=hi; high_used++;
        }
        levels_out[i]=k;
    }
}
