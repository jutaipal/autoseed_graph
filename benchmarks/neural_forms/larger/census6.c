#include "operators.c"
/* Full census with bounded scratch space. Retain exact examples. */
static void flush(I size, I *edge, double *w, I *places,I *where,
                  U *totals, U *byclass, I *example, uint8_t *flags) {
    I count[12];
    score(size,edge,w,count,flags);
    for(int j=0;j<12;j++) totals[j]+=count[j];
    for(I k=0;k<size;k++){
        unsigned near=flags[2*k],exact=flags[2*k+1];
        /* strata 0 all other, 1 pure Kenyon -> MBON, 2 other pure
           Kenyon-source, 3 pure MBON-target with other source. */
        U *stratum=byclass+where[k]*14;
        stratum[0]++;
        for(int j=0;j<6;j++) {
            stratum[1+j]+=(near>>j)&1;
            stratum[7+j]+=(exact>>j)&1;
        }
        stratum[13]+=((near&9)==8);
        if (!exact) continue;
        for(int j=0;j<6;j++) if ((exact>>j)&1) {
            int smallest=256, sum=0;
            for(int l=0;l<9;l++) {
                int a=(int)w[edge[9*k+l]];
                if (a<smallest) smallest=a;
                sum+=a;
            }
            /* Prefer examples not already explained by a simpler form. */
            int other=(j==3 ? !(near&1) : j==5 ? !(near&16) : 0);
            I *best=example+8*j;
            int value=other*1000000+smallest*3000+sum;
            if (value>best[0]) {
                best[0]=value;best[1]=near;
                for(int m=0;m<6;m++) best[m+2]=places[6*k+m];
            }
        }
    }
}

#define N 2048
U full(const U *x,U n,I cols,const I *lookup,double *w,const I *region,
       U *totals,U *byclass,I *example) {
    I edge[9*N],places[6*N],where[N],size=0;
    uint8_t flags[2*N];
    U total=0;
    for(U first=0,end;first<n;first=end) {
        for(end=first+1;end<n && (x[first]>>12)==(x[end]>>12);end++) {}
        if(end<first+3) continue;
        I u=x[first]>>36,v=(x[first]>>24)&4095,y=(x[first]>>12)&4095;
        int kc=region[u]==1 && region[v]==1 && region[y]==1;
        for(U a=first;a+2<end;a++) for(U b=a+1;b+1<end;b++) for(U c=b+1;c<end;c++) {
            I *p=places+6*size;
            p[0]=u;p[1]=v;p[2]=y;p[3]=x[a]&4095;p[4]=x[b]&4095;p[5]=x[c]&4095;
            int mb=region[p[3]]==2 && region[p[4]]==2 && region[p[5]]==2;
            where[size]=kc?(mb?1:2):(mb?3:0);
            for(int r=0;r<3;r++) for(int t=0;t<3;t++)
                edge[9*size+3*r+t]=lookup[p[r]*cols+p[3+t]];
            total++;
            if(++size==N){
                flush(size,edge,w,places,where,totals,byclass,example,flags);size=0;
            }
        }
    }
    flush(size,edge,w,places,where,totals,byclass,example,flags);
    return total;
}
