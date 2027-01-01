/* Exact support enumeration and projection tests on 3x3 blocks. */
#include <stdint.h>
#include <math.h>
#include <stddef.h>

typedef uint64_t U;
typedef int32_t I;

/* Each group contains the sorted neighbour IDs of a target. */
int64_t keys(I n,const I *ptr,const I *src,U *out,int64_t cap) {
    int64_t p=0;
    for (I t=0;t<n;t++) {
        I end=ptr[t+1];
        for (I a=ptr[t];a<end;a++) for (I b=a+1;b<end;b++)
            for (I c=b+1;c<end;c++) {
                if (p>=cap) return -1;
                out[p++]=((U)src[a]<<36)|((U)src[b]<<24)|((U)src[c]<<12)|(U)t;
            }
    }
    return p;
}

static U choose3(U n) { return n<3 ? 0 : n*(n-1)*(n-2)/6; }

/* Iterate lexicographically over triples of targets. Skip groups without a draw. */
U collect(const U *x,U n,const U *draw,U size,I *out) {
    U total=0,p=0;
    for (U i=0,j;i<n;i=j) {
        for (j=i+1;j<n && (x[i]>>12)==(x[j]>>12);j++) {}
        U end=total+choose3(j-i);
        while (p<size && draw[p]<end) {
            U r=draw[p]-total,a=i;
            while (r>=(j-a-1)*(j-a-2)/2) { r-=(j-a-1)*(j-a-2)/2; a++; }
            U b=a+1;
            while (r>=j-b-1) {r-=j-b-1; b++;}
            U c=b+1+r;
            I *z=out+6*p;
            z[0]=x[i]>>36; z[1]=(x[i]>>24)&4095; z[2]=(x[i]>>12)&4095;
            z[3]=x[a]&4095; z[4]=x[b]&4095; z[5]=x[c]&4095;
            p++;
        }
        total=end;
    }
    return total;
}

void shuffle(I m, const I *ord, const I *pick, double *w) {
    for (I i=m-1;i>=0;i--) {
        I a=ord[i], b=ord[pick[i]];
        double t=w[a]; w[a]=w[b]; w[b]=t;
    }
}

static inline double sq(double x) { return x*x; }

/* Order: unrestricted pool, sum, copies, additive, matched + common, cyclic. */
void score(I n,const I *index,const double *w,I *count,uint8_t *flags) {
    for (I i=0;i<12;i++) count[i]=0;
    for (I k=0;k<n;k++,index+=9) {
        double a=w[index[0]],b=w[index[1]],c=w[index[2]],d=w[index[3]],
               e=w[index[4]],f=w[index[5]],g=w[index[6]],h=w[index[7]],i=w[index[8]];
        double p=a*a+b*b+c*c,q=d*d+e*e+f*f,r=g*g+h*h+i*i;
        double u=a*d+b*e+c*f,v=a*g+b*h+c*i,z=d*g+e*h+f*i;
        double norm=p+q+r, cut=.99*norm;
        /* At most one eigenvalue of W W^T can reach .99 times trace. */
        double det=(cut-p)*(cut-q)*(cut-r)-(cut-p)*z*z-(cut-q)*v*v-(cut-r)*u*u-2*u*v*z;
        double row=sq(a+b+c)+sq(d+e+f)+sq(g+h+i);
        double col=sq(a+d+g)+sq(b+e+h)+sq(c+f+i);
        double s=a+b+c+d+e+f+g+h+i;
        unsigned hit=(det<=0) | ((col>=3*cut)<<1) | ((row>=3*cut)<<2)
                     | ((3*(row+col)-s*s>=9*cut)<<3);
        unsigned exact=(a*e==b*d && a*f==c*d && a*h==b*g && a*i==c*g)
          | ((a==d && b==e && c==f && a==g && b==h && c==i)<<1)
          | ((a==b && a==c && d==e && d==f && g==h && g==i)<<2)
          | ((a+e==b+d && a+f==c+d && a+h==b+g && a+i==c+g)<<3);
        /* The six matchings split into the two Latin-square partitions. */
        if (s*s<9*cut) {
            double t[6]={a+e+i,b+f+g,c+d+h,a+f+h,b+d+i,c+e+g};
            double best=0;
            for (int j=0;j<6;j++) {
                double energy=2*sq(t[j])+sq(s-t[j]);
                if (energy>best) best=energy;
            }
            double left=sq(t[0])+sq(t[1])+sq(t[2]);
            double right=sq(t[3])+sq(t[4])+sq(t[5]);
            hit |= ((best>=6*cut)<<4) | (((left>=3*cut)||(right>=3*cut))<<5);
            if (flags) {
                int l=(a==e&&a==i&&b==f&&b==g&&c==d&&c==h);
                int rr=(a==f&&a==h&&b==d&&b==i&&c==e&&c==g);
                exact |= ((l||rr)<<5) | (((l||rr)&&(a==b||b==c||a==c))<<4);
            }
        }
        for (int j=0;j<6;j++) count[j]+=(hit>>j)&1;
        if (flags) {
            flags[2*k]=hit; flags[2*k+1]=exact;
            for (int j=0;j<6;j++) count[j+6]+=(exact>>j)&1;
        }
    }
}
