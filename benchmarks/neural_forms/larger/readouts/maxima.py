"""Test maxima on entire processed inputs, with a receiver-preserving control."""
from counts import *
lev.receivers.argtypes=[ct.c_int,I,I,F,I]
lev.receivers.restype=None

def fanin(a,seed):
    s,t=np.nonzero(a); w=a[s,t].astype(float)
    assert w.min()>=1 and w.max()<=255
    n=len(a); org=np.argsort(t,kind='stable').astype(np.int32)
    starts=np.r_[0,np.bincount(t,minlength=n).cumsum()].astype(np.int32)
    def readout(vec):
        out=np.empty(n,np.int32)
        lev.receivers(n,starts,org,vec,out)
        return out
    original=readout(w)
    np.testing.assert_array_equal(original,capacity(a,np.arange(n))['capacity'])
    def summary(p):return [int(p.max()),int((p>=3).sum())]
    controls=[]
    for k,group in enumerate([s,t]):
        order=np.argsort(group,kind='stable').astype(np.int32)
        lo=np.maximum.accumulate(np.where(np.r_[True,np.diff(group[order])!=0],np.arange(len(w)),0)).astype(np.int32)
        hi=np.arange(1,len(w)+1,dtype=np.int32)
        rng=np.random.default_rng([76102,seed,k])
        draws=[]
        for j in range(399):
            picks=rng.integers(lo,hi,dtype=np.int32)
            shuffled=w.copy()
            lib.shuffle(len(w),order,picks,shuffled)
            p=readout(shuffled)
            if k==1: np.testing.assert_array_equal(p,original)
            if j==0:
                check=np.zeros_like(a);check[s,t]=shuffled
                np.testing.assert_array_equal(p,capacity(check,np.arange(n))['capacity'])
            draws.append(summary(p))
        controls.append(draws)
    null=np.asarray(controls)
    return dict(observed=summary(original),means=null.mean(1).tolist(),
                central95=np.quantile(null,[.025,.975],axis=1).tolist(),
                upper_p=((1+(null>=summary(original)).sum(1))/400).tolist(),null=controls)
if __name__=='__main__':
    result={}
    for j,k in enumerate(['worm','fly']):
        a,ids,labels,_=load(Path(sys.argv[1]),k)
        r=fanin(a,j);result[k]=r
        print(k,{t:v for t,v in r.items() if t!='null'})
        special=np.where(ids.astype(str)==('ADAL' if k=='worm' else '9813188'))[0][0]
        print(list(zip(ids[a[:,special]>0].tolist(),a[a[:,special]>0,special].tolist())))
    (Path(sys.argv[2])/'maxima.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
