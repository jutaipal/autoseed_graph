"""Each null draw permutes each selected edge once for all overlapping blocks."""
import numpy as np
import ctypes as ct
from pathlib import Path
import json,sys,time
from scipy.sparse import csc_matrix
from sources6 import matrices

I,U,F=[np.ctypeslib.ndpointer(d,flags="C_CONTIGUOUS") for d in [np.int32,np.uint64,np.float64]]
lib=ct.CDLL(str(Path(__file__).resolve().with_name('operators.so')))
lib.keys.argtypes=[ct.c_int,I,I,U,ct.c_int64]
lib.keys.restype=ct.c_int64
lib.collect.argtypes=[U,ct.c_uint64,U,ct.c_uint64,I]
lib.collect.restype=ct.c_uint64
lib.score.argtypes=[ct.c_int,I,F,I,ct.c_void_p]
lib.shuffle.argtypes=[ct.c_int,I,I,F]
lib.shuffle.restype=lib.score.restype=None
FORMS=['pool','sum','copies','additive','matched','cyclic']
DRAWS=399


def enumerate_blocks(a,seed,cap=32768):
    assert max(a.shape)<4096
    def cost(axis):
        d=np.count_nonzero(a,axis=axis).astype(np.int64)
        return int((d*(d-1)*(d-2)//6).sum())
    flip=cost(1)<cost(0)
    n=cost(1 if flip else 0)
    data=csc_matrix(a.T if flip else a)
    data.sort_indices()
    x=np.empty(n,dtype=np.uint64)
    if lib.keys(data.shape[1],data.indptr,data.indices,x,n)!=n:
        raise ArithmeticError('triple count')
    x.sort()
    count=lib.collect(x,n,np.empty(0,np.uint64),0,np.empty(0,np.int32))
    ranks=(np.arange(count,dtype=np.uint64) if count<=cap else
           np.sort(np.random.default_rng(seed).choice(count,cap,replace=False).astype(np.uint64)))
    ids=np.full((len(ranks),6),-1,np.int32)
    if lib.collect(x,n,ranks,len(ranks),ids)!=count or np.any(ids<0):
        raise ArithmeticError('triple unranking')
    if flip:
        ids=ids[:,[3,4,5,0,1,2]].copy()
    assert np.all(np.diff(ids[:,:3])>0) and np.all(np.diff(ids[:,3:])>0)
    return count,ids,ranks


def score(edge,w,observed=False):
    assert w.ndim==1 and edge.ndim==2 and edge.shape[1]==9
    counts=np.empty(12,np.int32)
    flags=np.empty((len(edge),2),np.uint8) if observed else None
    lib.score(len(edge),edge,w,counts,None if flags is None else flags.ctypes.data)
    return counts.reshape(2,6),flags


def null(edge,w,group,seed,draws):
    order=np.argsort(group,kind="stable").astype(np.int32)
    start=np.r_[True, np.diff(group[order])!=0]
    stops=np.arange(1,len(group)+1,dtype=np.int32)
    low=np.maximum.accumulate(np.where(start,stops-1,0))
    rng=np.random.default_rng(seed)
    rows=np.empty((draws,6),np.int32)
    for d in range(draws):
        picks=rng.integers(low,stops,dtype=np.int32)
        shuffled=w.copy()
        lib.shuffle(len(w),order,picks,shuffled)
        rows[d]=score(edge,shuffled)[0][0]
    return rows


def analyze(out,key,seed,a,ids,labels,draws=DRAWS):
    start=time.monotonic()
    n,blocks,ranks=enumerate_blocks(a,[76101,seed])
    if not n:
        raise ValueError(key+": no blocks")
    s,t=np.nonzero(a)
    w=a[s,t].astype(float)
    lut=np.full(a.shape,-1,np.int32)
    lut[s,t]=np.arange(len(w))
    edge=lut[blocks[:,:3,None],blocks[:,None,3:]].reshape(-1,9).copy()
    assert np.all(edge>=0) and np.all(np.isfinite(w))
    if labels is not None:
        assert np.all(np.diff(np.sort(blocks,axis=1))>0)
    keys=[s,t]
    if labels is not None:
        _,cat=np.unique(labels,return_inverse=True)
        keys.extend([s*100+cat[t],t*100+cat[s]])
        assert cat.max()<100
    counts,flags=score(edge,w,True)
    nulls=np.stack([null(edge,w,group,[76102,seed,i],draws) for i,group in enumerate(keys)])
    record=dict(name=key,seed=seed,universe=n,used=len(blocks),edges=len(w),
                near=counts[0].tolist(),exact=counts[1].tolist(),
                means=nulls.mean(1).tolist())
    np.savez_compressed(out/(key+'.npz'),blocks=blocks,ranks=ranks,flags=flags,
                        null=nulls,**({} if labels is None else
                        dict(labels=labels.astype(str),node_ids=ids.astype(str))))
    print(key,n,len(blocks),record['near'],np.round(nulls[:2].mean((0,1)),1),round(time.monotonic()-start,2),flush=True)
    return record


if __name__=='__main__':
    folder,out=map(Path,sys.argv[1:])
    out.mkdir(exist_ok=True,parents=True)
    results={}
    for name,seed,mat,ids,labels in matrices(folder):
        results[name]=analyze(out,name,seed,mat,ids,labels)
        (out/'networks.json').write_text(json.dumps(results,sort_keys=True,indent=2)+'\n')
