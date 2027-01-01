"""Subset capacity and one-hot rank stress test. Animal weights only."""
import numpy as np
import ctypes as ct
import sys, json, itertools
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parents[1]/'whole')]
from connectivity import load
from scan6 import lib, I, F
lev=ct.CDLL(str(here/'levels.so'))
lev.levels.argtypes=[ct.c_int,I,F,I,ct.c_void_p]
lev.levels.restype=None

def classify(edge,w,save=False):
    c=np.empty(4,np.int32); flags=np.empty(len(edge),np.uint8)
    lev.levels(len(edge),edge,w,c,flags.ctypes.data if save else None)
    return c,flags if save else None

def brute(a):
    x=np.array(sorted(itertools.product([0,1],repeat=3),key=sum))
    y=(x@a).transpose(1,0,2)
    m=np.concatenate((y,y-np.roll(y,1,axis=2)),axis=2)
    m=m*np.sign(m[-1])[None,:,:]
    same=(m==x.sum(1)[:,None,None]*m[1]).all(0)&(m[1]>0)
    ordered=((m[1:4].min(0)>m[0]) & (m[4:7].min(0)>m[1:4].max(0)) &
             (m[7]>m[4:7].max(0)))
    return sum(f[:,j:j+3].any(1).astype(int)<<i
               for i,(j,f) in enumerate([(0,same),(0,ordered),(3,same),(3,ordered)]))

def capacity(a,ids):
    # max response with k inputs vs min response with k+1. Monotone order.
    w=np.sort(a.astype(np.int64),axis=0)[::-1]
    d=(w>0).sum(0)
    pref=np.vstack((np.zeros(len(d),np.int64),w.cumsum(axis=0)))
    k=np.arange(len(d))[:,None]
    avail=(k<d)
    largest=pref[:-1]
    smallest=pref[-1]-np.take_along_axis(pref,np.maximum(0,d-k-1),axis=0)
    passed=avail & (largest<smallest)
    cap=np.cumprod(passed,axis=0).sum(0)
    z=np.flatnonzero(cap==cap.max())
    return dict(incoming=d.tolist(),capacity=cap.tolist(),neurons=ids.astype(str).tolist(),
                histogram=np.bincount(cap).tolist(),maximum=int(cap.max()),
                examples=[dict(id=str(ids[i]),weights=w[:d[i],i].tolist()) for i in z[:4]],
                at_least_three_inputs=int((d>=3).sum()),at_least_three_levels=int((cap>=3).sum()))

def errors(m,h):
    a=m[h]
    q=3*(a.sum(1,keepdims=True)+a.sum(2,keepdims=True))-a.sum((1,2),keepdims=True)
    e=np.linalg.norm(a-q/9,axis=(1,2))/np.linalg.norm(a,axis=(1,2))
    assert e.max()<=.1000000001
    i,j=np.triu_indices(3,k=1)
    rev=((a[:,:,i]-a[:,:,j])*(q[:,:,i]-q[:,:,j])<0).any((1,2))
    def winner(x):
        return (x.argmax(2),(x==x.max(2,keepdims=True)).sum(2)==1)
    w,b=winner(a);u,v=winner(q)
    flip=((u!=w)&b&v)
    f=flip.any(1)
    assert np.all(~f|rev)
    return dict(block_ids=h.tolist(),reverse=h[rev].tolist(),winner=h[f].tolist(),
                example_id=int(h[np.argmin(np.where(rev,e,np.inf))]) if rev.any() else None,
                onehot_total=int(flip.size),onehot_eligible=int((b&v).sum()),onehot_flip=int(flip.sum()))

def analyze(folder,key,seed):
    a,ids,_,_=load(folder,key)
    with np.load(here.parent/'results'/(key+'.npz')) as data:
        np.testing.assert_array_equal(ids.astype(str),data['node_ids'])
        b=data['blocks'];near=data['flags'][:,0]&8!=0
    s,t=np.nonzero(a);w=a[s,t].astype(float)
    lut=np.full(a.shape,-1,np.int32);lut[s,t]=np.arange(len(w))
    edge=lut[b[:,:3,None],b[:,None,3:]].reshape(-1,9).copy()
    assert edge.min()>=0
    c,flags=classify(edge,w,True)
    m=w[edge].reshape(-1,3,3).astype(np.int64)
    np.testing.assert_array_equal(flags,brute(m))
    np.testing.assert_array_equal(c,((flags[:,None]>>np.arange(4))&1).sum(0))
    err=errors(m,np.flatnonzero(near))
    ix=err['example_id']
    err.update(example=m[ix].tolist(),example_neurons=ids[b[ix]].astype(str).tolist())
    out=dict(n=len(b),observed=c.tolist(),bit_histogram=np.bincount(flags,minlength=16).tolist(),
             near_histogram=np.bincount(flags[near],minlength=16).tolist(),
             readout_flags=flags.tolist(),all_inputs=capacity(a,ids),approximation=err,null=[])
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
            counts,bits=classify(edge,shuffled,j<2)
            if j<2:
                np.testing.assert_array_equal(bits,brute(shuffled[edge].reshape(-1,3,3)))
                np.testing.assert_array_equal(np.bincount(group,shuffled),np.bincount(group,w))
            draws.append(counts.tolist())
        out['null'].append(draws)
    z=np.array(out['null'])
    out.update(null_means=z.mean(1).tolist(),p=((1+(z>=c).sum(1))/400).tolist())
    return out

if __name__=='__main__':
    loc=Path(sys.argv[2]); loc.mkdir(exist_ok=True,parents=True)
    results={}
    for seed,key in enumerate(['worm','fly']):
        r=analyze(Path(sys.argv[1]),key,seed)
        results[key]=r
        print(key,r['observed'],r['null_means'],r['p'],flush=True)
        print(r['all_inputs']['histogram'],r['all_inputs']['examples'])
        print('flips',len(r['approximation']['reverse']),len(r['approximation']['winner']))
    results['adjusted_shared']=np.minimum(1,4*np.max([v['p'] for v in results.values()],axis=(0,1))).tolist()
    (loc/'counts.json').write_text(json.dumps(results,separators=(',',':'))+'\n')
