"""Frozen-model paired next token checks. No in-context examples or training."""
import sys, json, itertools
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent),str(here.parents[1]/'whole')]
from behavior import fetch, final_weights, forward

pairs=['AB','XY','MN','PQ','EF','UV']
seed=77203
def patterns(n):
    rng=np.random.default_rng([seed,n])
    for pair in pairs:
        seen=set()
        for m in range(n//2+1):
            for trial in range(1 if m==0 else 2):
                while True:
                    seq=rng.permutation([0]*m+[1]*(n-m))
                    if tuple(seq) not in seen: break
                for flip in range(2):
                    items=''.join(pair[int(k)^flip] for k in seq)
                    key=tuple(seq^flip)
                    assert key not in seen
                    seen.add(key)
                    yield dict(pair=pair,n=n,m=m,trial=trial,flip=flip,items=items,
                               count=items.count(pair[0]))

def inputs(rec,task):
    a,b=rec['pair']
    if task=='count':
        q=['Count','Ġ'+a,'Ġin',':']
    else:
        q=['Which','Ġis','Ġmore','Ġcommon',',','Ġ'+a,'Ġor','Ġ'+b,'?']
    return q+['Ġ'+t for t in rec['items']]+['Ċ','Answer',':']

def probe(folder):
    fetch(folder)
    w={k:v.astype('f') for k,v in final_weights(folder).items()}
    v=json.loads((folder/'tokens.json').read_text())['model']['vocab']
    rows=[]; error=[]
    for n in [4,8,12,16]:
        for task in ['count','majority']:
            recs=[r for r in patterns(n) if task=='count' or 2*r['count']!=n]
            ids=np.array([[v[t] for t in inputs(r,task)] for r in recs])
            for j in range(0,len(recs),32):
                batch=ids[j:j+32]; z=forward(batch,w)
                if j==0:
                    z2=forward(batch[:2],w,slow=True)
                    err=float(np.max(np.abs(z[:2]-z2)))
                    assert err<.02
                    error.append(err)
                for r,logits,idx in zip(recs[j:j+32],z,batch):
                    c=r['count']; m=min(c,n-c)
                    if task=='count':
                        options=list(map(str,range(n+1)))
                        correct=c; wrong=n-c
                    else:
                        options=list(r['pair'])
                        correct=int(c<n-c); wrong=1-correct
                        assert correct==int(2*c<n)
                    allowed=np.array([v['Ġ'+s] for s in options])
                    scores=logits[allowed]
                    top=int(logits.argmax()); chosen=int(scores.argmax())
                    rows.append(dict(**r,task=task,truth=correct,other=wrong,choice=chosen,
                                     tokens=idx.tolist(),full_id=top,full_correct=int(top==allowed[correct]),
                                     scores=scores.tolist()))
            print(task,n,len(recs),flush=True)
    return dict(seed=seed,reference_max=max(error),rows=rows)

def score(d):
    n=np.array([r['n'] for r in d])
    c=np.array([r['count'] for r in d])
    maj=d[0]['task']=='majority'
    y=np.array([r['truth'] for r in d])
    other=np.array([r['other'] for r in d])
    p=np.array([r['choice'] for r in d])
    full=sum(r['full_correct'] for r in d)
    gain=(p==y).astype(int)-(p==other).astype(int)
    z=np.array([gain[[r['pair']==q for r in d]].sum() for q in pairs])
    null=np.array(list(itertools.product([1,-1],repeat=len(pairs))))@z
    assert np.array_equal(c[::2]+c[1::2],n[::2])
    assert all(r['flip']==i%2 for i,r in enumerate(d))
    neq=2*c!=n
    a=(p==y)[neq].reshape(-1,2)
    best=sum(max(np.bincount(y[n==k])) for k in np.unique(n))
    return dict(n=len(y),full=full,forced=int((p==y).sum()),other=int((p==other).sum()),
                oracle_constant_per_length=int(best),both=int(a.all(1).sum()),pairs=len(a),
                paired_differences=z.tolist(),sign_p=float(np.mean(np.abs(null)>=abs(z.sum()))),
                change=int(np.sum(p[::2]!=p[1::2])))
def summarize(raw):
    out=dict(seed=seed,reference_max=raw['reference_max'])
    for t in ['count','majority']:
        r=[i for i in raw['rows'] if i['task']==t]
        s={'all':score(r)}
        for n in [4,8,12,16]:
            dn=[v for v in r if v['n']==n]
            s[str(n)]=score(dn)
            if t=='majority':
                s['gap4_n'+str(n)]=score([v for v in dn if n-2*v['m']==4])
                s['ratio1to3_n'+str(n)]=score([v for v in dn if v['m']*4==n])
        out[t]=s
    return out
if __name__=='__main__':
    loc=Path(sys.argv[2]); loc.mkdir(parents=True,exist_ok=True)
    raw=probe(Path(sys.argv[1]))
    (loc/'prompts.json').write_text(json.dumps(raw,separators=(',',':'))+'\n')
    out=summarize(raw)
    (loc/'answers.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['count']['all'],out['majority']['all'])
