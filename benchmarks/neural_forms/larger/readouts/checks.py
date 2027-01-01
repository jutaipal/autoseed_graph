"""Independent exact integer tests and matched prompt verification."""
import sys,json,itertools
from fractions import Fraction as Fr
from pathlib import Path
from counts import *
from prompt_test import summarize as answers
from swap import summarize as swap_results
def read(d,k):return json.loads((d/(k+'.json')).read_text())
def subset(w):
    n=len(w)
    sets=[[sum(g) for g in itertools.combinations(w,k)] for k in range(n+1)]
    bounds=[[min(s),max(s)] for s in sets]
    assert all(b[0]>a[1] for a,b in zip(bounds,bounds[1:]))
    margin=min(Fr(b[0]-a[1],b[0]+a[1]) for a,b in zip(bounds,bounds[1:]))
    return dict(bounds=bounds,critical=str(margin),n_subsets=sum(map(len,sets)))
def run(folder,out):
    c=read(out,'counts')
    res={}
    rng=np.random.default_rng(77205)
    # C and brute tests on all signed input differences attainable from 1..4.
    a=np.array(list(itertools.product(range(1,5),repeat=3)))
    m=np.stack((a.repeat(len(a),axis=0),np.tile(a,(len(a),1)),np.ones((len(a)**2,3))),axis=2)
    edge=np.arange(m.size,dtype=np.int32).reshape(-1,9)
    np.testing.assert_array_equal(classify(edge,m.flatten().astype(float),True)[1],brute(m))
    for k in ['worm','fly']:
        r=c[k]
        w,ids,_,_=load(folder,k)
        full=r['all_inputs']
        bounds=subset(full['examples'][0]['weights'])
        data=np.load(here.parent/'results'/(k+'.npz'))
        b=data['blocks'][r['approximation']['block_ids']]
        a=w[b[:,:3,None],b[:,None,3:]].astype(int)
        X=np.zeros((9,5))
        for t in range(9):
            X[t,t//3]=1
            if t%3: X[t,2+t%3]=1
        p=(X@np.linalg.lstsq(X,a.reshape(-1,9).T,rcond=None)[0]).T.reshape(a.shape)
        np.testing.assert_allclose(9*p,np.rint(9*p),atol=1.e-10)
        e=np.linalg.norm(p-a,axis=(1,2))/np.linalg.norm(a,axis=(1,2))
        p=np.rint(9*p).astype(int)
        i,j=np.triu_indices(3,1)
        flip=((p[:,:,i]-p[:,:,j])*(a[:,:,i]-a[:,:,j])<0).any((1,2))
        rid=np.array(r['approximation']['block_ids'])
        assert rid[flip].tolist()==r['approximation']['reverse']
        chosen=(a[:,:,:,None]>a[:,:,None,:]).sum(-1)==2
        alt=(p[:,:,:,None]>p[:,:,None,:]).sum(-1)==2
        changed=(chosen.any(2)&alt.any(2)&~(chosen&alt).any(2)).any(1)
        assert rid[changed].tolist()==r['approximation']['winner']
        q=np.argmin(np.where(flip,e,np.inf))
        assert rid[q]==r['approximation']['example_id']
        res[k]=dict(**bounds,example_error=float(e[q]),fitted_times_nine=p[q].tolist(),
                    winner_changes=int(changed.sum()),some_pair_changes=int(flip.sum()))
        z=full['capacity']
        for d in rng.choice(np.flatnonzero(np.asarray(full['incoming'])<=10),size=20,replace=False):
            vals=w[:,d][w[:,d]>0].astype(int).tolist()
            sums=[sorted(map(sum,itertools.combinations(vals,i))) for i in range(len(vals)+1)]
            possible=next((t for t,(s,u) in enumerate(zip(sums,sums[1:])) if s[-1]>=u[0]),len(vals))
            assert possible==z[d]
    raw=read(out,'prompts')
    assert answers(raw)==read(out,'answers')
    trial=read(out,'swap');rows=trial['rows']
    assert swap_results(rows)==trial['challenge']
    assert len(set(r['pair'] for r in rows)&set(r['pair'] for r in raw['rows']))==0
    for r in raw['rows']+rows:
        assert r['choice']==int(np.argmax(r['scores']))
        assert r['count']==r['items'].count(r['pair'][0])
        assert r['truth']==(r['count'] if r.get('task')=='count' else int(r['count']*2<r['n']))
    res['swaps']={}
    for name,indices in [('order',[(0,1),(2,3)]),('majority',[(0,3),(1,2)])]:
        z=[]
        for batch in range(0,len(rows),4):
            for a,b in indices:
                r,s=rows[a+batch],rows[b+batch]
                if name=='order':assert sorted(r['items'])==sorted(s['items']) and r['truth']==s['truth']
                else:assert r['items'][:2]==s['items'][:2] and r['truth']!=s['truth']
                z.append(r['choice']!=s['choice'])
        res['swaps'][name]=[sum(z),len(z)]
    print(res)
    (out/'checks.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
