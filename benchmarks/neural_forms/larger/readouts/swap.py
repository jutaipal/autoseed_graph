"""New symbol pairs, matched n, counts, and all tokens beyond the second item."""
import numpy as np
import sys,json
from pathlib import Path
from prompt_test import fetch,final_weights,forward,inputs,here,score

pairs=['CD','GH','IJ','KL','RS','TW']
seed=77204

def challenge(n):
    rng=np.random.default_rng([seed,n])
    for pair in pairs:
        for m in sorted({n//4} | ({(n-4)//2} if n>=8 else set())):
            seen=set()
            for trial in range(1 if m==1 else 2):
                while True:
                    tail=''.join(rng.permutation(list('0'*(n-m-1)+'1'*(m-1))))
                    if tail not in seen: break
                seen.add(tail)
                for truth in [0,1]:
                    for flip in range(2):
                        order=('01' if flip==0 else '10')+tail
                        items=''.join(pair[int(b)^truth] for b in order)
                        assert items.count(pair[truth])==n-m>m>0
                        yield dict(pair=pair,n=n,m=m,trial=trial,truth=truth,
                                   flip=flip,items=items,count=items.count(pair[0]))

def summarize(rows):
    out={}
    for n in [4,8,12,16]:
        for m in sorted({r['m'] for r in rows if r['n']==n}):
            out[f"{n-m}:{m}"]=stats([r for r in rows if r['n']==n and r['m']==m])
    out['overall']=stats(rows)
    return out

def stats(rows):
    y=np.array([r['truth'] for r in rows])
    p=np.array([r['choice'] for r in rows])
    a=(y==p).reshape(-1,2)
    for r,s in zip(rows[::2],rows[1::2]):
        assert r['items'][1::-1]+r['items'][2:]==s['items']
        assert r['truth']==s['truth']
    return dict(pairs=len(a),leader_correct=int(a[:,0].sum()),leader_wrong=int(a[:,1].sum()),
                both_correct=int(a.all(1).sum()),forced=int(a.sum()),changed=int((a[:,0]!=a[:,1]).sum()),
                full=sum(r['full_correct'] for r in rows))
def run(folder,out):
    fetch(folder)
    vocab=json.loads((folder/'tokens.json').read_text())['model']['vocab']
    w={k:v.astype('f') for k,v in final_weights(folder).items()}
    rows=[]
    for n in [4,8,12,16]:
        recs=list(challenge(n))
        tokens=np.array([[vocab[t] for t in inputs(r,'majority')] for r in recs])
        for j in range(0,len(recs),32):
            z=forward(tokens[j:j+32],w)
            for logits,r,ids in zip(z,recs[j:j+32],tokens[j:j+32]):
                options=[vocab['Ġ'+s] for s in r['pair']]
                scores=logits[options]
                rows.append(dict(**r,tokens=ids.tolist(),scores=scores.tolist(),choice=int(scores.argmax()),
                                 full_id=int(logits.argmax()),full_correct=int(logits.argmax()==options[r['truth']])))
    assert len({tuple(r['tokens']) for r in rows})==len(rows)
    original=json.loads((here/'results/prompts.json').read_text())['rows']
    count=[r for r in original if r['task']=='count' and r['n']!=2*r['count']]
    maj=[r for r in original if r['task']=='majority']
    assert [r['items'] for r in count]==[r['items'] for r in maj]
    leading=np.array([r['pair'].index(r['items'][0]) for r in maj])
    pred=np.array([r['choice'] for r in maj])
    truth=np.array([r['truth'] for r in maj])
    base=dict(first_correct=int((leading==truth).sum()),first_matches=int((leading==pred).sum()),
              correct_on_conflict=int(((leading!=truth)&(pred==truth)).sum()),
              paired_counts=score(count),majority=score(maj))
    results=summarize(rows)
    print(results)
    (out/'swap.json').write_text(json.dumps(dict(seed=seed,original=base,challenge=results,rows=rows),
                                               separators=(',',':'))+'\n')
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
