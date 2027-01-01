"""Frozen multi-domain test, then exploratory ablations and location checks."""
import json
from pathlib import Path
import sys

import numpy as np
from scan6 import FORMS, score, lib
from sources6 import matrices


def summary(a, null):
    p=(1+np.sum(null>=a,axis=1))/(1+null.shape[1])
    return dict(observed=a.tolist(), expected=null.mean(1).tolist(),
                p=p.tolist(), worst=p.max(0).tolist(),
                excess=(a-null.mean(1).max(0)).tolist())


def primary(out):
    names=json.loads((out/'networks.json').read_text())
    byname={};groups={};records={}
    for name,net in names.items():
        with np.load(out/(name+'.npz')) as f:
            a=np.array(net['near'])/net['used']
            raw=f['null']/net['used']
            byname[name]=summary(a,raw)
            group=name if name in ('worm','fly') else name[:-8].rstrip('0123456789')+'_'+name.split('_')[-1]
            groups.setdefault(group,[]).append(name)
            records[name]=(a,raw[:2])
    domain={}
    for group,keys in groups.items():
        a,z=[np.mean([records[k][j] for k in keys],axis=0) for j in (0,1)]
        domain[group]=summary(a,z)
    joined={}
    include=['worm','fly']
    for key,added in [('animals',[]),('animals_rnn',['rnn_trained']),('all',['lm_trained'])]:
        include+=added
        worst=np.max([domain[k]['worst'] for k in include],axis=0)
        joined[key]=np.minimum(1.,6*worst).tolist()
    result=dict(forms=FORMS,groups=groups,domains=domain,individual=byname,bonferroni=joined)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('primary',joined,flush=True)


def post(folder,out):
    results={}
    for name,seed,a,ids,labels in matrices(folder):
        if name.endswith('_initial'):continue
        bio=labels is not None
        with np.load(out/(name+'.npz')) as file:
            blocks,flags=file['blocks'],file['flags']
            raw=file['null']
        s,t=np.nonzero(a)
        weights=a[s,t].astype(float)
        lut=np.full(a.shape,-1,np.int32)
        lut[s,t]=np.arange(len(s))
        edge=lut[blocks[:,:3,None],blocks[:,None,3:]].reshape(-1,9).copy()
        assert edge.min()>=0
        keys=[s,t]
        if bio:
            _,c=np.unique(labels,return_inverse=True)
            keys.extend([s*100+c[t],t*100+c[s]])
        kc=np.ones(len(edge),bool)
        if name=='fly':
            kc=((labels[blocks[:,:3]]=='KC').all(1)&(labels[blocks[:,3:]]=='MBON').all(1))
        def counts(w):
            hits,mask=score(edge,w,True)
            additive=(mask[:,0]&8)!=0
            unmatched=additive & ((mask[:,0]&1)==0)
            return [hits[0,3],unmatched.sum(),hits[1,3],(additive&kc).sum(),(additive&~kc).sum()]
        obs=counts(weights)
        draws=4999 if name=='worm' else 399
        ref=np.empty((len(keys),draws,len(obs)),np.int32)
        for k,group in enumerate(keys):
            order=np.argsort(group,kind='stable').astype(np.int32)
            boundary=np.r_[True,np.diff(group[order])!=0]
            stop=np.arange(1,len(group)+1,dtype=np.int32)
            low=np.maximum.accumulate(np.where(boundary,stop-1,0))
            rng=np.random.default_rng([76102,seed,k])
            for j in range(draws):
                w=weights.copy()
                lib.shuffle(len(w),order,rng.integers(low,stop,dtype=np.int32),w)
                ref[k,j]=counts(w)
        np.testing.assert_array_equal(ref[:,:399,0],raw[:,:,3])
        results[name]=dict(total=len(edge),pure_path=int(kc.sum()),**summary(np.array(obs),ref))
        np.savez_compressed(out/('follow_'+name+'.npz'),counts=ref)
        print(name,np.array(obs),ref.mean(1).round(1)[:2],np.round(results[name]['worst'],4),flush=True)
    for tag in ['rnn','lm']:
        names=[n for n in results if n.startswith(tag)]
        y,z=[],[]
        for n in names:
            y.append(np.array(results[n]['observed'])/results[n]['total'])
            z.append(np.load(out/('follow_'+n+'.npz'))['counts']/results[n]['total'])
        results[tag]=summary(np.mean(y,0),np.mean(z,0))
    (out/'followup.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    folder,out=map(Path,sys.argv[1:])
    primary(out)
    post(folder,out)
