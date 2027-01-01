"""Function-preserving change of coordinates at the Pythia MLP input."""
from pathlib import Path
import sys,json
import numpy as np
from sources6 import final_weights, strongest, fetch
from behavior import forward
from scan6 import score


def main(folder,out):
    fetch(folder)
    tokens=json.loads((folder/'tokens.json').read_text())['model']['vocab']
    prompts=json.loads((out/'addition.json').read_text())['prompts']
    inputs=np.array([[tokens[t] for t in p] for p in prompts])
    weights={k:v.astype(np.float32) for k,v in final_weights(folder).items()}
    original=forward(inputs,weights)
    rows={}
    rng=np.random.default_rng(76104)
    for layer in range(6):
        prefix=f'gpt_neox.layers.{layer}.'
        key=prefix+'mlp.dense_h_to_4h.weight'
        w=strongest(weights[key].T,.03,[76100,31+2*layer])
        s,t=np.nonzero(w)
        values=w[s,t].astype(float)
        lookup=np.full(w.shape,-1,np.int32)
        lookup[s,t]=np.arange(len(s))
        with np.load(out/f'lm{layer}_trained.npz') as f:
            blocks=f['blocks']
            baseline=f['flags'][:,0]
        edge=lookup[blocks[:,:3,None],blocks[:,None,3:]].reshape(-1,9).copy()
        assert edge.min()>=0
        trials=[]
        masks=rng.choice(np.array([-1.,1.],np.float32),(99,512))
        for sign in masks:
            count,flags=score(edge,values*sign[s],True)
            np.testing.assert_array_equal(flags[:,0]&1,baseline&1)
            hits=(flags[:,0]&8)!=0
            trials.append([int(hits.sum()),int(np.sum(hits & ((baseline&8)!=0)))])
        rows[layer]=dict(blocks=len(edge),baseline=int(np.sum((baseline&8)!=0)),trials=trials)
        # Flip LayerNorm channel and negate the corresponding MLP input weights.
        weights[key]*=masks[0][None,:]
        for k in ['weight','bias']:
            weights[prefix+'post_attention_layernorm.'+k]*=masks[0]
    changed=forward(inputs,weights)
    assert np.array_equal(original,changed)
    result=dict(seed=76104,max_logit_change=float(np.abs(original-changed).max()),layers=rows)
    (out/'invariance.json').write_text(json.dumps(result)+'\n')
    rates=np.array([np.asarray(v["trials"])[:,0]/v["blocks"] for v in rows.values()])
    retained=np.sum([np.asarray(v["trials"])[:,1] for v in rows.values()],axis=0)
    print(result['max_logit_change'],rates.mean(0).mean(),np.quantile(rates.mean(0),[.025,.975]),
          retained.mean()/sum(v['baseline'] for v in rows.values()),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
