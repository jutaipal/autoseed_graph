"""Exploratory functional check of the frozen Pythia-70M checkpoint.

No arithmetic training. The only prompts are 100 four-token strings a+b=.
Run the parallel-residual GPT-NeoX forward pass in NumPy with exact GELU.
"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtr, softmax, logsumexp
from sources6 import final_weights, fetch, strongest


def norm(x):
    z=x-x.mean(-1,keepdims=True)
    return z/np.sqrt((z*z).mean(-1,keepdims=True)+1.e-5)


def causal(q,k,v,slow):
    if slow:
        # Per-token prefix reference, no masking.
        parts=[]
        for t in range(q.shape[-2]):
            logits=(k[:,:,:t+1,:]*q[:,:,t:t+1,:]).sum(-1)/8.
            parts.append((softmax(logits,axis=-1)[...,None]*v[:,:,:t+1,:]).sum(-2))
        return np.stack(parts,2)
    scores=q@k.swapaxes(-1,-2)/8.
    scores[:,:,np.triu(np.ones(scores.shape[-2:],bool),1)]=-np.inf
    return softmax(scores,axis=-1)@v


def forward(ids,w,ablate=None,slow=False):
    x=w['gpt_neox.embed_in.weight'][ids]
    n,t=ids.shape
    for layer in range(6):
        prefix=f'gpt_neox.layers.{layer}.'
        def op(val,k):
            return val+w[prefix+k+'.bias']
        def ln(k):
            return op(norm(x)*w[prefix+k+'.weight'],k)
        def linear(a,k):
            weight=w[prefix+k+'.weight']
            if ablate is not None and k=='mlp.dense_h_to_4h':
                weight=weight.copy()
                weight[ablate[layer].T]=0.
            return op(a@weight.T,k)
        qkv=linear(ln('input_layernorm'),'attention.query_key_value').reshape(n,t,8,3,64)
        q,k,v=qkv.transpose(3,0,2,1,4)
        freq=w[prefix+'attention.rotary_emb.inv_freq']
        theta=np.arange(t,dtype=x.dtype)[:,None]*freq
        assert len(freq)==8
        def rope(a):
            u,y=a[...,:8],a[...,8:16]
            return np.concatenate((u*np.cos(theta)-y*np.sin(theta),
                                   y*np.cos(theta)+u*np.sin(theta),a[...,16:]),-1)
        h=causal(rope(q),rope(k),v,slow).transpose(0,2,1,3).reshape(n,t,512)
        a=linear(h,'attention.dense')
        g=linear(ln('post_attention_layernorm'),'mlp.dense_h_to_4h')
        x=x+a+linear(g*ndtr(g),'mlp.dense_4h_to_h')
    h=norm(x[:,-1,:])*w['gpt_neox.final_layer_norm.weight']+w['gpt_neox.final_layer_norm.bias']
    return h@w['embed_out.weight'].T


def masks(w,out):
    candidates=[]; targets=[]
    for i in range(6):
        a=w[f'gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight'].T
        keep=strongest(a,.03,[76100,31+2*i])!=0
        with np.load(out/f'lm{i}_trained.npz') as f:
            blocks=f['blocks'][(f['flags'][:,0]&8)!=0]
        mask=np.zeros_like(keep)
        mask[blocks[:,:3,None],blocks[:,None,3:]]=True
        assert np.all(keep[mask])
        targets.append(mask)
        candidates.append(keep)
    yield targets
    # Random edge ablations within each input coordinate among selected weights.
    # Overlap is allowed and measured. No tuning on arithmetic scores.
    for j in range(12):
        rng=np.random.default_rng([76103,j])
        control=[]
        for keep,mask in zip(candidates,targets):
            order=np.argsort(np.where(keep,rng.random(keep.shape),2),axis=1)
            select=np.arange(keep.shape[1])[None,:]<mask.sum(1)[:,None]
            m=np.zeros_like(mask)
            np.put_along_axis(m,order,select,axis=1)
            assert np.all(keep[m])
            np.testing.assert_array_equal(m.sum(1),mask.sum(1))
            control.append(m)
        yield control


def main(folder,out):
    fetch(folder)
    token=json.load(open(folder/'tokens.json'))['model']['vocab']
    values=np.array([token[str(i)] for i in range(19)])
    prompts=[f"{i}+{j}=" for i in range(10) for j in range(10)]
    ids=np.array([[token[c] for c in s] for s in prompts])
    truth=np.add.outer(np.arange(10),np.arange(10)).ravel()
    weights={k:v.astype(np.float32) for k,v in final_weights(folder).items()}
    logits=forward(ids,weights)
    alt=forward(ids[:4],weights,slow=True)
    error=float(np.max(np.abs(alt-logits[:4])))
    np.testing.assert_allclose(alt,logits[:4],rtol=1e-4,atol=.001)
    def record(z):
        digits=z[:,values]
        top=z.argmax(1)
        chosen=digits.argmax(1)
        correct=z[np.arange(len(z)),values[truth]]
        return dict(full=int((top==values[truth]).sum()),restricted=int((chosen==truth).sum()),
                    full_nll=float(np.mean(logsumexp(z,axis=1)-correct)),
                    restricted_nll=float(np.mean(logsumexp(digits,axis=1)-correct)),
                    top_token=top.tolist(),restricted_predictions=chosen.tolist(),
                    carry=int(((chosen==truth)&(truth>=10)).sum()),
                    restricted_logits=digits.tolist())
    baseline=record(logits)
    results=dict(prompts=prompts,truth=truth.tolist(),reference_error=error,baseline=baseline,ablations=[])
    print('base',baseline['full'],baseline['restricted'],baseline['full_nll'],error,flush=True)
    for j,m in enumerate(masks(weights,out)):
        if j==0: selected=m
        row=record(forward(ids,weights,m))
        row.update(edges=[int(k.sum()) for k in m],overlap=[int((k&t).sum()) for k,t in zip(m,selected)])
        results['ablations'].append(row)
        print(j,row['full'],row['restricted'],row['full_nll'],row['restricted_nll'],flush=True)
    (out/"addition.json").write_text(json.dumps(results,separators=(',',':'))+'\n')


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
