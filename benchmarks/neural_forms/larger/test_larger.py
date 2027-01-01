from itertools import combinations, permutations, product
from pathlib import Path
import json
import os
import unittest
import numpy as np
from scan6 import score, enumerate_blocks, null
from full import census
from sources6 import matrices


def reference(w):
    """Independent orthogonal projections, no use of trace inequalities."""
    u,s,v=np.linalg.svd(w)
    pool=u[:,0:1]*s[0]@v[0:1,:]
    row=w.mean(1,keepdims=True)
    col=w.mean(0,keepdims=True)
    def e(z):
        return np.linalg.norm(w-z)/np.linalg.norm(w)
    match,cyclic=[],[]
    for perm in permutations(range(3)):
        b=np.eye(3)[list(perm)]
        match.append(e((w*b).sum()/3*b+(w*(1-b)).sum()/6*(1-b)))
    for sign in [-1,1]:
        grid=np.fromfunction(lambda a,b:(a+sign*b)%3,(3,3))
        cyclic.append(e(sum((grid==k)*w[grid==k].mean() for k in range(3))))
    err=np.array([e(pool),e(col),e(row),e(row+col-w.mean()),min(match),min(cyclic)])
    if e(w.mean())<=.1:err[4:]=1.
    return np.stack([err<=.1,err<1e-12])


def c_flags(weights):
    w=np.array(weights,dtype=float).reshape(-1)
    return score(np.arange(w.size,dtype=np.int32).reshape(-1,9),w,True)[1]


class TestLarger(unittest.TestCase):
    def test_invariants(self):
        rng=np.random.default_rng(76500)
        exact=[np.ones((3,3)),np.arange(1,4)[:,None]+np.arange(1,4),
               np.array([[5,3,2],[2,5,3],[3,2,5]]),np.eye(3)+1,
               np.outer([1,2,3],[4,-5,6])]
        many=exact+list(rng.integers(1,15,(128,3,3)))+list(rng.normal(size=(128,3,3)))
        many+=list(1+rng.normal(0,.15,(150,3,3)))
        flags=c_flags(many)
        np.testing.assert_array_equal((flags[:,:,None]>>np.arange(6))&1,[reference(x) for x in many])
        self.assertTrue(np.all(flags[:,1]&flags[:,0]==flags[:,1]))

    def test_small_counts(self):
        rng=np.random.default_rng(76501)
        for size in [(6,9),(9,6),(8,8)]:
            a=rng.integers(0,5,size)
            expected=[r+c for r in combinations(range(size[0]),3) for c in combinations(range(size[1]),3)
                      if a[np.ix_(r,c)].all()]
            n,q,_=enumerate_blocks(a,9)
            self.assertEqual(n,len(expected))
            self.assertEqual(sorted(map(tuple,q)),expected)
            _,sample,indices=enumerate_blocks(a,9,13)
            np.testing.assert_array_equal(q[indices],sample)

    def test_empty(self):
        self.assertEqual(enumerate_blocks(np.eye(6),0)[0],0)

    def test_full(self):
        a=np.array([[1,2,3],[3,1,2],[2,3,1]],dtype=np.uint8)
        adj=np.zeros((6,6),np.uint8)
        adj[:3,3:]=a
        d=census(adj,np.arange(6),np.array(['KC']*3+['MBON']*3))
        self.assertEqual(d['total'],1)
        self.assertEqual(d['byclass'][1][0],1)
        self.assertEqual(d['exact'],[0,0,0,0,0,1])

    @unittest.skipUnless('INPUTS' in os.environ,'set INPUTS for source checks')
    def test_replay(self):
        path=Path('results')
        data=json.loads((path/'networks.json').read_text())
        for key,seed,a,_,types in matrices(Path(os.environ['INPUTS'])):
            with np.load(path/f'{key}.npz') as f:
                q=f['blocks']
                block=a[q[:,:3,None],q[:,None,3:]]
                self.assertTrue(np.all(block))
                np.testing.assert_array_equal(c_flags(block),f['flags'])
                self.assertEqual(len(np.unique(q,axis=0)),len(q))
                ix=np.random.default_rng([76502,seed]).choice(len(q),24,replace=False)
                np.testing.assert_array_equal((f['flags'][ix,:,None]>>np.arange(6))&1,
                    [reference(x.astype(float)) for x in block[ix]])
                s,t=np.nonzero(a)
                lut=np.full(a.shape,-1,np.int32)
                lut[s,t]=np.arange(len(s))
                edge=lut[q[:,:3,None],q[:,None,3:]].reshape(-1,9).copy()
                for j,g in enumerate([s,t]):
                    np.testing.assert_array_equal(null(edge,a[s,t].astype(float),g,[76102,seed,j],3),
                                                 f['null'][j,:3])
                self.assertEqual(len(q),data[key]['used'])


if __name__=='__main__':
    unittest.main()
