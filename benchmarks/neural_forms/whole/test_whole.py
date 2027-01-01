import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import sparse
from census import Census, CONTROLS, NETWORKS, evaluate
from connectivity import load
from check_scale import scan
from audit import factor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pilot import rectangles, residual

HERE = Path(__file__).resolve().parent
DATA = HERE/"results"


class Check(unittest.TestCase):
    def test_rectangles(self):
        rng = np.random.default_rng(75206)
        for n in (4,11,25):
            w = rng.integers(0,7,(n,n))
            np.fill_diagonal(w,0)
            c = Census(w)
            ids, i,j = rectangles(w)
            np.testing.assert_array_equal(w[i,j], c.w[c.blocks])
            self.assertEqual(c.n,len(ids))
            weights,freq,nodes = c.histogram()
            np.testing.assert_array_equal(c.count(),evaluate(weights,freq))
            np.testing.assert_array_equal(nodes,ids[np.unique(w[i,j],axis=0,return_index=True)[1]])

    def test_relative_error(self):
        rng = np.random.default_rng(75207)
        w = rng.integers(1,256,(17,17))
        np.fill_diagonal(w,0)
        c = Census(w)
        blocks = c.w[c.blocks].astype(float)
        a,b,d,e = blocks.T
        u,v = np.sqrt(a*e),np.sqrt(b*d)
        normalized = np.stack([u,v,v,u],1)
        actual = scan(c,c.w)
        self.assertEqual(actual[0],(residual(blocks)<=.1).sum())
        self.assertEqual(actual[2],(residual(normalized)<=.1).sum())
        # Single dominant connection can pass the raw test without pooling.
        example = np.array([[240.,1.,1.,20.]])
        self.assertLess(residual(example)[0],.1)
        self.assertGreater(residual(np.array([[np.sqrt(4800.),1.,1.,np.sqrt(4800.)]]))[0],.1)

    def test_shuffle(self):
        rng = np.random.default_rng(75208)
        w = rng.integers(0,256,(20,20))
        np.fill_diagonal(w,0)
        c = Census(w)
        labels = np.arange(20)%3
        for key in CONTROLS:
            u,v = (c.t,c.s) if key.startswith("receiver") else (c.s,c.t)
            group = u*3+labels[v] if key.endswith("class") else u
            p = c.randomized(key,labels,123)
            for _ in range(3):
                new = next(p)
                self.assertFalse(np.array_equal(new,c.w))
                np.testing.assert_array_equal(np.sort(group*256+new),np.sort(group*256+c.w))

    def test_rank_split(self):
        graph, _ = factor()
        x = np.random.default_rng(75209).normal(size=(128,6))
        a,b,c,d,r,s = x.T
        np.testing.assert_allclose(graph.eval_batch(x),(b+a*r)*(d+c*s))

    def test_failure_on_bad_inputs(self):
        for a in (np.eye(5),np.zeros((4,3)),np.array([[0,256],[1,0]])):
            with self.assertRaises(ValueError):
                Census(a)


@unittest.skipUnless("INPUTS" in os.environ, "set INPUTS for source-dependent tests")
class CheckSources(unittest.TestCase):
    def test_worm_against_pilot(self):
        w,ids,classes,_ = load(Path(os.environ["INPUTS"]),"worm")
        _,i,j = rectangles(w)
        c = Census(w)
        np.testing.assert_array_equal(w[i,j],c.w[c.blocks])
        s = w[np.ix_(classes=="S",classes=="I")]
        _,i,j = rectangles(s)
        e = residual(s[i,j].astype(float))
        self.assertEqual((len(e),sum(e<=.1),sum(e==0)),(1057,479,68))

    def test_full_archives_and_seed_replay(self):
        for name in NETWORKS:
            w,ids,classes,_ = load(Path(os.environ["INPUTS"]),name)
            result = json.loads((DATA/f"{name}.json").read_text())
            # Count on the opposite side of the graph independently.
            a = sparse.csr_matrix(w!=0,dtype=np.int64)
            shared = sparse.triu(a.T@a,1).data
            self.assertEqual((shared*(shared-1)//2).sum(),result["blocks"])
            c = Census(w)
            np.testing.assert_array_equal(c.count(),[result["near"],result["exact"]])
            with np.load(DATA/f"{name}_patterns.npz") as p:
                np.testing.assert_array_equal(p["node_ids"],ids.astype(str))
                for k,t in zip(("weights","count","example_rows"),c.histogram()):
                    np.testing.assert_array_equal(t,p[k])
            for key,row in result["controls"].items():
                f = np.loadtxt(DATA/f"{name}_{key}.tsv",skiprows=1,dtype=np.int64)
                generator = c.randomized(key,classes,row["seed"])
                np.testing.assert_array_equal(f[:3], [c.count(next(generator)) for _ in range(3)])
            del c


if __name__ == "__main__":
    unittest.main()
