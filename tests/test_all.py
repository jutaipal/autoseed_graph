"""pytest entry: runs each check_*.py script (each asserts its results against brute force or
the Python reference) and checks input validation."""
import os
import runpy

import networkx as nx
import pytest

import autoseed_graph

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = ["check_fastmotifs.py", "check_nulls.py", "check_mni.py", "check_cnulls.py", "check_families.py", "check_localmax.py"]  # need the C core


@pytest.mark.parametrize("script", ["check_kmer_nd.py", "check_graph_motifs.py", "check_grow.py"] + FAST)
def test_check_script(script, monkeypatch):
    if script in FAST and autoseed_graph.fastmotifs is None:
        pytest.skip("C core not built")
    monkeypatch.chdir(HERE)
    monkeypatch.syspath_prepend(HERE)
    runpy.run_path(os.path.join(HERE, script), run_name="__main__")


def test_input_validation():
    fm = autoseed_graph.fastmotifs
    if fm is None:
        pytest.skip("C core not built")
    G = nx.DiGraph([(0, 1), (1, 2)])
    nx.set_node_attributes(G, "a", "label")
    with pytest.raises(ValueError):
        fm.count_fragments(G, 11)
    G.edges[0, 1]["sign"] = 300
    G.edges[1, 2]["sign"] = 1
    with pytest.raises(ValueError):
        fm.count_fragments(G, 2, edge_label="sign")
    G.edges[0, 1]["sign"] = 0
    with pytest.raises(ValueError):
        fm.count_fragments(G, 2, edge_label="sign")


def test_public_api():
    for name in ("count_fragments", "local_maxima", "grow", "randomized", "randomized_reciprocal",
                 "permuted_labels", "fragment_arrays", "canonical"):
        assert callable(getattr(autoseed_graph, name))
    assert autoseed_graph.__version__ == "0.1.3"


def _planted_csv(tmp_path, undirected):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    ids = [f"n{i}" for i in range(300)]
    lab = {u: "XYZW"[i % 4] for i, u in enumerate(ids)}
    rows, seen = [], set()
    def add(a, b, t):
        key = frozenset((a, b)) if undirected else (a, b)
        if a != b and key not in seen:
            seen.add(key); rows.append((a, b, t))
    for _ in range(600):
        a, b = rng.choice(ids, 2, replace=False); add(a, b, str(rng.choice(["p", "q"])))
    xs = [u for u in ids if lab[u] == "X"]; ys = [u for u in ids if lab[u] == "Y"]; zs = [u for u in ids if lab[u] == "Z"]
    for i in range(20):  # planted: X -p- Y, Y -q- Z, X -p- Z (directed X->Y, Y->Z, X->Z)
        add(xs[i], ys[i], "p"); add(ys[i], zs[i], "q"); add(xs[i], zs[i], "p")
    pd.DataFrame({"id": ids, "label": [lab[u] for u in ids]}).to_csv(tmp_path / "n.csv", index=False)
    pd.DataFrame(rows, columns=["source", "target", "kind"]).to_csv(tmp_path / "e.csv", index=False)


@pytest.mark.parametrize("undirected", [False, True])
def test_mine_graph_script(tmp_path, undirected):
    if autoseed_graph.fastmotifs is None:
        pytest.skip("C core not built")
    pd = pytest.importorskip("pandas")
    import subprocess, sys
    _planted_csv(tmp_path, undirected)
    script = os.path.join(HERE, "..", "examples", "mine_graph.py")
    cmd = [sys.executable, script, "--nodes", str(tmp_path / "n.csv"), "--edges", str(tmp_path / "e.csv"),
           "--edge-label", "kind", "--k-max", "3", "--n-null", "10", "--min-count", "5", "--out", str(tmp_path / "o.csv")]
    subprocess.run(cmd + (["--undirected"] if undirected else []), check=True, capture_output=True)
    top = pd.read_csv(tmp_path / "o.csv").sort_values("score", ascending=False).iloc[0]
    assert top.observed == 20 and top.motif.startswith("A=X B=Y C=Z"), top.motif
    want = ["A-[p]-B", "A-[p]-C", "B-[q]-C"] if undirected else ["A-[p]->B", "A-[p]->C", "B-[q]->C"]
    assert all(w in top.motif for w in want), top.motif
