"""pytest entry: runs each check_*.py script (each asserts its results against brute force or
the Python reference) and checks input validation."""
import os
import runpy

import networkx as nx
import pytest

import autoseed_graph

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = ["check_fastmotifs.py", "check_nulls.py", "check_mni.py", "check_cnulls.py", "check_families.py", "check_localmax.py", "check_independent.py", "check_pwm_grow.py"]  # need the C core


@pytest.mark.parametrize("script", ["check_kmer_nd.py", "check_graph_motifs.py", "check_grow.py", "check_shoulders.py", "check_dyadic.py"] + FAST)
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
        fm.count_fragments(G, 17)
    G.edges[0, 1]["sign"] = 300
    G.edges[1, 2]["sign"] = 1
    with pytest.raises(ValueError):
        fm.count_fragments(G, 2, edge_label="sign")
    G.edges[0, 1]["sign"] = 0
    with pytest.raises(ValueError):
        fm.count_fragments(G, 2, edge_label="sign")
    with pytest.raises(ValueError):
        autoseed_graph.grow_pwm(G, ((0, 0), (0, 1, 0, 0)), min_att_deg=0)
    with pytest.raises(ValueError):
        autoseed_graph.grow_pwm(G, ((5, 0), (0, 1, 0, 0)))


def test_public_api():
    for name in ("count_fragments", "local_maxima", "grow", "randomized", "randomized_reciprocal",
                 "permuted_labels", "fragment_arrays", "canonical", "screen_motifs",
                 "empirical_null_stats", "StreamingNullStats", "edit_neighbours",
                 "parallel_squares", "graph_pwm", "graph_pwms", "core_extensions",
                 "graph_attachment_rates", "motif_families", "grow_pwm",
                 "dyadic_shell_graph", "permute_fibers", "is_homotypic_local", "filter_homotypic",
                 "soft_graph_pwm_scores", "screen_dyadic_motifs",
                 "fit_graph_layer_cake", "predict_graph_layer_cake",
                 "cmi_screen_binary", "cmi_screen_multiclass", "cmi_screen_gaussian",
                 "layer_cake_fit_binary", "layer_cake_fit_multiclass", "layer_cake_fit_gaussian",
                 "crystal_fluid_mdl_gate", "hypersphere_denoise_1edit",
                 "compress_feature_hypersphere",
                 "fit_hierarchical_pwm", "predict_hierarchical_pwm", "transform_hierarchical_pwm",
                 "huddinge_local_maxima_1d", "grow_monomer_pwm", "score_monomer_pwm",
                 "grow_bipartite_pwm", "score_bipartite_pwm"):
        assert callable(getattr(autoseed_graph, name))
    assert autoseed_graph.__version__ == "0.1.8"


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


def test_mine_graph_shoulders(tmp_path):
    if autoseed_graph.fastmotifs is None:
        pytest.skip("C core not built")
    pd = pytest.importorskip("pandas")
    import numpy as np
    import subprocess, sys
    rng = np.random.default_rng(7)
    ids = [f"n{i}" for i in range(400)]
    lab = {ids[i]: ("TF" if i < 120 else "gene") for i in range(400)}
    rows, seen = [], set()
    def add(a, b, s):
        if a != b and (a, b) not in seen:
            seen.add((a, b)); rows.append((a, b, s))
    for _ in range(1200):
        a, b = rng.choice(ids, 2, replace=False); add(a, b, str(rng.choice(["+", "-"])))
    tfs = ids[:120]; genes = ids[120:]
    for i in range(50):
        a, b, c = tfs[i], tfs[(i + 1) % 60], genes[i]
        add(a, b, "+"); add(a, c, "+"); add(b, c, "+")
    for i in range(14):
        a, b, c = tfs[60 + i], tfs[60 + ((i + 1) % 30)], genes[60 + i]
        add(a, b, "+"); add(a, c, "+"); add(b, c, "-")
    pd.DataFrame({"id": ids, "label": [lab[u] for u in ids]}).to_csv(tmp_path / "n.csv", index=False)
    pd.DataFrame(rows, columns=["source", "target", "sign"]).to_csv(tmp_path / "e.csv", index=False)
    script = os.path.join(HERE, "..", "examples", "mine_graph.py")
    cmd = [sys.executable, script, "--nodes", str(tmp_path / "n.csv"), "--edges", str(tmp_path / "e.csv"),
           "--edge-label", "sign", "--group-labels", "--k-max", "3", "--n-null", "199",
           "--support", "mni", "--min-count", "5", "--shoulders", "--alpha", "0.05",
           "--out", str(tmp_path / "o.csv")]
    subprocess.run(cmd, check=True, capture_output=True)
    df = pd.read_csv(tmp_path / "o.csv")
    assert set(df["kind"]) >= {"peak", "shoulder"}, df
    assert len(df) == 2, df
