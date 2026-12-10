"""pytest entry: runs each check_*.py script (each asserts its results against brute force or
the Python reference) and checks input validation."""
import os
import runpy

import networkx as nx
import pytest

import autoseed_graph

HERE = os.path.dirname(os.path.abspath(__file__))
FAST = ["check_fastmotifs.py", "check_nulls.py"]  # need the C core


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
    assert autoseed_graph.__version__ == "0.1.0"
