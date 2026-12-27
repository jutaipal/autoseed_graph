"""Validation tests for grouped reciprocal-dyad-preserving nulls, parent-anchored
vertical shard screening (vertical_shard=True), and motif_families."""
from collections import Counter
import networkx as nx
import numpy as np

import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm


def _check_grouped_reciprocal_invariants(G, H, group, frozen=None):
    """Verify exact per-node single degrees per group, per-node mutual degrees per
    oriented group pair, zero self-loops, and exact frozen-edge preservation."""
    assert set(H.nodes) == set(G.nodes)
    assert all(u != v for u, v in H.edges)

    def sig(X):
        E = {(u, v) for u, v in X.edges if u != v}
        s_out = Counter()
        s_in = Counter()
        m_deg = Counter()
        for u, v in E:
            g_uv = group(u, v, X.edges[u, v]) if group else 0
            if (v, u) in E:
                g_vu = group(v, u, X.edges[v, u]) if group else 0
                # count each mutual edge from u's side as (u, g_uv, g_vu)
                m_deg[(u, g_uv, g_vu)] += 1
            else:
                s_out[(u, g_uv)] += 1
                s_in[(v, g_uv)] += 1
        return s_out, s_in, m_deg

    assert sig(G) == sig(H), "grouped reciprocal degree invariants violated!"
    if frozen:
        for u, v in frozen:
            assert H.has_edge(u, v), f"frozen edge {(u, v)} missing"
            if G.has_edge(v, u):
                assert H.has_edge(v, u), f"frozen mutual partner {(v, u)} missing"


def test_grouped_reciprocal_python_and_c():
    rng = np.random.default_rng(123)
    G = nx.DiGraph()
    labs = ["A", "B", "C"]
    for i in range(90):
        G.add_node(i, label=labs[i % 3])
    # Add abundant asymmetric (A<->B) and symmetric (A<->A, C<->C) mutual pairs + single edges
    for _ in range(180):
        u, v = int(rng.integers(90)), int(rng.integers(90))
        if u != v:
            G.add_edge(u, v)
            if rng.random() < 0.35:
                G.add_edge(v, u)
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    # Pick 2 single and 2 mutual edges to freeze
    E = set(G.edges)
    singles = [e for e in E if (e[1], e[0]) not in E]
    mutuals = [e for e in E if (e[1], e[0]) in E and e[0] < e[1]]
    frozen = set(singles[:2] + mutuals[:2])

    Hp = ag.randomized_reciprocal(G, swaps_per_edge=10, seed=42, group=grp, frozen=frozen)
    Hc = fm.randomized_reciprocal(G, swaps_per_edge=10, seed=42, group=grp, frozen=frozen).to_networkx()
    _check_grouped_reciprocal_invariants(G, Hp, grp, frozen=frozen)
    _check_grouped_reciprocal_invariants(G, Hc, grp, frozen=frozen)
    assert set(Hp.edges) != set(G.edges), "Python grouped reciprocal did not rewire!"
    assert set(Hc.edges) != set(G.edges), "C grouped reciprocal did not rewire!"
    print("ok  grouped randomized_reciprocal (Python & C): single/mutual per-group degrees + frozen kept")


def test_reciprocal_null_suppresses_pure_dyad_inflation():
    """A random graph with elevated A<->A reciprocity but NO higher-order k=3 structure
    triggers false positives under edge-only null, but 0 under grouped reciprocal null."""
    rng = np.random.default_rng(7)
    G = nx.DiGraph()
    for i in range(80):
        G.add_node(i, label="A" if i < 40 else "B")
    # Background directed edges
    for u in range(80):
        for v in range(80):
            if u != v and rng.random() < 0.03:
                G.add_edge(u, v)
    # Plant 25 random A<->A mutual pairs (pure k=2 reciprocity, zero k>=3 coordination)
    for _ in range(25):
        u, v = int(rng.integers(40)), int(rng.integers(40))
        if u != v:
            G.add_edge(u, v)
            G.add_edge(v, u)
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    null_edge = [fm.randomized(G, seed=100 + r, group=grp) for r in range(99)]
    null_rec = [fm.randomized_reciprocal(G, seed=100 + r, group=grp) for r in range(99)]
    res_edge, _ = fm.grow(G, null_edge, 3, 3, min_count=4, support="mni", shoulders=True, alpha=0.05)
    res_rec, _ = fm.grow(G, null_rec, 3, 3, min_count=4, support="mni", shoulders=True, alpha=0.05)
    assert len(res_edge.get(3, [])) >= 1, "expected edge-only null to flag reciprocal triads"
    assert len(res_rec.get(3, [])) == 0, f"expected 0 under reciprocal null, got {res_rec}"
    print(f"ok  pure k=2 reciprocity: edge null flagged {len(res_edge[3])} triads, reciprocal null flagged 0")


def test_vertical_shard_kills_dangling_hitchhikers_and_keeps_closed_motif():
    """Plant a strong 3-node core (A<->A->B) with abundant random dangling leaves to C/D,
    plus ONE genuine closed 4-node motif (A<->A -> B and C -> {A, B}).
    Verify:
      1) Without planted 4-node motif, vertical_shard=True produces 0 k=4 false positives
         while vertical_shard=False produces dangling-leaf false positives.
      2) With planted closed 4-node motif, vertical_shard=True recovers it cleanly and
         suppresses the dangling leaves.
      3) C and Python grow(..., vertical_shard=True) match bit-for-bit."""
    rng = np.random.default_rng(2026)
    G0 = nx.DiGraph()
    for i in range(180):
        G0.add_node(i, label=["A", "B", "C", "D"][i % 4])
    # Dense random background so every A/B has ~3-4 random dangling edges to C/D
    for u in range(180):
        for v in range(180):
            if u != v and rng.random() < 0.035:
                G0.add_edge(u, v)
    # Plant 16 disjoint copies of 3-node core: a1<->a2, a1->b, a2->b (all A, A, B)
    A_nodes = [i for i in range(180) if G0.nodes[i]["label"] == "A"]
    B_nodes = [i for i in range(180) if G0.nodes[i]["label"] == "B"]
    C_nodes = [i for i in range(180) if G0.nodes[i]["label"] == "C"]
    cores = []
    for idx in range(16):
        a1, a2, b = A_nodes[2 * idx], A_nodes[2 * idx + 1], B_nodes[idx]
        G0.add_edge(a1, a2); G0.add_edge(a2, a1)
        G0.add_edge(a1, b); G0.add_edge(a2, b)
        cores.append((a1, a2, b))

    grp = lambda u, v, d: (G0.nodes[u]["label"], G0.nodes[v]["label"])
    nulls0 = [fm.randomized_reciprocal(G0, seed=500 + r, group=grp) for r in range(99)]
    res_off, _ = fm.grow(G0, nulls0, 3, 4, min_count=4, support="mni", shoulders=True, vertical_shard=False)
    res_on, _ = fm.grow(G0, nulls0, 3, 4, min_count=4, support="mni", shoulders=True, vertical_shard=True)
    assert len(res_off.get(3, [])) == 1, f"expected exact 1 planted k=3 core under reciprocal null, got {len(res_off.get(3, []))}"
    assert len(res_off.get(4, [])) >= 1, "expected dangling-leaf hitchhikers without vertical_shard"
    assert len(res_on.get(4, [])) == 0, f"expected 0 k=4 hitchhikers with vertical_shard, got {len(res_on[4])}"
    print(f"ok  dangling-leaf torture test: off={len(res_off[4])} false k=4 hits, vertical_shard=True -> 0")

    # Now plant ONE genuine closed 4-node extension on 12 of the 16 cores: c -> a1, c -> a2, c -> b
    G1 = G0.copy()
    for idx in range(12):
        a1, a2, b = cores[idx]
        c = C_nodes[idx]
        G1.add_edge(c, a1); G1.add_edge(c, a2); G1.add_edge(c, b)
    nulls1 = [fm.randomized_reciprocal(G1, seed=700 + r, group=grp) for r in range(99)]
    res1_c, labs_c, det1_c = fm.grow(
        G1, nulls1, 3, 4, min_count=4, support="mni", shoulders=True, vertical_shard=True, return_details=True,
    )
    assert len(res1_c.get(4, [])) >= 1, "vertical_shard failed to recover planted closed 4-node motif!"
    # Top k=4 motif must be closed (min undirected degree >= 2) and contain C
    top4 = det1_c[4]["selected"][0]
    k4_lab, k4_adj = top4["key"]
    degs = [sum(1 for j in range(4) if k4_adj[i * 4 + j] or k4_adj[j * 4 + i]) for i in range(4)]
    assert min(degs) >= 2 and labs_c.index("C") in k4_lab, f"unexpected top k=4: {top4}"
    print(f"ok  planted closed k=4 recovered cleanly (total k=4={len(res1_c[4])}, top z_vert={top4['vertical_z']:.2f})")

    # Bit-for-bit C == Python parity check on smaller graph with max_step=2 and vertical_shard=True
    G_small = nx.DiGraph()
    for i in range(52):
        G_small.add_node(i, label="A" if i < 26 else "B")
    rng2 = np.random.default_rng(99)
    for u in range(52):
        for v in range(52):
            if u != v and rng2.random() < 0.04:
                G_small.add_edge(u, v)
    # Plant 8 copies of 3-node A<->A->B + 5-node cooperative extension (two B's bridged)
    for i in range(8):
        a1, a2 = 2 * i, 2 * i + 1
        b1, b2, b3 = 26 + 3 * i, 26 + 3 * i + 1, 26 + 3 * i + 2
        G_small.add_edges_from([(a1, a2), (a2, a1), (a1, b1), (a2, b1), (b1, b2), (b2, b3), (b3, a1), (b2, a2)])
    nulls_s = [ag.randomized(G_small, seed=10 + r) for r in range(99)]
    rc, lc = fm.grow(G_small, nulls_s, 3, 5, min_count=4, support="mni", shoulders=True, max_step=2, vertical_shard=True)
    rp, lp = ag.grow(G_small, nulls_s, 3, 5, min_count=4, support="mni", shoulders=True, max_step=2, vertical_shard=True)
    assert lc == lp and rc.keys() == rp.keys()
    for kk in rc:
        assert [x[0] for x in rc[kk]] == [x[0] for x in rp[kk]], f"C != Python keys at k={kk}"
        for xc, xp in zip(rc[kk], rp[kk]):
            assert abs(xc[1] - xp[1]) < 1e-9 and xc[2] == xp[2] and abs(xc[3] - xp[3]) < 1e-9
    print("ok  C == Python bit-for-bit parity for grow(..., shoulders=True, max_step=2, vertical_shard=True)")

    # Test motif_families on disjoint vs overlapping motifs
    fams = ag.motif_families(G1, [r["key"] for r in det1_c[4]["selected"]], overlap_threshold=0.5)
    assert len(fams) >= 1 and sum(f["size"] for f in fams) == len(det1_c[4]["selected"])
    print(f"ok  motif_families grouped {len(det1_c[4]['selected'])} motifs into {len(fams)} physical family(ies)")


if __name__ == "__main__":
    test_grouped_reciprocal_python_and_c()
    test_reciprocal_null_suppresses_pure_dyad_inflation()
    test_vertical_shard_kills_dangling_hitchhikers_and_keeps_closed_motif()
    print("ALL INDEPENDENT-ENRICHMENT TESTS PASSED")
