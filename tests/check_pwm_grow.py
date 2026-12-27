"""Validation tests for fuzzy Graph-PWM seed extension (grow_pwm):
1. Pure null FWER calibration: planted 4-node core + random background/hubs -> 0 false extensions.
2. Planted noisy 12-node asymmetric circuit (15% edge dropout): exact grow shatters, grow_pwm
   recovers all 12 roles cleanly and stops at k=12 with 0 false extensions.
3. Twin collapse: parallel (false) twins AND clique (true) twins are logged as role multiplicities
   while grow_pwm expands past them into genuinely new downstream roles.
4. Symmetric seed automorphism preservation: symmetric core (A0 <-> A1) -> B extended asymmetrically
   recovers 100% of copies (not 50% from arbitrary orientation choice).
"""
import networkx as nx
import numpy as np

import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm


def _make_key(G, sub_nodes, label="label"):
    labels = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
    code = {l: i for i, l in enumerate(labels)}
    k = len(sub_nodes)
    nl = [code[G.nodes[u][label]] for u in sub_nodes]
    A = [[1 if G.has_edge(sub_nodes[i], sub_nodes[j]) else 0 for j in range(k)] for i in range(k)]
    return ag.canonical(nl, A)


def test_null_zero_false_extensions():
    rng = np.random.default_rng(101)
    G = nx.DiGraph()
    types = ["A", "B", "C", "D"]
    for i in range(400):
        G.add_node(i, label=types[i % 4])
    # Random background edges + hubs + mutual dyads
    for _ in range(3000):
        u, v = int(rng.integers(0, 400)), int(rng.integers(0, 400))
        if u != v:
            G.add_edge(u, v)
    for hub in range(0, 20):
        for t in rng.choice(400, size=25, replace=False):
            if hub != int(t):
                G.add_edge(hub, int(t))
                if rng.random() < 0.25:
                    G.add_edge(int(t), hub)

    # Plant 18 disjoint 4-node cores with ZERO true 5-node extensions
    by_t = {t: [i for i in range(400) if G.nodes[i]["label"] == t] for t in types}
    core_sample = None
    for c in range(18):
        a, b, cc, d = by_t["A"][20 + c], by_t["B"][20 + c], by_t["C"][20 + c], by_t["D"][20 + c]
        for u, v in [(a, b), (b, cc), (cc, d), (a, cc), (b, d)]:
            G.add_edge(u, v)
        if core_sample is None:
            core_sample = [a, b, cc, d]

    seed_key = _make_key(G, core_sample)
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    res = ag.grow_pwm(
        G, seed_key, k_max=10, group=grp, n_null=99, min_count=4, alpha=0.05,
        fuzzy_mismatches=1, collapse_twins=True, seed=11,
    )
    assert res["k_final"] == 4 and len(res["steps"]) == 0, f"Expected 0 false extensions, got {res['steps']}"
    print(f"[PASS] null zero false extensions: k0=4 -> k_final={res['k_final']}")


def test_planted_noisy_12node_recovery():
    rng = np.random.default_rng(202)
    G = nx.DiGraph()
    types = ["T0", "T1", "T2", "T3", "T4", "T5"]
    n_nodes = 600
    for i in range(n_nodes):
        G.add_node(i, label=types[i % 6])
    # Random background edges
    for _ in range(3000):
        u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
        if u != v:
            G.add_edge(u, v)

    # Plant 18 disjoint copies of a 12-node asymmetric circuit
    # Role labels cycle through T0..T5 twice (roles 0..11)
    # Core = roles 0..3 (exact), outer roles 4..11 have 3..4 consensus edges each with 15% dropout!
    role_types = [types[r % 6] for r in range(12)]
    core_edges = [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]
    outer_edges = [
        # role 4 (T4)
        (1, 4), (2, 4), (3, 4), (4, 0),
        # role 5 (T5)
        (2, 5), (3, 5), (4, 5), (5, 1),
        # role 6 (T0)
        (3, 6), (4, 6), (5, 6),
        # role 7 (T1)
        (4, 7), (5, 7), (6, 7), (7, 2),
        # role 8 (T2)
        (5, 8), (6, 8), (7, 8),
        # role 9 (T3)
        (6, 9), (7, 9), (8, 9), (9, 4),
        # role 10 (T4)
        (7, 10), (8, 10), (9, 10),
        # role 11 (T5)
        (8, 11), (9, 11), (10, 11), (11, 6),
    ]
    by_t = {t: [i for i in range(n_nodes) if G.nodes[i]["label"] == t] for t in types}
    n_copies = 18
    core_sample = None
    for c in range(n_copies):
        # Allocate 12 disjoint nodes matching role_types
        nodes_c = [by_t[types[r % 6]][2 * c + (r // 6)] for r in range(12)]
        # Clear any accidental background edges inside nodes_c so planted topology is clean
        for u in nodes_c:
            for v in nodes_c:
                if u != v and G.has_edge(u, v):
                    G.remove_edge(u, v)
        for i, j in core_edges:
            G.add_edge(nodes_c[i], nodes_c[j])
        for i, j in outer_edges:
            if rng.random() > 0.15:  # 15% independent edge dropout!
                G.add_edge(nodes_c[i], nodes_c[j])
        if core_sample is None:
            core_sample = nodes_c[:4]

    seed_key = _make_key(G, core_sample)
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])

    # First verify exact grow shatters well before k=12 (with 29 outer edges * 15% dropout,
    # P(all 29 intact) = 0.85^29 = 0.009 -> ~0 exact 12-node copies!)
    nulls_exact = [fm.randomized_reciprocal(G, seed=500 + r, group=grp) for r in range(29)]
    exact_res, _ = fm.grow(G, nulls_exact, 4, 12, min_count=4, support="mni",
                           shoulders=True, vertical_shard=True, alpha=0.05)
    exact_max_k = max((k for k, v in exact_res.items() if v), default=0)
    assert exact_max_k < 10, f"Expected exact grow to shatter before k=10 under 15% dropout, got k={exact_max_k}"

    # Now run fuzzy grow_pwm: should recover all 12 roles and stop cleanly at k=12!
    res = ag.grow_pwm(
        G, seed_key, k_max=15, group=grp, n_null=99, min_count=4, alpha=0.05,
        fuzzy_mismatches=1, fuzzy_min_deg=3, collapse_twins=True, seed=22,
    )
    assert res["k_final"] == 12, f"Expected full k=12 recovery, got k_final={res['k_final']}: {res['steps']}"
    assert res["mni_final"] >= 6, f"Expected strong MNI >= 6 at k=12, got {res['mni_final']}"
    mean_p = res["steps"][-1]["mean_consensus_edge_prob"]
    assert mean_p >= 0.78, f"Expected high consensus PWM conservation, got {mean_p}"
    print(f"[PASS] noisy 12-node recovery: exact max_k={exact_max_k} vs grow_pwm k_final={res['k_final']} "
          f"(MNI={res['mni_final']}, mean_edge_P={mean_p:.3f})")


def test_twin_collapse_parallel_and_clique():
    rng = np.random.default_rng(303)
    G = nx.DiGraph()
    types = ["A", "B", "C", "D", "E", "F"]
    n_nodes = 480
    for i in range(n_nodes):
        G.add_node(i, label=types[i % 6])
    for _ in range(2200):
        u, v = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
        if u != v:
            G.add_edge(u, v)

    by_t = {t: [i for i in range(n_nodes) if G.nodes[i]["label"] == t] for t in types}
    n_copies = 14
    core_sample = None
    for c in range(n_copies):
        a = by_t["A"][c]
        bs = [by_t["B"][c * 5 + j] for j in range(5)]   # b0 + 4 parallel twins
        cc = by_t["C"][c]
        ds = [by_t["D"][c * 4 + j] for j in range(4)]   # d0 + 3 clique twins
        e = by_t["E"][c]
        f = by_t["F"][c]
        all_c = [a, cc, e, f] + bs + ds
        for u in all_c:
            for v in all_c:
                if u != v and G.has_edge(u, v):
                    G.remove_edge(u, v)
        # Core edges + parallel B twins (no edges among bs)
        for b in bs:
            G.add_edge(a, b)
            G.add_edge(b, cc)
        # Clique D twins (mutual all-to-all among ds, identical edges from cc and a)
        for d in ds:
            G.add_edge(cc, d)
            G.add_edge(a, d)
            for d2 in ds:
                if d != d2:
                    G.add_edge(d, d2)
        # Downstream genuinely new roles E and F
        for b in bs:
            G.add_edge(b, e)
        for d in ds:
            G.add_edge(d, e)
            G.add_edge(d, f)
        G.add_edge(cc, e)
        G.add_edge(e, f)
        G.add_edge(cc, f)
        if core_sample is None:
            core_sample = [a, bs[0], cc, ds[0]]

    seed_key = _make_key(G, core_sample)
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    res = ag.grow_pwm(
        G, seed_key, k_max=10, group=grp, n_null=99, min_count=4, alpha=0.05,
        fuzzy_mismatches=0, collapse_twins=True, seed=33,
    )
    added = [s["added_role"] for s in res["steps"]]
    assert set(added) == {"E", "F"} and res["k_final"] == 6, f"Expected added E, F (k=6), got {added}"
    # Clique twins of D have unfrozen mutual edges d0 <-> d1 so collapse_twins logs them as 'clique'
    # while parallel twins of B are automatically neutralised by frozen-core exchangeability!
    twin_kinds = {rec["kind"] for recs in res["twin_roles"].values() for rec in recs}
    assert "clique" in twin_kinds, f"Expected clique twins logged, got {res['twin_roles']}"
    # Also directly verify _is_twin_of_role detects both parallel (false) and clique (true) twins
    from autoseed_graph.pwm_grow import _is_twin_of_role
    adj = np.array(res["consensus_adj"], dtype=np.int8)
    r_b = res["role_label_names"].index("B")
    r_d = res["role_label_names"].index("D")
    om_b = sum((1 << i) for i in range(6) if i != r_b and adj[i, r_b])
    im_b = sum((1 << i) for i in range(6) if i != r_b and adj[r_b, i])
    assert _is_twin_of_role((res["role_labels"][r_b], om_b, im_b), res["role_labels"], adj, 6) == (r_b, "parallel")
    om_d = sum((1 << i) for i in range(6) if i != r_d and adj[i, r_d]) | (1 << r_d)
    im_d = sum((1 << i) for i in range(6) if i != r_d and adj[r_d, i]) | (1 << r_d)
    assert _is_twin_of_role((res["role_labels"][r_d], om_d, im_d), res["role_labels"], adj, 6) == (r_d, "clique")
    print(f"[PASS] twin collapse: parallel twins auto-neutralised, clique twins collapsed, grew cleanly to {res['role_label_names']}")


def test_symmetric_seed_asymmetric_extension():
    rng = np.random.default_rng(404)
    G = nx.DiGraph()
    types = ["A", "B", "C", "D"]
    for i in range(320):
        G.add_node(i, label=types[i % 4])
    for _ in range(1600):
        u, v = int(rng.integers(0, 320)), int(rng.integers(0, 320))
        if u != v:
            G.add_edge(u, v)

    by_t = {t: [i for i in range(320) if G.nodes[i]["label"] == t] for t in types}
    n_copies = 14
    core_sample = None
    for c in range(n_copies):
        a0, a1 = by_t["A"][2 * c], by_t["A"][2 * c + 1]
        b, cc = by_t["B"][c], by_t["C"][c]
        for u in (a0, a1, b, cc):
            for v in (a0, a1, b, cc):
                if u != v and G.has_edge(u, v):
                    G.remove_edge(u, v)
        # Symmetric core: a0 <-> a1, a0 -> b, a1 -> b
        G.add_edge(a0, a1); G.add_edge(a1, a0)
        G.add_edge(a0, b); G.add_edge(a1, b)
        # Asymmetric extension: cc attaches ONLY to a0 and b (never a1!)
        G.add_edge(a0, cc); G.add_edge(cc, a0); G.add_edge(b, cc)
        if core_sample is None:
            core_sample = [a0, a1, b]

    seed_key = _make_key(G, core_sample)
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"])
    res = ag.grow_pwm(
        G, seed_key, k_max=6, group=grp, n_null=99, min_count=4, alpha=0.05,
        fuzzy_mismatches=0, collapse_twins=True, seed=44,
    )
    assert res["k_final"] == 4, f"Expected k_final=4, got {res['k_final']}: {res['steps']}"
    assert res["steps"][0]["added_role"] == "C"
    assert res["steps"][0]["observed_mni"] == n_copies, f"Expected all {n_copies} copies via automorphism alignment, got {res['steps'][0]['observed_mni']}"
    print(f"[PASS] symmetric seed asymmetric extension: recovered {res['steps'][0]['observed_mni']}/{n_copies} copies")


if __name__ == "__main__":
    test_null_zero_false_extensions()
    test_planted_noisy_12node_recovery()
    test_twin_collapse_parallel_and_clique()
    test_symmetric_seed_asymmetric_extension()
    print("ALL grow_pwm TESTS PASSED")
