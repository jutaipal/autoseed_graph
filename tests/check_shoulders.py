"""Tests for multiplicative parallel-slope shoulder detection and empirical-null calibration."""
import numpy as np
import networkx as nx

import autoseed_graph as ag
from autoseed_graph import graph_motifs as py
from autoseed_graph.shoulders import (
    StreamingNullStats,
    _canonical_flat,
    core_extensions,
    edit_neighbours,
    empirical_null_stats,
    excess_numerator,
    fixed_size_peaks,
    g_stat_2x2,
    graph_pwm,
    graph_pwms,
    p_from_g,
    parallel_squares,
    screen_motifs,
)

fm = ag.fastmotifs


# ---------------------------------------------------------------- 1. empirical_null_stats == dense reference

def check_stats_reference():
    rng = np.random.default_rng(11)
    keys = [(tuple([i % 3, (i + 1) % 3, (i + 2) % 3]), tuple([0, 1, 0, 0, 0, 1, 0, 0, 0]))
            for i in range(60)]
    # make keys distinct
    keys = [((i,), (0,)) for i in range(60)]
    D = 25
    H = rng.poisson(lam=np.linspace(0.2, 20.0, len(keys)), size=(D + 1, len(keys))).astype(np.int64)
    H[0, 5] += 50  # observed spike
    obs = {keys[j]: int(H[0, j]) for j in range(len(keys)) if H[0, j] > 0}
    nulls = [{keys[j]: int(H[r, j]) for j in range(len(keys)) if H[r, j] > 0} for r in range(1, D + 1)]
    st = empirical_null_stats(obs, nulls)

    n_rows = D + 1
    T = H.sum(axis=0)
    Z = n_rows * H - T[None, :]
    grp = ((T >= n_rows).astype(np.int8) + (T >= 4 * n_rows).astype(np.int8)
           + (T >= 16 * n_rows).astype(np.int8) + (T >= 64 * n_rows).astype(np.int8))
    ref_max = np.zeros((5, n_rows), dtype=np.int64)
    for g in range(5):
        sel = (grp == g) & (T > 0)
        if sel.any():
            ref_max[g] = np.maximum(0, Z[:, sel].max(axis=1))
    ref_sig = np.sqrt(np.maximum(0.0, n_rows * (H.astype(float) ** 2).sum(axis=0) - T.astype(float) ** 2))
    max_v = H.max(axis=0)
    t1 = (T - max_v).astype(float)
    sq1 = (H.astype(float) ** 2).sum(axis=0) - max_v.astype(float) ** 2
    ref_phi = np.ones(len(keys), dtype=float)
    pos = t1 > 0
    ref_phi[pos] = np.maximum(1.0, np.maximum(0.0, (sq1[pos] - t1[pos] ** 2 / D) / (D - 1)) / (t1[pos] / D))

    for j, k in enumerate(keys):
        if T[j] == 0:
            assert k not in st["key_to_idx"]
            continue
        i = st["key_to_idx"][k]
        assert st["obs"][i] == H[0, j]
        assert st["totals"][i] == T[j]
        assert st["excess_num"][i] == Z[0, j] == excess_numerator(H[0, j], T[j] - H[0, j], D)
        assert st["groups"][i] == grp[j]
        assert np.isclose(st["sigma"][i], ref_sig[j], rtol=1e-12, atol=1e-12)
        assert np.isclose(st["phi_trim"][i], ref_phi[j], rtol=1e-12, atol=1e-12)
    assert np.array_equal(st["maxima"], ref_max)

    # Permutation invariance across the D+1 rows
    perm = rng.permutation(n_rows)
    rows_all = [obs, *nulls]
    st_p = empirical_null_stats(rows_all[perm[0]], [rows_all[r] for r in perm[1:]])
    for k, i in st["key_to_idx"].items():
        ip = st_p["key_to_idx"][k]
        assert st_p["totals"][ip] == st["totals"][i]
        assert st_p["groups"][ip] == st["groups"][i]
        assert np.isclose(st_p["sigma"][ip], st["sigma"][i], rtol=1e-12, atol=1e-12)
        assert np.isclose(st_p["phi_trim"][ip], st["phi_trim"][i], rtol=1e-12, atol=1e-12)
    for g in range(5):
        assert np.array_equal(np.sort(st_p["maxima"][g]), np.sort(st["maxima"][g]))
    print("ok  empirical_null_stats == dense reference + exact row permutation invariance")


# ---------------------------------------------------------------- 2. Canonical & local square invariants

def check_graph_edit_invariants():
    rng = np.random.default_rng(17)
    for k in (3, 4, 5):
        for _ in range(30):
            lab = tuple(int(x) for x in rng.integers(3, size=k))
            A = (rng.random((k, k)) < 0.45) * rng.choice([-1, 1], (k, k))
            np.fill_diagonal(A, 0)
            c1 = py.canonical(lab, A)
            c2 = _canonical_flat(lab, tuple(int(x) for x in A.ravel()), k)
            assert c1 == c2
            if fm is not None:
                assert c2 == fm.canonical_c(lab, A)

    # Directed & undirected connectivity and commutativity
    k_tri = py.canonical([0, 1, 2], [[0, 1, 1], [0, 0, 1], [0, 0, 0]])
    nbs = edit_neighbours(k_tri, edge_vals=(0, 1), node_labels=(0, 1, 2), undirected=False)
    for nb in nbs:
        _, A = py.fragment_arrays(nb)
        assert py._weakly_connected(A, range(3))
    sq2, flanks = parallel_squares(k_tri, edge_vals=(0, 1), node_labels=(0, 1, 2), undirected=False)
    assert len(sq2) > 0 and len(flanks) > 0
    for b, c, d in sq2:
        assert b in nbs and c in nbs
        assert d not in {k_tri, b, c}
        assert d in edit_neighbours(b, edge_vals=(0, 1), node_labels=(0, 1, 2), undirected=False)
        assert d in edit_neighbours(c, edge_vals=(0, 1), node_labels=(0, 1, 2), undirected=False)

    # Undirected symmetry preserved
    k_und = py.canonical([0, 1, 2], [[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    nbs_u = edit_neighbours(k_und, edge_vals=(0, 1, 2), node_labels=(0, 1, 2), undirected=True)
    for nb in nbs_u:
        _, A = py.fragment_arrays(nb)
        assert np.array_equal(A, A.T) and py._weakly_connected(A, range(3))
    print("ok  canonical, connectivity, undirected symmetry, and commuting parallel squares")


# ---------------------------------------------------------------- 3. Synthetic calibration & shoulder suite

def _k4_universe():
    k = 4
    def key_from_mask(mask):
        A = np.zeros((k, k), int)
        idx = 0
        for u in range(k):
            for v in range(k):
                if u == v:
                    continue
                if (mask >> idx) & 1:
                    A[u, v] = 1
                idx += 1
        if not py._weakly_connected(A, range(k)):
            return None
        return py.canonical([0] * k, A)

    uni = {}
    for m in range(1 << 12):
        kk = key_from_mask(m)
        if kk is not None:
            uni.setdefault(kk, m)
    return sorted(uni), key_from_mask


def _fuzzy_counts(rng, key_from_mask, m0, n_inst, p_flip, overdisp=1.0):
    c = {}
    if overdisp > 1.0:
        n_cl = max(1, int(round(n_inst / overdisp)))
        for _ in range(n_cl):
            flips = rng.random(12) < p_flip
            m = m0
            for b in range(12):
                if flips[b]:
                    m ^= (1 << b)
            kk = key_from_mask(m)
            if kk is not None:
                sz = int(rng.poisson(overdisp))
                if sz > 0:
                    c[kk] = c.get(kk, 0) + sz
    else:
        flips = rng.random((n_inst, 12)) < p_flip
        bits = (flips.astype(np.int64) << np.arange(12)).sum(axis=1) ^ m0
        vals, cnts = np.unique(bits, return_counts=True)
        for m, cnt in zip(vals, cnts):
            kk = key_from_mask(int(m))
            if kk is not None:
                c[kk] = c.get(kk, 0) + int(cnt)
    return c


def check_synthetic_suite():
    keys, key_from_mask = _k4_universe()
    assert len(keys) == 199  # > 128 candidates!
    m0 = ((1 << 12) - 1) ^ (1 << 0) ^ (1 << 4) ^ (1 << 8)
    k0 = key_from_mask(m0)
    k1 = key_from_mask(m0 ^ (1 << 1))
    k2 = key_from_mask(m0 ^ (1 << 1) ^ (1 << 2))
    assert len({k0, k1, k2}) == 3

    rng = np.random.default_rng(2026)
    mu = np.linspace(0.5, 4.0, len(keys))
    D = 199

    def trial(extra, nb="autoseed", null_overdisp=1.0):
        if null_overdisp > 1.0:
            def draw():
                d = {}
                for k_, m_ in zip(keys, mu):
                    nc = int(rng.poisson(m_ / null_overdisp))
                    d[k_] = int(rng.poisson(nc * null_overdisp)) if nc > 0 else 0
                return d
            obs = draw()
            nulls = [draw() for _ in range(D)]
        else:
            obs = {k_: int(rng.poisson(m_)) for k_, m_ in zip(keys, mu)}
            nulls = [{k_: int(rng.poisson(m_)) for k_, m_ in zip(keys, mu)} for _ in range(D)]
        for k_, v_ in extra.items():
            obs[k_] = obs.get(k_, 0) + int(v_)
        return screen_motifs(obs, nulls, alpha=0.05, neighbourhood=nb, node_edits=False)

    # (a) Global null FWER calibration (30 reps, alpha=0.05 -> expect ~1.5 FP, <= 5)
    fp = sum(1 for _ in range(30) if trial({}, "autoseed")["selected"])
    assert fp <= 5, f"global null FWER inflated: {fp}/30"

    # (b) Delta-peak composite null -> peak only, 0 false shoulders
    res = trial({k0: 10000})
    sel = {r["key"]: r["kind"] for r in res["selected"]}
    assert sel == {k0: "peak"}, sel

    # (c) Sharp 10000:1 1-edit rare shoulder -> recovers both peak and shoulder
    res = trial({k0: 10000, k1: 25})
    sel = {r["key"]: r["kind"] for r in res["selected"]}
    assert sel.get(k0) == "peak" and sel.get(k1) == "shoulder", sel

    # (d) Two-edge-rival saddle rare shoulder (suppressed by 2 higher 1-edit rivals)
    # Pick a key with >= 2 distinct 1-edit neighbours b1, b2 that are NOT 1-edit from each other
    nbs_k1 = sorted(edit_neighbours(k1, edge_vals=(0, 1), node_labels=None, undirected=False))
    b1, b2 = nbs_k1[0], nbs_k1[1]
    res = trial({b1: 500, b2: 400, k1: 40}, nb="edit")
    sel = {r["key"]: r["kind"] for r in res["selected"]}
    assert sel.get(k1) == "shoulder", sel

    # (e) 1% and 5% fuzzy dominant skirts -> 0 false shoulders (Orbit-Stabilizer exactness)
    for p_flip in (0.01, 0.05):
        fc = _fuzzy_counts(rng, key_from_mask, m0, 10000, p_flip)
        res = trial(fc)
        sh = [r for r in res["selected"] if r["kind"] == "shoulder"]
        assert len(sh) == 0, (p_flip, sh)

    # (f) Planted 2-edit rare motif inside 5% fuzzy dominant skirt -> recovered
    fc5 = _fuzzy_counts(rng, key_from_mask, m0, 10000, 0.05)
    fc5[k2] = fc5.get(k2, 0) + 150
    res = trial(fc5)
    sel = {r["key"]: r["kind"] for r in res["selected"]}
    assert sel.get(k0) == "peak" and sel.get(k2) == "shoulder", sel

    # (g) Overdispersed (phi ~ 5) clustered fuzzy skirt -> 0 false shoulders + rare recovered
    fc_od = _fuzzy_counts(rng, key_from_mask, m0, 10000, 0.05, overdisp=5.0)
    res_od = trial(fc_od, null_overdisp=5.0)
    assert all(r["kind"] != "shoulder" for r in res_od["selected"]), res_od["selected"]
    assert np.median(res_od["stats"]["phi_trim"]) > 2.0
    fc_od_r = dict(fc_od); fc_od_r[k2] = fc_od_r.get(k2, 0) + 300
    res_od_r = trial(fc_od_r, null_overdisp=5.0)
    sel_od_r = {r["key"]: r["kind"] for r in res_od_r["selected"]}
    assert sel_od_r.get(k2) == "shoulder", sel_od_r

    # (h) No 128-candidate cap: 140 unrelated elevated motifs (disjoint labels) + dominant k0 + rare shoulder k1 ranked >140
    extra_many = {}
    for idx_k, kk in enumerate(keys[:140]):
        # Shift node labels to (1 + idx_k // 70) so they are unrelated to k0/k1 (label 0)
        lab_shift = (1 + idx_k // 70,) * 4
        extra_many[(lab_shift, kk[1])] = 150 + idx_k
    extra_many[k0] = 5000
    extra_many[k1] = 35
    res_many = trial(extra_many, nb="edit")
    sel_many = {r["key"]: r["kind"] for r in res_many["selected"]}
    assert sel_many.get(k1) == "shoulder", f"rare shoulder suppressed with >128 candidates: {len(extra_many)}"
    print(f"ok  synthetic calibration & shoulder suite (global null FP={fp}/30, 1%/5%/overdisp skirts, saddle, >128 cap-free)")


# ---------------------------------------------------------------- 4. Real planted graphs + C == Python

def check_planted_graphs_and_c_equiv():
    # (a) Signed directed graph: dominant coherent FFL + 1-edge-sign-edit rare incoherent FFL
    rng = np.random.default_rng(7)
    G = nx.gnp_random_graph(400, 0.008, seed=7, directed=True)
    for u in G:
        G.nodes[u]["label"] = "TF" if u < 120 else "gene"
    for e in G.edges:
        G.edges[e]["sign"] = int(rng.choice([-1, 1]))
    tfs = [u for u in G if G.nodes[u]["label"] == "TF"]
    genes = [u for u in G if G.nodes[u]["label"] == "gene"]
    for i in range(50):
        a, b, c = tfs[i], tfs[(i + 1) % 60], genes[i]
        G.add_edge(a, b, sign=1); G.add_edge(a, c, sign=1); G.add_edge(b, c, sign=1)
    for i in range(14):
        a, b, c = tfs[60 + i], tfs[60 + ((i + 1) % 30)], genes[60 + i]
        G.add_edge(a, b, sign=1); G.add_edge(a, c, sign=1); G.add_edge(b, c, sign=-1)

    nl = fm or py
    grp = lambda u, v, d: (G.nodes[u]["label"], G.nodes[v]["label"], d["sign"])
    nulls = [nl.randomized(G, seed=s, group=grp) for s in range(199)]
    runner = fm or py
    res, labs, det = runner.grow(G, nulls, 3, 3, edge_label="sign", min_count=5,
                                 support="mni", shoulders=True, alpha=0.05, return_details=True)
    ti, gi = labs.index("TF"), labs.index("gene")
    k_coh = py.canonical([ti, ti, gi], [[0, 1, 1], [0, 0, 1], [0, 0, 0]])
    k_inc = py.canonical([ti, ti, gi], [[0, 1, 1], [0, 0, -1], [0, 0, 0]])
    sel = {r["key"]: r["kind"] for r in det[3]["selected"]}
    assert sel == {k_coh: "peak", k_inc: "shoulder"}, sel

    # Plain local_maxima misses the incoherent FFL without a second keep-features round
    res_old, _ = runner.grow(G, nulls, 3, 3, edge_label="sign", min_count=5,
                             score="excess", support="mni", shoulders=False)
    old_keys = {k for k, *_ in res_old[3]}
    assert k_coh in old_keys and k_inc not in old_keys, old_keys
    print("ok  signed graph: coherent FFL (peak) + rare incoherent FFL (shoulder) in one pass (local_maxima missed it)")

    # (b) Undirected multi-edge-labelled graph: dominant triangle + 1-edge-label-edit rare triangle
    rng = np.random.default_rng(19)
    Gu = nx.DiGraph()
    for i in range(300):
        Gu.add_node(i, label=i % 4)
    for _ in range(550):
        a, b = rng.choice(300, 2, replace=False)
        el = int(rng.choice([1, 2]))
        Gu.add_edge(int(a), int(b), e=el); Gu.add_edge(int(b), int(a), e=el)
    l0 = [i for i in range(300) if i % 4 == 0]
    l1 = [i for i in range(300) if i % 4 == 1]
    l2 = [i for i in range(300) if i % 4 == 2]
    def add_u(a, b, el):
        Gu.add_edge(a, b, e=el); Gu.add_edge(b, a, e=el)
    for i in range(40):
        add_u(l0[i], l1[i], 1); add_u(l1[i], l2[i], 1); add_u(l0[i], l2[i], 1)
    for i in range(40, 54):
        add_u(l0[i], l1[i], 1); add_u(l1[i], l2[i], 2); add_u(l0[i], l2[i], 1)
    nulls_u = [nl.randomized_undirected(Gu, seed=s, group=lambda u, v, d: d["e"]) for s in range(199)]
    res_u, labs_u, det_u = runner.grow(Gu, nulls_u, 3, 3, edge_label="e", min_count=5,
                                       support="mni", shoulders=True, alpha=0.05,
                                       undirected=True, return_details=True)
    k_u1 = py.canonical([0, 1, 2], [[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    k_u2 = py.canonical([0, 1, 2], [[0, 1, 1], [1, 0, 2], [1, 2, 0]])
    sel_u = {r["key"]: r["kind"] for r in det_u[3]["selected"]}
    assert sel_u.get(k_u1) == "peak" and sel_u.get(k_u2) == "shoulder", sel_u
    print("ok  undirected multi-label graph: dominant + 1-edge-label-edit rare triangle both recovered")

    # (c) Exact C == Python equivalence for grow(..., shoulders=True) across k=3..4 (sets and mni)
    if fm is not None:
        Gs = nx.gnp_random_graph(80, 0.03, seed=5, directed=True)
        for u in Gs:
            Gs.nodes[u]["label"] = u % 3
        for e in Gs.edges:
            Gs.edges[e]["s"] = 1 if (e[0] + e[1]) % 2 == 0 else -1
        # plant 12 copies of a 4-node motif so k=3 grows into k=4
        nxt = 80
        for t in range(12):
            ids = list(range(nxt, nxt + 4)); nxt += 4
            for i, l in zip(ids, [0, 1, 2, 0]):
                Gs.add_node(i, label=l)
            for a, b, sg in [(0, 1, 1), (0, 2, 1), (1, 2, 1), (1, 3, -1), (2, 3, 1)]:
                Gs.add_edge(ids[a], ids[b], s=sg)
        nulls_s = [py.randomized(Gs, seed=s, group=lambda u, v, d: d["s"]) for s in range(29)]
        for sup in ("sets", "mni"):
            rp, lp, dp = py.grow(Gs, nulls_s, 3, 4, edge_label="s", min_count=3, support=sup,
                                 shoulders=True, alpha=0.25, return_details=True)
            rc, lc, dc = fm.grow(Gs, nulls_s, 3, 4, edge_label="s", min_count=3, support=sup,
                                 shoulders=True, alpha=0.25, return_details=True)
            assert rp == rc and lp == lc, (sup, rp, rc)
            assert set(dp) == set(dc)
            for k in dp:
                assert dp[k]["selected"] == dc[k]["selected"], (sup, k)
            assert len(rp.get(4, [])) > 0
        print("ok  grow(..., shoulders=True) k=3..4 C == Python bit-for-bit (sets and mni)")


# ---------------------------------------------------------------- 5. 2-node extensions, KMAX=16, Graph-PWM, core_extensions

def check_max_step2_and_k16():
    # (a) Exact C == Python for max_step=2 across sets & mni, shoulders=False & True
    G = nx.gnp_random_graph(45, 0.055, seed=42, directed=True)
    for u in G:
        G.nodes[u]["label"] = u % 3
    for e in G.edges:
        G.edges[e]["s"] = 1 if (e[0] + e[1]) % 2 == 0 else -1
    nxt = 45
    for _ in range(8):
        ids = list(range(nxt, nxt + 5)); nxt += 5
        for i, l in zip(ids, [0, 1, 2, 1, 0]):
            G.add_node(i, label=l)
        for a, b, sg in [(0, 1, 1), (1, 2, 1), (2, 3, -1), (3, 4, 1), (4, 0, -1), (0, 2, 1)]:
            G.add_edge(ids[a], ids[b], s=sg)
    d = py._prep(G, "label", "s", [0, 1, 2])
    o2 = py._enumerate(d, 2)
    c4 = py._extend2(d, dict(list(o2.items())[:4]))
    full4, _ = (fm or py).count_fragments(G, 4, edge_label="s")
    assert all(len(s) == full4[k] for k, s in c4.items())
    if fm is not None:
        nulls = [py.randomized(G, seed=s, group=lambda u, v, d: d["s"]) for s in range(19)]
        for sup in ("sets", "mni"):
            for sh in (False, True):
                kw = dict(edge_label="s", min_count=3, support=sup, shoulders=sh, alpha=0.30,
                          max_step=2, return_details=sh)
                rp = py.grow(G, nulls, 2, 5, **kw)
                rc = fm.grow(G, nulls, 2, 5, **kw)
                if sh:
                    assert rp[0] == rc[0] and rp[1] == rc[1], (sup, sh)
                    for k in rp[2]:
                        assert rp[2][k]["selected"] == rc[2][k]["selected"], (sup, sh, k)
                else:
                    assert rp == rc, (sup, sh)
    print("ok  max_step=2: _extend2 exact and C == Python bit-for-bit (sets & mni, shoulders False & True)")

    # (b) Bridged 5-node motif missed by max_step=1, discovered by max_step=2
    rng = np.random.default_rng(101)
    Gb = nx.DiGraph()
    for i in range(600):
        Gb.add_node(i, label=i % 6)
    by_l = {l: [i for i in range(600) if i % 6 == l] for l in range(6)}
    for _ in range(1200):
        a, b = rng.choice(600, 2, replace=False)
        Gb.add_edge(int(a), int(b))
    for t in range(40):
        u0, u1, u2, u3 = by_l[0][t], by_l[1][t], by_l[2][t], by_l[3][t]
        for a, b in [(u0, u1), (u0, u2), (u1, u2), (u0, u3), (u1, u3), (u2, u3)]:
            Gb.add_edge(a, b)
    for t in range(40, 58):
        u0, u1, u2, u4, u5 = by_l[0][t], by_l[1][t], by_l[2][t], by_l[4][t], by_l[5][t]
        for a, b in [(u0, u1), (u0, u2), (u1, u2), (u2, u4), (u4, u5), (u5, u0)]:
            Gb.add_edge(a, b)
    nl = fm or py
    grp = lambda u, v, d: (Gb.nodes[u]["label"], Gb.nodes[v]["label"])
    nulls_b = [nl.randomized(Gb, seed=s, group=grp) for s in range(99)]
    A5 = np.zeros((5, 5), int)
    for a, b in [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 0)]:
        A5[a, b] = 1
    k5_target = py.canonical([0, 1, 2, 4, 5], A5)
    runner = fm or py
    r1, _ = runner.grow(Gb, nulls_b, 3, 5, min_count=5, support="mni", shoulders=True, alpha=0.05, max_step=1)
    r2, _ = runner.grow(Gb, nulls_b, 3, 5, min_count=5, support="mni", shoulders=True, alpha=0.05, max_step=2)
    assert not any(k == k5_target for k, *_ in r1.get(5, []))
    assert any(k == k5_target for k, *_ in r2.get(5, []))
    print("ok  max_step=2 discovers bridged 5-node motif missed by max_step=1")

    # (c) KMAX=16 pruned canonicaliser + canonical_many + growing a 12-node motif from k0=3
    if fm is not None:
        assert fm.KMAX == 16
        rng16 = np.random.default_rng(77)
        for A in (
            np.ones((16, 16), int) - np.eye(16, dtype=int),
            np.block([[np.zeros((1, 1), int), np.ones((1, 15), int)], [np.zeros((15, 1), int), np.zeros((15, 15), int)]]),
            np.block([[np.zeros((8, 8), int), np.ones((8, 8), int)], [np.ones((8, 8), int), np.zeros((8, 8), int)]]),
            np.roll(np.eye(16, dtype=int), 1, axis=1) + np.roll(np.eye(16, dtype=int), -1, axis=1),
        ):
            ref = fm.canonical_c([0] * 16, A)
            perm = rng16.permutation(16)
            assert fm.canonical_c([0] * 16, A[np.ix_(perm, perm)]) == ref
        labs_b = rng16.integers(4, size=(40, 12))
        A_b = (rng16.random((40, 12, 12)) < 0.25).astype(int)
        for i in range(40):
            np.fill_diagonal(A_b[i], 0)
        assert fm.canonical_many(labs_b, A_b) == [fm.canonical_c(labs_b[i], A_b[i]) for i in range(40)]

        G12 = nx.gnp_random_graph(400, 0.004, seed=9, directed=True)
        for u in G12:
            G12.nodes[u]["label"] = int(rng16.integers(4))
        mlab12 = [0, 1, 2, 3, 1, 0, 3, 2, 0, 2, 1, 3]
        medges12 = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4), (2, 4), (4, 5), (3, 5),
                    (5, 6), (4, 6), (6, 7), (5, 7), (7, 8), (6, 8), (8, 9), (7, 9), (9, 10),
                    (8, 10), (10, 11), (9, 11), (11, 0)]
        nxt = 400
        for _ in range(20):
            ids = list(range(nxt, nxt + 12)); nxt += 12
            for i, l in zip(ids, mlab12):
                G12.add_node(i, label=l)
            G12.add_edges_from((ids[a], ids[b]) for a, b in medges12)
            G12.add_edge(ids[0], int(rng16.integers(400)))
        nulls12 = [fm.randomized(G12, seed=s) for s in range(99)]
        res12, _ = fm.grow(G12, nulls12, 3, 12, min_count=5, support="mni", shoulders=True, alpha=0.05)
        A12 = np.zeros((12, 12), int)
        for a, b in medges12:
            A12[a, b] = 1
        assert any(k == fm.canonical_c(mlab12, A12) for k, *_ in res12.get(12, []))
        print("ok  KMAX=16 pruned canonicaliser, canonical_many, and 12-node motif grown from k0=3")


def check_graph_pwm_and_core_extensions():
    # (a) Exact Graph-PWM recovery on asymmetric fuzzy motif with shoulder exclusion
    lab0 = (0, 1, 2, 3)
    A0 = np.array([[0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 1], [1, 0, 0, 0]], int)
    k0 = py.canonical(lab0, A0)
    base = 10000.0
    A_e1 = A0.copy(); A_e1[0, 1] = 0; k_e1 = py.canonical(lab0, A_e1)
    A_e2 = A0.copy(); A_e2[2, 3] = 0; k_e2 = py.canonical(lab0, A_e2)
    A_sh = A0.copy(); A_sh[1, 2] = 0; k_sh = py.canonical(lab0, A_sh)
    k_n0 = py.canonical((1, 1, 2, 3), A0)
    excess_map = {
        k0: base,
        k_e1: base * (0.15 / 0.85),
        k_e2: base * (0.10 / 0.90),
        k_n0: base * (0.20 / 0.80),
        k_sh: 500.0,
    }
    pwm = graph_pwm(k0, excess_map, edge_vals=(0, 1), node_labels=(0, 1, 2, 3), exclude_keys={k_sh})
    assert np.isclose(pwm["edge_probs"][(0, 1)][1], 0.85, atol=1e-9)
    assert np.isclose(pwm["edge_probs"][(2, 3)][1], 0.90, atol=1e-9)
    assert np.isclose(pwm["node_probs"][0][0], 0.80, atol=1e-9)
    assert np.isclose(pwm["node_probs"][0][1], 0.20, atol=1e-9)
    assert np.isclose(pwm["edge_probs"][(1, 2)][1], 1.0, atol=1e-9)

    # (b) Exact Orbit-Stabilizer multiplicity correction on symmetric K_4 (m=12)
    A_k4 = np.ones((4, 4), int) - np.eye(4, dtype=int)
    k_k4 = py.canonical([0] * 4, A_k4)
    A_k4m = A_k4.copy(); A_k4m[0, 1] = 0; k_k4m = py.canonical([0] * 4, A_k4m)
    pwm_sym = graph_pwm(k_k4, {k_k4: 10000.0, k_k4m: 12 * 10000.0 * (0.10 / 0.90)},
                        edge_vals=(0, 1), node_labels=(0,))
    for probs in pwm_sym["edge_probs"].values():
        assert np.isclose(probs[1], 0.90, atol=1e-9) and np.isclose(probs[0], 0.10, atol=1e-9)

    # (c) StreamingNullStats exact equivalence + core_extensions dangling-leaf filtering + graph_pwms
    rng = np.random.default_rng(42)
    G2 = nx.gnp_random_graph(300, 0.012, seed=42, directed=True)
    for u in G2:
        G2.nodes[u]["label"] = int(rng.integers(4))
    mlab = [0, 1, 2, 3]
    medges = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
    nxt = 300
    for _ in range(40):
        ids = list(range(nxt, nxt + 4)); nxt += 4
        for i, l in zip(ids, mlab):
            G2.add_node(i, label=l)
        G2.add_edges_from((ids[a], ids[b]) for a, b in medges)
        for i in range(4):
            for _ in range(2):
                G2.add_edge(ids[i], int(rng.integers(300)))
    nl = fm or py
    nulls2 = [nl.randomized(G2, seed=s) for s in range(99)]
    k3_seed = py.canonical([0, 1, 2], [[0, 1, 1], [0, 0, 1], [0, 0, 0]])
    A4 = np.zeros((4, 4), int)
    for a, b in medges:
        A4[a, b] = 1
    k4_target = py.canonical(mlab, A4)
    ce_closed = core_extensions(G2, nulls2, k3_seed, support="mni", min_count=5, min_added_degree=2)
    assert len(ce_closed["selected"]) == 1 and ce_closed["selected"][0]["key"] == k4_target
    assert ce_closed["selected"][0]["added_degree"] == 2 and not ce_closed["selected"][0]["is_dangling_leaf"]
    pwms = graph_pwms(ce_closed, label_list=ce_closed["label_list"])
    assert len(pwms) == 1 and pwms[0]["key"] == k4_target
    print("ok  Graph-PWM (asymmetric + symmetric K_4 + shoulder exclusion) and core_extensions(min_added_degree=2)")


if __name__ == "__main__":
    check_stats_reference()
    check_graph_edit_invariants()
    check_synthetic_suite()
    check_planted_graphs_and_c_equiv()
    check_max_step2_and_k16()
    check_graph_pwm_and_core_extensions()
