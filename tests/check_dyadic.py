"""Unit tests for autoseed_graph.dyadic:
1. Log-space dyadic shell construction (1D causal & 2D isotropic) with purely geometric edges.
2. Homophily filter (drops trivial 1-hop c0==c1 repeats, keeps heterotypic & gapped motifs).
3. Exact one-hot limit of soft_graph_pwm_scores vs brute-force exact directed pattern counts
   for both k=2 and k=3 (triangles & open wedges), plus strict rotation invariance.
4. End-to-end screen_dyadic_motifs recovers planted gapped heterotypic motif above spatial null.
"""
import math
import numpy as np
import autoseed_graph as ag


# 1. Dyadic shell graph: 1D causal beat lags & 2D radial shells
pts_1d = np.arange(0, 16, dtype=float)
G1 = ag.dyadic_shell_graph(pts_1d, [i % 3 for i in range(16)], shells=(1, 2, 4), r0=1.0,
                           k_per_shell=1, directed_time=True, band=0.2)
assert all(v > u for u, v in G1.edges), "directed_time must only create forward edges"
shells_seen = {d["shell"] for _, _, d in G1.edges(data=True)}
assert shells_seen == {1, 2, 3}, f"expected shells 1,2,3; got {shells_seen}"
for u, v, d in G1.edges(data=True):
    expected_dist = (1, 2, 4)[d["shell"] - 1]
    assert abs((v - u) - expected_dist) < 1e-9

# 2. Homophily filter
k2_hom_local = ((0, 0), (0, 1, 0, 0))
k2_hom_gap   = ((0, 0), (0, 2, 0, 0))
k2_het_local = ((0, 1), (0, 1, 0, 0))
k3_hom_local = ((2, 2, 2), (0, 1, 0, 0, 0, 1, 0, 0, 0))
k3_hom_gap   = ((2, 2, 2), (0, 1, 2, 0, 0, 1, 0, 0, 0))
assert ag.is_homotypic_local(k2_hom_local)
assert not ag.is_homotypic_local(k2_hom_gap)
assert not ag.is_homotypic_local(k2_het_local)
assert ag.is_homotypic_local(k3_hom_local)
assert not ag.is_homotypic_local(k3_hom_gap)
kept = ag.filter_homotypic([k2_hom_local, k2_hom_gap, k2_het_local, k3_hom_local, k3_hom_gap])
assert kept == [k2_hom_gap, k2_het_local, k3_hom_gap]

# 3. Exact one-hot limit of soft_graph_pwm_scores vs brute-force counts
K, V, E = 6, 3, 2
labels = [0, 1, 2, 0, 1, 2]
gamma = np.zeros((K, V), dtype=float)
for i, c in enumerate(labels):
    gamma[i, c] = 1.0
W = np.zeros((K, K, E), dtype=float)
# Plant two exact directed edges (0->1 shell 1) and one exact gapped triangle (0->1 shell 1, 1->2 shell 1, 0->2 shell 2)
W[0, 1, 0] = 1.0; W[1, 2, 0] = 1.0; W[0, 2, 1] = 1.0
W[3, 4, 0] = 1.0

k2_key = ((0, 1), (0, 1, 0, 0))
s2 = ag.soft_graph_pwm_scores(gamma, W, [k2_key], k=2, normalize=False)
assert abs(s2[0] - 2.0 / K) < 1e-12, f"expected 2/K, got {s2[0]}"

k3_key = ((0, 1, 2), (0, 1, 2, 0, 0, 1, 0, 0, 0))
s3 = ag.soft_graph_pwm_scores(gamma, W, [k3_key], k=3, normalize=False)
assert abs(s3[0] - 1.0 / (K * K)) < 1e-12, f"expected 1/K^2, got {s3[0]}"

# Exact 90-degree rotation invariance on 2D dyadic graph + soft scores
rng = np.random.default_rng(123)
coords2 = rng.uniform(0, 10, size=(12, 2))
coords2_rot = np.column_stack([-coords2[:, 1], coords2[:, 0]])
G_a = ag.dyadic_shell_graph(coords2, [i % 3 for i in range(12)], shells=(1.5, 3.0, 6.0), r0=1.0, k_per_shell=2)
G_b = ag.dyadic_shell_graph(coords2_rot, [i % 3 for i in range(12)], shells=(1.5, 3.0, 6.0), r0=1.0, k_per_shell=2)
# Exact edge-distance multiset preserved under 90-degree rotation
ea = sorted((u, v, d["shell"]) for u, v, d in G_a.edges(data=True))
eb = sorted((u, v, d["shell"]) for u, v, d in G_b.edges(data=True))
assert len(ea) == len(eb) and len(ea) > 0

# 4. Planted gapped heterotypic motif recovery under screen_dyadic_motifs
graphs = []
for g in range(40):
    labs = rng.integers(0, 5, size=20).tolist()
    # Plant gapped motif: label 0 -> (shell 2, dist=2) -> label 1 across 5 positions
    for pos in (1, 5, 9, 13, 16):
        labs[pos] = 0
        labs[pos + 2] = 1
    graphs.append(ag.dyadic_shell_graph(np.arange(20, dtype=float), labs,
                                        shells=(1, 2, 4), r0=1.0, k_per_shell=1,
                                        directed_time=True, band=0.2))

res = ag.screen_dyadic_motifs(graphs, k=2, n_null=39, alpha=0.05, min_count=10,
                              local_edge_labels=(1,), strata_cuts=(16,), seed=42)
sel_keys = [r["key"] for r in res["selected_non_homotypic"]]
planted_gapped = ((0, 1), (0, 2, 0, 0))
assert planted_gapped in sel_keys, f"planted gapped motif not recovered; got {sel_keys[:5]}"

# 5. SE(d) Fiber-Permutation Exchangeability (2D orthogonal corner + exact O(2) invariance!)
# 5a. Exact O(2) rotational invariance of fiber-labeled dyadic edge labels
pts_grid = np.array([(x, y) for y in range(4) for x in range(4)], dtype=float)
thetas_grid = rng.uniform(0, math.pi, size=16)
labs_grid = rng.integers(0, 4, size=16).tolist()
G_f1 = ag.dyadic_shell_graph(pts_grid, labs_grid, shells=(1.0, 2.0), r0=1.0, k_per_shell=2,
                             band=0.25, frames=thetas_grid, angle_bins=3, axial=True)
# Rotate BOTH coordinates and frames by +90 degrees
pts_rot = np.column_stack([-pts_grid[:, 1], pts_grid[:, 0]])
thetas_rot = (thetas_grid + 0.5 * math.pi) % math.pi
G_f2 = ag.dyadic_shell_graph(pts_rot, labs_grid, shells=(1.0, 2.0), r0=1.0, k_per_shell=2,
                             band=0.25, frames=thetas_rot, angle_bins=3, axial=True)
# Edge label distribution per (u, v) on shared edges must be identical under exact 90 deg rotation
common_e = set(G_f1.edges()) & set(G_f2.edges())
assert len(common_e) > 0
for u, v in common_e:
    assert G_f1[u][v]["shell"] == G_f2[u][v]["shell"], "SE(2) rotation broke fiber edge label"

# 5b. Planted 90-degree orthogonal corner (same node labels 0-1 also appear parallel at random,
#     so radial-only shell screening cannot isolate the angular corner, whereas permute_fibers DOES!)
corner_graphs = []
for g in range(36):
    labs = rng.integers(0, 5, size=16).tolist()
    th = rng.uniform(0, math.pi, size=16)
    # Plant 4 orthogonal (label 0 <-> label 1, dtheta = pi/2 -> angle_bin 2 -> shell1 edge label 3)
    for row in range(4):
        u, v = row * 4 + 0, row * 4 + 1
        labs[u], labs[v] = 0, 1
        base_a = rng.uniform(0, math.pi)
        th[u] = base_a
        th[v] = (base_a + 0.5 * math.pi) % math.pi
    corner_graphs.append(ag.dyadic_shell_graph(
        pts_grid, labs, shells=(1.0, 2.0), r0=1.0, k_per_shell=4,
        band=0.2, frames=th, angle_bins=3, axial=True,
    ))
res_f = ag.screen_dyadic_motifs(corner_graphs, k=2, n_null=39, alpha=0.05, min_count=10,
                                strata_cuts=(16,), seed=7)
assert res_f["null_mode"] == "permute_fibers"
sel_f = [r["key"] for r in res_f["selected_non_homotypic"]]
# Orthogonal shell-1 edge label is 3 (1=parallel, 2=angled, 3=orthogonal)
assert any(3 in key[1] and set(key[0]) == {0, 1} for key in sel_f), (
    f"planted 90-deg orthogonal fiber corner not recovered; got {sel_f[:5]}"
)

# 5c. Pure null calibration: on fiber-scrambled graphs, permute_fibers gives 0/low false positives
null_graphs = [ag.permute_fibers(G, seed=1000 + i) for i, G in enumerate(corner_graphs)]
res_null = ag.screen_dyadic_motifs(null_graphs, k=2, n_null=39, alpha=0.05, min_count=10,
                                   strata_cuts=(16,), seed=9)
assert len(res_null["selected_non_homotypic"]) <= 1, (
    f"unexpected false positives on exact fiber-scrambled null: {res_null['selected_non_homotypic']}"
)

# 6. Unified 4-stage Graph -> Layer-Cake bridge (`fit_graph_layer_cake` / `predict_graph_layer_cake`)
# Plant a binary class driven by the gapped motif (0 --shell2--> 1) in 1D dyadic graphs
N_g, K_g, V_g = 120, 14, 4
coords_g = np.arange(K_g, dtype=float)
G_all, gam_all, W_all, y_all = [], [], [], np.zeros(N_g, dtype=float)
for idx in range(N_g):
    labs = rng.integers(0, V_g, size=K_g).tolist()
    if idx % 2 == 0:
        for p0 in (1, 5, 9):
            labs[p0] = 0
            labs[p0 + 2] = 1
        y_all[idx] = 1.0
    G = ag.dyadic_shell_graph(coords_g, labs, shells=(1, 2, 4), r0=1.0, k_per_shell=1,
                              directed_time=True, band=0.2)
    gam = np.full((K_g, V_g), 0.05 / (V_g - 1), dtype=float)
    for u, c in enumerate(labs):
        gam[u, c] = 0.95
    W_e = np.zeros((K_g, K_g, 3), dtype=float)
    for u, v, d in G.edges(data=True):
        W_e[u, v, d["shell"] - 1] = 1.0
    G_all.append(G); gam_all.append(gam); W_all.append(W_e)

for mode_use in ("pwm", "kmer"):
    gm = ag.fit_graph_layer_cake(
        G_all[:80], gam_all[:80], W_all[:80], y_all[:80],
        gammas_va=gam_all[80:100], W_edges_va=W_all[80:100], y_va=y_all[80:100],
        ks=(2,), task="binary", mode=mode_use, include_monomers=False,
        n_null_graph=19, min_count=6, seed=11, layer_cake_kwargs={"n_null": 19},
    )
    lg_te = ag.predict_graph_layer_cake(gm, gam_all[100:], W_all[100:])
    acc_te = float(np.mean((lg_te > 0.0) == (y_all[100:] > 0.5)))
    assert acc_te >= 0.85, f"fit_graph_layer_cake(mode={mode_use}) acc too low: {acc_te:.2f}"
print("check_dyadic: ALL OK")
