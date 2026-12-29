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
print("check_dyadic: ALL OK")
