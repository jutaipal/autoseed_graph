"""Isometric log-space dyadic gapped graphs, homophily filtering, and soft Graph-PWM scoring.

Domain-independent primitives shared across 1D sequences/music (dyadic beat/bp shells),
2D images (dyadic radial shells), and 3D structures:

1. ``dyadic_shell_graph`` builds a multi-hop graph whose fixed edge labels are purely
   geometric (dyadic shell index 1..S in log2 distance/time). Keeping content on the
   nodes—never on the fixed edges—preserves exact null exchangeability under
   ``permuted_labels`` (avoiding freezing content inside the spatial null).
2. ``is_homotypic_local`` / ``filter_homotypic`` remove trivial 1-hop smoothness repeats
   (identical node labels connected solely by local 1-hop edges) while retaining both
   heterotypic boundaries and long-range gapped skip constellations.
3. ``soft_graph_pwm_scores`` evaluates discovered k=2 and k=3 motif keys via exact
   additive soft/fuzzy matrix-trace contractions over soft node posteriors and smooth
   RBF edge tensors (eliminating discrete isomorphism cliffs under continuous warps).
4. ``screen_dyadic_motifs`` runs ``permuted_labels`` (within each graph) + calibrated
   peak/shoulder screening (``screen_motifs``) + homophily filtering in one call.
"""
import math
import networkx as nx
import numpy as np

from .graph_motifs import count_fragments as _py_count_fragments, permuted_labels
from .shoulders import StreamingNullStats, screen_motifs


def dyadic_shell_graph(coords, labels, shells=(1.0, 2.0, 4.0), r0=1.0, k_per_shell=2,
                       directed_time=False, band=0.5, label_attr="label", edge_label="shell"):
    """Build a purely geometric dyadic multi-hop directed graph from node coordinates.

    Parameters
    ----------
    coords : array-like of shape (K,) or (K, d)
        Node coordinates in 1D (beat-time, sequence index) or d-D Euclidean space.
    labels : Sequence[int]
        Discrete node content labels (kept on nodes, never leaked onto fixed edges).
    shells : Sequence[float]
        Dyadic shell radii in units of ``r0`` (e.g. ``(1, 2, 4)`` or ``(0.5, 1, 2, 4, 8)``).
        Shell ``s`` covers ``|log2(dist / (r0 * shells[s]))| <= band``.
    k_per_shell : int
        Maximum outgoing edges per node in each shell (spread angularly in d >= 2, or
        closest to exact shell center in 1D).
    directed_time : bool
        If True (for 1D causal sequences/music), only add forward edges ``coords[j] > coords[i]``.
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    K, dim = pts.shape
    if len(labels) != K:
        raise ValueError(f"coords length {K} != labels length {len(labels)}")
    if r0 <= 0.0:
        raise ValueError("r0 must be positive")

    G = nx.DiGraph()
    for i in range(K):
        G.add_node(i, **{label_attr: int(labels[i])})

    diff = pts[None, :, :] - pts[:, None, :]  # (K, K, d): vec i -> j
    dist = np.sqrt((diff * diff).sum(axis=-1))
    targets = [float(r0) * float(s) for s in shells]
    if any(t <= 0.0 for t in targets):
        raise ValueError("All shell radii must be positive")

    for i in range(K):
        for s_idx, r_t in enumerate(targets, start=1):
            lo = r_t * (2.0 ** (-band))
            hi = r_t * (2.0 ** band)
            mask = (dist[i] >= lo) & (dist[i] <= hi)
            mask[i] = False
            if directed_time:
                mask &= (pts[:, 0] > pts[i, 0])
            cands = np.where(mask)[0]
            if len(cands) == 0:
                continue
            if len(cands) > k_per_shell:
                if dim >= 2:
                    ang = np.arctan2(diff[i, cands, 1], diff[i, cands, 0])
                    order = cands[np.argsort(ang)]
                    step = max(1, len(order) // k_per_shell)
                    chosen = order[::step][:k_per_shell]
                else:
                    err = np.abs(np.log2(dist[i, cands] / r_t))
                    chosen = cands[np.argsort(err)[:k_per_shell]]
            else:
                chosen = cands
            for j in chosen:
                G.add_edge(i, int(j), **{edge_label: int(s_idx)})
    return G


def is_homotypic_local(key, local_edge_labels=(1,)):
    """Return True iff every node has the same label AND every active edge is local."""
    labs, adj = key
    if len(set(labs)) > 1:
        return False
    local_set = set(local_edge_labels)
    active = [e for e in adj if e > 0]
    return bool(active) and all(e in local_set for e in active)


def filter_homotypic(items, local_edge_labels=(1,)):
    """Filter trivial local homotypic repeats from a list of motif keys or screen_motifs records."""
    out = []
    for item in items:
        key = item["key"] if isinstance(item, dict) else item
        if not is_homotypic_local(key, local_edge_labels=local_edge_labels):
            out.append(item)
    return out


def soft_graph_pwm_scores(gamma, W_edges, motif_keys, k, normalize=True):
    """Exact additive soft/fuzzy Graph-PWM scoring for discovered k=2 or k=3 motif keys.

    Parameters
    ----------
    gamma : ndarray of shape (K, V)
        Soft node prototype posteriors per node.
    W_edges : ndarray of shape (K, K, E)
        Smooth non-negative edge affinity tensor (channel ``e-1`` matches edge label ``e >= 1``).
    motif_keys : Sequence[tuple]
        Canonical motif keys ``(node_labels, flat_adj)`` from ``autoseed_graph``.
    k : int
        Motif size (2 or 3).
    normalize : bool
        If True, apply Fisher-Vector-style ``sqrt(max(0, s))`` + L2 unit normalization.
    """
    if k not in (2, 3):
        raise ValueError("soft_graph_pwm_scores supports k=2 or k=3")
    g = np.asarray(gamma, dtype=np.float64)
    W = np.asarray(W_edges, dtype=np.float64)
    K, V = g.shape
    M = len(motif_keys)
    if M == 0:
        return np.zeros(0, dtype=np.float64)
    if W.shape[:2] != (K, K):
        raise ValueError(f"W_edges shape {W.shape} incompatible with K={K}")

    eye_off = 1.0 - np.eye(K, dtype=np.float64)
    W_all = np.concatenate([eye_off[:, :, None], W], axis=2)  # index 0 = no edge constraint
    W_all_T = np.transpose(W_all, (1, 0, 2))
    out = np.zeros(M, dtype=np.float64)

    if k == 2:
        for m, (labs, adj) in enumerate(motif_keys):
            c0, c1 = labs
            A = W_all[:, :, adj[1]] * W_all_T[:, :, adj[2]]
            out[m] = float(np.einsum("i,ij,j->", g[:, c0], A, g[:, c1])) / float(max(K, 1))
    else:
        for m, (labs, adj) in enumerate(motif_keys):
            c0, c1, c2 = labs
            A01 = W_all[:, :, adj[1]] * W_all_T[:, :, adj[3]]
            A12 = W_all[:, :, adj[5]] * W_all_T[:, :, adj[7]]
            A02 = W_all[:, :, adj[2]] * W_all_T[:, :, adj[6]]
            P01 = (g[:, c0:c0 + 1] * A01) * g[None, :, c1]
            P12 = A12 * g[None, :, c2]
            out[m] = float(((P01 @ P12) * A02).sum()) / float(max(K * K, 1))

    if normalize:
        out = np.sqrt(np.maximum(out, 0.0))
        nrm = float(np.linalg.norm(out))
        if nrm > 1e-12:
            out = out / nrm
    return out


def screen_dyadic_motifs(graphs, k, n_null=39, alpha=0.05, min_count=4,
                         local_edge_labels=(1,), strata_cuts=(16,),
                         label="label", edge_label="shell", swaps_per_node=3,
                         tol=None, seed=0):
    """Screen pooled dyadic graphs against within-graph ``permuted_labels`` spatial nulls.

    Returns the ``screen_motifs`` result dict augmented with ``selected_non_homotypic``
    and ``n_homotypic_filtered``.
    """
    from . import fastmotifs as _fm

    U = nx.DiGraph()
    offset = 0
    for gid, G in enumerate(graphs):
        node_map = {u: offset + idx for idx, u in enumerate(G.nodes())}
        for u, data in G.nodes(data=True):
            U.add_node(node_map[u], **{label: data[label], "_gid": gid})
        for u, v, data in G.edges(data=True):
            U.add_edge(node_map[u], node_map[v], **{edge_label: data[edge_label]})
        offset += len(node_map)

    def _count(H, mc):
        if _fm is not None:
            cnts, _ = _fm.count_fragments(H, k=k, label=label, edge_label=edge_label, min_count=mc)
            return cnts
        return _py_count_fragments(H, k=k, label=label, edge_label=edge_label, min_count=mc)

    obs = _count(U, min_count)
    st = StreamingNullStats(n_null, strata_cuts=strata_cuts)
    st.add_row(0, obs)
    stratum_fn = lambda u: U.nodes[u]["_gid"]
    for r in range(1, n_null + 1):
        H = permuted_labels(U, swaps_per_node=swaps_per_node, tol=tol,
                            seed=int(seed) + 100 * k + r, label=label, stratum=stratum_fn)
        st.add_row(r, _count(H, 1))
    stats = st.finalize()
    res = screen_motifs(obs, stats=stats, alpha=alpha, min_count=min_count,
                        include_shoulders=True, neighbourhood="autoseed")
    sel_het = filter_homotypic(res["selected"], local_edge_labels=local_edge_labels)
    res["selected_non_homotypic"] = sel_het
    res["n_homotypic_filtered"] = len(res["selected"]) - len(sel_het)
    return res
