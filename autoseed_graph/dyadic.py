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


def _normalize_frames(frames, K, dim):
    """Convert 2D scalar angles (K,) or d-D vectors (K, d) to unit vectors (K, d)."""
    arr = np.asarray(frames, dtype=np.float64)
    if arr.ndim == 1:
        if len(arr) != K:
            raise ValueError(f"frames length {len(arr)} != K={K}")
        if dim != 2:
            raise ValueError("1D angle array frames requires 2D coordinates")
        return np.column_stack([np.cos(arr), np.sin(arr)])
    if arr.shape != (K, dim):
        raise ValueError(f"frames shape {arr.shape} != ({K}, {dim})")
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.where(nrm > 1e-12, arr / np.maximum(nrm, 1e-12), 0.0)


def _fiber_edge_label(shell_idx, f_u, f_v, angle_bins=3, axial=True):
    """SE(d)-invariant edge label combining purely geometric shell index and fiber angle."""
    dot = float(np.dot(f_u, f_v))
    if axial:
        ang = math.acos(min(1.0, max(0.0, abs(dot))))  # [0, pi/2]
        frac = ang / (0.5 * math.pi)
    else:
        ang = math.acos(min(1.0, max(-1.0, dot)))       # [0, pi]
        frac = ang / math.pi
    ab = min(angle_bins - 1, max(0, int(math.floor(frac * angle_bins))))
    return (int(shell_idx) - 1) * int(angle_bins) + ab + 1


def dyadic_shell_graph(coords, labels, shells=(1.0, 2.0, 4.0), r0=1.0, k_per_shell=2,
                       directed_time=False, band=0.5, label_attr="label", edge_label="shell",
                       frames=None, angle_bins=3, axial=True):
    """Build a geometric dyadic multi-hop directed graph from node coordinates.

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
    frames : array-like of shape (K,) or (K, d), optional
        Optional local node orientation frames (2D angles in radians or d-D vectors).
        Stored as node fiber ``_frame`` so ``permute_fibers`` / ``screen_dyadic_motifs``
        permute ``(label, frame)`` jointly and recompute SE(d)-invariant edge angles,
        preserving exact null exchangeability without losing angular geometry.
    angle_bins : int
        Number of relative-angle bins per shell when ``frames`` is provided.
    axial : bool
        If True, treat frames modulo 180 degrees (undirected bars/ridges); else full 360 deg.
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    K, dim = pts.shape
    if len(labels) != K:
        raise ValueError(f"coords length {K} != labels length {len(labels)}")
    if r0 <= 0.0:
        raise ValueError("r0 must be positive")
    f_unit = _normalize_frames(frames, K, dim) if frames is not None else None

    G = nx.DiGraph()
    if f_unit is not None:
        G.graph["_angle_bins"] = int(angle_bins)
        G.graph["_axial"] = bool(axial)
    for i in range(K):
        attrs = {label_attr: int(labels[i])}
        if f_unit is not None:
            attrs["_frame"] = f_unit[i]
        G.add_node(i, **attrs)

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
                ji = int(j)
                if f_unit is not None:
                    el = _fiber_edge_label(s_idx, f_unit[i], f_unit[ji],
                                           angle_bins=angle_bins, axial=axial)
                    G.add_edge(i, ji, **{edge_label: el, "_shell": int(s_idx)})
                else:
                    G.add_edge(i, ji, **{edge_label: int(s_idx)})
    return G


def permute_fibers(G, seed=0, label="label", edge_label="shell",
                   angle_bins=None, axial=None, stratum=None):
    """Exact SE(d) fiber-permutation null: keeps base manifold geometry (topology and
    ``_shell``) fixed while uniformly permuting each node's fiber ``(label, _frame)``
    within each stratum and recomputing relative-angle edge labels.

    Unlike naive ``permuted_labels`` with frozen angular edge labels (which leaks content
    into the fixed edges and destroys null exchangeability), permuting ``(label, _frame)``
    jointly yields exact null exchangeability AND full SE(d) angular shape sensitivity.
    """
    rng = np.random.default_rng(int(seed))
    ab = int(angle_bins if angle_bins is not None else G.graph.get("_angle_bins", 3))
    ax = bool(axial if axial is not None else G.graph.get("_axial", True))

    groups = {}
    for u in G.nodes():
        key = stratum(u) if stratum is not None else 0
        groups.setdefault(key, []).append(u)

    new_lab = {}
    new_frm = {}
    for nodes in groups.values():
        perm = rng.permutation(len(nodes))
        for dst_u, src_idx in zip(nodes, perm):
            src_u = nodes[int(src_idx)]
            new_lab[dst_u] = G.nodes[src_u][label]
            new_frm[dst_u] = G.nodes[src_u]["_frame"]

    H = nx.DiGraph()
    H.graph["_angle_bins"] = ab
    H.graph["_axial"] = ax
    for u, data in G.nodes(data=True):
        d_out = dict(data)
        d_out[label] = new_lab[u]
        d_out["_frame"] = new_frm[u]
        H.add_node(u, **d_out)
    for u, v, data in G.edges(data=True):
        d_out = dict(data)
        s_idx = int(data.get("_shell", data[edge_label]))
        d_out[edge_label] = _fiber_edge_label(s_idx, new_frm[u], new_frm[v],
                                              angle_bins=ab, axial=ax)
        d_out["_shell"] = s_idx
        H.add_edge(u, v, **d_out)
    return H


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


def soft_graph_pwm_scores(gamma, W_edges, motif_keys, k, normalize=True, mode="pwm"):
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
    mode : ``"pwm"`` (default) or ``"kmer"`` / ``"exact"``
        Default ``"pwm"`` evaluates the full soft/fuzzy Graph-PWM contraction over ``gamma``
        and ``W_edges``. Setting ``mode="kmer"`` (or ``"exact"``) explicitly reverts to hard
        discrete one-hot node/edge subgraph counts (the exact k-mer/subgraph limit).
    """
    if k not in (2, 3):
        raise ValueError("soft_graph_pwm_scores supports k=2 or k=3")
    if mode not in ("pwm", "kmer", "exact"):
        raise ValueError(f"mode must be 'pwm', 'kmer', or 'exact', got {mode!r}")
    g = np.asarray(gamma, dtype=np.float64)
    W = np.asarray(W_edges, dtype=np.float64)
    K, V = g.shape
    M = len(motif_keys)
    if M == 0:
        return np.zeros(0, dtype=np.float64)
    if W.shape[:2] != (K, K):
        raise ValueError(f"W_edges shape {W.shape} incompatible with K={K}")
    if mode in ("kmer", "exact"):
        g_hard = np.zeros_like(g)
        g_hard[np.arange(K), np.argmax(g, axis=1)] = 1.0
        g = g_hard
        W = (W >= 0.5).astype(np.float64)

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
                         local_edge_labels=None, strata_cuts=(16,),
                         label="label", edge_label="shell", swaps_per_node=3,
                         tol=None, seed=0):
    """Screen pooled dyadic graphs against exact within-graph spatial nulls.

    If graphs carry node orientation fibers ``_frame`` (created via
    ``dyadic_shell_graph(..., frames=...)``), null replicates use ``permute_fibers``
    (permuting ``(label, _frame)`` jointly and recomputing SE(d)-invariant edge angles);
    otherwise they use ``permuted_labels``.

    Returns the ``screen_motifs`` result dict augmented with ``selected_non_homotypic``
    and ``n_homotypic_filtered``.
    """
    from . import fastmotifs as _fm

    has_frames = bool(graphs) and all(
        "_frame" in data for G in graphs for _, data in G.nodes(data=True)
    )
    angle_bins = int(graphs[0].graph.get("_angle_bins", 3)) if has_frames else 1
    axial = bool(graphs[0].graph.get("_axial", True)) if has_frames else True
    if local_edge_labels is None:
        local_edge_labels = tuple(range(1, angle_bins + 1)) if has_frames else (1,)

    U = nx.DiGraph()
    if has_frames:
        U.graph["_angle_bins"] = angle_bins
        U.graph["_axial"] = axial
    offset = 0
    for gid, G in enumerate(graphs):
        node_map = {u: offset + idx for idx, u in enumerate(G.nodes())}
        for u, data in G.nodes(data=True):
            attrs = {label: data[label], "_gid": gid}
            if has_frames:
                attrs["_frame"] = data["_frame"]
            U.add_node(node_map[u], **attrs)
        for u, v, data in G.edges(data=True):
            eattrs = {edge_label: data[edge_label]}
            if has_frames:
                eattrs["_shell"] = int(data.get("_shell", 1))
            U.add_edge(node_map[u], node_map[v], **eattrs)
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
        r_seed = int(seed) + 100 * k + r
        if has_frames:
            H = permute_fibers(U, seed=r_seed, label=label, edge_label=edge_label,
                               angle_bins=angle_bins, axial=axial, stratum=stratum_fn)
        else:
            H = permuted_labels(U, swaps_per_node=swaps_per_node, tol=tol,
                                seed=r_seed, label=label, stratum=stratum_fn)
        st.add_row(r, _count(H, 1))
    stats = st.finalize()
    res = screen_motifs(obs, stats=stats, alpha=alpha, min_count=min_count,
                        include_shoulders=True, neighbourhood="autoseed")
    sel_het = filter_homotypic(res["selected"], local_edge_labels=local_edge_labels)
    res["selected_non_homotypic"] = sel_het
    res["n_homotypic_filtered"] = len(res["selected"]) - len(sel_het)
    res["null_mode"] = "permute_fibers" if has_frames else "permuted_labels"
    return res


def _graph_motif_feature_matrix(gammas, W_list, keys_by_k, mode="pwm", include_monomers=True):
    """Build per-graph feature matrix combining optional monomer posteriors and k=2,3 Graph-PWM scores."""
    N = len(gammas)
    blocks = []
    if include_monomers and N > 0:
        g_arr = [np.asarray(g, dtype=np.float64) for g in gammas]
        m_mean = np.vstack([g.mean(axis=0) for g in g_arr])
        m_max = np.vstack([g.max(axis=0) for g in g_arr])
        blocks.append(np.hstack([m_mean, m_max]))
    for k, keys in keys_by_k:
        if not keys:
            continue
        rows = [
            soft_graph_pwm_scores(g, W, keys, k=k, normalize=False, mode=mode)
            for g, W in zip(gammas, W_list)
        ]
        blocks.append(np.sqrt(np.maximum(np.vstack(rows), 0.0) + 1e-8))
    if not blocks:
        return np.zeros((N, 0), dtype=np.float64)
    return np.hstack(blocks)


def fit_graph_layer_cake(
    graphs_tr,
    gammas_tr,
    W_edges_tr,
    y_tr,
    *,
    gammas_va=None,
    W_edges_va=None,
    y_va=None,
    ks=(2, 3),
    task="binary",
    mode="pwm",
    include_monomers=True,
    max_motifs_per_k=48,
    n_null_graph=39,
    min_count=4,
    alpha=0.05,
    seed=0,
    layer_cake_kwargs=None,
):
    """Unified 4-stage Graph Autoseed + Layer-Cake bridge (`dyadic` -> `layer_cake`).

    Connects unsupervised graph/dyadic motif deconvolution (Stages 1-2: ``screen_dyadic_motifs``)
    and soft Graph-PWM scoring (Stage 3: ``soft_graph_pwm_scores``, ``mode='pwm'`` default with
    ``mode='kmer'``/``'exact'`` revert option) directly into supervised CMI Layer-Cake peeling,
    Joint Back-Solve, and hypersphere compression (Stage 4: ``layer_cake_fit_*``).
    """
    from .layer_cake import (
        layer_cake_fit_binary,
        layer_cake_fit_gaussian,
        layer_cake_fit_multiclass,
    )

    if task not in ("binary", "gaussian", "multiclass"):
        raise ValueError(f"task must be 'binary', 'gaussian', or 'multiclass', got {task!r}")
    if mode not in ("pwm", "kmer", "exact"):
        raise ValueError(f"mode must be 'pwm', 'kmer', or 'exact', got {mode!r}")

    keys_by_k = []
    discovery = {}
    for k in ks:
        if k not in (2, 3):
            raise ValueError(f"fit_graph_layer_cake supports k in (2, 3), got {k}")
        res_k = screen_dyadic_motifs(
            graphs_tr, k=k, n_null=n_null_graph, alpha=alpha, min_count=min_count, seed=seed,
        )
        het_sig = [r["key"] for r in res_k["selected_non_homotypic"]]
        extra_peaks = [
            r["key"] for r in sorted(res_k["peaks"], key=lambda z: -z["excess"])
            if r["excess"] > 0 and r["key"] not in set(het_sig)
        ]
        # Filter local homotypic repeats consistently with screen_dyadic_motifs
        has_frames = res_k["null_mode"] == "permute_fibers"
        ab = int(graphs_tr[0].graph.get("_angle_bins", 3)) if (has_frames and graphs_tr) else 1
        loc = tuple(range(1, ab + 1)) if has_frames else (1,)
        extra_peaks = filter_homotypic(extra_peaks, local_edge_labels=loc)
        pool = list(dict.fromkeys(het_sig + extra_peaks))[:int(max_motifs_per_k)]
        keys_by_k.append((k, pool))
        discovery[f"k={k}"] = dict(
            null_mode=res_k["null_mode"],
            n_raw_sig=len(res_k["selected"]),
            n_het_sig=len(het_sig),
            pool_size=len(pool),
        )

    F_tr_raw = _graph_motif_feature_matrix(
        gammas_tr, W_edges_tr, keys_by_k, mode=mode, include_monomers=include_monomers,
    )
    mu = np.mean(F_tr_raw, axis=0) if F_tr_raw.shape[1] > 0 else np.zeros(0, dtype=np.float64)
    sd = np.std(F_tr_raw, axis=0) if F_tr_raw.shape[1] > 0 else np.ones(0, dtype=np.float64)
    sd = np.where(sd > 1e-8, sd, 1.0)
    F_tr = (F_tr_raw - mu) / sd if F_tr_raw.shape[1] > 0 else F_tr_raw

    F_va = None
    if gammas_va is not None and W_edges_va is not None and y_va is not None:
        F_va_raw = _graph_motif_feature_matrix(
            gammas_va, W_edges_va, keys_by_k, mode=mode, include_monomers=include_monomers,
        )
        F_va = (F_va_raw - mu) / sd if F_va_raw.shape[1] > 0 else F_va_raw

    lc_kw = dict(seed=seed, alpha=alpha)
    if layer_cake_kwargs:
        lc_kw.update(layer_cake_kwargs)

    if task == "binary":
        fit_res = layer_cake_fit_binary(F_tr, y_tr, F_va=F_va, y_va=y_va, **lc_kw)
    elif task == "gaussian":
        fit_res = layer_cake_fit_gaussian(F_tr, y_tr, F_va=F_va, y_va=y_va, **lc_kw)
    else:
        fit_res = layer_cake_fit_multiclass(F_tr, y_tr, F_va=F_va, y_va=y_va, **lc_kw)

    return dict(
        task=task,
        mode=mode,
        include_monomers=bool(include_monomers),
        keys_by_k=keys_by_k,
        discovery=discovery,
        feat_mean=mu,
        feat_std=sd,
        layer_cake=fit_res,
    )


def predict_graph_layer_cake(model, gammas, W_edges, include_confounders=True):
    """Predict continuous target (gaussian) or log-odds (binary/multiclass) for new graphs."""
    F_raw = _graph_motif_feature_matrix(
        gammas, W_edges, model["keys_by_k"],
        mode=model["mode"], include_monomers=model["include_monomers"],
    )
    F = (F_raw - model["feat_mean"]) / model["feat_std"] if F_raw.shape[1] > 0 else F_raw
    lc = model["layer_cake"]
    if model["task"] == "gaussian":
        return lc["predict"](F, include_confounders=include_confounders)
    return lc["predict_logits"](F, include_confounders=include_confounders)
