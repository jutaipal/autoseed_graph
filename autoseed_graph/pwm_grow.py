"""Fuzzy Graph-PWM seed extension (grow_pwm) for discovering large (k = 7..25+)
asymmetric biological circuits beyond the exact-isomorphism k(k-1) fragmentation wall.

Generalises the DNA Autoseed / localmax-motif paradigm (exact core seed -> probabilistic
PWM with mismatch tolerance -> iterative local extension) to labelled directed graphs:

1. Anchors the physical instances I_k of an exact core motif M_k in G and freezes all
   internal edges of I_k when generating D degree-, cell-type-, hemisphere-, and
   reciprocal-dyad-preserving null graphs G_1..G_D (via randomized_reciprocal(..., frozen=...)).
   Conditional on M_k, G_0 and G_1..G_D are strictly exchangeable:
     - 1-edge dangling leaves on any anchored neuron have null == obs identically (zero excess),
     - Hub-degree confounding is controlled per physical neuron,
     - Exact empirical-null FWER p-values remain valid at any size k (even when global null
       counts of M_k are 10^-30).
2. Evaluates all candidate external-node attachments (label, out_mask, in_mask) with
   attachment degree >= min_att_deg (default 2) symmetrically across G_0 and G_1..G_D,
   optionally pooling fuzzy m-mismatch attachment signatures (and symmetric 1-bit consensus
   bridges where >= 2 noisy variants meet) when consensus degree >= fuzzy_min_deg (default 3)
   while always requiring >= 2 matched consensus edges.
3. Calibrates extension MNI support with StreamingNullStats stratified empirical-null
   max-statistics at FWER level alpha.
4. Optionally detects and collapses structural twins — both false/parallel twins (same label,
   identical edges to all i != j, no edge to j) and true/clique twins (same label, identical
   edges to all i != j, mutual edge w <-> j) — logging their exact multiplicity on role j so
   growth expands outward into genuinely new functional roles and brain areas.
5. Recomputes the full probabilistic Graph-PWM (per-edge empirical conservation P_ij across
   all k roles) at every step.
"""
from collections import defaultdict
import math
import numpy as np

from .shoulders import StreamingNullStats
from . import graph_motifs as _py

try:
    from . import fastmotifs as _fm
except Exception:
    _fm = None


def _popcount(x):
    return int(x).bit_count()


def _max_mismatches_for(deg0, fuzzy_mismatches, fuzzy_min_deg):
    """Allowed Hamming distance for a consensus signature of degree deg0."""
    if not fuzzy_mismatches or deg0 < fuzzy_min_deg:
        return 0
    if isinstance(fuzzy_mismatches, float) and 0.0 < fuzzy_mismatches < 1.0:
        return max(1, int(math.floor(fuzzy_mismatches * deg0)))
    return int(fuzzy_mismatches)


def _prep_full_adj(G, node_to_idx, n):
    """Full adjacency sets (out_s, in_s) for G on integer node indices 0..n-1."""
    out_s = [set() for _ in range(n)]
    in_s = [set() for _ in range(n)]
    for u, v in G.edges():
        if u != v and u in node_to_idx and v in node_to_idx:
            a, b = node_to_idx[u], node_to_idx[v]
            out_s[a].add(b)
            in_s[b].add(a)
    return out_s, in_s


def _prep_anchor_adj(H, anchor_mask, node_to_idx, n, same_node_order=True):
    """Fast adjacency dicts (out_d, in_d) populated ONLY for anchor nodes u where anchor_mask[u] is True."""
    out_d = defaultdict(set)
    in_d = defaultdict(set)
    if hasattr(H, "arrays"):
        src, dst, _ = H.arrays()
        if not same_node_order and hasattr(H, "nodes"):
            nmap = np.fromiter((node_to_idx[u] for u in H.nodes), dtype=np.int32, count=len(H.nodes))
            src = nmap[src]
            dst = nmap[dst]
        neq = (src != dst)
        ko = neq & anchor_mask[src]
        for a, b in zip(src[ko].tolist(), dst[ko].tolist()):
            out_d[a].add(b)
        ki = neq & anchor_mask[dst]
        for a, b in zip(src[ki].tolist(), dst[ki].tolist()):
            in_d[b].add(a)
    else:
        for u, v in H.edges():
            if u != v and u in node_to_idx and v in node_to_idx:
                a, b = node_to_idx[u], node_to_idx[v]
                if anchor_mask[a]:
                    out_d[a].add(b)
                if anchor_mask[b]:
                    in_d[b].add(a)
    return out_d, in_d


def _seed_ordered_instances(G, seed_key, label, label_list, node_to_idx,
                            max_vertex_sets=1000, max_aut=24):
    """Return ordered role-aligned tuples [(u_0, ..., u_{k-1}), ...] matching canonical seed_key in G.
    Preserves up to max_aut automorphisms per distinct physical vertex set so symmetric seeds
    never lose signal to arbitrary orientation choices when extending asymmetrically."""
    import networkx as nx
    lab, flat = seed_key
    k = len(lab)
    M = nx.DiGraph()
    for i, lc in enumerate(lab):
        M.add_node(i, _lab=label_list[lc])
    for i in range(k):
        for j in range(k):
            if flat[i * k + j]:
                M.add_edge(i, j)

    needed = {label_list[lc] for lc in lab}
    sub_nodes = [u for u in G.nodes if G.nodes[u][label] in needed]
    sub_set = set(sub_nodes)
    H = nx.DiGraph()
    for u in sub_nodes:
        H.add_node(u, _lab=G.nodes[u][label])
    for u, v in G.edges():
        if u != v and u in sub_set and v in sub_set:
            H.add_edge(u, v)

    gm = nx.algorithms.isomorphism.DiGraphMatcher(H, M, node_match=lambda a, b: a["_lab"] == b["_lab"])
    by_vset = defaultdict(list)
    for mp in gm.subgraph_isomorphisms_iter():
        fs = frozenset(mp.keys())
        if fs not in by_vset and len(by_vset) >= max_vertex_sets:
            continue
        lst = by_vset[fs]
        if len(lst) < max_aut:
            inv = {v: node_to_idx[u] for u, v in mp.items()}
            lst.append(tuple(inv[i] for i in range(k)))
    tuples = []
    for lst in by_vset.values():
        tuples.extend(lst)
    return tuples


def _instance_internal_edges(instances, out_s, idx_to_node):
    """Collect all directed edges present inside any instance tuple (to freeze during null rewiring)."""
    frozen = set()
    seen_sets = set()
    for tup in instances:
        fs = frozenset(tup)
        if fs in seen_sets:
            continue
        seen_sets.add(fs)
        for u in tup:
            ou = out_s[u]
            nu = idx_to_node[u]
            for v in tup:
                if u != v and v in ou:
                    frozen.add((nu, idx_to_node[v]))
    return frozen


def _count_attachment_candidates(instances, out_adj, in_adj, lab_codes, k,
                                 min_att_deg=2, fuzzy_mismatches=1, fuzzy_min_deg=3,
                                 min_edge_conservation=0.5):
    """Exact MNI support for all candidate external-node attachment signatures
    (w_lab, out_mask, in_mask) across anchor tuples ``instances`` in one graph.

    For each anchor tuple u = (u_0, ..., u_{k-1}) and external neighbour w not in u:
      - out_mask bit j is 1 iff u_j -> w
      - in_mask  bit j is 1 iff w -> u_j
    Exact signatures with att_deg >= min_att_deg are counted directly.
    If fuzzy_mismatches > 0, each candidate consensus signature with att_deg >= fuzzy_min_deg
    (including symmetric 1-bit consensus bridges where >= 2 observed noisy variants meet)
    aggregates all external nodes w within Hamming distance <= max_mm(deg0) that share >= 2
    matching consensus edges, subject to the symmetric majority-consensus invariant: every
    consensus edge bit in sig must be present in at least ``min_edge_conservation`` (default
    50%) of the matched (anchor, w) pairs. This prevents phantom 0%-support edges and
    suppresses deg=2 noise pooling symmetrically across G_0 and G_1..G_D.

    Returns (mni_dict, exact_hits) where mni_dict maps sig -> int MNI support.
    """
    use_any_fuzzy = bool(fuzzy_mismatches) and (fuzzy_mismatches > 0)
    raw_min_deg = max(2, min(2, int(min_att_deg))) if use_any_fuzzy else max(1, int(min_att_deg))
    exact_hits = defaultdict(list)

    for ai, tup in enumerate(instances):
        tset = set(tup)
        w_out = {}
        w_in = {}
        for j, u in enumerate(tup):
            bit = 1 << j
            ou = out_adj[u] if isinstance(out_adj, list) else out_adj.get(u, ())
            for w in ou:
                if w not in tset:
                    w_out[w] = w_out.get(w, 0) | bit
            iu = in_adj[u] if isinstance(in_adj, list) else in_adj.get(u, ())
            for w in iu:
                if w not in tset:
                    w_in[w] = w_in.get(w, 0) | bit
        for w in set(w_out.keys()) | set(w_in.keys()):
            om = w_out.get(w, 0)
            im = w_in.get(w, 0)
            if _popcount(om) + _popcount(im) >= raw_min_deg:
                exact_hits[(lab_codes[w], om, im)].append((ai, w))

    if not exact_hits:
        return {}, exact_hits

    cand_set = {s for s in exact_hits if (_popcount(s[1]) + _popcount(s[2])) >= min_att_deg}

    # Symmetric 1-bit consensus bridges: if >= 2 observed signatures of the same label
    # share a 1-bit superset of degree >= fuzzy_min_deg, evaluate that consensus too
    # (recovers consensus even if 0% of biological copies retain all attachment edges,
    # while the majority-consensus gate below rejects any phantom outlier edge).
    if use_any_fuzzy:
        bridge_hits = defaultdict(int)
        for wlab, om, im in exact_hits:
            deg = _popcount(om) + _popcount(im)
            if deg + 1 < fuzzy_min_deg or deg + 1 < min_att_deg:
                continue
            for j in range(k):
                bit = 1 << j
                if not (om & bit):
                    bridge_hits[(wlab, om | bit, im)] += 1
                if not (im & bit):
                    bridge_hits[(wlab, om, im | bit)] += 1
        for bsig, cnt in bridge_hits.items():
            if cnt >= 2:
                cand_set.add(bsig)

    if not cand_set:
        return {}, exact_hits

    by_lab = defaultdict(list)
    for sig, hits in exact_hits.items():
        by_lab[sig[0]].append((sig[1], sig[2], hits))

    mni = {}
    for sig in cand_set:
        wlab, om0, im0 = sig
        deg0 = _popcount(om0) + _popcount(im0)
        max_mm = _max_mismatches_for(deg0, fuzzy_mismatches, fuzzy_min_deg)
        role_sets = [set() for _ in range(k + 1)]
        if max_mm > 0:
            matched_groups = []
            tot_hits = 0
            for om, im, hits in by_lab.get(wlab, ()):
                dist = _popcount(om ^ om0) + _popcount(im ^ im0)
                if dist <= max_mm:
                    matched = _popcount(om & om0) + _popcount(im & im0)
                    if matched >= 2:
                        nh = len(hits)
                        tot_hits += nh
                        matched_groups.append((om, im, hits, nh))
            if tot_hits == 0:
                continue
            # Symmetric majority-consensus check: every consensus edge bit must appear in
            # >= min_edge_conservation of matched hits (prevents phantom edges in both G_0 and nulls)
            if min_edge_conservation > 0:
                req = min_edge_conservation * tot_hits
                ok_cons = True
                tmp_om = om0
                while tmp_om:
                    bit = tmp_om & -tmp_om
                    tmp_om ^= bit
                    if sum(nh for om, _, _, nh in matched_groups if om & bit) < req:
                        ok_cons = False
                        break
                if not ok_cons:
                    continue
                tmp_im = im0
                while tmp_im:
                    bit = tmp_im & -tmp_im
                    tmp_im ^= bit
                    if sum(nh for _, im, _, nh in matched_groups if im & bit) < req:
                        ok_cons = False
                        break
                if not ok_cons:
                    continue
            for _, _, hits, _ in matched_groups:
                for ai, w in hits:
                    tup = instances[ai]
                    for j in range(k):
                        role_sets[j].add(tup[j])
                    role_sets[k].add(w)
        else:
            for ai, w in exact_hits.get(sig, ()):
                tup = instances[ai]
                for j in range(k):
                    role_sets[j].add(tup[j])
                role_sets[k].add(w)
        sup = min(len(s) for s in role_sets)
        if sup > 0:
            mni[sig] = sup
    return mni, exact_hits


def _is_twin_of_role(sig, role_labels, consensus_adj, k):
    """Check if candidate (w_lab, out_mask, in_mask) is a structural twin of an existing role j:
      - 'parallel' (false twin): same label, no edge between w and j, identical consensus edges to all i != j.
      - 'clique' (true twin): same label, mutual edge w <-> j, identical consensus edges to all i != j.
    Returns (j, twin_kind) or None."""
    wlab, om, im = sig
    for j in range(k):
        if role_labels[j] != wlab:
            continue
        e_jw = bool(om & (1 << j))
        e_wj = bool(im & (1 << j))
        if e_jw != e_wj:
            continue
        twin_kind = "clique" if e_jw else "parallel"
        ok = True
        for i in range(k):
            if i == j:
                continue
            e_ij = bool(consensus_adj[i, j])
            e_ji = bool(consensus_adj[j, i])
            if bool(om & (1 << i)) != e_ij or bool(im & (1 << i)) != e_ji:
                ok = False
                break
        if ok:
            return j, twin_kind
    return None


def _extend_instances(instances, sig, exact_hits, k,
                      fuzzy_mismatches=1, fuzzy_min_deg=3,
                      max_branch=3, max_vertex_sets=1000, max_aut=24):
    """Advance anchor instances I_k -> I_{k+1} using the selected signature sig = (w_lab, om0, im0),
    keeping highest-overlap matches per anchor and bounding distinct vertex sets and automorphisms."""
    wlab, om0, im0 = sig
    deg0 = _popcount(om0) + _popcount(im0)
    max_mm = _max_mismatches_for(deg0, fuzzy_mismatches, fuzzy_min_deg)

    per_anchor = defaultdict(list)
    for (sl, om, im), hits in exact_hits.items():
        if sl != wlab:
            continue
        if max_mm > 0:
            dist = _popcount(om ^ om0) + _popcount(im ^ im0)
            if dist > max_mm:
                continue
            matched = _popcount(om & om0) + _popcount(im & im0)
            if matched < 2:
                continue
        else:
            if om != om0 or im != im0:
                continue
            dist = 0
            matched = deg0
        for ai, w in hits:
            per_anchor[ai].append((dist, -matched, w))

    by_vset = defaultdict(list)
    seen_tuples = set()
    # Order anchors by best match quality first so clean copies are never dropped by caps
    anchor_order = sorted(per_anchor.keys(), key=lambda ai: min(per_anchor[ai]))
    for ai in anchor_order:
        cands = sorted(per_anchor[ai])
        tup = instances[ai]
        added = 0
        for _, _, w in cands:
            nt = tup + (w,)
            if nt in seen_tuples:
                continue
            fs = frozenset(nt)
            if fs not in by_vset and len(by_vset) >= max_vertex_sets:
                continue
            if len(by_vset[fs]) >= max_aut:
                continue
            seen_tuples.add(nt)
            by_vset[fs].append(nt)
            added += 1
            if added >= max_branch:
                break

    new_tuples = []
    for lst in by_vset.values():
        new_tuples.extend(lst)
    return new_tuples


def _compute_pwm_matrix(instances, out_s, k):
    """Exact empirical edge-conservation probability matrix P[i, j] in [0, 1] across instances."""
    P = np.zeros((k, k), dtype=np.float64)
    if not instances:
        return P
    for tup in instances:
        for i in range(k):
            ou = out_s[tup[i]]
            for j in range(k):
                if i != j and tup[j] in ou:
                    P[i, j] += 1.0
    P /= float(len(instances))
    return P


def grow_pwm(
    G,
    seed_key,
    k_max=16,
    label="label",
    null_fn=None,
    group=None,
    n_null=99,
    min_count=4,
    alpha=0.05,
    min_att_deg=2,
    fuzzy_mismatches=1,
    fuzzy_min_deg=3,
    min_edge_conservation=0.5,
    collapse_twins=True,
    max_branch=3,
    max_vertex_sets=1000,
    max_aut=24,
    seed=42,
    on_step=None,
):
    """Discover large (k = 7..25+) fuzzy Graph-PWM circuits starting from an exact core seed_key.

    At every step k -> k + 1:
      1. Freezes the internal edges of the current motif's physical instances I_k in G and
         generates n_null exchangeable rewired null graphs preserving per-node degrees,
         group (e.g. cell-type + hemisphere / hemilineage), and reciprocal dyads.
      2. Counts exact / fuzzy MNI support for every candidate external-node attachment
         (w_lab, out_mask, in_mask) with attachment degree >= min_att_deg across G and all
         n_null null graphs symmetrically.
      3. Calibrates all candidates via StreamingNullStats stratified empirical-null
         max-statistics at FWER level alpha.
      4. If collapse_twins=True and a top significant candidate is a structural twin (parallel
         or clique) of an existing role j, records its observed vs. expected multiplicity on
         role j and selects the top non-twin significant extension so the circuit grows into
         genuinely new functional roles and brain areas.

    Parameters
    ----------
    G : nx.DiGraph
        Input labelled directed graph.
    seed_key : tuple[tuple[int, ...], tuple[int, ...]]
        Canonical key of an enriched exact core seed (using sorted label_list codes of G).
    k_max : int
        Maximum circuit size (number of distinct functional roles). No KMAX=16 limit.
    null_fn : callable or None
        Custom null generator ``null_fn(G, seed=..., frozen=...) -> graph``.
        Defaults to ``fastmotifs.randomized_reciprocal(G, group=group, frozen=frozen, seed=...)``
        (falling back to ``graph_motifs.randomized_reciprocal`` if C core is unavailable).
    group : callable or None
        Edge grouping function ``(u, v, edge_data) -> hashable`` passed to default null_fn.
    n_null : int
        Number of frozen-core null rewirings per extension step (default 99).
    min_count : int
        Minimum MNI support required to accept an extension.
    alpha : float
        FWER significance level per extension step.
    min_att_deg : int
        Minimum number of edges connecting an added node to the current k-node circuit (default 2).
    fuzzy_mismatches : int or float
        Allowed edge mismatches for fuzzy pooling when consensus degree >= fuzzy_min_deg.
        If int (default 1), fixed Hamming radius; if float in (0, 1), fractional tolerance
        floor(fuzzy_mismatches * deg0) (always >= 1 and requiring >= 2 matched edges).
    fuzzy_min_deg : int
        Minimum consensus attachment degree to enable fuzzy matching (default 3).
    min_edge_conservation : float
        Minimum fraction (in [0, 1], default 0.5) of matched instances that must contain each
        consensus edge bit, enforced symmetrically in both G_0 and null graphs.
    collapse_twins : bool
        If True, structural twins (parallel or clique) of an existing role are logged as
        role multiplicities rather than consuming a new role slot.

    Returns
    -------
    dict with keys: k0, k_final, role_labels, role_label_names, consensus_adj, pwm_edge_prob,
    twin_roles, steps, instances (as original node IDs), mni_final, n_neurons_final, label_list.
    """
    if int(min_att_deg) < 1:
        raise ValueError(f"min_att_deg must be >= 1, got {min_att_deg!r}")
    if int(n_null) < 1:
        raise ValueError(f"n_null must be >= 1, got {n_null!r}")
    if fuzzy_mismatches < 0:
        raise ValueError(f"fuzzy_mismatches must be >= 0, got {fuzzy_mismatches!r}")
    if not (0.0 <= float(min_edge_conservation) <= 1.0):
        raise ValueError(f"min_edge_conservation must be in [0, 1], got {min_edge_conservation!r}")

    nodes = list(G.nodes)
    n = len(nodes)
    node_to_idx = {u: i for i, u in enumerate(nodes)}
    idx_to_node = nodes
    label_list = sorted({G.nodes[u][label] for u in nodes}, key=str)
    code = {l: i for i, l in enumerate(label_list)}
    lab_codes = [code[G.nodes[u][label]] for u in nodes]

    k0 = len(seed_key[0])
    if k0 < 1 or len(seed_key[1]) != k0 * k0:
        raise ValueError("seed_key must be (label_codes_tuple, flat_k_by_k_adj_tuple)")
    if any(int(c) < 0 or int(c) >= len(label_list) for c in seed_key[0]):
        raise ValueError(f"seed_key contains label code outside 0..{len(label_list) - 1}")

    out_s0, in_s0 = _prep_full_adj(G, node_to_idx, n)
    instances = _seed_ordered_instances(
        G, seed_key, label, label_list, node_to_idx,
        max_vertex_sets=max_vertex_sets, max_aut=max_aut,
    )
    if not instances:
        return dict(k0=k0, k_final=0, steps=[], instances=[], role_labels=[],
                    role_label_names=[], consensus_adj=[], pwm_edge_prob=[],
                    twin_roles={}, mni_final=0, n_neurons_final=0, label_list=label_list)

    role_labels = list(seed_key[0])
    consensus_adj = np.array(seed_key[1], dtype=np.int8).reshape(k0, k0)
    twin_records = defaultdict(list)
    steps = []

    if null_fn is None:
        if _fm is not None:
            def null_fn(H, seed, frozen):
                return _fm.randomized_reciprocal(H, swaps_per_edge=10, seed=seed, group=group, frozen=frozen)
        else:
            def null_fn(H, seed, frozen):
                return _py.randomized_reciprocal(H, swaps_per_edge=10, seed=seed, group=group, frozen=frozen)

    k = k0
    while k < k_max:
        frozen = _instance_internal_edges(instances, out_s0, idx_to_node)
        anchor_mask = np.zeros(n, dtype=bool)
        for tup in instances:
            for u in tup:
                anchor_mask[u] = True

        obs_mni, exact_hits0 = _count_attachment_candidates(
            instances, out_s0, in_s0, lab_codes, k,
            min_att_deg=min_att_deg, fuzzy_mismatches=fuzzy_mismatches, fuzzy_min_deg=fuzzy_min_deg,
            min_edge_conservation=min_edge_conservation,
        )
        if not obs_mni:
            break

        # Stream exact exchangeable null counts across all candidates (symmetrically, no pre-filtering!)
        acc = StreamingNullStats(n_null)
        acc.add_row(0, obs_mni)
        same_order = None
        for r in range(1, n_null + 1):
            Hr = null_fn(G, seed=int(seed) + k * 10000 + r, frozen=frozen)
            if same_order is None:
                same_order = bool(hasattr(Hr, "nodes") and Hr.nodes == nodes)
            or_d, ir_d = _prep_anchor_adj(Hr, anchor_mask, node_to_idx, n, same_node_order=same_order)
            nmni, _ = _count_attachment_candidates(
                instances, or_d, ir_d, lab_codes, k,
                min_att_deg=min_att_deg, fuzzy_mismatches=fuzzy_mismatches, fuzzy_min_deg=fuzzy_min_deg,
                min_edge_conservation=min_edge_conservation,
            )
            acc.add_row(r, nmni)
        stats = acc.finalize()

        draws = stats["n_null"]
        strata = stats["strata"]
        maxima = stats["maxima"]
        k2i = stats["key_to_idx"]
        obs_arr = stats["obs"]
        tot_arr = stats["totals"]
        exc_arr = stats["excess_num"]
        grp_arr = stats["groups"]

        sig_cands = []
        for sig, ov in obs_mni.items():
            if ov < min_count:
                continue
            ik = k2i.get(sig)
            if ik is None:
                continue
            za = int(exc_arr[ik])
            if za <= 0:
                continue
            gk = int(grp_arr[ik])
            p_emp = min(1.0, strata * float(np.mean(maxima[gk] >= za))) if strata > 0 else 1.0
            if p_emp <= alpha:
                mu = float(tot_arr[ik] - obs_arr[ik]) / draws
                deg = _popcount(sig[1]) + _popcount(sig[2])
                sig_cands.append(dict(
                    sig=sig,
                    observed=int(ov),
                    expected=round(mu, 4),
                    excess=round(za / draws, 4),
                    p=round(p_emp, 5),
                    att_deg=deg,
                ))

        if not sig_cands:
            break
        sig_cands.sort(key=lambda x: (-x["excess"], -x["att_deg"], x["sig"]))

        chosen = None
        skipped_twins = []
        for cand in sig_cands:
            tw = _is_twin_of_role(cand["sig"], role_labels, consensus_adj, k) if collapse_twins else None
            if tw is not None:
                tw_j, tw_kind = tw
                skipped_twins.append((tw_j, tw_kind, cand))
                twin_records[tw_j].append(dict(
                    at_k=k,
                    kind=tw_kind,
                    observed=cand["observed"],
                    expected=cand["expected"],
                    p=cand["p"],
                ))
            elif chosen is None:
                chosen = cand

        if chosen is None:
            break

        sig_win = chosen["sig"]
        new_instances = _extend_instances(
            instances, sig_win, exact_hits0, k,
            fuzzy_mismatches=fuzzy_mismatches, fuzzy_min_deg=fuzzy_min_deg,
            max_branch=max_branch, max_vertex_sets=max_vertex_sets, max_aut=max_aut,
        )
        if not new_instances:
            break

        k_next = k + 1
        role_mni = min(len({tup[j] for tup in new_instances}) for j in range(k_next))
        if role_mni < min_count:
            break
        new_adj = np.zeros((k_next, k_next), dtype=np.int8)
        new_adj[:k, :k] = consensus_adj
        wlab, om, im = sig_win
        for j in range(k):
            if om & (1 << j):
                new_adj[j, k] = 1
            if im & (1 << j):
                new_adj[k, j] = 1
        role_labels.append(wlab)
        consensus_adj = new_adj
        instances = new_instances
        k = k_next

        pwm_p = _compute_pwm_matrix(instances, out_s0, k)
        cons_edges = [(i, j) for i in range(k) for j in range(k) if consensus_adj[i, j]]
        mean_cons_p = float(np.mean([pwm_p[i, j] for i, j in cons_edges])) if cons_edges else 1.0
        min_cons_p = float(np.min([pwm_p[i, j] for i, j in cons_edges])) if cons_edges else 1.0

        step_rec = dict(
            k=k,
            added_role=label_list[wlab],
            in_from_roles=[j for j in range(k - 1) if om & (1 << j)],
            out_to_roles=[j for j in range(k - 1) if im & (1 << j)],
            att_deg=chosen["att_deg"],
            observed_mni=chosen["observed"],
            expected_mni=chosen["expected"],
            excess=chosen["excess"],
            p=chosen["p"],
            n_sig_candidates=len(sig_cands),
            n_twins_collapsed=len(skipped_twins),
            n_instances=len(instances),
            final_role_mni=int(role_mni),
            mean_consensus_edge_prob=round(mean_cons_p, 3),
            min_consensus_edge_prob=round(min_cons_p, 3),
        )
        steps.append(step_rec)
        if on_step is not None:
            on_step(step_rec)

    pwm_final = _compute_pwm_matrix(instances, out_s0, k)
    role_mni_final = min(len({tup[j] for tup in instances}) for j in range(k)) if instances else 0
    all_nodes_used = {idx_to_node[u] for tup in instances for u in tup}
    return dict(
        k0=k0,
        k_final=k,
        role_labels=role_labels,
        role_label_names=[label_list[c] for c in role_labels],
        consensus_adj=consensus_adj.tolist(),
        pwm_edge_prob=np.round(pwm_final, 3).tolist(),
        twin_roles={int(j): v for j, v in twin_records.items()},
        steps=steps,
        instances=[tuple(idx_to_node[u] for u in tup) for tup in instances],
        mni_final=int(role_mni_final),
        n_neurons_final=len(all_nodes_used),
        label_list=label_list,
    )
