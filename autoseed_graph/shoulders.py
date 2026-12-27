"""Multiplicative parallel-slope shoulder detection and stratified empirical-null calibration.

Generalises the local-maximum motif rule to detect genuine rare motifs ("shoulders")
lying near abundant peaks without subtracting or freezing previously discovered features:

1. Exact integer background-corrected excess counts (never enrichment ratios) define
   local maxima at fixed fragment size k:
       Z_{r, k} = (D + 1) * H_{r, k} - T_k,   T_k = sum_{r=0}^D H_{r, k},
   so Z_{0, k} = D * (O_k - mean(N_k)).
2. Stratified empirical-null max-statistic calibration pools fragments by permutation-
   invariant total count T_k >= (D + 1) * c and computes M_{g, r} = max_{k in g} Z_{r, k},
   yielding finite-sample calibrated FWER p-values across both peaks and slope residuals
   without constructing the full motif-space graph and with no candidate-count cap.
3. Multiplicative parallel-slope skirt predictors evaluate non-peak positive-excess
   fragments along commuting local graph-edit squares (single edge edits, single
   node-label substitutions, and optionally shared-(k-1)-core edits across node swaps):
   - 2-edit uphill squares (d > max(b, c) > 0): predicts skirt b * c / d (exact for
     product-form fuzzy skirts and conservative on linear ramps).
   - 1-edit (and 1-node-swap) uphill peak flanks: groups orthogonal parallel steps by
     unique canonical flank d (Orbit-Stabilizer conservation), sums signed excess across
     split c-orbits, applies a leave-one-out min-ratio flank guard when >= 3 flanks exist,
     and predicts b * max(0, sum c) / (sum d).
   - Quasi-Poisson one-sided 2x2 G-test scaled by permutation-invariant leave-max-out
     empirical overdispersion phi_trim controls sampling variance of large predicted
     skirts under clustered or overlapping graph occurrences.
"""
from collections import defaultdict
from itertools import combinations, permutations, product
import math

import numpy as np

from .graph_motifs import WILD, _rank

_DEFAULT_STRATA_CUTS = (1, 4, 16, 64)


def excess_numerator(observed, null_sum, n_null):
    """Exact integer excess numerator Z_0 = D * O - sum(N) = D * (O - mean(N))."""
    return int(n_null) * int(observed) - int(null_sum)


def g_stat_2x2(a, b, c, d):
    """One-sided signed G-statistic (2 * LLR) for a * d > b * c in [[b, a], [d, c]]."""
    if a <= 0.0 or b <= 0.0 or d <= 0.0:
        return 0.0
    if a * d <= b * c:
        return 0.0
    tot = a + b + c + d
    r0, r1 = b + a, d + c
    c0, c1 = b + d, a + c
    g = 0.0
    for obs, exp in ((a, r0 * c1 / tot), (b, r0 * c0 / tot),
                     (c, r1 * c1 / tot), (d, r1 * c0 / tot)):
        if obs > 0.0 and exp > 0.0:
            g += 2.0 * obs * math.log(obs / exp)
    return g


def p_from_g(g):
    """One-sided chi2_1 p-value for a non-negative G-statistic."""
    return 0.5 * math.erfc(math.sqrt(max(0.0, g) * 0.5))


def _g_stat_pred(a, pred, var_pred):
    """One-sided 1-df Poisson likelihood-ratio G-statistic for a > pred when pred has
    delta-method variance var_pred (reduces to 1-sample Poisson deviance as var_pred -> 0)."""
    if a <= 0.0 or a <= pred:
        return 0.0
    if pred <= 0.0:
        return float("inf")
    if var_pred <= 1e-12 * pred * pred:
        return 2.0 * (a * math.log(a / pred) - (a - pred))
    k_eff = (pred * pred) / var_pred
    mu = pred * (a + k_eff) / (pred + k_eff)
    g = 0.0
    if a > 0.0 and mu > 0.0:
        g += 2.0 * a * math.log(a / mu)
    mu_ref = k_eff * (mu / pred)
    if k_eff > 0.0 and mu_ref > 0.0:
        g += 2.0 * k_eff * math.log(k_eff / mu_ref)
    return max(0.0, g)


def _weakly_connected_flat(flat, k):
    """Fast weak-connectivity test on a flat length-(k*k) adjacency sequence."""
    if k <= 1:
        return True
    seen = 1
    stack = [0]
    count = 1
    while stack:
        i = stack.pop()
        row = i * k
        for j in range(k):
            bit = 1 << j
            if not (seen & bit) and (flat[row + j] or flat[j * k + i]):
                seen |= bit
                count += 1
                if count == k:
                    return True
                stack.append(j)
    return count == k


def _colour_cells(labels, flat, k):
    """Isomorphism-invariant colour refinement cells of a k-node labelled digraph."""
    colors = _rank(labels)
    while True:
        sig = []
        for i in range(k):
            row = i * k
            out_s = tuple(sorted((flat[row + j], colors[j]) for j in range(k) if flat[row + j]))
            in_s = tuple(sorted((flat[j * k + i], colors[j]) for j in range(k) if flat[j * k + i]))
            sig.append((colors[i], out_s, in_s))
        new = _rank(sig)
        if len(set(new)) == len(set(colors)):
            break
        colors = new
    return [[i for i in range(k) if colors[i] == c] for c in sorted(set(colors))]


def _canonical_flat(labels, flat, k):
    """Exact canonical key (tuple_labels, tuple_flat_adj) matching graph_motifs.canonical."""
    cells = _colour_cells(labels, flat, k)
    best = None
    for parts in product(*(permutations(c) for c in cells)):
        p = [i for part in parts for i in part]
        clab = tuple(labels[i] for i in p)
        cflat = tuple(flat[i * k + j] for i in p for j in p)
        key = (clab, cflat)
        if best is None or key < best:
            best = key
    return best


def _canonical_orders_flat(labels, flat, k, limit=256):
    """Return (canonical_key, list_of_canonical_node_orders) for a k-node labelled digraph."""
    cells = _colour_cells(labels, flat, k)
    best = None
    orders = []
    for parts in product(*(permutations(c) for c in cells)):
        p = [i for part in parts for i in part]
        clab = tuple(labels[i] for i in p)
        cflat = tuple(flat[i * k + j] for i in p for j in p)
        key = (clab, cflat)
        if best is None or key < best:
            best = key
            orders = [p]
        elif key == best and len(orders) < limit:
            orders.append(p)
    return best, orders


def _make_canon_cache():
    """Return (canon_fn, cache_dict) using pruned C core for symmetric or large k <= KMAX."""
    try:
        from . import fastmotifs as _fm
    except Exception:
        _fm = None
    kmax = getattr(_fm, "KMAX", 0) if _fm is not None else 0
    cache = {}

    def canon(labels, flat, k):
        raw = (labels, flat)
        hit = cache.get(raw)
        if hit is not None:
            return hit
        if _fm is not None and 6 <= k <= kmax and all(0 <= x <= 65535 for x in labels):
            cells = _colour_cells(labels, flat, k)
            if k >= 9 or max(len(c) for c in cells) >= 4:
                res = _fm.canonical_c(labels, np.asarray(flat, dtype=np.int8).reshape(k, k))
                cache[raw] = res
                return res
        res = _canonical_flat(labels, flat, k)
        cache[raw] = res
        return res

    return canon, cache


def _apply_edits(labels, flat, k, edits, undirected, canon):
    """Apply one or more single-slot edits to (labels, flat) and return canonical key or None.

    Each edit is either:
      - ("e", u, v, new_val): set edge (u, v) (and (v, u) if undirected) to new_val
      - ("n", v, new_lab):    set node v's label to new_lab
    Returns None if any edge deletion disconnects the k-node fragment.
    """
    nlab = list(labels)
    nflat = list(flat)
    check_conn = False
    for ed in edits:
        if ed[0] == "e":
            _, u, v, val = ed
            if val == 0 and nflat[u * k + v] != 0:
                check_conn = True
            nflat[u * k + v] = val
            if undirected:
                nflat[v * k + u] = val
        else:
            _, v, val = ed
            nlab[v] = val
    if check_conn and not _weakly_connected_flat(nflat, k):
        return None
    return canon(tuple(nlab), tuple(nflat), k)


def _edge_slots(k, undirected):
    if undirected:
        return [(u, v) for u in range(k) for v in range(u + 1, k)]
    return [(u, v) for u in range(k) for v in range(k) if u != v]


def _all_single_edits(labels, flat, k, edge_vals, node_labels, undirected):
    """List of (slot_id, edit_tuple) for all elementary single-slot edits on (labels, flat)."""
    out = []
    for u, v in _edge_slots(k, undirected):
        cur = flat[u * k + v]
        slot = ("e", u, v)
        for val in edge_vals:
            if val != cur:
                out.append((slot, ("e", u, v, val)))
    if node_labels:
        for v in range(k):
            cur = labels[v]
            slot = ("n", v)
            for nl in node_labels:
                if nl != cur:
                    out.append((slot, ("n", v, nl)))
    return out


def edit_neighbours(key, edge_vals=(0, 1), node_labels=None, undirected=False, canon_fn=None):
    """Fixed-size 1-edit neighbours of canonical fragment key.

    Includes all single edge edits (edge_vals, preserving weak connectivity) and,
    if node_labels is provided, all single node-label substitutions.
    """
    labels, flat = key
    k = len(labels)
    canon = canon_fn or _make_canon_cache()[0]
    out = set()
    for _, ed in _all_single_edits(labels, flat, k, edge_vals, node_labels, undirected):
        q = _apply_edits(labels, flat, k, (ed,), undirected, canon)
        if q is not None and q != key:
            out.add(q)
    return out


def parallel_squares(key, edge_vals=(0, 1), node_labels=None, undirected=False, canon_fn=None):
    """Local commuting graph-edit squares anchored at canonical fragment key.

    Returns (sq2, flanks_by_b):
      - sq2: deduplicated list of (b, c, d) with b = key^i, c = key^j, d = key^{i,j}
        on distinct slots (allowing symmetry-equivalent b == c), requiring
        d not in {key, b, c} and key not in {b, c}.
      - flanks_by_b: dict b -> dict d -> set of distinct canonical c targets reachable
        via orthogonal edits j (Orbit-Stabilizer conservation: each unique canonical
        flank d is counted once while its split c-orbit sums).
    """
    labels, flat = key
    k = len(labels)
    canon = canon_fn or _make_canon_cache()[0]
    edits = _all_single_edits(labels, flat, k, edge_vals, node_labels, undirected)
    single = []
    for slot, ed in edits:
        b = _apply_edits(labels, flat, k, (ed,), undirected, canon)
        if b is not None and b != key:
            single.append((slot, ed, b))
    sq2_seen = set()
    sq2 = []
    flanks_by_b = {}
    for ii, (si, ei, b) in enumerate(single):
        for jj, (sj, ej, c) in enumerate(single):
            if si == sj:
                continue
            d = _apply_edits(labels, flat, k, (ei, ej), undirected, canon)
            if d is None or d == key or d == b or d == c:
                continue
            if jj > ii:
                sq_key = (b, c, d) if b <= c else (c, b, d)
                if sq_key not in sq2_seen:
                    sq2_seen.add(sq_key)
                    sq2.append(sq_key)
            if c != b:
                flanks_by_b.setdefault(b, {}).setdefault(d, set()).add(c)
    return sq2, flanks_by_b


class StreamingNullStats:
    """Memory-bounded streaming accumulator for exact integer excess and stratified
    empirical-null max-statistics.

    Call ``add_row(r, counts_dict)`` for row ``r = 0`` (observed) and ``r = 1..n_null``
    (each null graph, which may be discarded immediately afterwards), then ``finalize()``
    to obtain the exact same stats dict as ``empirical_null_stats``.
    """

    def __init__(self, n_null, strata_cuts=_DEFAULT_STRATA_CUTS):
        if int(n_null) < 1:
            raise ValueError("n_null must be >= 1")
        self.n_null = int(n_null)
        self.strata_cuts = tuple(int(c) for c in strata_cuts)
        self.key_to_idx = {}
        self.keys = []
        self._k_chunks = []
        self._v_chunks = []
        self._r_chunks = []

    def add_row(self, row_idx, counts):
        """Stream one count dict (row 0 = observed, 1..n_null = null draws) into compact NumPy chunks."""
        if not counts:
            return
        k2i = self.key_to_idx
        keys = self.keys
        rk = []
        rv = []
        for k, v in counts.items():
            vi = int(v)
            if vi <= 0:
                continue
            kid = k2i.get(k)
            if kid is None:
                kid = len(keys)
                k2i[k] = kid
                keys.append(k)
            rk.append(kid)
            rv.append(vi)
        if rk:
            self._k_chunks.append(np.asarray(rk, dtype=np.int64))
            self._v_chunks.append(np.asarray(rv, dtype=np.int64))
            self._r_chunks.append(np.full(len(rk), int(row_idx), dtype=np.int32))

    def finalize(self):
        """Compute exact totals, excess numerators, strata, maxima, sigma, and phi_trim."""
        draws = self.n_null
        n_rows = draws + 1
        n_bins = len(self.strata_cuts) + 1
        m = len(self.keys)
        if m == 0:
            return dict(
                keys=[],
                key_to_idx={},
                n_null=draws,
                obs=np.empty(0, dtype=np.int64),
                totals=np.empty(0, dtype=np.int64),
                excess_num=np.empty(0, dtype=np.int64),
                groups=np.empty(0, dtype=np.int8),
                strata=0,
                maxima=np.zeros((n_bins, n_rows), dtype=np.int64),
                sigma=np.empty(0, dtype=np.float64),
                phi_trim=np.empty(0, dtype=np.float64),
            )

        ak = np.concatenate(self._k_chunks)
        av = np.concatenate(self._v_chunks)
        ar = np.concatenate(self._r_chunks)
        self._k_chunks.clear()
        self._v_chunks.clear()
        self._r_chunks.clear()

        totals = np.zeros(m, dtype=np.int64)
        np.add.at(totals, ak, av)
        sum_sq = np.zeros(m, dtype=np.float64)
        np.add.at(sum_sq, ak, av.astype(np.float64) ** 2)
        max_v = np.zeros(m, dtype=np.int64)
        np.maximum.at(max_v, ak, av)

        obs = np.zeros(m, dtype=np.int64)
        obs_mask = ar == 0
        if obs_mask.any():
            obs[ak[obs_mask]] = av[obs_mask]
        excess_num = obs * n_rows - totals  # exact D * obs - sum(nulls)

        groups = np.zeros(m, dtype=np.int8)
        for cut in self.strata_cuts:
            groups += (totals >= cut * n_rows).astype(np.int8)
        strata = int(len(np.unique(groups)))

        ent_z = av * n_rows - totals[ak]
        maxima = np.zeros((n_bins, n_rows), dtype=np.int64)
        np.maximum.at(maxima, (groups[ak], ar), ent_z)

        # Exact pooled RMS of Z_{r, k} = (D + 1) * H_{r, k} - T_k across all D + 1 rows
        var_z = np.maximum(0.0, float(n_rows) * sum_sq - totals.astype(np.float64) ** 2)
        sigma = np.sqrt(var_z)

        # Permutation-invariant leave-max-out dispersion estimate over the remaining D rows
        t1 = (totals - max_v).astype(np.float64)
        sq1 = sum_sq - max_v.astype(np.float64) ** 2
        phi_trim = np.ones(m, dtype=np.float64)
        if draws > 1:
            pos = t1 > 0.0
            mu1 = t1[pos] / draws
            v1 = np.maximum(0.0, (sq1[pos] - (t1[pos] ** 2) / draws) / (draws - 1))
            phi_trim[pos] = np.maximum(1.0, v1 / mu1)

        return dict(
            keys=self.keys,
            key_to_idx=self.key_to_idx,
            n_null=draws,
            obs=obs,
            totals=totals,
            excess_num=excess_num,
            groups=groups,
            strata=strata,
            maxima=maxima,
            sigma=sigma,
            phi_trim=phi_trim,
        )


def empirical_null_stats(obs_counts, null_counts, strata_cuts=_DEFAULT_STRATA_CUTS):
    """Vectorised exact integer excess and stratified empirical-null max-statistics.

    Parameters
    ----------
    obs_counts : dict[key, int]
        Observed fragment counts (e.g. from count_fragments).
    null_counts : Sequence[dict[key, int]]
        Counts from D >= 1 exchangeable null graphs (counted with the same rules).
    strata_cuts : tuple[int, ...]
        Mean-count thresholds defining permutation-invariant pooled-total strata
        T_k >= (D + 1) * c.

    Returns
    -------
    dict with keys: keys, key_to_idx, n_null, obs, totals, excess_num, groups,
    strata, maxima, sigma, phi_trim.
    """
    null_list = list(null_counts)
    if len(null_list) < 1:
        raise ValueError("null_counts must contain at least 1 null count dict")
    acc = StreamingNullStats(len(null_list), strata_cuts=strata_cuts)
    acc.add_row(0, obs_counts)
    for r, cnt in enumerate(null_list, start=1):
        acc.add_row(r, cnt)
    return acc.finalize()


def fixed_size_peaks(scores, nb_map):
    """Positive local maxima of exact integer excess at fixed fragment size.

    Handles equal-excess plateaus cleanly: a connected equal-excess plateau with
    no strictly higher neighbour emits its canonical lexicographically smallest
    representative; strict isolated maxima are returned directly.
    Returns (peaks_set, plateau_members_set).
    """
    pos = {k: z for k, z in scores.items() if z > 0}
    remaining = set(pos)
    peaks = set()
    plateau_members = set()
    for root in sorted(pos):
        if root not in remaining:
            continue
        remaining.remove(root)
        comp = [root]
        todo = [root]
        higher = False
        while todo:
            u = todo.pop()
            for y in nb_map[u]:
                zy = pos.get(y, 0)
                if zy > pos[root]:
                    higher = True
                elif zy == pos[root] and y in remaining:
                    remaining.remove(y)
                    comp.append(y)
                    todo.append(y)
        if not higher:
            peaks.add(min(comp))
            if len(comp) > 1:
                plateau_members.update(comp)
    return peaks, plateau_members


def _sub_wild_key(labels, flat, k, v, canon):
    wl = list(labels)
    wl[v] = WILD
    return canon(tuple(wl), flat, k)


def _del_core_key(labels, flat, k, v, canon):
    """Canonical (k-1)-node core after deleting node v, or None if disconnected."""
    if k <= 1:
        return None
    rest = [u for u in range(k) if u != v]
    k1 = k - 1
    rflat = tuple(flat[i * k + j] for i in rest for j in rest)
    if not _weakly_connected_flat(rflat, k1):
        return None
    rlab = tuple(labels[u] for u in rest)
    return canon(rlab, rflat, k1)


def _swap_flanks_for_peak(key_a, key_b, edge_vals, sub_group_labels, undirected, canon,
                          pos_keys, node_edits, wild_code=WILD):
    """Core-commuting parallel flanks (d -> set(c)) for 1-node-swap uphill peak b of a.

    For every shared connected (k-1)-core C = b - v == a - w and core isomorphism aligning
    b - v to a - w, applies single-slot edits strictly inside the shared core C to obtain
    parallel pairs (b -> d, a -> c), grouped by unique canonical d (Orbit-Stabilizer).
    """
    lab_a, flat_a = key_a
    lab_b, flat_b = key_b
    k = len(lab_a)
    if k <= 2:
        return {}
    k1 = k - 1

    # Map canonical core -> list of (v, rest_nodes, rlab, rflat) in b and a
    cores_b = defaultdict(list)
    for v in range(k):
        rest = [u for u in range(k) if u != v]
        rflat = tuple(flat_b[i * k + j] for i in rest for j in rest)
        if not _weakly_connected_flat(rflat, k1):
            continue
        rlab = tuple(lab_b[u] for u in rest)
        ck = canon(rlab, rflat, k1)
        cores_b[ck].append((v, rest, rlab, rflat))

    if not cores_b:
        return {}

    core_edge_slots = _edge_slots(k1, undirected)
    d_map = {}
    for w in range(k):
        rest_a = [u for u in range(k) if u != w]
        rflat_a = tuple(flat_a[i * k + j] for i in rest_a for j in rest_a)
        if not _weakly_connected_flat(rflat_a, k1):
            continue
        rlab_a = tuple(lab_a[u] for u in rest_a)
        ck = canon(rlab_a, rflat_a, k1)
        if ck not in cores_b:
            continue
        _, orders_a = _canonical_orders_flat(rlab_a, rflat_a, k1)
        for v, rest_b, rlab_b, rflat_b in cores_b[ck]:
            _, orders_b = _canonical_orders_flat(rlab_b, rflat_b, k1, limit=1)
            pb = orders_b[0]
            ord_b = [rest_b[i] for i in pb] + [v]
            b_lab = tuple(lab_b[i] for i in ord_b)
            b_flat = tuple(flat_b[i * k + j] for i in ord_b for j in ord_b)

            # Deduplicate aligned a representations (automorphisms fixing w's attachment)
            aligned_a = []
            seen_a = set()
            for pa in orders_a:
                ord_a = [rest_a[i] for i in pa] + [w]
                a_lab = tuple(lab_a[i] for i in ord_a)
                a_flat = tuple(flat_a[i * k + j] for i in ord_a for j in ord_a)
                pair = (a_lab, a_flat)
                if pair not in seen_a:
                    seen_a.add(pair)
                    aligned_a.append(pair)

            # Enumerate core edits that map b_aligned -> d in pos_keys
            core_edits = []
            for u1, u2 in core_edge_slots:
                cur = b_flat[u1 * k + u2]
                for val in edge_vals:
                    if val == cur:
                        continue
                    ed = ("e", u1, u2, val)
                    d = _apply_edits(b_lab, b_flat, k, (ed,), undirected, canon)
                    if d is not None and d in pos_keys and d != key_b and d != key_a:
                        core_edits.append((ed, d))
            if node_edits:
                for u in range(k1):
                    cur = b_lab[u]
                    wl_b = list(b_lab)
                    wl_b[u] = wild_code
                    gk = canon(tuple(wl_b), b_flat, k)
                    for nl in sub_group_labels.get(gk, ()):
                        if nl == cur:
                            continue
                        ed = ("n", u, nl)
                        d = _apply_edits(b_lab, b_flat, k, (ed,), undirected, canon)
                        if d is not None and d in pos_keys and d != key_b and d != key_a:
                            core_edits.append((ed, d))

            for ed, d in core_edits:
                for a_lab, a_flat in aligned_a:
                    c = _apply_edits(a_lab, a_flat, k, (ed,), undirected, canon)
                    if c is not None and c != key_a and c != key_b and c != d:
                        d_map.setdefault(d, set()).add(c)
    return d_map


def graph_attachment_rates(G, label="label", edge_label=None, label_list=None):
    """Precompute O(V + E) per-label attachment statistics used as Empirical-Bayes
    structural priors in vertical shard screening when a parent's null count is small.

    Returns a dict with:
      - n_lab: {label_code: node_count}
      - q1_out: {(src_code, dst_code, eval): fraction of src_code nodes with >=1 outgoing edge}
      - q1_in: {(dst_code, src_code, eval): fraction of dst_code nodes with >=1 incoming edge}
      - p_edge: {(src_code, dst_code, eval): edge density |E| / (N_src * N_dst)}
    """
    base = G.G if hasattr(G, "to_networkx") and hasattr(G, "G") else G
    if label_list is None:
        label_list = sorted({base.nodes[u][label] for u in base.nodes}, key=str)
    code = {l: i for i, l in enumerate(label_list)}
    n_lab = defaultdict(int)
    node_code = {}
    for u in base.nodes:
        c = code[base.nodes[u][label]]
        node_code[u] = c
        n_lab[c] += 1
    out_has = defaultdict(set)
    in_has = defaultdict(set)
    e_cnt = defaultdict(int)
    H = G.to_networkx() if hasattr(G, "to_networkx") else G
    for u, v, data in H.edges(data=True):
        if u == v:
            continue
        lu = node_code[u]
        lv = node_code[v]
        ev = int(data[edge_label]) if edge_label else 1
        out_has[(lu, lv, ev)].add(u)
        in_has[(lv, lu, ev)].add(v)
        e_cnt[(lu, lv, ev)] += 1
    q1_out = {k: len(s) / n_lab[k[0]] for k, s in out_has.items() if n_lab[k[0]] > 0}
    q1_in = {k: len(s) / n_lab[k[0]] for k, s in in_has.items() if n_lab[k[0]] > 0}
    p_edge = {
        k: c / (n_lab[k[0]] * n_lab[k[1]])
        for k, c in e_cnt.items()
        if n_lab[k[0]] > 0 and n_lab[k[1]] > 0
    }
    return dict(n_lab=dict(n_lab), q1_out=q1_out, q1_in=q1_in, p_edge=p_edge)


def _q_struct_drop(lab, flat, k, drops, rates, undirected=False):
    """Structural configuration-model prior probability q_struct(P -> M) for extending
    an induced parent P = M \\ drops to M."""
    if not rates:
        return 0.25 ** len(drops)
    n_lab = rates["n_lab"]
    q1_out = rates["q1_out"]
    q1_in = rates["q1_in"]
    p_edge = rates["p_edge"]
    drop_set = set(drops)
    if len(drops) == 1:
        w = drops[0]
        lw = lab[w]
        inc = []
        for u in range(k):
            if u == w:
                continue
            eo = flat[u * k + w]
            ei = flat[w * k + u]
            if undirected:
                if eo != 0:
                    inc.append(("out", lab[u], eo))
            else:
                if eo != 0:
                    inc.append(("out", lab[u], eo))
                if ei != 0:
                    inc.append(("in", lab[u], ei))
        if len(inc) == 1:
            dr, lu, ev = inc[0]
            return float(q1_out.get((lu, lw, ev), 0.0) if dr == "out" else q1_in.get((lu, lw, ev), 0.0))
        lam = float(n_lab.get(lw, 1))
        for dr, lu, ev in inc:
            p = p_edge.get((lu, lw, ev), 0.0) if dr == "out" else p_edge.get((lw, lu, ev), 0.0)
            lam *= p
        return float(1.0 - math.exp(-max(0.0, lam)))
    # 2-node extension: product of expected-partner lambdas over added vertices & cross-edges
    lam = 1.0
    for w in drops:
        lam *= float(n_lab.get(lab[w], 1))
    for w in drops:
        lw = lab[w]
        for u in range(k):
            if u in drop_set:
                continue
            eo = flat[u * k + w]
            ei = flat[w * k + u]
            if undirected:
                if eo != 0:
                    lam *= p_edge.get((lab[u], lw, eo), 0.0)
            else:
                if eo != 0:
                    lam *= p_edge.get((lab[u], lw, eo), 0.0)
                if ei != 0:
                    lam *= p_edge.get((lw, lab[u], ei), 0.0)
    w1, w2 = drops[0], drops[1]
    eo = flat[w1 * k + w2]
    ei = flat[w2 * k + w1]
    if undirected:
        if eo != 0:
            lam *= p_edge.get((lab[w1], lab[w2], eo), 0.0)
    else:
        if eo != 0:
            lam *= p_edge.get((lab[w1], lab[w2], eo), 0.0)
        if ei != 0:
            lam *= p_edge.get((lab[w2], lab[w1], ei), 0.0)
    return float(1.0 - math.exp(-max(0.0, lam)))


def _vertical_shard_eval(key, obs_m, sn_m, phi_m, parent_levels, rates, prior, undirected, canon):
    """Evaluate parent-anchored vertical shard excess S_vert(M | P) against all connected
    induced selected parents P in parent_levels (preferring k - 1; falling back to k - 2
    when max_step=2 bridged an unenriched intermediate). Returns None if no selected parent
    is found, else a dict for the strictest parent P* = argmin_P Z_vert(M | P)."""
    lab, flat = key
    k = len(lab)
    c0 = float(max(0.0, prior))
    best = None
    for drop_n in (1, 2):
        pmap = parent_levels.get(k - drop_n)
        if not pmap:
            continue
        kk = k - drop_n
        if kk < 1:
            continue
        found_at_step = False
        for drops in combinations(range(k), drop_n):
            drop_set = set(drops)
            keep = [i for i in range(k) if i not in drop_set]
            pflat = tuple(flat[i * k + j] for i in keep for j in keep)
            if not _weakly_connected_flat(pflat, kk):
                continue
            plab = tuple(lab[i] for i in keep)
            pk = canon(plab, pflat, kk)
            pentry = pmap.get(pk)
            if pentry is None:
                continue
            found_at_step = True
            obs_p, sn_p = float(pentry[0]), float(pentry[1])
            qs = _q_struct_drop(lab, flat, k, drops, rates, undirected=undirected)
            denom = sn_p + c0
            f0 = min(1.0, (sn_m + c0 * qs) / denom) if denom > 0.0 else min(1.0, qs)
            sv = float(obs_m) - f0 * obs_p
            var = (
                max(1.0, float(phi_m)) * obs_p * f0 * (1.0 - f0)
                + (obs_p * obs_p * f0 * (1.0 - f0) / denom if denom > 0.0 else 0.0)
                + 1.0
            )
            zv = sv / math.sqrt(var)
            if best is None or zv < best["vertical_z"]:
                best = dict(
                    vertical_excess=sv,
                    vertical_z=zv,
                    vertical_p=0.5 * math.erfc(max(0.0, zv) / math.sqrt(2.0)) if zv > 0.0 else 1.0,
                    vertical_f0=f0,
                    vertical_parent=pk,
                )
        if found_at_step:
            break
    return best


def screen_motifs(
    obs_counts,
    null_counts=None,
    alpha=0.05,
    alpha_skirt=None,
    min_count=1,
    undirected=False,
    neighbourhood="autoseed",
    include_shoulders=True,
    strata_cuts=_DEFAULT_STRATA_CUTS,
    node_edits=None,
    eval_all_threshold=2000,
    prefilter_p=0.15,
    stats=None,
    parent_levels=None,
    attachment_rates=None,
    vertical_prior=5.0,
    alpha_vertical=None,
):
    """Calibrated fixed-size peak and multiplicative parallel-slope shoulder screen.

    Evaluates ALL observed positive-excess fragments (no candidate-count cap) using
    exact integer background-corrected excess counts and stratified empirical-null
    max-statistics.

    Parameters
    ----------
    obs_counts : dict[key, int]
        Observed counts at fixed fragment size k (from count_fragments or grow).
    null_counts : Sequence[dict[key, int]]
        Counts from D >= 1 exchangeable null graphs.
    alpha : float
        FWER significance level for stratified empirical-null p-values (default 0.05).
    alpha_skirt : float or None
        Bonferroni-adjusted quasi-Poisson 2x2 G-test significance level for skirt
        residuals (default: same as alpha).
    min_count : int
        Minimum observed count for a motif to be included in ``selected`` (stats and
        empirical-null maxima always use all counts to preserve exact exchangeability).
    undirected : bool
        If True, edge edits toggle undirected pairs (u, v) and (v, u) symmetrically.
    neighbourhood : {"edit", "autoseed"}
        "edit": 1-edit neighbourhood (single edge edit or single node-label substitution),
        exact generalisation of the edge-edit hypercube.
        "autoseed": union of 1-edit and 1-node-swap (Autoseed / Huddinge-1 neighbourhood),
        also suppressing dangling-node shadows sharing a (k-1)-core and testing core-
        commuting flanks across node swaps.
    include_shoulders : bool
        If True, evaluate non-peak positive-excess fragments with multiplicative
        parallel-slope models; if False, report calibrated peaks only.
    strata_cuts : tuple[int, ...]
        Pooled-total strata cuts (mean count thresholds).
    node_edits : bool or None
        Include single node-label substitutions as commuting edits. Default (None): True
        whenever more than one node label appears among positive-excess fragments.
    eval_all_threshold : int
        When the number of positive-excess fragments exceeds this threshold, candidates
        with raw excess p > max(prefilter_p, alpha) are skipped (exact for significance
        because residual <= excess).
    prefilter_p : float
        Raw p-value ceiling used only when len(pos_keys) > eval_all_threshold.

    Returns
    -------
    dict with keys: "peaks", "shoulders", "selected", "stats".
    """
    if neighbourhood not in ("edit", "autoseed"):
        raise ValueError('neighbourhood must be "edit" or "autoseed"')
    if alpha_skirt is None:
        alpha_skirt = alpha
    if alpha_vertical is None:
        alpha_vertical = alpha

    if stats is None:
        if null_counts is None:
            raise ValueError("provide either null_counts or precomputed stats")
        stats = empirical_null_stats(obs_counts, null_counts, strata_cuts=strata_cuts)
    draws = stats["n_null"]
    key_to_idx = stats["key_to_idx"]
    totals_arr = stats["totals"]
    obs_arr = stats["obs"]
    excess_arr = stats["excess_num"]
    groups_arr = stats["groups"]
    strata = stats["strata"]
    maxima = stats["maxima"]
    sigma_arr = stats["sigma"]
    phi_arr = stats["phi_trim"]

    def emp_p(stratum, score_num):
        if score_num <= 0.0 or strata == 0:
            return 1.0
        return min(1.0, strata * float(np.mean(maxima[stratum] >= score_num)))

    raw_scores = {}
    for k, v in obs_counts.items():
        if int(v) <= 0:
            continue
        i = key_to_idx.get(k)
        if i is not None:
            raw_scores[k] = int(excess_arr[i])

    raw_pos_keys = {k for k, z in raw_scores.items() if z > 0}
    if not raw_pos_keys:
        return dict(peaks=[], shoulders=[], selected=[], stats=stats)

    ks = {len(k[0]) for k in raw_pos_keys}
    if len(ks) != 1:
        raise ValueError(f"screen_motifs expects fragments of a single size k; got {sorted(ks)}")
    k_size = next(iter(ks))

    canon, canon_cache = _make_canon_cache()

    # Optional parent-anchored vertical shard screening (suppressing passive dangling-node
    # carry-over from smaller selected motifs, generalising motifscan's parent-anchored shard rule).
    vert_info = {}
    n_vert_tested = 0
    if parent_levels:
        scores = {}
        for key, raw_z in raw_scores.items():
            if raw_z <= 0:
                continue
            ik = key_to_idx[key]
            v = int(obs_arr[ik])
            tk = int(totals_arr[ik])
            sn_m = float(tk - v)
            vi = _vertical_shard_eval(
                key, v, sn_m, float(phi_arr[ik]), parent_levels,
                attachment_rates, vertical_prior, undirected, canon,
            )
            if vi is not None:
                vert_info[key] = vi
                if v >= min_count and emp_p(int(groups_arr[ik]), raw_z) <= alpha:
                    n_vert_tested += 1
                eff_z = min(float(raw_z), vi["vertical_excess"] * draws)
                if eff_z > 0.0:
                    scores[key] = eff_z
            else:
                scores[key] = float(raw_z)
        vert_cutoff = alpha_vertical / max(1, n_vert_tested)
    else:
        scores = raw_scores
        vert_cutoff = 1.0

    pos_keys = {k for k, z in scores.items() if z > 0}
    if not pos_keys:
        return dict(peaks=[], shoulders=[], selected=[], stats=stats)

    # Edge and node label alphabets observed in positive-excess fragments
    edge_vals = (0,) + tuple(sorted({int(e) for key in pos_keys for e in key[1] if e != 0}))
    obs_node_labels = sorted({int(l) for key in pos_keys for l in key[0]})
    if node_edits is None:
        node_edits = len(obs_node_labels) > 1

    e_slots = _edge_slots(k_size, undirected)

    try:
        from . import fastmotifs as _fm
    except Exception:
        _fm = None
    use_c_batch = (
        _fm is not None
        and k_size <= _fm.KMAX
        and len(pos_keys) >= 16
        and all(0 <= l < 65535 for l in obs_node_labels)
        and all(-128 <= e <= 127 for e in edge_vals)
    )
    wild_code = 65535 if use_c_batch else WILD

    def _wild_key(lab_t, flat_t, v_pos):
        wl = list(lab_t)
        wl[v_pos] = wild_code
        wlt = tuple(wl)
        if use_c_batch:
            hit = canon_cache.get((wlt, flat_t))
            if hit is not None:
                return hit
            res = _fm.canonical_c(wlt, np.asarray(flat_t, dtype=np.int8).reshape(k_size, k_size))
            canon_cache[(wlt, flat_t)] = res
            return res
        return canon(wlt, flat_t, k_size)

    pos_list = list(pos_keys)
    sub_groups = defaultdict(list)
    sub_group_labels = defaultdict(set)
    del_groups = defaultdict(list)
    sub_key_of = {}
    del_key_of = {}

    if use_c_batch and (node_edits or neighbourhood == "autoseed"):
        n_pos = len(pos_list)
        lab_arr = np.ascontiguousarray([k[0] for k in pos_list], np.uint16).reshape(n_pos * k_size)
        A_arr = np.ascontiguousarray([k[1] for k in pos_list], np.int8).reshape(n_pos * k_size * k_size)
        kl = 2 * k_size + k_size * k_size
        kl1 = 2 * (k_size - 1) + (k_size - 1) ** 2
        sub_out = np.zeros(n_pos * k_size * kl, np.uint8)
        del_out = np.zeros(n_pos * k_size * max(kl1, 1), np.uint8)
        ok_out = np.zeros(n_pos * k_size, np.uint8)
        _fm._L.neighbour_keys(n_pos, k_size, lab_arr, A_arr, sub_out, del_out, ok_out, 0)
        sub_out = sub_out.reshape(n_pos, k_size, kl)
        del_out = del_out.reshape(n_pos, k_size, max(kl1, 1))
        ok_out = ok_out.reshape(n_pos, k_size)
        dec_sub_cache = {}
        for j, key in enumerate(pos_list):
            lab_k = key[0]
            if node_edits:
                for v in range(k_size):
                    sb = sub_out[j, v].tobytes()
                    gk = dec_sub_cache.get(sb)
                    if gk is None:
                        gk = _fm._decode(sb, k_size)
                        dec_sub_cache[sb] = gk
                    sub_key_of[(key, v)] = gk
                    sub_groups[gk].append(key)
                    sub_group_labels[gk].add(lab_k[v])
            if neighbourhood == "autoseed":
                for v in range(k_size):
                    if ok_out[j, v]:
                        dk = del_out[j, v].tobytes()
                        del_key_of[(key, v)] = dk
                        del_groups[dk].append(key)
                    else:
                        del_key_of[(key, v)] = None
    else:
        if node_edits:
            for key in pos_list:
                lab, flat = key
                for v in range(k_size):
                    gk = _sub_wild_key(lab, flat, k_size, v, canon)
                    sub_key_of[(key, v)] = gk
                    sub_groups[gk].append(key)
                    sub_group_labels[gk].add(lab[v])
        if neighbourhood == "autoseed":
            for key in pos_list:
                lab, flat = key
                for v in range(k_size):
                    ck = _del_core_key(lab, flat, k_size, v, canon)
                    del_key_of[(key, v)] = ck
                    if ck is not None:
                        del_groups[ck].append(key)

    edit_nb_map = {key: set() for key in pos_list}
    if use_c_batch:
        raw_pairs = []
        seen_raw = set()
        raw_to_srcs = defaultdict(list)
        for key in pos_list:
            lab, flat = key
            for u, v in e_slots:
                cur = flat[u * k_size + v]
                for val in edge_vals:
                    if val == cur:
                        continue
                    nflat = list(flat)
                    nflat[u * k_size + v] = val
                    if undirected:
                        nflat[v * k_size + u] = val
                    if val == 0 and cur != 0 and not _weakly_connected_flat(nflat, k_size):
                        continue
                    raw = (lab, tuple(nflat))
                    raw_to_srcs[raw].append(key)
                    if raw not in seen_raw:
                        seen_raw.add(raw)
                        raw_pairs.append(raw)
        if raw_pairs:
            b_lab = np.asarray([p[0] for p in raw_pairs], dtype=np.uint16)
            b_A = np.asarray([p[1] for p in raw_pairs], dtype=np.int8)
            c_keys = _fm.canonical_many(b_lab, b_A)
            for raw, ck in zip(raw_pairs, c_keys):
                canon_cache[raw] = ck
                if ck in pos_keys:
                    for src in raw_to_srcs[raw]:
                        if ck != src:
                            edit_nb_map[src].add(ck)
    else:
        for key in pos_list:
            lab, flat = key
            enbs = edit_nb_map[key]
            for u, v in e_slots:
                cur = flat[u * k_size + v]
                for val in edge_vals:
                    if val == cur:
                        continue
                    q = _apply_edits(lab, flat, k_size, (("e", u, v, val),), undirected, canon)
                    if q is not None and q != key and q in pos_keys:
                        enbs.add(q)

    nb_map = {}
    for key in pos_list:
        enbs = edit_nb_map[key]
        if node_edits:
            for v in range(k_size):
                for q in sub_groups[sub_key_of[(key, v)]]:
                    if q != key:
                        enbs.add(q)
        if neighbourhood == "autoseed":
            anbs = set(enbs)
            for v in range(k_size):
                ck = del_key_of[(key, v)]
                if ck is not None:
                    for q in del_groups[ck]:
                        if q != key:
                            anbs.add(q)
            nb_map[key] = anbs
        else:
            nb_map[key] = enbs

    peak_keys, plateau_members = fixed_size_peaks(scores, nb_map)

    def z_of(k):
        if parent_levels:
            return float(scores.get(k, 0.0))
        i = key_to_idx.get(k)
        return float(excess_arr[i]) if i is not None else 0.0

    def sigma_of(k):
        i = key_to_idx.get(k)
        return float(sigma_arr[i]) if i is not None else 0.0

    def _attach_vertical(rec, key):
        vi = vert_info.get(key)
        if vi is not None:
            v_pass = (vi["vertical_excess"] > 0.0 and vi["vertical_p"] <= vert_cutoff)
            rec["vertical_excess"] = vi["vertical_excess"]
            rec["vertical_z"] = vi["vertical_z"]
            rec["vertical_p"] = vi["vertical_p"]
            rec["vertical_f0"] = vi["vertical_f0"]
            rec["vertical_parent"] = vi["vertical_parent"]
            rec["vertical_pass"] = v_pass
            return v_pass
        return True

    # Build calibrated peak records
    peak_records = []
    for key in sorted(peak_keys, key=lambda x: (-scores[x], x)):
        ik = key_to_idx[key]
        za = float(scores[key])
        raw_ea = float(excess_arr[ik]) / draws
        v = int(obs_arr[ik])
        tk = int(totals_arr[ik])
        mu = (tk - v) / draws
        ea = za / draws
        gk = int(groups_arr[ik])
        p_emp = emp_p(gk, za)
        rec = dict(
            key=key,
            kind="peak",
            observed=v,
            expected=mu,
            excess=raw_ea,
            predicted_skirt=0.0,
            residual=ea,
            p=p_emp,
            p_skirt=None,
            min_g_adj=None,
            skirt_pass=True,
            phi_trim=float(phi_arr[ik]),
            stratum=gk,
            model_type="peak",
            uphill_count=0,
        )
        v_pass = _attach_vertical(rec, key)
        rec["significant"] = (p_emp <= alpha and v >= min_count and v_pass)
        peak_records.append(rec)

    shoulder_records = []
    if include_shoulders:
        eval_all = len(pos_keys) <= eval_all_threshold
        raw_cut = max(prefilter_p, alpha)
        flank_p_cut = max(0.05, 1.0 / (draws + 1))
        raw_records = []

        # Cached Orbit-Stabilizer 2-edit skirt maps keyed by genuine uphill source d:
        # d_2edit_cache[d] = {a: (pred, var_pred, n_terms, single_pair_or_None)}
        d_2edit_cache = {}

        def _is_genuine_flank_or_source(k_cand):
            ic = key_to_idx.get(k_cand)
            if ic is None:
                return False
            zc = z_of(k_cand)
            return (zc > 0.0
                    and zc > 4.0 * float(sigma_arr[ic])
                    and float(np.mean(maxima[int(groups_arr[ic])] >= zc)) <= flank_p_cut)

        def _get_2edit_from_d(d_key):
            cached = d_2edit_cache.get(d_key)
            if cached is not None:
                return cached
            d_lab, d_flat = d_key
            zd = z_of(d_key)
            ed_v = zd / draws
            # Count exact Orbit-Stabilizer multiplicity m(d -> x) over ALL valid single-slot edits on d
            mult = defaultdict(int)
            pos_d_edits = []
            for u, v in e_slots:
                cur = d_flat[u * k_size + v]
                slot = ("e", u, v)
                for val in edge_vals:
                    if val == cur:
                        continue
                    ed = ("e", u, v, val)
                    x = _apply_edits(d_lab, d_flat, k_size, (ed,), undirected, canon)
                    if x is not None and x != d_key:
                        mult[x] += 1
                        if x in pos_keys and z_of(x) < zd:
                            pos_d_edits.append((slot, ed, x))
            if node_edits:
                for v in range(k_size):
                    cur = d_lab[v]
                    slot = ("n", v)
                    gk_d = _wild_key(d_lab, d_flat, v)
                    for nl in sub_group_labels.get(gk_d, ()):
                        if nl == cur:
                            continue
                        ed = ("n", v, nl)
                        x = _apply_edits(d_lab, d_flat, k_size, (ed,), undirected, canon)
                        if x is not None and x != d_key:
                            mult[x] += 1
                            if x in pos_keys and z_of(x) < zd:
                                pos_d_edits.append((slot, ed, x))
            # Accumulate exact unordered slot-pair contributions to every 2-edit target a in pos_keys
            # Deduplicate unordered slot pairs {si, sj} (for same slot pair, different values can't co-occur)
            by_a = defaultdict(list)
            for ii, (si, ei, b) in enumerate(pos_d_edits):
                for jj in range(ii + 1, len(pos_d_edits)):
                    sj, ej, c = pos_d_edits[jj]
                    if si == sj:
                        continue
                    a_tgt = _apply_edits(d_lab, d_flat, k_size, (ei, ej), undirected, canon)
                    if a_tgt is None or a_tgt == d_key or a_tgt == b or a_tgt == c or a_tgt not in pos_keys:
                        continue
                    by_a[a_tgt].append((b, c))
            out_d = {}
            for a_tgt, pairs in by_a.items():
                pred = 0.0
                grad = defaultdict(float)
                for b, c in pairs:
                    eb = z_of(b) / draws
                    ec = z_of(c) / draws
                    w = 1.0 / (mult[b] * mult[c] * ed_v)
                    pred += w * eb * ec
                    if b == c:
                        grad[b] += 2.0 * w * eb
                    else:
                        grad[b] += w * ec
                        grad[c] += w * eb
                var_pred = (pred * pred) / ed_v
                for x, gx in grad.items():
                    var_pred += gx * gx * (z_of(x) / draws)
                single_exact = None
                if len(pairs) == 1:
                    b0, c0 = pairs[0]
                    if mult[b0] == 1 and mult[c0] == 1:
                        single_exact = (z_of(b0) / draws, z_of(c0) / draws, ed_v)
                out_d[a_tgt] = (pred, var_pred, len(pairs), single_exact)
            d_2edit_cache[d_key] = out_d
            return out_d

        for key in sorted(pos_keys, key=lambda x: (-scores[x], x)):
            if key in peak_keys or key in plateau_members:
                continue
            za = scores[key]
            uphill_all = [q for q in nb_map[key] if scores.get(q, 0) >= za]
            if not uphill_all:
                continue
            if any(scores.get(q, 0) == za for q in uphill_all):
                continue
            # Parallel-slope shoulders are defined along commuting edit directions
            # (1-edit uphill neighbours OR 2-edit uphill squares with zd > za, such as
            # a planted 2-edit motif rising above 1-edit skirts while beaten by a peak
            # via node-swap). Fragments beaten *only* by a multi-edit node-swap with no
            # 1-edit uphill neighbour and no 2-edit uphill square remain suppressed.
            uphill_edit = [q for q in edit_nb_map[key] if scores.get(q, 0) > za]
            ik = key_to_idx[key]
            gk = int(groups_arr[ik])
            if not eval_all and emp_p(gk, za) > raw_cut:
                continue

            lab, flat = key
            ea = za / draws
            ph = float(phi_arr[ik])
            max_pred = 0.0
            min_g_adj = float("inf")
            has_model = False
            model_type = "none"

            # Collect active single-slot edits landing in pos_keys (exact for 2-edit squares
            # and for 1-edit uphill peaks, avoiding O(L^2) work when node labels are many)
            active_edits = []
            for u, v in e_slots:
                cur = flat[u * k_size + v]
                slot = ("e", u, v)
                for val in edge_vals:
                    if val == cur:
                        continue
                    ed = ("e", u, v, val)
                    b = _apply_edits(lab, flat, k_size, (ed,), undirected, canon)
                    if b is not None and b != key and b in pos_keys:
                        active_edits.append((slot, ed, b))
            if node_edits:
                for v in range(k_size):
                    cur = lab[v]
                    slot = ("n", v)
                    gk_sub = sub_key_of[(key, v)]
                    for nl in sub_group_labels.get(gk_sub, ()):
                        if nl == cur:
                            continue
                        ed = ("n", v, nl)
                        b = _apply_edits(lab, flat, k_size, (ed,), undirected, canon)
                        if b is not None and b != key and b in pos_keys:
                            active_edits.append((slot, ed, b))

            # 1) 2-edit uphill squares with Orbit-Stabilizer conservation:
            # Find distinct genuine uphill sources d (d > max(b, c) > 0, d significant)
            uphill_d_sources = set()
            for ii, (si, ei, b) in enumerate(active_edits):
                zb = z_of(b)
                if zb <= 0.0:
                    continue
                for jj in range(ii + 1, len(active_edits)):
                    sj, ej, c = active_edits[jj]
                    if si == sj:
                        continue
                    zc = z_of(c)
                    if zc <= 0.0:
                        continue
                    d = _apply_edits(lab, flat, k_size, (ei, ej), undirected, canon)
                    if d is None or d == key or d == b or d == c or d not in pos_keys:
                        continue
                    zd = z_of(d)
                    if zd > zb and zd > zc and _is_genuine_flank_or_source(d):
                        uphill_d_sources.add(d)

            if not uphill_edit and not any(z_of(d) > za for d in uphill_d_sources):
                continue

            for d in uphill_d_sources:
                info = _get_2edit_from_d(d).get(key)
                if info is None:
                    continue
                pred, var_pred, _, single_exact = info
                if pred > max_pred:
                    max_pred = pred
                    model_type = "2edit"
                if single_exact is not None:
                    g_raw = g_stat_2x2(ea, single_exact[0], single_exact[1], single_exact[2])
                else:
                    g_raw = _g_stat_pred(ea, pred, var_pred)
                g_adj = g_raw / ph
                if g_adj < min_g_adj:
                    min_g_adj = g_adj
                has_model = True

            # 2) 1-edit uphill peak flanks with Orbit-Stabilizer conservation + LOO guard
            uphill_edit_peaks = set()
            flanks_by_b = {}
            for si, ei, b in active_edits:
                if b not in peak_keys or scores.get(b, 0) <= za:
                    continue
                uphill_edit_peaks.add(b)
                # Build post-edit (lab_b, flat_b) in the aligned coordinate frame of key
                nlab_b = list(lab)
                nflat_b = list(flat)
                if ei[0] == "e":
                    _, u, v, val = ei
                    nflat_b[u * k_size + v] = val
                    if undirected:
                        nflat_b[v * k_size + u] = val
                else:
                    _, v, val = ei
                    nlab_b[v] = val
                nlab_b_t = tuple(nlab_b)
                nflat_b_t = tuple(nflat_b)

                # Orthogonal edge edits j (slot != si) mapping b -> d in pos_keys
                for u, v in e_slots:
                    sj = ("e", u, v)
                    if sj == si:
                        continue
                    cur = flat[u * k_size + v]
                    for val in edge_vals:
                        if val == cur:
                            continue
                        ej = ("e", u, v, val)
                        d = _apply_edits(nlab_b_t, nflat_b_t, k_size, (ej,), undirected, canon)
                        if d is None or d not in pos_keys or d == key or d == b:
                            continue
                        c = _apply_edits(lab, flat, k_size, (ej,), undirected, canon)
                        if c is None or c == key or c == b or c == d:
                            continue
                        flanks_by_b.setdefault(b, {}).setdefault(d, set()).add(c)

                # Orthogonal node-label edits j (slot != si) mapping b -> d in pos_keys
                if node_edits:
                    for v in range(k_size):
                        sj = ("n", v)
                        if sj == si:
                            continue
                        cur = lab[v]
                        gk_b = _wild_key(nlab_b_t, nflat_b_t, v)
                        for nl in sub_group_labels.get(gk_b, ()):
                            if nl == cur:
                                continue
                            ej = ("n", v, nl)
                            d = _apply_edits(nlab_b_t, nflat_b_t, k_size, (ej,), undirected, canon)
                            if d is None or d not in pos_keys or d == key or d == b:
                                continue
                            c = _apply_edits(lab, flat, k_size, (ej,), undirected, canon)
                            if c is None or c == key or c == b or c == d:
                                continue
                            flanks_by_b.setdefault(b, {}).setdefault(d, set()).add(c)

            def _eval_flank_map(b_peak, d_map, tag_pool, tag_loo):
                nonlocal max_pred, min_g_adj, has_model, model_type
                zb = z_of(b_peak)
                eb = zb / draws
                flank_list = []
                for d, c_set in d_map.items():
                    id_ = key_to_idx.get(d)
                    if id_ is None:
                        continue
                    zd = z_of(d)
                    if (zd > 0.0 and zd < zb and zd > 4.0 * float(sigma_arr[id_])
                            and float(np.mean(maxima[int(groups_arr[id_])] >= zd)) <= flank_p_cut):
                        ed_j = zd / draws
                        ec_j = sum(z_of(c) for c in c_set) / draws
                        flank_list.append((ed_j, ec_j, d))
                if not flank_list:
                    return
                sum_d = sum(x[0] for x in flank_list)
                sum_c = max(0.0, sum(x[1] for x in flank_list))
                pred = eb * (sum_c / sum_d)
                if pred > max_pred:
                    max_pred = pred
                    model_type = tag_pool
                g_adj = g_stat_2x2(ea, eb, sum_c, sum_d) / ph
                if g_adj < min_g_adj:
                    min_g_adj = g_adj
                has_model = True
                if len(flank_list) >= 3:
                    flank_sorted = sorted(flank_list, key=lambda x: x[1] / x[0])
                    trimmed = flank_sorted[1:]
                    td = sum(x[0] for x in trimmed)
                    tc = max(0.0, sum(x[1] for x in trimmed))
                    pred_t = eb * (tc / td)
                    if pred_t > max_pred:
                        max_pred = pred_t
                        model_type = tag_loo
                    g_adj_t = g_stat_2x2(ea, eb, tc, td) / ph
                    if g_adj_t < min_g_adj:
                        min_g_adj = g_adj_t

            for b_peak, d_map in flanks_by_b.items():
                _eval_flank_map(b_peak, d_map, "1edit_pool", "1edit_loo")

            # 3) For neighbourhood=="autoseed": core-commuting flanks for 1-node-swap uphill peaks
            if neighbourhood == "autoseed":
                for b_peak in uphill_all:
                    if b_peak not in peak_keys or b_peak in uphill_edit_peaks:
                        continue
                    d_map = _swap_flanks_for_peak(
                        key, b_peak, edge_vals, sub_group_labels, undirected, canon,
                        pos_keys, node_edits, wild_code=wild_code,
                    )
                    if d_map:
                        _eval_flank_map(b_peak, d_map, "swap_pool", "swap_loo")

            res = max(0.0, ea - max_pred)
            v = int(obs_arr[ik])
            tk = int(totals_arr[ik])
            mu = (tk - v) / draws
            raw_ea = float(excess_arr[ik]) / draws
            raw_records.append(dict(
                key=key,
                kind="shoulder",
                observed=v,
                expected=mu,
                excess=raw_ea,
                predicted_skirt=max_pred,
                residual=res,
                has_model=has_model,
                min_g_adj=min_g_adj if has_model else None,
                p_skirt=p_from_g(min_g_adj) if has_model else None,
                phi_trim=ph,
                stratum=gk,
                model_type=model_type,
                uphill_count=len(uphill_all),
            ))

        n_skirt_model = max(1, sum(1 for r in raw_records if r["has_model"]))
        g_cutoff = alpha_skirt / n_skirt_model
        for rec in raw_records:
            hm = rec.pop("has_model")
            skirt_pass = (not hm) or (rec["p_skirt"] <= g_cutoff)
            v_pass = _attach_vertical(rec, rec["key"])
            if rec["residual"] > 0.0 and skirt_pass:
                p_emp = emp_p(rec["stratum"], rec["residual"] * draws)
            else:
                p_emp = 1.0
            rec["skirt_pass"] = skirt_pass
            rec["p"] = p_emp
            rec["significant"] = (p_emp <= alpha and rec["observed"] >= min_count and skirt_pass and v_pass)
            shoulder_records.append(rec)

    selected = sorted(
        [r for r in peak_records if r["significant"]] + [r for r in shoulder_records if r["significant"]],
        key=lambda r: (-r["residual"], -r["excess"], r["key"]),
    )
    return dict(peaks=peak_records, shoulders=shoulder_records, selected=selected, stats=stats)


# ---------------------------------------------------------------- Graph-PWM (probabilistic motif model)

def _shannon_ic(probs):
    """Information content in bits: log2(K) - H(p) for a K-category distribution."""
    n = len(probs)
    if n <= 1:
        return 0.0
    h = 0.0
    for p in probs.values():
        if p > 0.0:
            h -= p * math.log2(p)
    return max(0.0, math.log2(n) - h)


def graph_pwm(
    key,
    excess_map,
    edge_vals=None,
    node_labels=None,
    undirected=False,
    exclude_keys=None,
    pseudo=0.0,
    label_list=None,
):
    """Build an AutoSeed-style probabilistic graph motif (Graph-PWM) from a seed and its
    1-edit neighbourhood, with exact Orbit-Stabilizer multiplicity correction.

    For each node slot v and each edge slot (u, v), estimates the multinomial probability
    of every node label / edge state from the positive excess counts of ``key`` and its
    1-edit neighbours, dividing each neighbour's excess by the number of equivalent edits
    on ``key`` that map to that canonical neighbour (exact for symmetric motifs).

    Any neighbour in ``exclude_keys`` (e.g. another peak or a detected rare shoulder) is
    excluded from the seed's degeneracy model so distinct adjacent motifs are not merged.

    Returns dict with keys: key, node_probs, edge_probs, obligatory_edges, node_ic,
    edge_ic, total_ic, base_excess, and (if label_list is given) labels.
    """
    labels, flat = key
    k = len(labels)
    excl = set(exclude_keys) if exclude_keys else set()
    excl.discard(key)

    if edge_vals is None:
        ev = {0} | {int(e) for e in flat if e != 0}
        for kk in excess_map:
            if len(kk[0]) == k:
                ev.update(int(e) for e in kk[1] if e != 0)
        edge_vals = tuple(sorted(ev))
    else:
        edge_vals = tuple(sorted({0} | {int(e) for e in edge_vals} | {int(e) for e in flat if e != 0}))

    if node_labels is None:
        nl_set = set(int(l) for l in labels)
        for kk in excess_map:
            if len(kk[0]) == k:
                nl_set.update(int(l) for l in kk[0])
        node_labels = tuple(sorted(nl_set))
    else:
        node_labels = tuple(sorted(set(int(l) for l in node_labels) | set(int(l) for l in labels)))

    canon = _make_canon_cache()[0]
    base_w = max(0.0, float(excess_map.get(key, 0.0)))

    # 1) Node-label 1-edit multiplicities & per-node distributions
    node_targets = {}
    node_mult = defaultdict(int)
    for v in range(k):
        cur = labels[v]
        for nl in node_labels:
            if nl == cur:
                continue
            q = _apply_edits(labels, flat, k, (("n", v, nl),), undirected, canon)
            if q is not None and q != key:
                node_targets[(v, nl)] = q
                node_mult[q] += 1

    node_probs = []
    node_ic = []
    for v in range(k):
        cur = labels[v]
        weights = {}
        for nl in node_labels:
            if nl == cur:
                weights[nl] = base_w + pseudo
            else:
                q = node_targets.get((v, nl))
                if q is None or q in excl:
                    weights[nl] = pseudo
                else:
                    weights[nl] = max(0.0, float(excess_map.get(q, 0.0))) / node_mult[q] + pseudo
        tot = sum(weights.values())
        if tot > 0.0:
            probs = {nl: w / tot for nl, w in weights.items()}
        else:
            probs = {nl: (1.0 if nl == cur else 0.0) for nl in node_labels}
        node_probs.append(probs)
        node_ic.append(_shannon_ic(probs))

    # 2) Edge-slot 1-edit multiplicities & per-edge distributions
    e_slots = _edge_slots(k, undirected)
    edge_targets = {}
    edge_mult = defaultdict(int)
    obligatory_edges = set()
    for u, v in e_slots:
        cur = flat[u * k + v]
        for ev in edge_vals:
            if ev == cur:
                continue
            q = _apply_edits(labels, flat, k, (("e", u, v, ev),), undirected, canon)
            if q is None:
                if ev == 0 and cur != 0:
                    obligatory_edges.add((u, v))
            elif q != key:
                edge_targets[(u, v, ev)] = q
                edge_mult[q] += 1

    edge_probs = {}
    edge_ic = {}
    for u, v in e_slots:
        cur = flat[u * k + v]
        weights = {}
        for ev in edge_vals:
            if ev == cur:
                weights[ev] = base_w + pseudo
            else:
                q = edge_targets.get((u, v, ev))
                if q is None or q in excl:
                    weights[ev] = 0.0 if (ev == 0 and (u, v) in obligatory_edges) else pseudo
                else:
                    weights[ev] = max(0.0, float(excess_map.get(q, 0.0))) / edge_mult[q] + pseudo
        tot = sum(weights.values())
        if tot > 0.0:
            probs = {ev: w / tot for ev, w in weights.items()}
        else:
            probs = {ev: (1.0 if ev == cur else 0.0) for ev in edge_vals}
        edge_probs[(u, v)] = probs
        edge_ic[(u, v)] = _shannon_ic(probs)

    out = dict(
        key=key,
        node_probs=node_probs,
        edge_probs=edge_probs,
        obligatory_edges=obligatory_edges,
        node_ic=node_ic,
        edge_ic=edge_ic,
        total_ic=float(sum(node_ic) + sum(edge_ic.values())),
        base_excess=base_w,
    )
    if label_list is not None:
        out["labels"] = [label_list[i] for i in labels]
    return out


def graph_pwms(screened, label_list=None, undirected=False, exclude_selected=True, pseudo=0.0):
    """Build Graph-PWMs for every selected motif (peaks and shoulders) in ``screen_motifs`` output.

    When ``exclude_selected=True`` (default), each motif's PWM excludes all other selected
    peaks and shoulders from its 1-edit neighbourhood so distinct rare shoulders remain
    separated from a dominant peak's fuzzy degeneracy model.
    """
    selected = screened.get("selected", [])
    if not selected:
        return []
    st = screened["stats"]
    draws = st["n_null"]
    excess_map = {k: float(st["excess_num"][i]) / draws
                  for i, k in enumerate(st["keys"]) if st["excess_num"][i] > 0}
    sel_keys = {r["key"] for r in selected}
    out = []
    for r in selected:
        excl = (sel_keys - {r["key"]}) if exclude_selected else None
        pwm = graph_pwm(
            r["key"], excess_map, undirected=undirected,
            exclude_keys=excl, pseudo=pseudo, label_list=label_list,
        )
        out.append(dict(
            kind=r["kind"],
            observed=r["observed"],
            expected=r["expected"],
            residual=r["residual"],
            p=r["p"],
            **pwm,
        ))
    return out


# ---------------------------------------------------------------- Seed-centred core extensions

def _added_edge_degree(ext_key, seed_key, undirected, canon):
    """Maximum number of edges linking an added node v (with ext_key - v == seed_key) to the core."""
    lab, flat = ext_key
    k1 = len(lab)
    k = k1 - 1
    best = 0
    for v in range(k1):
        rest = [u for u in range(k1) if u != v]
        rflat = tuple(flat[i * k1 + j] for i in rest for j in rest)
        if not _weakly_connected_flat(rflat, k):
            continue
        rlab = tuple(lab[u] for u in rest)
        if canon(rlab, rflat, k) == seed_key:
            if undirected:
                deg = sum(1 for u in rest if flat[v * k1 + u] != 0)
            else:
                deg = sum((1 if flat[v * k1 + u] != 0 else 0) + (1 if flat[u * k1 + v] != 0 else 0)
                          for u in rest)
            if deg > best:
                best = deg
    return best


def core_extensions(
    G,
    null_graphs,
    seed_key,
    label="label",
    edge_label=None,
    support="mni",
    min_count=1,
    min_added_degree=1,
    alpha=0.05,
    undirected=False,
    threads=0,
):
    """Seed-centred local (k+1)-node extension around a single discovered k-node seed.

    Strictly local: collects occurrences of ``seed_key`` in G and null_graphs, streams
    their (k+1)-node extensions into StreamingNullStats, and screens them in the fixed-core
    edit hypercube (neighbourhood="edit") with multiplicative parallel-slope shoulders.

    Annotates every extension with ``added_degree`` (number of edges connecting the newly
    added node to the seed core) and ``is_dangling_leaf`` (added_degree == 1). Setting
    ``min_added_degree=2`` restricts ``selected`` to closed/multi-edge extensions (excluding
    1-edge dangling-leaf shadows on small cores).
    """
    from . import graph_motifs as _py
    try:
        from . import fastmotifs as _fm
    except Exception:
        _fm = None

    k = len(seed_key[0])
    kt = k + 1
    n_null = len(null_graphs)
    if n_null < 1:
        raise ValueError("null_graphs must contain at least 1 null graph")

    label_list = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
    acc = StreamingNullStats(n_null)
    dec_obs = {}

    if _fm is not None and kt <= _fm.KMAX:
        gs = [_fm._Graph(H, label, edge_label, label_list) for H in [G] + list(null_graphs)]
        kl = 2 * k + k * k
        sk, ns = _fm._sorted_keys([_fm._key_bytes(seed_key)], kl)
        dec_cache = {}
        for r_idx, g in enumerate(gs):
            rows = _fm._rows(_fm._L.esu_collect(*g.args(), k, sk, ns, threads))
            raw = _fm._ext(_fm._L.extend_count, g, rows, k, sk, ns, None, 0, 1, threads, support)
            row_d = {}
            for b, c in raw.items():
                dk = dec_cache.get(b)
                if dk is None:
                    dk = _fm._decode(b, kt)
                    dec_cache[b] = dk
                row_d[dk] = c
            acc.add_row(r_idx, row_d)
            if r_idx == 0:
                dec_obs = row_d
            del rows, raw, row_d
    else:
        for r_idx, H in enumerate([G] + list(null_graphs)):
            d = _py._prep(H, label, edge_label, label_list)
            o_seed = _py._enumerate(d, k).get(seed_key, set())
            ext = _py._extend(d, {seed_key: o_seed}) if o_seed else {}
            row_d = _py._support(ext, d) if support == "mni" else {kk: len(s) for kk, s in ext.items()}
            acc.add_row(r_idx, row_d)
            if r_idx == 0:
                dec_obs = row_d

    stats = acc.finalize()
    scr = screen_motifs(
        dec_obs, alpha=alpha, min_count=min_count,
        undirected=undirected, neighbourhood="edit", stats=stats,
    )
    canon = _make_canon_cache()[0]
    deg_cache = {}
    for bucket in ("peaks", "shoulders", "selected"):
        for r in scr[bucket]:
            ek = r["key"]
            deg = deg_cache.get(ek)
            if deg is None:
                deg = _added_edge_degree(ek, seed_key, undirected, canon)
                deg_cache[ek] = deg
            r["added_degree"] = deg
            r["is_dangling_leaf"] = (deg == 1)
    if min_added_degree > 1:
        scr["selected"] = [r for r in scr["selected"] if r["added_degree"] >= min_added_degree]
    scr["seed_key"] = seed_key
    scr["label_list"] = label_list
    return scr


# ---------------------------------------------------------------- Instance-overlap motif families

def _induced_occurrences_vf2(G, key, label, edge_label, label_list, max_sets=5000):
    """Fast VF2 induced subgraph occurrence finder for a single labelled fragment key.
    Avoids O(|E|^k) full ESU enumeration when querying specific motifs at k >= 5."""
    import networkx as nx
    lab, flat = key
    k = len(lab)
    M = nx.DiGraph()
    for i, lc in enumerate(lab):
        M.add_node(i, _lab=label_list[lc])
    for i in range(k):
        for j in range(k):
            ev = flat[i * k + j]
            if ev != 0:
                M.add_edge(i, j, _e=ev)

    # Build lightweight induced-match view restricted to nodes whose label appears in key
    needed = {label_list[lc] for lc in lab}
    sub_nodes = [u for u in G.nodes if G.nodes[u][label] in needed]
    H = nx.DiGraph()
    for u in sub_nodes:
        H.add_node(u, _lab=G.nodes[u][label])
    sub_set = set(sub_nodes)
    for u, v, data in G.edges(data=True):
        if u != v and u in sub_set and v in sub_set:
            ev = int(data[edge_label]) if edge_label else 1
            H.add_edge(u, v, _e=ev)

    nm = lambda a, b: a["_lab"] == b["_lab"]
    em = (lambda a, b: a["_e"] == b["_e"]) if edge_label else None
    gm = nx.algorithms.isomorphism.DiGraphMatcher(H, M, node_match=nm, edge_match=em)
    sets = set()
    for mp in gm.subgraph_isomorphisms_iter():
        # Verify exact induced adjacency (subgraph_isomorphisms_iter already checks induced in nx!)
        fs = frozenset(mp.keys())
        if fs not in sets:
            sets.add(fs)
            if max_sets is not None and len(sets) >= max_sets:
                break
    return [tuple(s) for s in sets]


def motif_families(G, keys, label="label", edge_label=None, overlap_threshold=0.5, threads=0, max_sets=5000):
    """Group selected motifs by physical neuron-set overlap in G.

    Prevents a single dense physical module from appearing as dozens of overlapping
    induced views: for each motif key (of any size k), collects the set of physical nodes
    participating in its induced occurrences in G (using fast VF2 subgraph matching at
    k >= 5 or C occurrences at k <= 4), computes the symmetric Szymkiewicz-Simpson
    overlap coefficient |N_i & N_j| / min(|N_i|, |N_j|), and returns connected
    components above ``overlap_threshold``, preserving input priority order (the first key
    in each component is its representative).
    """
    from . import graph_motifs as _py
    try:
        from . import fastmotifs as _fm
    except Exception:
        _fm = None

    key_list = list(keys)
    if not key_list:
        return []
    label_list = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
    by_k = defaultdict(list)
    for k in key_list:
        by_k[len(k[0])].append(k)

    node_sets = {}
    occ_counts = {}
    for k_sz, ks in by_k.items():
        if _fm is not None and k_sz <= 4 and k_sz <= _fm.KMAX:
            for mk in ks:
                occs = _fm.occurrences(G, [mk], k_sz, label=label, edge_label=edge_label, threads=threads)
                occ_counts[mk] = len(occs)
                ns = set()
                for tup in occs:
                    ns.update(tup)
                node_sets[mk] = ns
        else:
            for mk in ks:
                occs = _induced_occurrences_vf2(G, mk, label, edge_label, label_list, max_sets=max_sets)
                occ_counts[mk] = len(occs)
                ns = set()
                for tup in occs:
                    ns.update(tup)
                node_sets[mk] = ns

    n = len(key_list)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(n):
        ni = node_sets[key_list[i]]
        if not ni:
            continue
        for j in range(i + 1, n):
            nj = node_sets[key_list[j]]
            if not nj:
                continue
            inter = len(ni & nj)
            ov = inter / min(len(ni), len(nj))
            if ov >= overlap_threshold:
                union(i, j)

    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    families = []
    for root in sorted(comps):
        idxs = comps[root]
        members = [key_list[i] for i in idxs]
        union_nodes = set()
        for mk in members:
            union_nodes.update(node_sets[mk])
        rep = members[0]
        families.append(dict(
            representative=rep,
            members=members,
            size=len(members),
            n_neurons=len(union_nodes),
            rep_neurons=len(node_sets[rep]),
            rep_occurrences=occ_counts[rep],
        ))
    return families
