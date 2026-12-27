"""Labelled graph fragments and Huddinge-style local maxima.

Graph analogue of kmer_nd.py. Host: directed graph (networkx.DiGraph) with node
labels and optional edge labels (e.g. sign). Fragment = connected (weakly) induced
k-node subgraph, up to labelled isomorphism. Count = number of node sets.

Neighbours of fragment P (distance 1):
  (i)  substitution: P with one node relabelled (structure unchanged);
  (ii) node swap: remove node v, add node w: P - v == Q - w (labelled, induced),
       with P - v weakly connected.
On directed labelled paths (sequences) this is exactly the Huddinge distance-1
neighbourhood (tested in test_graph_motifs.py against kmer_nd.py).
Local maximum: score strictly greater than all observed neighbours.

Canonical forms use brute force over k! node orders: intended for k <= 6.
"""
from collections import Counter, defaultdict
from itertools import permutations, product

import networkx as nx
import numpy as np

WILD = -1  # wildcard node label used for substitution groups


def _rank(values):
    order = {v: r for r, v in enumerate(sorted(set(values)))}
    return [order[v] for v in values]


def canonical(labels, A):
    """Canonical key of labelled digraph: min over node orders of (labels, adjacency).

    Exact. Node orders are restricted to those consistent with an
    isomorphism-invariant colour refinement (labels, then in/out neighbour colours
    with edge labels), so only permutations within equal-colour cells are tried.
    """
    k = len(labels)
    A = np.asarray(A)
    colors = _rank(list(labels))
    while True:
        sig = [(colors[i],
                tuple(sorted((int(A[i, j]), colors[j]) for j in range(k) if A[i, j])),
                tuple(sorted((int(A[j, i]), colors[j]) for j in range(k) if A[j, i])))
               for i in range(k)]
        new = _rank(sig)
        if len(set(new)) == len(set(colors)):
            break
        colors = new
    cells = [[i for i in range(k) if colors[i] == c] for c in sorted(set(colors))]
    best = None
    for parts in product(*(permutations(c) for c in cells)):
        p = [i for part in parts for i in part]
        key = (tuple(labels[i] for i in p), tuple(A[np.ix_(p, p)].ravel().tolist()))
        if best is None or key < best:
            best = key
    return best


def _parts(key):
    labels, flat = key
    k = len(labels)
    return list(labels), np.array(flat, dtype=int).reshape(k, k)


def fragment_arrays(key):
    """Fragment key -> (labels, adjacency): label codes (index into label_list) and a k x k
    integer matrix, A[i, j] = edge label of i -> j (0 = no edge)."""
    return _parts(key)


def _weakly_connected(A, nodes):
    nodes = list(nodes)
    if not nodes:
        return False
    seen, stack = {nodes[0]}, [nodes[0]]
    while stack:
        i = stack.pop()
        for j in nodes:
            if j not in seen and (A[i, j] or A[j, i]):
                seen.add(j)
                stack.append(j)
    return len(seen) == len(nodes)


def _esu(nbrs, k):
    """ESU enumeration (Wernicke 2006) of connected k-node sets; nbrs: undirected adjacency."""
    def extend(sub, ext, v, nsub):
        if len(sub) == k:
            yield tuple(sub)
            return
        ext = set(ext)
        while ext:
            w = ext.pop()
            ext2 = ext | {u for u in nbrs[w] if u > v and u not in nsub}
            yield from extend(sub + [w], ext2, v, nsub | nbrs[w])

    for v in nbrs:
        yield from extend([v], {u for u in nbrs[v] if u > v}, v, nbrs[v] | {v})


def canonical_orbits(labels, A):
    """(canonical key, orbit of each node): the orbit of node i is the smallest position it takes
    among all node orders that give the canonical key (orders that differ by automorphisms).
    Brute force over all k! orders (reference implementation)."""
    key = canonical(labels, A)
    A = np.asarray(A)
    k = len(labels)
    pos = [set() for _ in range(k)]
    for p in permutations(range(k)):
        if (tuple(labels[i] for i in p), tuple(A[np.ix_(p, p)].ravel().tolist())) == key:
            for position, node in enumerate(p):
                pos[node].add(position)
    return key, [min(x) for x in pos]


def _support(occ, d):
    """Minimum-image support {key: min over orbits of #distinct nodes} from occurrence sets."""
    lab, out, _ = d
    sup = {}
    for key, sets in occ.items():
        images = defaultdict(set)
        for U in sets:
            U = tuple(U)
            _, orb = canonical_orbits([lab[i] for i in U], [[out[i].get(j, 0) for j in U] for i in U])
            for node, o in zip(U, orb):
                images[o].add(node)
        sup[key] = min(len(v) for v in images.values())
    return sup


def count_fragments(G, k, label="label", edge_label=None, support="sets"):
    """Count connected induced k-node fragments of digraph G.

    label: node attribute holding the node label.
    edge_label: edge attribute holding edge label (e.g. sign); None = all edges 1.
    Edge-label values must be nonzero integers. Returns (Counter{key: count}, label_list)
    where keys use integer codes into label_list.
    support: "sets" = number of node sets (occurrences, may overlap); "mni" = minimum-image support,
    the minimum over the fragment's node orbits of the number of distinct nodes taking that position
    (one hub with many partners counts once).
    """
    if support == "mni":
        labs = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
        d = _prep(G, label, edge_label, labs)
        return Counter(_support(_enumerate(d, k), d)), labs
    if support != "sets":
        raise ValueError('support must be "sets" or "mni"')
    nodes = list(G.nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    label_list = sorted({G.nodes[u][label] for u in nodes}, key=str)
    code = {l: i for i, l in enumerate(label_list)}
    lab = [code[G.nodes[u][label]] for u in nodes]
    out = defaultdict(dict)
    nbrs = {i: set() for i in range(len(nodes))}
    for a, b, data in G.edges(data=True):
        if a == b:
            continue  # self-loops ignored
        i, j = idx[a], idx[b]
        out[i][j] = data[edge_label] if edge_label else 1
        nbrs[i].add(j)
        nbrs[j].add(i)
    counts = Counter()
    for U in _esu(nbrs, k):
        A = [[out[i].get(j, 0) for j in U] for i in U]
        counts[canonical([lab[i] for i in U], A)] += 1
    return counts, label_list


def randomized_reciprocal(G, swaps_per_edge=10, seed=None, group=None, frozen=None):
    """Null graph keeping, per node, the number of mutual partners and the single
    in/out degrees (so the total number of mutual pairs is fixed).

    Single edges: directed swaps a->b, c->d => a->d, c->b. Mutual pairs: undirected
    swaps {a,b}, {c,d} => {a,d}, {c,b}. Swaps creating self-loops, duplicates or new
    mutual pairs are rejected. Edge attributes are dropped (use edge_label=None).
    group: optional function (u, v, edge_data) -> hashable; swaps only between single
    edges of the same group, and between mutual pairs of the same (oriented) group pair
    (symmetric mutual groups allow random endpoint flips; asymmetric groups keep their
    endpoint orientation so per-type-pair mutual degrees are preserved).
    frozen: optional set of edges (u, v) that are never swapped (for mutual pairs,
    freezing either direction freezes the pair).
    """
    rng = np.random.default_rng(seed)
    E = {(a, b) for a, b in G.edges if a != b}
    pos = {u: i for i, u in enumerate(G.nodes)}
    mutual = [(a, b) for a, b in E if (b, a) in E and pos[a] < pos[b]] if E else []
    single = [(a, b) for a, b in E if (b, a) not in E]
    eset = set(E)
    if group is None and frozen is None:
        for _ in range(swaps_per_edge * len(single)):
            i, j = rng.integers(len(single), size=2)
            (a, b), (c, d) = single[i], single[j]
            if a == d or c == b or (a, d) in eset or (d, a) in eset or (c, b) in eset or (b, c) in eset:
                continue
            eset -= {(a, b), (c, d)}
            eset |= {(a, d), (c, b)}
            single[i], single[j] = (a, d), (c, b)
        for _ in range(swaps_per_edge * len(mutual)):
            i, j = rng.integers(len(mutual), size=2)
            (a, b), (c, d) = mutual[i], mutual[j]
            if rng.random() < 0.5:
                c, d = d, c
            new = [(a, d), (d, a), (c, b), (b, c)]
            if a == d or c == b or any(e in eset for e in new):
                continue
            eset -= {(a, b), (b, a), (c, d), (d, c)}
            eset |= set(new)
            mutual[i], mutual[j] = (a, d), (c, b)
    else:
        fz = set(frozen) if frozen else set()
        fz_und = {frozenset(e) for e in fz}
        # Single edge groups
        s_gid = [group(a, b, G.edges[a, b]) if group else 0 for a, b in single]
        if fz:
            s_gid = [("__frozen__", i) if e in fz else g for i, (e, g) in enumerate(zip(single, s_gid))]
        s_mem = defaultdict(list)
        for i, g in enumerate(s_gid):
            s_mem[g].append(i)
        for _ in range(swaps_per_edge * len(single)):
            i = int(rng.integers(len(single)))
            grp = s_mem[s_gid[i]]
            if len(grp) < 2:
                continue
            j = grp[int(rng.integers(len(grp)))]
            (a, b), (c, d) = single[i], single[j]
            if a == d or c == b or (a, d) in eset or (d, a) in eset or (c, b) in eset or (b, c) in eset:
                continue
            eset -= {(a, b), (c, d)}
            eset |= {(a, d), (c, b)}
            single[i], single[j] = (a, d), (c, b)
        # Mutual pair groups (canonically oriented by group rank)
        rank_map = {}
        def _grank(g):
            r = rank_map.get(g)
            if r is None:
                r = len(rank_map)
                rank_map[g] = r
            return r
        m_gid = []
        m_sym = []
        m_orient = []
        for i, (a, b) in enumerate(mutual):
            if group:
                r1 = _grank(group(a, b, G.edges[a, b]))
                r2 = _grank(group(b, a, G.edges[b, a]))
                if r1 > r2:
                    a, b = b, a
                    r1, r2 = r2, r1
                g = (r1, r2)
                sym = (r1 == r2)
            else:
                g = 0
                sym = True
            if frozenset((a, b)) in fz_und:
                g = ("__frozen__", i)
            m_orient.append((a, b))
            m_gid.append(g)
            m_sym.append(sym)
        mutual = m_orient
        m_mem = defaultdict(list)
        for i, g in enumerate(m_gid):
            m_mem[g].append(i)
        for _ in range(swaps_per_edge * len(mutual)):
            i = int(rng.integers(len(mutual)))
            grp = m_mem[m_gid[i]]
            if len(grp) < 2:
                continue
            j = grp[int(rng.integers(len(grp)))]
            (a, b), (c, d) = mutual[i], mutual[j]
            if m_sym[i] and rng.random() < 0.5:
                c, d = d, c
            if a == c or b == d or a == d or c == b:
                continue
            new = [(a, d), (d, a), (c, b), (b, c)]
            if any(e in eset for e in new):
                continue
            eset -= {(a, b), (b, a), (c, d), (d, c)}
            eset |= set(new)
            mutual[i], mutual[j] = (a, d), (c, b)
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    H.add_edges_from(eset)
    return H


def randomized_undirected(G, swaps_per_edge=10, seed=None, group=None, frozen=None):
    """Null graph for undirected edges stored as mutual pairs (u -> v and v -> u, same attributes).

    Degree-preserving double edge swaps {a, b}, {c, d} => {a, d}, {c, b} (or {a, c}, {b, d}), only between
    edges of the same group(u, v, edge_data) (e.g. the edge label), so every node keeps its number of
    partners per group. Self-loops and duplicate edges are rejected. Returns a DiGraph with both
    directions of every edge and the edge's attributes. Every edge of G must be mutual.
    frozen: optional set of edges (u, v) (either direction) that are never swapped (keep-features).
    """
    rng = np.random.default_rng(seed)
    und = [(a, b) for a, b in G.edges if a < b] if all(isinstance(u, (int, np.integer)) for u in G) else None
    if und is None:  # node ids not orderable as ints: order by position
        pos = {u: i for i, u in enumerate(G.nodes)}
        und = [(a, b) for a, b in G.edges if pos[a] < pos[b]]
    for a, b in und:
        if not G.has_edge(b, a):
            raise ValueError(f"edge {a}->{b} is not mutual; randomized_undirected needs undirected edges")
    attrs = [dict(G.edges[a, b]) for a, b in und]
    gid = [group(a, b, G.edges[a, b]) if group else 0 for a, b in und]
    if frozen:
        fz = {frozenset(e) for e in frozen}
        gid = [("__frozen__", i) if frozenset(e) in fz else g for i, (e, g) in enumerate(zip(und, gid))]
    members = defaultdict(list)
    for i, g in enumerate(gid):
        members[g].append(i)
    present = {frozenset(e) for e in und}
    m = len(und)
    for _ in range(swaps_per_edge * m):
        i = int(rng.integers(m))
        grp = members[gid[i]]
        j = grp[int(rng.integers(len(grp)))]
        (a, b), (c, d) = und[i], und[j]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4 or frozenset((a, d)) in present or frozenset((c, b)) in present:
            continue
        present -= {frozenset((a, b)), frozenset((c, d))}
        present |= {frozenset((a, d)), frozenset((c, b))}
        und[i], und[j] = (a, d), (c, b)
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    for (a, b), at in zip(und, attrs):
        H.add_edge(a, b, **at); H.add_edge(b, a, **at)
    return H


def randomized(G, swaps_per_edge=10, seed=None, group=None, frozen=None):
    """Null graph: Maslov-Sneppen swaps (a->b, c->d  =>  a->d, c->b).

    Node labels and every node's in/out degree are kept; self-loops and duplicate
    edges are rejected. Each edge keeps its attributes (they travel with the source).
    group: optional function (u, v, edge_data) -> hashable; swaps only between edges
    of the same group (e.g. same sign, same layer pair), so per-group degrees are kept.
    Without group, use only with edge_label=None (attributes get mixed across edges).
    frozen: optional set of edges (u, v) that are never swapped (keep-features null:
    edges of already-found motif occurrences stay in place).
    """
    rng = np.random.default_rng(seed)
    edges = [(a, b) for a, b in G.edges if a != b]
    attrs = [dict(G.edges[a, b]) for a, b in edges]
    gid = [group(a, b, G.edges[a, b]) if group else 0 for a, b in edges]
    if frozen:
        gid = [("__frozen__", i) if e in frozen else g for i, (e, g) in enumerate(zip(edges, gid))]
    members = defaultdict(list)
    for i, g in enumerate(gid):
        members[g].append(i)
    eset = set(edges)
    m = len(edges)
    for _ in range(swaps_per_edge * m):
        i = int(rng.integers(m))
        grp = members[gid[i]]
        j = grp[int(rng.integers(len(grp)))]
        (a, b), (c, d) = edges[i], edges[j]
        if a == d or c == b or (a, d) in eset or (c, b) in eset:
            continue
        eset -= {(a, b), (c, d)}
        eset |= {(a, d), (c, b)}
        edges[i], edges[j] = (a, d), (c, b)
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    H.add_edges_from((a, b, at) for (a, b), at in zip(edges, attrs))
    return H


def permuted_labels(G, swaps_per_node=10, tol=0.05, seed=None, label="label", stratum=None,
                    edge_attr=None):
    """Null graph with the same wiring and permuted node labels.

    Label swaps between two nodes (of different labels, and of the same stratum(node) if
    given, e.g. a spatial bin) are accepted while the type-pair edge table
    M[label(u), label(v)] stays within tol of the original: sum |M - M0| <= tol * edges
    (tol=None: plain permutation within strata). Starts from the real labelling.
    edge_attr: optional (name, function(label of source) -> value) to recompute an edge
    attribute that belongs to the source label (e.g. sign from neurotransmitter).
    """
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes)
    lab = {u: G.nodes[u][label] for u in nodes}
    succ = {u: [v for v in G.successors(u) if v != u] for u in nodes}
    pred = {u: [v for v in G.predecessors(u) if v != u] for u in nodes}
    M0 = Counter((lab[a], lab[b]) for a, b in G.edges if a != b)
    M = Counter(M0)
    err, m = 0, sum(M0.values())
    strata = defaultdict(list)
    for u in nodes:
        strata[stratum(u) if stratum else 0].append(u)

    def delta(u, v):  # change of M if labels of u and v are swapped
        d = Counter()
        for x, nl in ((u, lab[v]), (v, lab[u])):
            for w in succ[x]:
                if w in (u, v):
                    continue
                d[(lab[x], lab[w])] -= 1; d[(nl, lab[w])] += 1
            for w in pred[x]:
                if w in (u, v):
                    continue
                d[(lab[w], lab[x])] -= 1; d[(lab[w], nl)] += 1
        for a, b in ((u, v), (v, u)):  # edges between u and v
            if G.has_edge(a, b):
                d[(lab[a], lab[b])] -= 1; d[(lab[b], lab[a])] += 1
        return d

    accepted = 0
    for _ in range(swaps_per_node * len(nodes)):
        u = nodes[int(rng.integers(len(nodes)))]
        p = strata[stratum(u) if stratum else 0]
        v = p[int(rng.integers(len(p)))]
        if lab[u] == lab[v]:
            continue
        d = delta(u, v)
        new_err = err + sum(abs(M[key] + dv - M0[key]) - abs(M[key] - M0[key]) for key, dv in d.items() if dv)
        if tol is not None and new_err > tol * m:
            continue
        err = new_err
        for key, dv in d.items():
            M[key] += dv
        lab[u], lab[v] = lab[v], lab[u]
        accepted += 1
    H = nx.DiGraph()
    for u in nodes:
        H.add_node(u, **{**G.nodes[u], label: lab[u]})
    for a, b, data in G.edges(data=True):
        data = dict(data)
        if edge_attr:
            data[edge_attr[0]] = edge_attr[1](lab[a])
        H.add_edge(a, b, **data)
    H.graph["label_swaps_accepted"] = accepted
    H.graph["table_error"] = err / max(m, 1)
    return H


def local_maxima(scores, min_score=-np.inf):
    """Return [(key, score)] of fragments that beat all distance-1 neighbours.

    scores: dict{key: score} from count_fragments (or enrichment()).
    """
    keys = list(scores)
    s = np.array([scores[k] for k in keys], dtype=float)
    groups = defaultdict(lambda: [(-np.inf, -1), (-np.inf, -1)])  # top-2 per group
    member = []  # group keys of each fragment
    for i, key in enumerate(keys):
        labels, A = _parts(key)
        k = len(labels)
        g = set()
        for v in range(k):
            wl = labels.copy()
            wl[v] = WILD
            g.add(("sub", canonical(wl, A)))  # (i) substitution group
            rest = [u for u in range(k) if u != v]
            if k > 1 and _weakly_connected(A, rest):  # (ii) node-swap group
                g.add(("del", canonical([labels[u] for u in rest], A[np.ix_(rest, rest)])))
        member.append(g)
        for gk in g:
            t = groups[gk]
            if s[i] > t[0][0]:
                t[1] = t[0]
                t[0] = (s[i], i)
            elif s[i] > t[1][0]:
                t[1] = (s[i], i)
    out = []
    for i in range(len(keys)):
        best = -np.inf
        for gk in member[i]:
            (s1, i1), (s2, _) = groups[gk]
            best = max(best, s2 if i1 == i else s1)
        if s[i] > best and s[i] >= min_score:
            out.append((keys[i], s[i]))
    return sorted(out, key=lambda x: -x[1])


# ---------------------------------------------------------------- seed growing

def _prep(G, label, edge_label, label_list):
    """Integer-indexed arrays of G (labels coded by label_list)."""
    if hasattr(G, "to_networkx"):  # fastmotifs.NullGraph
        G = G.to_networkx()
    nodes = list(G.nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    code = {l: i for i, l in enumerate(label_list)}
    lab = [code[G.nodes[u][label]] for u in nodes]
    out = defaultdict(dict)
    nbrs = {i: set() for i in range(len(nodes))}
    for a, b, data in G.edges(data=True):
        if a == b:
            continue
        i, j = idx[a], idx[b]
        out[i][j] = data[edge_label] if edge_label else 1
        nbrs[i].add(j)
        nbrs[j].add(i)
    return lab, out, nbrs


def _key(U, lab, out):
    U = tuple(U)
    return canonical([lab[i] for i in U], [[out[i].get(j, 0) for j in U] for i in U])


def _enumerate(d, k):
    lab, out, nbrs = d
    occ = defaultdict(set)
    for U in _esu(nbrs, k):
        occ[_key(U, lab, out)].add(frozenset(U))
    return occ


def _extend(d, occ):
    """All (k+1)-node connected sets containing an occurrence in occ, grouped by fragment."""
    lab, out, nbrs = d
    child = defaultdict(set)
    seen = set()
    for sets in occ.values():
        for U in sets:
            for w in set().union(*(nbrs[u] for u in U)) - U:
                U2 = U | {w}
                if U2 not in seen:
                    seen.add(U2)
                    child[_key(U2, lab, out)].add(U2)
    return child


def _extend2(d, occ):
    """All (k+2)-node connected sets containing an occurrence in occ, grouped by fragment."""
    lab, out, nbrs = d
    child = defaultdict(set)
    seen = set()
    for sets in occ.values():
        for U in sets:
            n1 = sorted(set().union(*(nbrs[u] for u in U)) - U)
            u_or_n1 = U | set(n1)
            for i in range(len(n1)):
                w1 = n1[i]
                for j in range(i + 1, len(n1)):
                    U2 = U | {w1, n1[j]}
                    if U2 not in seen:
                        seen.add(U2)
                        child[_key(U2, lab, out)].add(U2)
            for w1 in n1:
                for w2 in nbrs[w1]:
                    if w2 not in u_or_n1:
                        U2 = U | {w1, w2}
                        if U2 not in seen:
                            seen.add(U2)
                            child[_key(U2, lab, out)].add(U2)
    return child


def _merge_occ(a, b):
    """Merge two {key: set_of_frozensets} occurrence dicts."""
    if not a:
        return b
    if not b:
        return a
    out = defaultdict(set, {k: set(v) for k, v in a.items()})
    for k, v in b.items():
        out[k] |= v
    return out


def _score(o, e, pseudo, score, z_min):
    """Fragment score from observed count o and expected count e (mean over nulls).
    ratio:  (o + pseudo) / (e + pseudo).
    excess: o - e (as motifscan's shard extension).
    With z_min (either score), fragments with (o - e) / sqrt(e + 1) < z_min are not scored
    (approximate Poisson z; +1 avoids e = 0). Returns None for fragments that are not scored."""
    if score not in ("ratio", "excess"):
        raise ValueError('score must be "ratio" or "excess"')
    if z_min is not None and (o - e) / np.sqrt(e + 1.0) < z_min:
        return None
    return (o + pseudo) / (e + pseudo) if score == "ratio" else o - e


def grow(G, null_graphs, k0, k_max, label="label", edge_label=None, min_count=5, pseudo=1.0,
         score="ratio", z_min=None, support="sets", shoulders=False, alpha=0.05,
         undirected=False, neighbourhood="autoseed", return_details=False, max_step=1,
         vertical_shard=False, vertical_prior=5.0, alpha_vertical=None):
    """Autoseed-style growth of enriched fragments.

    Level k0: all connected k0-node fragments are enumerated. At each level, score =
    (obs + pseudo) / (expected + pseudo) (score="ratio") or obs - expected
    (score="excess", optional z_min, see _score), expected = mean count over null_graphs;
    fragments with obs >= min_count are kept and their local maxima become seeds.
    Level k+1 = all fragments containing a seed occurrence (counts are exact, since
    every occurrence of such a fragment contains a seed occurrence), in data and nulls.
    Note: at k > k0 local maxima are taken among these candidates only (greedy).

    With max_step=2, level k also includes all connected 2-node extensions of seeds
    selected at level k - 2 (bridging unenriched (k - 1)-node intermediates such as
    cycles or cooperative 2-node relays); growth stops early only when the last
    max_step consecutive levels produce no seeds.

    With shoulders=True, replaces ratio/z_min local-maximum selection with calibrated
    exact-excess local maxima plus multiplicative parallel-slope shoulder detection
    (autoseed_graph.shoulders.screen_motifs) at significance level alpha, without
    subtracting previously found motifs and with no candidate-count cap; reported score
    is the excess residual (excess for peaks, excess - predicted_skirt for shoulders).

    With vertical_shard=True (requires shoulders=True), suppresses passive dangling-node
    carry-over from smaller selected motifs by scoring each level k > k0 candidate by its
    parent-anchored vertical shard excess S_vert(M) = min_{P in parents} (C_0(M) - f_0 * C_0(P))
    and requiring Bonferroni-calibrated binomial-thinning significance (generalising
    motifscan's parent-anchored shard rule to graphs).

    Returns ({k: [(key, score, obs, expected), ...]}, label_list), or
    (res, label_list, details) when return_details=True.
    """
    if max_step not in (1, 2):
        raise ValueError("max_step must be 1 or 2")
    if vertical_shard and not shoulders:
        raise ValueError("vertical_shard=True requires shoulders=True")
    label_list = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
    data = [_prep(H, label, edge_label, label_list) for H in [G] + list(null_graphs)]
    occ = [_enumerate(d, k0) for d in data]
    n_null = len(null_graphs)
    res = {}
    details = {}
    seed_occ = {}  # k -> list[dict[key, set[frozenset]]] per graph (only last max_step kept)
    parent_levels = {}  # k -> {key: (obs, null_sum)} for selected motifs
    att_rates = None
    if shoulders:
        from .shoulders import screen_motifs, graph_attachment_rates
        if vertical_shard:
            att_rates = graph_attachment_rates(G, label=label, edge_label=edge_label, label_list=label_list)
    for k in range(k0, k_max + 1):
        if k > k0:
            s1 = seed_occ.get(k - 1)
            s2 = seed_occ.get(k - 2) if max_step == 2 else None
            if s1 is None and s2 is None:
                break
            new_occ = []
            for gi, d in enumerate(data):
                c1 = _extend(d, s1[gi]) if s1 is not None else {}
                c2 = _extend2(d, s2[gi]) if s2 is not None else {}
                new_occ.append(_merge_occ(c1, c2))
            occ = new_occ
        cnt = (lambda o, d: _support(o, d)) if support == "mni" else (lambda o, d: {key: len(s) for key, s in o.items()})
        obs = cnt(occ[0], data[0])
        if shoulders:
            null_cnts = [cnt(o, d) for o, d in zip(occ[1:], data[1:])]
            p_arg = ({kk: v for kk, v in parent_levels.items() if kk in (k - 1, k - 2)}
                     if (vertical_shard and k > k0) else None)
            scr = screen_motifs(
                obs, null_cnts, alpha=alpha, min_count=min_count,
                undirected=undirected, neighbourhood=neighbourhood,
                parent_levels=p_arg, attachment_rates=att_rates,
                vertical_prior=vertical_prior, alpha_vertical=alpha_vertical,
            )
            details[k] = scr
            res[k] = [(r["key"], r["residual"], r["observed"], r["expected"]) for r in scr["selected"]]
            seeds = {r["key"] for r in scr["selected"]}
            if vertical_shard and seeds:
                parent_levels[k] = {
                    r["key"]: (int(r["observed"]), float(r["expected"]) * n_null)
                    for r in scr["selected"]
                }
        else:
            exp = Counter()
            for o, d in zip(occ[1:], data[1:]):
                exp.update(cnt(o, d))
            sc = {key: _score(c, exp.get(key, 0) / n_null, pseudo, score, z_min)
                  for key, c in obs.items() if c >= min_count}
            sc = {key: v for key, v in sc.items() if v is not None}
            maxima = local_maxima(sc)
            res[k] = [(key, s, obs[key], exp.get(key, 0) / n_null) for key, s in maxima]
            seeds = {key for key, _ in maxima}
        if k == k_max:
            break
        if seeds:
            seed_occ[k] = [{key: o[key] for key in seeds if key in o} for o in occ]
        else:
            seed_occ[k] = None
        seed_occ.pop(k - max_step, None)
        if not seeds and (max_step == 1 or seed_occ.get(k - 1) is None):
            break
    if return_details:
        return res, label_list, details
    return res, label_list


# ---------------------------------------------------------------- repeated-unit (twin) families

def twin_roles(key, attached="all"):
    """Roles of a fragment that can repeat: orbits whose nodes are structural twins (same label, no edges
    among them, identical edges to every other node). Returns [(orbit positions, core positions,
    {core position: (edge core->role, edge role->core)}, role label)]; edge values 0 = no edge.
    attached="all": only roles with an edge to every core node (e.g. two TFs -> n shared targets);
    a role tied to fewer core nodes measures a single node's degree, which degree-preserving nulls
    explain, and repeats each core for every unattached core node. attached="any": all twin roles."""
    lab, A = _parts(key)
    k = len(lab)
    _, orb = canonical_orbits(lab, A)
    roles = []
    for o in sorted(set(orb)):
        O = [i for i in range(k) if orb[i] == o]
        core = [i for i in range(k) if orb[i] != o]
        if not core or any(A[i, j] for i in O for j in O):
            continue
        att = {c: (int(A[c, O[0]]), int(A[O[0], c])) for c in core}
        if any((int(A[c, i]), int(A[i, c])) != att[c] for i in O for c in core):
            continue
        if attached == "all" and any(att[c] == (0, 0) for c in core):
            continue
        roles.append((O, core, att, lab[O[0]]))
    return roles


def twin_families(G, null_graphs, key, label="label", edge_label=None, n_max=100, attached="all"):
    """Repeated-unit families of fragment key (reference implementation, networkx).

    For each twin role of the fragment (see twin_roles, attached), the core is the fragment without that role.
    For every distinct core occurrence (the core part of an occurrence of the fragment), m = number of
    nodes w with the role's label whose edges to the core are exactly the role's edges (both directions,
    labels included; edges among such nodes are not checked). Returns a list of dicts, one per role:
    role (orbit positions), core (positions), observed[n] = number of cores with m >= n and
    expected[n] = mean over null graphs, for n = 1..n_max.
    """
    labs = sorted({G.nodes[u][label] for u in G.nodes}, key=str)
    code = {l: i for i, l in enumerate(labs)}
    k = len(key[0])
    out = []
    graphs = [G] + [H.to_networkx() if hasattr(H, "to_networkx") else H for H in null_graphs]
    for O, core, att, rlab in twin_roles(key, attached):
        curves = []
        for H in graphs:
            d = _prep(H, label, edge_label, labs)
            occ = _enumerate(d, k).get(key, set())
            lab_i, outd, _ = d
            nodes = list(H.nodes)
            el = lambda a, b: outd[a].get(b, 0)
            cores = {}
            for U in occ:
                U = tuple(U)
                _, orb = canonical_orbits([lab_i[i] for i in U], [[el(i, j) for j in U] for i in U])
                # orbit id of the role = smallest canonical position of O (O[0] is the smallest)
                cnodes = tuple(sorted((u, o) for u, o in zip(U, orb) if o != O[0]))
                cores[tuple(u for u, _ in cnodes)] = {u: o for u, o in cnodes}
            # pattern by core orbit id (canonical smallest position of each core node's orbit)
            _, korb = canonical_orbits(list(key[0]), np.array(key[1]).reshape(k, k))
            att_by_orbit = {korb[c]: att[c] for c in core}
            m = []
            for cn, corb in cores.items():
                cnt = 0
                for w in range(len(nodes)):
                    if w in corb or lab_i[w] != rlab:
                        continue
                    if all((el(c, w), el(w, c)) == att_by_orbit[corb[c]] for c in cn):
                        cnt += 1
                m.append(cnt)
            m = np.array(m, int)
            curves.append(np.array([(m >= n).sum() for n in range(1, n_max + 1)]))
        out.append(dict(role=O, core=core, observed=curves[0],
                        expected=np.mean(curves[1:], axis=0) if len(curves) > 1 else np.zeros(n_max)))
    return out


def collapse_twins(G, label="label", edge_label=None, max_rounds=20):
    """Merge structural twins: nodes with the same label and identical labelled in- and out-neighbours
    (e.g. genes of one operon, which share every regulator). One pass merges every twin group: twins
    share all neighbours, so merging them changes no other node's neighbourhood (the loop only confirms
    that no twins are left). Twins adjacent to each other are not merged (their neighbourhoods differ).

    Returns (Q, members): Q a DiGraph with one node per group (the first member's id), node attributes
    label and multiplicity (group size), edges carrying edge_label as in G; members = {node of Q: [nodes of G]}.
    Self-loops are dropped, as in the rest of the package.
    """
    el = (lambda d: d[edge_label]) if edge_label else (lambda d: 1)
    members = {u: [u] for u in G.nodes}
    H = nx.DiGraph()
    H.add_nodes_from((u, {label: G.nodes[u][label]}) for u in G.nodes)
    H.add_edges_from((a, b, {"_e": el(d)}) for a, b, d in G.edges(data=True) if a != b)
    for _ in range(max_rounds):
        sig = {}
        for u in H.nodes:
            s = (H.nodes[u][label],
                 frozenset((v, H.edges[v, u]["_e"]) for v in H.predecessors(u)),
                 frozenset((v, H.edges[u, v]["_e"]) for v in H.successors(u)))
            sig.setdefault(s, []).append(u)
        groups = [g for g in sig.values() if len(g) > 1]
        if not groups:
            break
        for g in groups:
            rep = g[0]
            for u in g[1:]:
                members[rep].extend(members.pop(u))
                H.remove_node(u)
    Q = nx.DiGraph()
    for u in H.nodes:
        Q.add_node(u, **{label: H.nodes[u][label], "multiplicity": len(members[u])})
    for a, b, d in H.edges(data=True):
        Q.add_edge(a, b, **({edge_label: d["_e"]} if edge_label else {}))
    return Q, {u: members[u] for u in Q.nodes}
