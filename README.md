# autoseed_graph

**An experimental generalisation of Autoseed (Nitta et al. 2015, eLife) from DNA sequences to
grids and graphs.** It may be useful for mining labelled graphs such as connectomes, but it is
research code: the definitions below are design choices that are still being evaluated, and
results depend strongly on the null model.

Lab-internal; licensing to be decided.

## The idea

Autoseed picks motif seeds from sequencing data as **local maxima** of k-mer counts. A k-mer is
kept only if it is more frequent (or more enriched) than every k-mer one step away, i.e. one base
substitution or a one-base shift (Huddinge distance 1). That removes the many near-copies of each
real motif without clustering or thresholds.

autoseed_graph keeps that rule and changes what a "k-mer" is:

| | fragment | one step away |
|---|---|---|
| sequence (Autoseed) | k-mer | one substitution, or a shift by one base |
| d-dimensional grid (`kmer_nd`) | a patch of any shape (boolean mask) | one cell changed, or a one-cell shift along any axis |
| labelled directed graph (`graph_motifs`) | a connected k-node subgraph with node labels and edge labels (e.g. sign) | one node relabelled, or one node removed and another added (remaining part stays connected) |

On a sequence (a directed path) the graph rule gives exactly the Huddinge distance-1
neighbourhood; the tests check this against the grid code.

Around this core:

- **Growing** (`grow`): local maxima at k nodes are extended by one node at a time, re-scored, and
  the local maxima at k+1 kept, like extending a seed. Counts are exact; at k > k0 the maxima are
  taken among the grown candidates only (greedy).
- **Scores** against null graphs: `score="ratio"`, (obs + 1)/(exp + 1), or `score="excess"`,
  obs - exp, with an optional `z_min` on (obs - exp)/sqrt(exp + 1), as in motifscan's seed
  extension. Use excess when nulls give expected counts near zero.
- **Null models**:
  - `randomized(G, group=, frozen=)`: degree-preserving edge swaps (Maslov & Sneppen 2002), only
    within groups such as (source type, target type, sign, spatial bin of target).
  - `frozen`: edges that never move. Freezing all occurrences of motifs found so far gives the
    graph version of motifscan's *keep-features* control: the next round finds motifs given the
    previous ones.
  - `randomized_reciprocal(G)`: also keeps each node's number of mutual partners.
  - `permuted_labels(G, tol=, stratum=)`: the same wiring with labels swapped between nodes (within
    strata) while the type-to-type edge table stays within `tol`. Keeping it exactly (`tol=0`)
    usually allows no swaps at all.

Sequence-motif tools from the same line of work: [motifscan](https://github.com/jutaipal/motifscan).

## Install

```bash
pip install "git+https://github.com/jutaipal/autoseed_graph"   # numpy, networkx; builds the C core
```

For the examples and tests, clone the repository:

```bash
git clone https://github.com/jutaipal/autoseed_graph && cd autoseed_graph
pip install ".[test,examples]"     # + pytest, pandas, pyarrow, scipy
cd tests && python -m pytest -q    # about 1 minute
```

The C core (`autoseed_graph.fastmotifs`) is built at install time with OpenMP if available,
otherwise serially (same results). If no C compiler works, the package still installs and
`autoseed_graph.fastmotifs` is `None`; the pure-Python `autoseed_graph.graph_motifs` has the same
functions, only slower. Tested on Linux; a CI workflow for Linux and macOS is included.

## Quick start

```python
import networkx as nx
import autoseed_graph as ag
from autoseed_graph import fastmotifs as fm   # C core, same results as ag.graph_motifs

# G: networkx DiGraph, node attribute "label", optional integer edge attribute (here "sign")
nulls = [ag.randomized(G, seed=s, group=lambda u, v, d: d["sign"]) for s in range(10)]
res, labels = fm.grow(G, nulls, 3, 5, edge_label="sign", min_count=5, score="excess", z_min=3)
for key, score, observed, expected in res[3]:
    node_labels, A = ag.fragment_arrays(key)   # label codes (index into labels), A[i, j] = edge i -> j
```

With 30 feed-forward loops A -> B -> C, A -> C planted in a random 400-node graph, the top
3-node local maximum is that loop (observed 33, expected 2.0).

Grid version: `ag.kmer_nd.count_patches(arrays, shape, mask=...)` and
`ag.kmer_nd.local_maxima(counts, shape, mask=...)`.

## Connectome examples (`examples/`)

### 1. Trained networks with a known answer

`ann_motifs.py`: 60 small multilayer networks (4-8-4-1, pruned) trained on
y = (a XOR b) AND (c OR d); all 60 still solve the task after pruning. Inputs are labelled a-d,
hidden units by layer, edges by weight sign; nulls swap edges within (layer pair, sign).

Growing 3-node seeds to 6 nodes recovers the XOR circuit: a and b each drive two first-layer
units with opposite signs, both units feed one second-layer unit, and that unit inhibits the
output (12 occurrences, about 0 expected). The OR part appears as c, d -> a shared unit. The
networks also mix a or b with c or d in the first layer (50 units per pair), and the method
reports that mixing as separate maxima. `python examples/ann_motifs.py 60 6` (about 15 s).

### 2. *C. elegans* (Cook et al. 2019)

Data: [Netzschleuder `celegans_2019`](https://networks.skewed.de/net/celegans_2019),
network `hermaphrodite_chemical` (or `_corrected`), CSV format; unzip into a folder with
`nodes.csv` and `edges.csv`.

**Edge direction:** in this CSV the edges run post- to pre-synaptic (all 808 muscle-motor-neuron
edges go muscle -> motor neuron, and ASH-AVA appears only as AVA -> ASH). The example reverses
them on load. Check this for any version you download.

Nodes are labelled with neuron classes derived from cell names (`celegans_classes.py`: AVAL/AVAR
-> AVA, SMDDL -> SMD, RMED/RMEV -> RME; muscles and other cells by type; 122 classes). Nulls keep
every cell's in/out degree and its number of mutual partners (`randomized_reciprocal`).

```bash
python examples/run_celegans_grow.py <folder> 3 5 20 4   # k 3..5, 20 nulls, min count 4; about 10 s
```

The top local maxima are textbook circuits, found without supervision:

| motif | observed | expected |
|---|---|---|
| AVA -> DA, VA (backward-locomotion command interneuron to A-type motor neurons) | 159 | 1.0 |
| PVC -> DB, VB (forward-locomotion command interneuron to B-type motor neurons) | 50 | 0.15 |
| VA ⇄ VD -> body-wall muscle | 77 | 0 |
| IL1 -> RMD -> muscle, IL2 -> RME -> muscle, OLL -> SMD -> muscle (head circuits) | 73-118 | 1-3 |

Caveats: expected counts near zero mean that this null does not keep which classes connect to
which, so known class-to-class links count as enriched; and growth mostly adds further targets to
a hub (AVA -> AS, DA, DA, VA at 5 nodes, 2,884 overlapping occurrences).

### 3. *Drosophila* optic lobe, FlyWire v783

Data, into one folder (set `FLYWIRE_DATA` to it):

- `proofread_connections_783.feather` (852 MB) from [Zenodo record 10676866](https://zenodo.org/records/10676866)
  (Dorkenwald et al. 2024; neurotransmitter predictions Eckstein et al. 2024);
- the annotation repository [flyconnectome/flywire_annotations](https://github.com/flyconnectome/flywire_annotations)
  cloned as `ann/` (Schlegel et al. 2024), for cell types, side, position and neurotransmitter.

```bash
export FLYWIRE_DATA=/path/to/folder
python examples/fly_build.py 600 5 right     # columnar types (>= 600 cells per side), edges >= 5 synapses
python examples/fly_build.py 600 5 left      # then keep the same 30 types on both sides
python examples/fly_nulls.py spatial 45 6 5 10 right.csv 15 right   # about 1 min per round
python examples/fly_nulls.py spatial 45 6 5 10 left.csv 15 left
python examples/fly_compare.py right.csv left.csv
```

The right lobe network has 30 columnar cell types, 22,799 neurons and 120,669 connections; edge
sign follows each type's usual neurotransmitter (acetylcholine +, GABA and glutamate -). Nulls
swap a neuron's partner only for another neuron of the same type in the same 45 µm bin, and each
keep-features round freezes all occurrences of the motifs found so far.

Results (15 rounds per side, fragments of 3-5 neurons, z >= 10):

| size | right | left | found on both sides |
|---|---|---|---|
| 3 neurons | 115 | 101 | 89 (70 %) |
| 4 neurons | 104 | 91 | 68 (54 %) |
| 5 neurons | 98 | 88 | 57 (44 %) |

- Round 1 gives within-column units such as L1 ⇄ Mi1 -> T2a, C3 ⇄ L5 -> Tm3 and Tm9 -> T5.
- Rounds 2-7 give Mi1 and Tm3 converging on each of the four T4 subtypes, on both sides; Mi9,
  Mi4 and C3 -> T4 appear later (rounds 13-14) and more weakly.
- It does **not** converge: 6-12 new motifs per round still pass z >= 10 after 15 rounds, because
  a spatial null that mixes neighbouring columns leaves almost every within-column triad
  enriched. A null that keeps column identity is the next step.

The label-permutation null (`fly_nulls.py labels ...`) gives realistic expected counts, but its
excess (10-20 %) is about the size of the type-table drift it allows, so it is not conclusive.

## Limits

- Fragment size: at most 10 nodes in the C core; enumeration cost grows quickly (all 5-node
  subgraphs of *C. elegans* are about 90 million). Use `grow` from small seeds.
- Edge labels: nonzero integers in -128..127. Node labels: at most 65,535 distinct values.
- Null graph construction is pure Python (several seconds per null on 100,000 edges).
- Local maxima above the starting size are greedy (among grown candidates); `permuted_labels` and
  the graph neighbour rule are new definitions without an established benchmark.

## References

- Nitta KR, Jolma A, Yin Y, et al. (2015) Conservation of transcription factor binding specificities
  across 600 million years of bilateria evolution. eLife.
- Milo R, et al. (2002) Network motifs: simple building blocks of complex networks. Science 298:824-827.
- Maslov S, Sneppen K (2002) Specificity and stability in topology of protein networks. Science 296:910-913.
- Wernicke S (2006) Efficient detection of network motifs. IEEE/ACM Trans Comput Biol Bioinform 3:347-359.
- Cook SJ, et al. (2019) Whole-animal connectomes of both *Caenorhabditis elegans* sexes. Nature 571:63-71.
- Dorkenwald S, et al. (2024) Neuronal wiring diagram of an adult brain. Nature.
- Schlegel P, et al. (2024) Whole-brain annotation and multi-connectome cell typing of *Drosophila*. Nature 634:139-152.
- Eckstein N, Bates AS, et al. (2024) Neurotransmitter classification from electron microscopy images
  at synaptic sites in *Drosophila melanogaster*. Cell.

Follow the data providers' terms when using the connectome data.
