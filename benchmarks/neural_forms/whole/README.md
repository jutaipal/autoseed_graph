# Shared weighted sums across whole connectomes

**Near-proportional wiring was more common than expected in both animals.
Exact proportionality showed no consistent excess.** Relative to shuffling
the same nonzero synapse counts, the increase was 1.56–2.24 percentage points
in the worm and 2.70–2.82 points in the larval fly. These are local structural
patterns. Neither the synaptic signs nor the neurons' transfer functions can
be inferred from these counts alone.

[Original pilot](../README.md) · [Frozen scope](PROTOCOL.md) · [Writer audit](audit.py)
· [Worm](results/worm.json) · [Fly](results/fly.json) · [Combined fly map](results/all.json)
· [Gap junctions](results/gap.json) · [Raw data and controls](results/)

## Full census

Take every pair of senders and every pair of receivers with all four directed
edges present. Count each choice once, including overlapping blocks. All
four nodes are distinct because we remove self-connections. One shared
weighted sum can generate both columns of a rank-one matrix. We call a
block approximate when the best such approximation has relative Frobenius
error at most 10%. The approximate count includes exact hits.

| Matrix | Nodes | Edges | Blocks | Approximate | Sender shuffle | Receiver shuffle | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Worm chemical | 279 | 2,194 | 15,382 | 7,018 (45.62%) | 43.39% | 44.07% | 1,536 (9.99%) |
| Larval fly axon to dendrite | 2,952 | 63,518 | 3,845,569 | 1,827,692 (47.53%) | 44.71% | 44.82% | 240,626 (6.26%) |
| Larval fly all compartments | 2,952 | 110,140 | 20,027,907 | 9,590,435 (47.89%) | 44.49% | 44.87% | 1,644,298 (8.21%) |
| Worm gap junctions | 279 | 514 undirected | 838 | 398 (47.49%) | — | — | 152 (18.14%) |

The last two rows are sensitivity checks. The combined fly matrix includes
the primary fly map. In the symmetric gap matrix, each choice of source and
target pairs has a transpose. The raw directed enumeration has 1,676 blocks,
796 approximate and 304 exact. The table counts each transpose pair once.
We did not apply directed shuffles to gap junctions.

Each shuffle holds the entire adjacency mask fixed and reassigns weights
within each sender or receiver. Overlaps are preserved in every draw.
The statistic is a count for the entire network. The 999 draws per primary
control gave inclusive, plus-one upper p values of .001 and .006 in worm,
.001 and .001 in fly. **Bonferroni-adjusted p values** across these four
tests were .004 and .024 in worm and .004 and .004 in fly. Each animal
is represented by one reconstruction. The original sensory-to-interneuron
subset overlaps the whole worm and gave no significant enrichment by itself.

**Exact sharing.** In the worm the two null means were 12.05% and 10.30%
compared with 9.99% observed. In the primary fly matrix the null means
were 7.03% and 6.93% compared with 6.26% observed. All 999 shuffles in
both fly controls exceeded the observed exact count. This lower-tail finding
is descriptive. The primary test was for excess approximate sharing.

## Could one large contact explain this?

A nearly single-entry matrix can pass the primary metric. In a post hoc check
we removed multiplicative sender and receiver gains, making both row norms
equal and both column norms equal. For positive counts this amounts to using
diagonal entries √(ad) and off-diagonal entries √(bc) up to common scale.
The same error threshold then tests whether the ratios agree, independently
of all four node gains. The fraction fell considerably, but the excess remained.

| Matrix | Observed after rescaling | Sender shuffle | Receiver shuffle |
|---|---:|---:|---:|
| Worm chemical | 3,269 (21.25%) | 19.56% | 18.94% |
| Fly axon to dendrite | 726,107 (18.88%) | 16.32% | 16.36% |

This uses the first 199 draws of each control, with the primary counts
reproduced for every draw. Each descriptive upper p was .005. Further
restricting shuffles to the partner's annotated cell class also preserved
the excess for both metrics. For the original metric the class-specific
means were 43.80% and 44.09% in worm and 44.86% and 44.81% in fly.
None of these controls simultaneously preserves both endpoint strengths,
spatial proximity and bilateral organisation. Additional activity or
perturbation data would be needed to show functional pooling.

## What the writer did

The [SAN writer](https://github.com/jutaipal/self-abstracting-networks/blob/878930447a7d9df26be24dba5ac52a34d87971e9/san/hasa/polynomial_graph.py)
factored the four-term polynomial with two gain variables into the 95-bit
program (rx₀ + x₁)(sz₀ + z₁). Given rows (a,b) and (c,d), bind r = b/d,
s = c/d. The complete map with output selectors z is

$$
x^T Wz = d(rx_0+x_1)(sz_0+z_1) + \frac{ad-bc}{d}x_0z_0.
$$

The second term vanishes precisely for exact sharing. Its magnitude depends
on the pivot, so the approximate test uses singular values instead. The
two z coordinates select outputs and imply no multiplicative synapses.
The code cost above excludes bindings, scale and residual.

For example, AVBL and PHBR each have seven contacts to each of AVAL and
AVAR. The two outputs have identical count-weighted contributions
7(x_AVBL + x_PHBR). In fly, neurons 7542938 and 3410499 both have 28 contacts
to 10865025 and 27 to 7939979. This gives the same input sum with two gains.
These examples were selected by the strongest weakest contact among exact
patterns, breaking ties by total weight. They are illustrations.

We used a single parametric SAN program to avoid repeating a Python search
millions of times. The decoded program was applied to every distinct ordered
count pattern on all four coordinate probes. Exact integer identities held
after clearing denominators. Maximum floating error was 2.28e−13 or less.
The unrestricted local writer independently checked 25 patterns per map
with seeds [75202, map index], including the example and uniform samples
from the exact and nonexact sets. We did not search for a minimum bit cost
for every block. [The archive](results/writer.json) includes the codewords.

## Inputs, validation and reproduction

The [worm matrices](https://github.com/openworm/VarshneyEtAl2011/tree/3c684013b636d356b133a9bda09fbe27b79b7cbb)
come from [Varshney et al.](https://doi.org/10.1371/journal.pcbi.1001066).
The [larval fly archive](https://github.com/brain-networks/larval-drosophila-connectome/tree/15e065f5c29f08c96ccd64ea8fe0f51510629009)
contains Winding et al. supplementary data S1. The 2,952 rows include 346
without matching annotations, retained as an unknown class. This is the
larval brain dataset used in the prior comparison. It does not cover an adult
fly. See [source hashes and parsing](connectivity.py). Whole-network scope
includes all available nodes, including rows that have no outgoing contacts.

The [C scanner](blocks.c) compares 10000(ad−bc)² with 99(a²+b²+c²+d²)².
This is equivalent to the singular-value threshold since the product of
squared singular values is the squared determinant and t(1−t) increases for
t in [0,1/2], with t the smaller squared singular value divided by the sum.
The [gain check](check_scale.c) substitutes 2(ad+bc) for the sum of squares.
Independent SVD totals, transposed sparse-product counts, complete archive
regeneration and seed replay passed. The combined fly run used 199 draws
per control, the primary runs 999. The two fly censuses including shuffles
took about 89 and 90 seconds respectively, peaking below 900 MiB on this host.

With the pinned SAN checkout on PYTHONPATH as in the parent instructions,
run from the repository root. In the SAN repository itself set PYTHONPATH to
the repository root. Use Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3
and GCC. All paths below are temporary except the source directory.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
export INPUTS="$work/inputs"
cp -R benchmarks/neural_forms "$work/neural_forms"
cd "$work/neural_forms/whole"
mv results expected
for pair in 'blocks blocks' 'check_scale scale'
do
  set -- $pair
  nohup gcc -std=c11 -Wall -Wextra -Werror -O3 -march=native -fPIC -shared "$1.c" -o "$2.so"
done
for graph in worm gap fly all
do
  draws=999
  if [ "$graph" = all ]; then draws=199; fi
  nohup python -u census.py "$INPUTS" results "$graph" --draws "$draws" > "$work/$graph.log" 2>&1
done
nohup python check_scale.py "$INPUTS" results > "$work/scale.log" 2>&1
nohup python audit.py results > "$work/audit.log" 2>&1
nohup python -m unittest -v test_whole > "$work/tests.log" 2>&1
diff -qr -x '*_time.json' expected results
```

Each patterns archive contains ordered integer quadruples, frequencies,
one example per pattern and the node ID lookup vector. Each TSV stores one
network count per replicate in seed order. Timing files are machine-specific.
