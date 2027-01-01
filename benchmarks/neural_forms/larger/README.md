# Which six-neuron patterns recur across brains and trained networks?

**One of six tested forms passed the shared enrichment test.** In some
3 × 3 blocks each weight is approximately a sender offset plus a receiver
offset, Wᵢⱼ ≈ aᵢ + bⱼ. The joint result was borderline after correction
(p = .045). The same structural test also passed for the initial digit
networks. These observations cannot establish a shared algorithm.

[Question](PROMPTS.md) · [Frozen protocol](PROTOCOL.md) · [Primary results](results/summary.json)
· [Full animal census](results/census.json) · [Follow-up checks](results/followup.json)
· [Prior 2 × 2 study](../whole/README.md)

## Meaning of the form

Let x be the three input signals. If the coefficients are exactly additive,
each local output contribution satisfies

$$
y_j = \sum_i a_i x_i + b_j\sum_i x_i,
\qquad y_j-y_k=(b_j-b_k)\sum_i x_i.
$$

Thus only two quantities are needed, a weighted sum and the ordinary sum.
Redistributing activity while keeping its sum fixed should leave the **output
differences** unchanged in the ideal linear block. That prediction can be
tested separately from a count pattern. Background inputs, inhibition,
nonlinearities and timing can all break it. Nothing here implies symbolic
addition. Even the roles of the two sums have a free choice of zero since
a constant can be added to all aᵢ and subtracted from every bⱼ.

## Primary comparison

A match has at most 10% relative Frobenius error under least-squares
projection. Shuffles hold the mask fixed and permute weights independently
within every sender or within every receiver. Entries below are percentages
of eligible blocks, averaged equally across seeds or layers for the ANN
panels. Comparisons are within each row. Sparsity and sign differ across rows.

| Matrix | Additive | Sender shuffle | Receiver shuffle | Larger one-sided p |
|---|---:|---:|---:|---:|
| Worm chemical | 0.986 | 0.457 | 0.514 | .0075 |
| Larval fly axon to dendrite, sampled | 1.877 | 0.290 | 0.458 | .0025 |
| Six digit RNNs after training | 2.508 | 1.621 | 1.672 | .0025 |
| Same six before training | 1.980 | 1.700 | 1.709 | .0050 |
| Pythia-70M, six MLP input projections | 3.595 | 2.592 | 0.713 | .0025 |
| Pythia-70M, step zero | 2.166 | 2.153 | 2.171 | .5050 |

The animal counts were 138/13,999 and 615/32,768 for the fixed test.
The initial RNN excess cautions against attributing all detected patterns
to training. Excess above the larger null mean increased in five of six
paired seeds. The networks share the digit task. Pythia is one small
language model. The six layers are strata in that model.

| Family | Worm | Fly | Trained RNN | Pythia | Corrected joint p |
|---|---:|---:|---:|---:|---:|
| Common weighted sum with output gains | 4.629% | 10.889% | 6.046% | 13.566% | 1 |
| Equal input weights per output | 0.107% | 0.238% | 0.848% | 0.571% | 1 |
| Identical output columns | 0.121% | 0.046% | 0.889% | 1.029% | 1 |
| Additive coefficients | 0.986% | 1.877% | 2.508% | 3.595% | .045 |
| Matched input plus common sum | 0.043% | 0.012% | 0.680% | 0.208% | 1 |
| Circular convolution, free ordering | 0.057% | 0.012% | 0.885% | 0.270% | 1 |

The last two tests exclude matrices within 10% of a constant. The cyclic
family allows two partitions into three disjoint matchings. The matched
family allows each of six matchings to have one gain and the remaining
entries another. Families overlap. A corrected p of 1 says the conjunction
failed, even if one panel was strongly enriched. For example, the broader
weighted-sum family failed in the worm at this larger size (p = .170).

The shared test is an intersection-union test. Take the largest inclusive
upper-tail permutation p across both shuffles and all required panels,
then apply Bonferroni over the six forms. Each primary p uses (1 + number
at least as large as observed)/400. For groups, compare the mean observed
rate with the mean of independently shuffled rates at each draw. Overlapping
blocks always share a single randomized edge value. The primary joint p is
limited by two of 399 worm receiver draws at or above the observed statistic.
Extending the same worm permutations to 4,999 gave .0068 on this contrast.
This is a precision check using the same data. It does not establish
independent replication.

### What survives further checks?

- Holding partner classes fixed as well gave upper p at most .0025 for
  additive blocks in both animals in the extended tests. Unannotated
  fly cells form one class. Neither control simultaneously holds both
  endpoint strengths or spatial location fixed.
- Excluding matches also explained by a shared weighted sum left 55 worm
  and 205 sampled fly blocks. The two ordinary null means were 10.9–12.9
  and 43.2–56.9. The corresponding fractions were 0.401% against
  0.247–0.249% in trained RNNs and 0.777% against 0.163–0.296% in Pythia.
  These are exploratory subtractions.
- Exact additive fits were rare. There were 16 in worm against 33.6–34.9
  expected and 5 in the fly sample against 4.6–4.8. No sampled signed RNN
  or Pythia block matched this formula exactly. The observed enrichment
  concerned approximate structure.

## Where in a fly?

The full scan found **1,579,178 of 78,130,399** eligible larval fly blocks
within tolerance (2.02%). We used the frozen sample for all null comparisons.
The complete scan counted 7,198 exact additive cases and 1,346 exact cyclic
cases. Examples were selected after screening and may occur by chance.

| Projection | All blocks | Additive | Within projection |
|---|---:|---:|---:|
| Three Kenyon cells to three mushroom body output neurons | 48,250,840 | 1,224,238 | 2.54% |
| All remaining blocks | 29,879,559 | 354,940 | 1.19% |

This projection supplied 77.5% of additive matches and 61.8% of all
opportunities. In the frozen sample the pathway had 487 matches against
60.5–107.1 expected, and the rest had 128 against 34.4–43.1. Thus the excess
also extends beyond this projection. These are counts of overlapping wiring
patterns in one reconstruction. They do not define a unique anatomical seat
of calculation or the fraction of neurons carrying it.

One striking **exact** fly count matrix has the form

$$
\begin{pmatrix}5&3&2\\2&5&3\\3&2&5\end{pmatrix}.
$$

Rows are 9583435, 9039416, 8297018 and columns are 7980369, 15480928,
6611100. The linear map commutes with a cyclic shift of its ports. Free
ordering was allowed, and cyclic forms failed the shared enrichment test.
One exact additive example has rows (11,3,6), (17,9,12), (10,2,5).
The [archive](results/census.json) gives source IDs, classes, all six
selected examples per animal and the SAN writer's decoded programs.
These examples use strong contacts by ranking first for distinction from
a simpler form for additive and cyclic hits, then by minimum and total count.
A 10% matrix threshold has no general guarantee on relative behavioral error.

For separate functional evidence in the **adult** fly, see
[Lyu et al., Nature](https://pmc.ncbi.nlm.nih.gov/articles/PMC11104186/).
Recordings and perturbations support vector computations in the central
complex during navigation. Those experiments concern a different life
stage and circuit. Their evidence is stronger than a match in anatomical
counts for identifying the actual operation.

## Where in a language model?

The largest additive excess above both null means was in Pythia's third
and fifth MLP input matrices (zero-based 2 and 4). Rates were 5.45% and
5.16%, against the larger respective null means of 1.50% and 2.83%.
Hidden units 1888 and 1167 participated in 1,147/1,786 and 1,030/1,691
hits in those layers. These are descriptive concentrations with heavy
overlap and no functional localization claim.

**A counterexample to fixed locations.** Multiply each MLP's preceding
LayerNorm scale and bias channel by the same chosen sign, and multiply the
corresponding input column of the MLP weight by that sign. For diagonal D
with ±1 entries, (W D)(D h) = W h exactly. The top-magnitude mask also stays
fixed. Across 99 coordinate choices, 47.6% of the original additive hits
survived on average. Total prevalence changed little (3.595% to 3.549%).
For the first choice, only 2,794 of 5,867 original matches remained and
every one of the 100 prompts had bit-identical full output logits.
The rank-one classification was invariant throughout. See
[the experiment](invariance.py) and [retention counts](results/invariance.json).
The mathematical object with a stable interpretation is the mapping and
its symmetries. Local coordinates may give several descriptions of it.

**Arithmetic probe.** A NumPy forward pass on all 100 prompts of the form
`a+b=` for decimal digits produced one correct next token, also one if
restricted to the 19 possible answers. The checkpoint gave almost no
baseline success to explain. Zeroing the union of edges in sampled additive
matches gave 2/100 unrestricted, versus 1–2 under twelve controls matching
the number of removed strong weights per input channel. Those controls
permit overlap and do not match output degrees. Full-vocabulary mean
negative log likelihood was 3.968 before, 4.809 after and 3.932–4.898 in
the controls. The probe gives no evidence for an arithmetic-specific role.
It covers one prompt style and model. The independent per-prefix attention
check reproduced batched logits within 0.0021 on four prompts. We used
float32 operations on the released half-precision weights and have not
cross-checked against a separate inference engine. [Raw probe](results/addition.json).

For evidence concerning different, larger LLMs, see
[Nikankin et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/8c5f30296296d2ae402ebbd09aaa9c12-Paper-Conference.pdf).
Their interventions implicate multiple attention and MLP components in
arithmetic. Our small model does not resolve how those systems operate.

## Reproduction and audit

The [animal files](../whole/connectivity.py) use the original worm chemical
matrix and all 2,952 larval fly rows, including unlabelled cells. Self-edges
are excluded. RNNs are the six [archived digit classifiers' bridges](https://github.com/jutaipal/self-abstracting-networks/blob/da18eb429d0d0584a29fe5ed7faace241a5eae88/connectome/run/train.py).
We re-created their initial bridges with the two flanking recurrent matrices
as byte checks. We used the [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m)
final checkpoint and six step-zero projection slices. [Inputs and hashes](sources6.py)
pin the exact revisions. No model was trained here.

All observed masks were counted by enumerating triples of neighbours,
sorting by shared triplet and counting ways to choose three partners.
Large populations used a uniform sample of 32,768 without replacement.
The full animal scan is separate. Thresholds select 6% of absolute RNN
bridge weights and 3% of absolute MLP input weights, retaining signs.
Every RNN seed and every language-model layer uses its own mask.
A complete graph conditioned on high magnitudes is a different population
from a contact matrix. The null tests keep this selection fixed.
There is no independent animal or language-model replicate here.

The scorer uses analytic projections in [C](operators.c). For rank one,
at most one eigenvalue of W Wᵀ can reach 99% of its trace. The determinant
of 0.99 trace(W Wᵀ) I − W Wᵀ is therefore nonpositive precisely when the
criterion holds. The other families use group means or double centering.
The SAN polynomial writer was run on illustrated exact matrices, verifying
all coefficients of the map xᵀWz. The family definitions were supplied.
They were not learned from the network by symbolic regression.

Run from this repository root with Python 3.12, NumPy 2.3.5, SciPy 1.17.0,
pandas 2.2.3 and GCC. The input fetch needs about 220 MB and supports
prepopulated files with matching hashes. Use the pinned SAN writer.

```bash
set -e
work=$(mktemp -d)
export INPUTS="$work/data" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup git init -q "$work/san"
nohup git -C "$work/san" sparse-checkout set san
nohup git -C "$work/san" remote add origin https://github.com/jutaipal/self-abstracting-networks.git
nohup git -C "$work/san" fetch --depth=1 --filter=blob:none origin 878930447a7d9df26be24dba5ac52a34d87971e9
nohup git -C "$work/san" checkout --detach FETCH_HEAD
cp -R benchmarks/neural_forms "$work/neural_forms"
cd "$work/neural_forms/larger"
mv results expected
export PYTHONPATH="$work/san:$PWD/..:$PWD/../whole"
for name in operators census6
do
  nohup gcc -Wall -Wextra -Werror -O3 -ffp-contract=off -fPIC -shared "$name.c" -o "$name.so"
done
for script in scan6 full stats behavior invariance
do
  nohup python -u "$script.py" "$INPUTS" results > "$work/$script.log" 2>&1
done
nohup python -m unittest -v test_larger > "$work/test.log" 2>&1
cmp expected/census.json results/census.json
cmp expected/summary.json results/summary.json
```

The five tests cover a brute-force enumeration, independent numeric
projections, empty support, exact cyclic recovery, re-evaluation of all
flags, 24 independent reference checks per matrix and replay of the first
three draws per primary direction. The full animal census was reproduced
byte for byte. The extended checks replay all primary draws on the trained
panels. Logits may vary slightly with BLAS.

Each matrix NPZ contains node IDs for both sides in `blocks`, sampled
lexicographic ranks, one byte of near and one of exact flags per block
(lowest bit first in protocol order), and null counts indexed by direction,
draw and family. Animal files additionally store node names and classes.
Follow-up files use additive, additive excluding pool, exact additive, pure
Kenyon to MBON and remainder counts. The last two columns are meaningful
only for fly. Seeds 76100, 76101 and 76102 with matrix index and, for nulls,
direction identify threshold ties, sampling and shuffles. Seeds 76103 and
76104 govern ablations and signs. Source-dependent unit tests use 76502.
