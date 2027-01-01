# Can a pair of neurons share a calculation?

[Six-neuron study](larger/README.md) compares six mathematical forms across animals, digit RNNs and Pythia-70M.

[Whole worm and larval fly follow-up](whole/README.md) covers the complete networks and a check for differences in node strength.

The SAN writer recovered **|x₀ + x₁|** from 96 queries to a two-ReLU network.
In six trained RNNs, **414 of 771** small blocks could be approximated
by a shared weighted sum within 10% relative matrix error. The worm
connectome contained **68 exact examples** in 1,057 blocks, a count consistent
with shuffled weights. This pilot tests local algebra. It cannot infer a
physiological transfer function from synapse counts.

[Protocol](PROTOCOL.md) · [Writer interface](writer.py) · [Evaluator](pilot.py)
· [Primary results](results/summary.json) · [Exploratory checks](results/sensitivity.json)

## What was identified

**A nonlinear function from observations.** The hidden activities were
ReLU(2x₀ + 2x₁) and ReLU(−3x₀ − 3x₁). The readout weights were 1/2 and 1/3.
For s = x₀ + x₁, the readout is max(s,0) + max(−s,0) = |s|.
Only (x,y) entered the existing UniversalMathGraphProjector. Its vocabulary
already includes addition and absolute value. Iterative deepening returned
their composition. Smooth residuals and table memorisation were disabled.
None of 99 permutations met the same 1e−8 fitting tolerance. This demonstrates
recovery on a planted example. Many programs can agree on a finite sample.

| Independent inputs | Writer RMSE | Writer max error | Affine RMSE | Affine fraction with error > 0.1 |
|---|---:|---:|---:|---:|
| 512 inside [−1,1]² | 5.64e−17 | 2.22e−16 | 0.492 | 87.5% |
| 512 with both absolute coordinates in [1,4] | 3.03e−16 | 1.78e−15 | 3.274 | 95.5% |

**An exact local expression from wiring.** For source signals x₀ and x₁ and
a matrix W with senders in rows, introduce two formal output selectors z₀ and z₁.
Compile the polynomial xᵀWz using the original [SAN split writer](https://github.com/jutaipal/self-abstracting-networks/blob/878930447a7d9df26be24dba5ac52a34d87971e9/san/hasa/polynomial_graph.py).
Setting z to either coordinate vector reads one output. Multiplication by z
encodes the two channels in a scalar polynomial. The neural layer itself
can be entirely linear. One shared scalar suffices precisely when W is rank
one, because then W = uvᵀ and xᵀWz = (xᵀu)(vᵀz). Conversely, that product
forces proportional columns. The writer searches all seven unordered cuts.
The input versus output cut was fixed for scoring. We checked its rank by
the determinant and checked all decoded coefficients over the rationals.

For example, in the [Varshney et al. dataset](https://doi.org/10.1371/journal.pcbi.1001066),
AVM has 6 chemical contacts to each of AVBL and AVBR and PVR has 4 to each.
The writer produced **(6x_AVM + 4x_PVR)(z_AVBL + z_AVBR)** in 83 bits
versus 94 for the best direct/Horner candidate. This is block 981
(zero-based) in the worm archive. The sign of each contribution, synaptic
gain, other inputs and time dependence are unknown. Changing the sign of
one entry can break exact sharing while leaving counts unchanged.

**Approximate sharing in trained networks.** Let e = σ₂ / ‖W‖F, the relative
Frobenius error of the best rank-one approximation. We used the smaller
singular value computed via the determinant and independently verified it
by SVD. This is an external approximate diagnostic. The exact writer found
no rank-one blocks in the unrounded ANN weights. The error criterion e ≤ 0.10
bounds local matrix error. It gives no uniform bound on relative response
error near cancellation and says nothing about digit accuracy.

## Frozen screen

Data follow [bridge.py](https://github.com/jutaipal/self-abstracting-networks/blob/da18eb429d0d0584a29fe5ed7faace241a5eae88/connectome/run/bridge.py).
Use the [OpenWorm matrices](https://github.com/openworm/VarshneyEtAl2011/tree/3c684013b636d356b133a9bda09fbe27b79b7cbb)
and the source's S and I class codes. The 76 by 82 S-to-I matrix has 374
occupied positions. Keep the 374 largest absolute interlayer weights per
digit RNN, retaining signs. A block consists of two rows and two columns
with all four positions occupied. These are contributions to preactivation
in a larger recurrent network. The mask selects which blocks to inspect.
No model was refit or altered.

| Matrix | Blocks | e ≤ 0.10 | Exact | Sender shuffle mean | Receiver shuffle mean | Upper p, sender / receiver |
|---|---:|---:|---:|---:|---:|---:|
| Worm | 1,057 | 479 | 68 | 449.7 | 449.2 | .069 / .053 |
| 8101 | 138 | 74 | 0 | 60.7 | 60.1 | .017 / .016 |
| 8102 | 119 | 53 | 0 | 48.0 | 49.1 | .191 / .264 |
| 8103 | 118 | 70 | 0 | 52.3 | 52.4 | .002 / .003 |
| 8104 | 133 | 66 | 0 | 58.6 | 59.1 | .111 / .137 |
| 8105 | 115 | 65 | 0 | 49.7 | 50.2 | .009 / .005 |
| 8106 | 148 | 86 | 0 | 65.4 | 63.1 | .001 / .002 |

Each null permutes values within every row or within every column of
the fixed support. All rectangles sharing an edge see the same permuted
value. Each control preserves the full weight multiset at one end.
Neither control preserves both ends' strengths or bilateral dependence
simultaneously. The table gives unadjusted (1 + exceedances) / 1000 for
999 draws. After Bonferroni correction across 14 primary tests, only 8103
(.028, .042) and 8106 (.014, .028) pass both at .05. These Monte Carlo
estimates have limited resolution near the cutoff. Treat the six seeds as
replicates on one task and split. There is no pooled independence test.

The ANN fraction is 53.7% versus 43.4% and 43.3% from the null totals.
Removing ANN signs increases the fraction to 681/771. Matched edge counts
cannot make signed ANN and unsigned anatomical weights directly comparable.
The worm's 68 exact cases compare with means of 69.0 and 61.5
(descriptive upper p = .563 and .252). Excluding rectangles containing a
putative left/right pair by name leaves 368/827 near matches against means
354.2 and 355.8, and 51 exact against 55.4 and 47.5. These results leave
enrichment in the worm unresolved. Block abundance itself was held fixed.

**Cost check.** Overlapping blocks are encoded separately. Direct,
best direct/Horner and split-enabled totals were 147,104, 117,298 and
116,084 bits for the worm. Split search improved 176 blocks, sometimes
through other algebraic cuts. ANN totals were 392,382, 283,125 and
283,125 bits, with zero strict split gains. Summing local codes double
counts edges and excludes identifiers. This does not measure whole-matrix
compression. All 1,828 blocks survived exact readback. The largest numerical
discrepancy on 64 additional probes per distinct matrix was 2.85e−14 or less.

## Follow-up after seeing the primary results

[Initialization and sign checks](sensitivity.py) replay the first four draws of
[train.py](https://github.com/jutaipal/self-abstracting-networks/blob/da18eb429d0d0584a29fe5ed7faace241a5eae88/connectome/run/train.py).
Both flanking recurrent matrices must match the saved initial values bit
for bit. Re-selecting the top 374 edges at initialization gave 312/753
(41.4%) near matches. All six fractions increased after training, by
0.31 to 22.3 percentage points. Locations change, so these are distribution
comparisons only. The original null tests condition on the trained masks.

For a stricter form, require an even number of negative signs and replace
each magnitude by the block mean. This restricts the operation to a scaled
sum or difference, copied with equal or opposite output signs. Within the
same error allowance there were 177/753 initial and 222/771 trained examples.
In seed 8106, the contributions of units 50 and 60 to units 20 and 74
both approximate **−0.266(x₅₀ + x₆₀)** with 1.29% relative matrix error
using the unrounded gain. This is a deliberately selected illustration.
The template was supplied in this follow-up and encoded by the writer.

**Open question.** Does a shared sum predict responses under perturbation?
This screen stops at the local preactivation. A useful next test would freeze
a block chosen by weights, perturb the two inputs along its proposed null
direction and compare the two output responses with matched control pairs.
An independent functional readout would be needed for the worm. Calibration
and classification metrics are inapplicable to this algebraic screen.

## Reproduce

Use Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Run from the repository
root. The input loader verifies eight file digests. Source data remain
upstream. The two output folders should be fresh.

```bash
set -e
work=$(mktemp -d)
nohup git clone --filter=blob:none --sparse --no-checkout --depth 1 -b math-graph-neural-pilot https://github.com/jutaipal/self-abstracting-networks.git "$work/san"
nohup git -C "$work/san" sparse-checkout set san tests benchmarks/polynomial_graph
nohup git -C "$work/san" fetch --depth=1 --filter=blob:none origin 878930447a7d9df26be24dba5ac52a34d87971e9
nohup git -C "$work/san" checkout --detach FETCH_HEAD
export PYTHONPATH="$work/san" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup python -m unittest discover -s "$work/san/tests" -p 'test_polynomial*.py' > "$work/san-tests.log" 2>&1
cd benchmarks/neural_forms
nohup python -m unittest -v test_pilot > "$work/local-tests.log" 2>&1
nohup python sources.py "$work/inputs" > "$work/data.log" 2>&1
nohup python pilot.py "$work/inputs" "$work/replay" > "$work/pilot.log" 2>&1
nohup python sensitivity.py "$work/inputs" "$work/replay" > "$work/check.log" 2>&1
for f in results/*.json.gz results/summary.json results/sensitivity.json
do
    cmp "$f" "$work/replay/${f#results/}" || exit 1
done
```

The 24 existing polynomial tests and six local tests passed. All numerical
archives and summaries reproduced byte for byte here. Timing is excluded.
The primary run took 54.2 s and peaked at 62,704 KiB on this Linux host.
Random seeds 74201–74204 set discovery, permutations and both toy test sets.
Null seeds are [74205, network ID or 0, axis], numerical probes use 74206.
Each compressed network JSON stores zero-based source/target IDs, weights,
a dictionary of codewords and decoded expressions, block indices, relative
errors and every paired count vector. The first two counts are near and exact.
The worm adds near and exact after homolog exclusion. The toy archive stores
the discovery and test tables, label permutations and their outcomes. The
sensitivity archive stores both sets of block IDs, signs, gains and errors.
