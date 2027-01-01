# What the contacts and frozen outputs can tell us about number

Follow-up on [the 3 × 3 study](../README.md) based directly on its pinned
animal inputs and language-model weights. No published behavioural
comparisons enter these results. See [questions and timing](DESIGN.md).
The earlier [data](../results) and [code](../) are unchanged.
All scores below are descriptive unless a specific test is identified.

## One output, complete incoming set

Use every non-self positive chemical input in the processed matrix
(279 worm and 2,952 larval fly neurons, axon to dendrite in fly).
Assume an active sender contributes one unit per contact and an inactive
sender contributes zero. Sum once, with no noise, dynamics or other input.
A fixed threshold per boundary must work for **every** subset. Sort incoming
weights. Let L(k) sum the k smallest and U(k) sum the k largest. Necessity
and sufficiency for counts zero through K in order are U(k) < L(k+1) for
each k below K. Both extremes are realizable. Stop at the first failure.
This is a constrained prefix calculation. It says nothing about the ability
to detect any larger count in isolation, to decode jointly across cells or
to count over time. A threshold bank is a hypothetical external decoder.

| Screen | Worm | Larval fly |
|---|---:|---:|
| At least three incoming senders | 226 | 2,417 |
| K at least three | 18 | 25 |
| Largest K | 8 | 7 |
| Neuron ID | ADAL | 9813188 (Kenyon cell) |
| Sorted weights | eight 1s | 5 5 5 6 6 6 7 |
| All subsets checked directly at maximum | 256 | 128 |
| Sender-shuffle mean maximum, 399 draws | 5.484 | 5.932 |
| Upper-tail p on maximum, including observed | .0900 | .2525 |
| Sender-shuffle mean number with K ≥ 3 | 8.341 | 18.850 |
| Upper-tail p on that number, exploratory | .0025 | .0600 |

The second control (within each receiver) leaves every multiset unchanged,
hence every K unchanged. Maxima are selected across all neurons and
compared with maxima after shuffling. Even estimates for a single
reconstruction are conditional on this edge mask, network processing and
noise model. In particular, countable fan-in by itself is weak evidence of
specialization. Equal weights give an exact linear count in ADAL. In the
fly the ranges of responses from count 0 to 7 are 0, 5–7, 10–13, 15–19,
21–25, 27–30, 33–35, 40. For a common gain changing across trials in
[1−g,1+g], the strict guarantee requires g below min over adjacent levels
of (L(k+1)−U(k))/(L(k+1)+U(k)). The critical points are 1/15 (worm)
and 1/26 (fly). These are analytical sensitivities, not measured noise.

## Two readouts on the same complete three-by-three blocks

For each block test all three output columns and all three pairwise
differences separately. Allow either sign for a difference, chosen once.
An exact counter needs three equal nonzero coefficients. A threshold
counter needs three strictly positive coefficients after a common sign
choice and the two smallest together must exceed the largest. This is
equivalent to the preceding interval test for K=3. Verify independently
by evaluating all eight states. A block is positive if **any** readout in
the named family passes. Single-output and difference tests overlap.

| Criterion | Worm / 13,999 | Sender / receiver means | Fly / 32,768 | Sender / receiver means | Adjusted shared p |
|---|---:|---:|---:|---:|---:|
| Single, exact | 2,326 | 4048.93 / 3707.60 | 1,981 | 2632.63 / 3104.61 | 1 |
| Single, ordered | 8,478 | 8225.48 / 8355.81 | 23,458 | 16933.41 / 19534.00 | 1 |
| Difference, exact | 170 | 220.77 / 207.73 | 404 | 238.94 / 263.57 | 1 |
| Difference, ordered | 1,640 | 809.36 / 1250.19 | 9,817 | 3395.58 / 5548.02 | .23 |

Counts with both ordered readouts were 1,394 and 8,879 in worm and fly,
respectively. Counts with only the difference were 246 and 938. Of the
approximate additive matches, 86 of 138 and 546 of 615 respectively
admit ordered differences (including exact). Fits were made in the same
matrices, so this subset description is not a test of independent evidence.
The common enrichment test is the maximum inclusive one-sided permutation
p over the two animals and both endpoint shuffles times four, capped at
one. Each block uses the same randomized edge as every overlapping block.
399 shuffles per direction as in the original scan. No shared result
survives. Full counts, flags and draws are in [counts.json](results/counts.json)
(bits from low to high follow table order). [maxima.json](results/maxima.json)
stores both global nulls in the order maximum K, number with K at least 3.

A difference removes common input but still scales with overall gain.
For the ideal additive matrix, the difference equals a constant times the
count. A genuinely relative readout y1/y2 cancels common gain. It cannot
strictly order 1, 2, 3 for all subsets of these positive contact blocks.
The ratio for several active inputs is a positive weighted average of
their singleton ratios, lying between their minimum and maximum.
This proof covers a single ratio and monotone thresholds only.
No human, behavioural or physiological data were used. A homology, a
two-system architecture or a behavioural counting ceiling is unidentified.

## Errors concealed by a good fit

The orthogonal additive projection is row mean + column mean − grand mean.
Compare every pair of outputs with each single input active in turn, using
integer ninths to avoid tie errors. A block counts once if at least one
strict ordering reverses. Zero margins are never reversals. Count a winner
change separately when both winners are unique. Any reversal occurred in
8/138 worm and 123/615 fly matches, a winner change in 3/138 and 42/615.
These overlapping blocks are not independent animals or observed decisions.
The smallest relative Frobenius error with a strict reversal in the frozen
fly sample was 3.26664%, block index 17502 (zero based). Rows of contacts
were (22,6,21), (22,8,21), (16,2,17). The third row under the fit becomes
(16⅔,2,16⅓). The first–third contrast goes from −1 to +⅓. The matrix fit
is dominated by shared levels. Decision fidelity depends on the margin.

## Language-model output

Frozen Pythia-70M, existing float32 NumPy forward, same tokenizer and weights
as [before](../README.md). Each letter has a preceding space. Examples
of exact prompt construction, with a newline before the last word, are

```text
Count A in: A B A A
Answer:
```
```text
Which is more common, A or B? A B A A
Answer:
```

No examples, tuning or generation. Evaluate the top next token, then the
largest score restricted to space-prefixed integers 0..length or the two
letters. A comparison across tasks is affected by different option counts.
The count assay used 528 prompts, 50 forced correct, zero unrestricted.
It includes 96 balanced lists. The subset of 432 non-tied prompts uses
exactly the same lists as majority. A constant reference chooses the
most frequent truth separately per length in the evaluation set, an
optimistic trivial baseline. On the matched subset it scores 48 correct,
compared with 50 for the model. No pair of different counts
was jointly solved across the 216 letter inversions (0/216). This
is a test of a single format and model, not a capacity limit.

For majority, 337/432 forced, 79/432 unrestricted. Six paired sign
differences against predicting the opposite give a descriptive two-sided
p=.03125 (p=1 for count) under exchangeability of signs across the six
letter pairs. This test cannot distinguish a frequency judgment from
positional shortcuts. Always taking the first letter gives 346/432. The
forced model agrees with it on 409/432, scoring 7/86 when it is wrong.
The initial lists are shared across pairs within the two tasks, and the
two orientations of each pattern are correlated. Never treat the prompts
as independent replicates of training.

Six disjoint symbol pairs in the follow-up cross leading position with
true majority. The same first two letters in reversed order give 26/132
changed answers. Holding both leading positions fixed and interchanging
the remaining letters to reverse the actual majority also gives 26/132
changed answers. These comparisons reuse the same 264 prompts and need
not involve the same errors. Forced accuracy is 158/264, with 92/132 when
the first letter wins and 66/132 when it loses. Unrestricted accuracy is
2/264. Both interventions affect answers. Pure first-letter copying and a
permutation-invariant majority algorithm each fail as complete accounts.
The change in overall accuracy between datasets also reflects a different
distribution of symbols and margins. Only within-pair changes isolate order.
Three-to-one proportions give 13/24, 28/48, 29/48, 32/48 for lengths
4,8,12,16. At fixed gap four the scores are 28/48, 28/48 and 28/48 for
8,12,16. This small design establishes no unique ratio or gap law.

## Verification and boundaries

Raw token IDs, choices, allowed logits and truth in [prompts.json](results/prompts.json)
and [swap.json](results/swap.json). Summaries in [answers.json](results/answers.json)
and [checks.json](results/checks.json). All models and external inputs are
pinned in the parent study. Seeds 77203 (prompts), 77204 (follow-up),
77205 (small validation subsets), 76102 (original permutations). Reuse
the parent environment and input cache. Run from this directory, with
INPUTS the absolute path to the verified data folder. No network if it is
populated. No need to overwrite any captured data.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
nohup gcc -O3 -fPIC -shared -o ../operators.so ../operators.c
nohup gcc -Wall -Wextra -Werror -O3 -fPIC -shared -o levels.so levels.c
for job in counts maxima prompt_test swap checks
do
  nohup python "$job.py" "$INPUTS" "$out" > "$out/$job.log" 2>&1
done
for name in counts maxima prompts answers swap checks
do
  cmp "results/$name.json" "$out/$name.json"
done
```

The generated matrices are checked against explicit binary patterns, sorted
bounds against brute force, integer projections against least squares and
batched attention against individual prefixes. BLAS implementations may
change logits. There is no independent inference-engine replication.
The question subjects, sites and prompts were chosen for illustration.
No actual reasoning errors in humans are predicted by this experiment.

## Future directions

* Obtain per-trial choices coupled to number, duration, area, item identity
  and position. Cross equal ratio with equal gap, reserve configurations
  and animals before training a decoder. Use held-out log loss.
* For the named cells vary input identity at fixed count and rescale common
  drive. Stop calling a readout a reliable count if adjacent ranges overlap.
  A sign reversal in a downstream comparison would test the margin account.
* In a larger frozen model test unseen alphabets, reordered options and
  rephrased prompts. A permutation-invariant readout should retain its
  decision under reordering and reverse it with the true majority.
