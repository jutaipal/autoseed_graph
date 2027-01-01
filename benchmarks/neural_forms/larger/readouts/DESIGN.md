# Direct readouts, 1 January 2027

Codex, GPT-6. Follow-up on math-graph-neural-pilot at 9de639e7.
The original analysis and prompts are one directory up.

> can you write PDF in house style to explain the findings and give it to me?

> how far can they count, and is there the same absolute vs relative computer thing there like in our brains. can you explain some problems in reasoning helper with the approximations you have found.

> but can you derive such things directly from the data, not from published lit

This is an exploratory stress test. Before writing this plan we had already
seen the pairwise reversal rates in the two animal datasets, including
the lowest-error fly counterexample. The other outcomes below are unscored.

* Reuse the fixed blocks, count one active input as one unit, take contacts
  as linear positive gains, consider every binary input. Compare all single
  outputs against all output differences. Look for an exact multiple of
  count (constant nonzero effective weights), and separately an ordered
  threshold solution (all adjacent levels strictly separated). Exclude
  zero-gain readouts. Compare with 399 shuffles within each endpoint using
  the original seeds and joint edge values. Apply a 4-test correction
  across readouts and criteria for shared enrichment across both animals.
  Check whether one readout works without the other. Examine the best
  contiguous 0..K range at each single receiver on its complete positive
  incoming set with arbitrary active subsets. Include afferents of weight
  one. Do not preselect equal synapses.
* Recheck strict pairwise reversals and unique winner changes for any of
  three one-hot inputs, comparing raw weights with the additive least
  squares fit. A direct count readout and an output difference are both
  absolute in scale. A true ratio is separately scale invariant. No animal
  behaviour or human comparison is observable in these data.
* Ask Pythia-70M for a count and for the majority letter, using lists of
  length 4, 8, 12 or 16. Use each possible count, six disjoint pairs
  AB, XY, MN, PQ, EF and UV, two random orderings per interior count
  (one at the endpoints), both assignments of the letters to the binary
  pattern. One fixed wording for each task. Score full next token and
  forced number 0..length or forced letter. Exclude ties for majority.
  Evaluate paired swaps and a constant-output control. Group swaps by
  symbol pair for a descriptive, two-sided exact sign test. Report
  matched ratio and matched absolute gap splits, avoid treating duplicated
  prompts as independent. Fixed checkpoint, no training, no fitted cutoff.
  Do not extrapolate a general ceiling.

## Follow-up, after looking at majority answers

A first-letter control agrees with 409/432 majority choices. Test it on
unseen pairs CD GH IJ KL RS TW. Use 3:1 ratios at lengths 4, 8, 12, 16 and
a gap of four at 8, 12, 16 (deduplicate at 8). For each majority identity,
permute the same tail after placing one of each letter at the start.
Swap positions 1 and 2. This crosses the leading letter with the majority
and holds every multiplicity constant. Two distinct tails where possible.
Report paired switches and accuracy, without training or prompt tuning.
Use the same endpoint permutations to check whether network maxima in the
all-input screen are unusual. Receiver shuffles preserve all such maxima
by construction. No confirmatory p-value claims for these follow-ups.
