# Six-neuron shared operators, 1 January 2027

Before scoring, fix the corpus and comparisons. Use every non-loop chemical
edge (whole worm, whole larval fly axon to dendrite), the largest absolute
6% of the 468 by 482 interlayer weights in each of the six trained digit RNNs
and their original initializations, and the largest absolute 3% of each
512 by 2048 MLP input matrix in Pythia-70M, final and step zero. Select by
absolute value, break ties reproducibly, keep signs. Densities are chosen
to obtain enough complete 3 by 3 blocks at each size. No raw between-domain
prevalence claim. Count the complete mask, then use a uniform sample without
replacement of at most 32,768 blocks per matrix for all primary comparisons.

Predefine six overlapping families. Approximate means relative matrix error
at most 0.10, including exact. Use optimal least squares in each family.

1. Rank one (any common weighted sum with output gains).
2. Equal inputs (all rows equal, a literal three-input sum with output gains).
3. Copies (all columns equal, a weighted sum copied without output gains).
4. Additive coefficients (row effect plus column effect).
5. Matched plus common (one gain on a permutation, one gain elsewhere).
6. Cyclic (a three-tap circular convolution allowing row or column reordering).

Count exact fits separately. For families 5 and 6 also require the distance
from the constant matrix to exceed 0.10 so uniform wiring cannot pass.
In every graph shuffle weights on fixed connections independently within
each sender and within each receiver, 399 draws per direction. Preserve
all block overlaps and use the same sampled positions for all draws.
Aggregate rates over seeds or layers with equal weight. A shared enrichment
requires passing in both directions in every named domain. Take the maximum
one-sided plus-one p across these requirements and Bonferroni over six forms.
Report animal-only, animal + digit RNN, and all-domain intersections separately.
Compare trained versus initialized excess over matched controls. A signature
at initialization is insufficient evidence of learning. Stratification by
cell type, unsigned controls, individual seed and layer results and functional
tests are exploratory. No inference from structure alone to neural computation.
