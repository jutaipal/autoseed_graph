# A two-input, two-output test of the SAN math–graph writer

Frozen pilot, 1 January 2027. Base 06bcc195. No changes to shared code.

1. Ask the existing projector to recover the input-output map of two opposing
   ReLUs, with and without a scalar-output shuffle. Check a linear baseline,
   unseen inputs and extrapolation. No lookup or residual counts as recovery.
2. Use the S to I chemical synapse counts from the Varshney worm data and all
   six digit RNN bridge matrices from SAN connectome-extension at da18eb42.
   Use the same class definitions and edge budget as bridge.py at cut 1.
   Take all fully populated 2 by 2 rectangles in this mask. Keep signed,
   unrounded weights. No threshold changes after seeing results.
3. Write the local map as x^T W z with two independent readout coordinates z.
   Use the original SAN polynomial writer to search partitions. Verify the
   input versus readout rank by an independent determinant check, the decoded
   coefficients exactly and the outputs on unseen probes numerically. Compare
   with the writer's direct and Horner-only alternatives. No fitted biological
   dynamics, no assumption of a multiplicative synapse.
4. Primary screen for approximate pooling: at most 10% relative Frobenius
   error under best rank-one approximation. Report exact sharing separately.
   Randomise nonzero edge values within each sender or within each receiver,
   holding locations fixed (999 whole-mask permutations per control,
   inclusive upper tail with plus one, Bonferroni over 7 x 2 tests).
   Keep overlaps intact. Check sensitivity to unsigned ANN magnitudes and to
   removing worm rectangles with a left/right homologous pair. Record all
   seeds and draws. No independent-population or whole-network accuracy claims.
