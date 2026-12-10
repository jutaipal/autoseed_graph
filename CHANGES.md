# Changes

## v0.1.0 (2026-12-10)

First release, experimental.

- `kmer_nd`: patches of any shape in d-dimensional symbol grids; Huddinge-1 local maxima (one
  substitution or one-cell shift), optional flip/axis-swap symmetry, enrichment over background.
- `graph_motifs`: connected induced k-node fragments of labelled, signed digraphs (ESU enumeration,
  exact canonical form); local maxima under one-relabel / one-node-swap neighbours (reduces to the
  Huddinge neighbourhood on sequences); `grow` from k0 to k_max with exact counts; scores `ratio` and
  `excess` (+ `z_min`); nulls `randomized` (grouped, frozen edges), `randomized_reciprocal`,
  `permuted_labels`; `fragment_arrays`.
- `fastmotifs`: C/OpenMP core giving identical results to `graph_motifs.count_fragments` / `grow`,
  plus `occurrences` and hash-partitioned counting (`n_parts`); built at install time, serial
  without OpenMP, optional (pure Python otherwise).
- Tests (pytest, about 1 min): brute-force checks of neighbours, enumeration, canonical forms,
  1D reduction, C = Python, null models, input validation.
- Examples: XOR/OR multilayer networks, C. elegans, FlyWire optic lobe.
