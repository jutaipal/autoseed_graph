"""autoseed_graph: Autoseed-style local-maximum motif discovery in grids and graphs.

Lineage: Huddinge-distance local maxima of k-mer counts (Nitta et al. 2015 eLife;
Autoseed, Toivonen et al. 2020) and motifscan (feature-keeping nulls, excess scoring),
generalised from sequences to d-dimensional grids (kmer_nd) and labelled directed
graphs (graph_motifs; C/OpenMP core in fastmotifs).
"""
__version__ = "0.1.8"

from . import kmer_nd, graph_motifs, shoulders, pwm_grow, dyadic, layer_cake, hierarchical_pwm
from .graph_motifs import (canonical, count_fragments, local_maxima, grow, randomized,
                           randomized_reciprocal, randomized_undirected, permuted_labels,
                           fragment_arrays, collapse_twins)
from .shoulders import (screen_motifs, empirical_null_stats, StreamingNullStats,
                        edit_neighbours, parallel_squares, graph_pwm, graph_pwms,
                        core_extensions, graph_attachment_rates, motif_families)
from .pwm_grow import grow_pwm
from .dyadic import (dyadic_shell_graph, permute_fibers, is_homotypic_local, filter_homotypic,
                     soft_graph_pwm_scores, screen_dyadic_motifs,
                     fit_graph_layer_cake, predict_graph_layer_cake)
from .layer_cake import (cmi_screen_binary, cmi_screen_multiclass, cmi_screen_gaussian,
                         layer_cake_fit_binary, layer_cake_fit_multiclass, layer_cake_fit_gaussian,
                         crystal_fluid_mdl_gate, hypersphere_denoise_1edit,
                         compress_feature_hypersphere)
from .hierarchical_pwm import (fit_hierarchical_pwm, predict_hierarchical_pwm,
                               transform_hierarchical_pwm, huddinge_local_maxima_1d,
                               grow_monomer_pwm, score_monomer_pwm,
                               grow_bipartite_pwm, score_bipartite_pwm)

try:  # C/OpenMP core, built at install time (setup.py); optional
    from . import fastmotifs
except Exception as _e:  # pragma: no cover
    fastmotifs = None
    _fast_error = _e
