# Ur-Autoseed & Prediction-Guided Extremum Shifting (Pilot)

Experimental branch generalizing `autoseed_graph` to continuous visual graphs on a strict zero-homology Oxford-IIIT Pet split (`Train=2480`, `Val=600` unseen furry breeds, `Test=600` with `100` unseen hairless `Sphynx` + `Rot90` OOD).

## Progression Across Versions

1. **Ur-Autoseed v2 (`ur_autoseed_v2_experiment.py`):** Spatial-geometry-preserving null (`ag.permuted_labels`) + GPU Soft/Fuzzy Graph-PWM contraction over sparse NMS curvelet graphs.
2. **Prediction-Guided Extremum Shifting (`prediction_guided_autoseed.py`):** Verifies synthetic + real-vision math that moving maxima/minima jointly in the residual field of all features & weights beats both frozen unsupervised modes and independent marginal shifting.
3. **True Combined 1-Hop Control (`true_prediction_guided_ur_autoseed.py`):** Revealed the **homophily trap** (9/10 raw 1-hop `permuted_labels` peaks were trivial `c0==c1` smoothness repeats, letting random 1-hop motifs beat unsupervised 1-hop seeds under shifting).
4. **Improved Ur-Autoseed v3 (`ur_autoseed_v3_dyadic_gapped.py`):** Fixes the homophily trap + integrates **isometric log-polar dyadic gapped shells** ($r \in \{15, 30, 60\}\text{px}$, unit-spaced in $\log_2 r$, strictly additive/soft readout) + **Round-2 Residual Structural Rewiring** (prune weakest 25% + `autoseed_graph` local-max residual birth) + **Recursive Compositional Nesting (`L2→L3` competitive max/LSE)** + **Anti-Motif Craters**.

## Zero-Homology Oxford-IIIT Pet Results (Same Split Across All Rows)

| Model | Readout Params | Val AUC (unseen furry) | Test Clean (50% Sphynx) | Sphynx Recall | `Rot90` OOD (`logit r`) | `cat85` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| Flat `MWS-Autoseed` (global modes) | 24 | — | 0.506 | 0.040 | 0.506 | 0.022 |
| Ur-Autoseed v1 (sparse NMS, exact iso) | 66 | 0.671 | 0.554 | 0.080 | 0.567 (`0.492`) | 0.028 |
| Ur-Autoseed v2 (sparse NMS, spatial null + soft PWM) | 963 | 0.753 | 0.586 | 0.190 | 0.552 (`0.740`) | 0.060 |
| v2.5 1-Hop Pred-Guided `autoseed_graph` `L2+L3` | 35 | 0.785 | 0.594 | 0.350 | 0.605 (`0.976`) | 0.027 |
| **v3 `M1` Frozen Dyadic-Gapped `autoseed_graph` `L2+L3`** | **54** | 0.756 | 0.585 | 0.110 | 0.589 (`0.987`) | **0.003** |
| **v3 `M2` Pred-Guided Dyadic `autoseed_graph` `L2+L3`** | **54** | 0.796 | **0.650** | **0.480** | **0.648** (`0.963`) | 0.048 |
| *v3 `M3b` Matched Random Dyadic Control `L2+L3`* | *54* | *0.799* | *0.616* | *0.330* | *0.627 (`0.970`)* | *0.037* |
| **v3 `M4` Round-2 Rewired Dyadic `autoseed_graph` `L2+L3`** | **65** | 0.790 | **0.652** | 0.270 | **0.653** (`0.969`) | 0.055 |
| **v3 `M5` Full Ur-Autoseed v3 (Rewired + Rec + Craters + L1)** | **611** | **0.816** | **0.681** | **0.370** | **0.680** (`0.975`) | **0.030** |
| *v3 `M6` Matched Random Dyadic Full Control* | *611* | *0.800* | *0.634* | *0.280* | *0.644 (`0.977`)* | *0.035* |
| *Reference: 241k End-to-End CNN* | *241k* | *—* | *0.664* | *0.290* | *0.662* | *0.133* |
| *Reference: 2005 HOG / 2012 IFV+SPM* | *1.6k / 15.4k* | *— / 0.898* | *0.683 / 0.732* | *0.540 / 0.320* | *0.648 / 0.625* | *0.067 / 0.055* |
