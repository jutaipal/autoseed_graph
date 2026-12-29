# Ur-Autoseed & Prediction-Guided Extremum Shifting (Pilot)

Experimental branch generalizing `autoseed_graph` to continuous visual graphs on a strict zero-homology Oxford-IIIT Pet split (`Train=2480`, `Val=600` unseen furry breeds, `Test=600` with `100` unseen hairless `Sphynx` + `Rot90` OOD).

## Progression Across Versions

1. **Ur-Autoseed v2 (`ur_autoseed_v2_experiment.py`):** Spatial-geometry-preserving null (`ag.permuted_labels`) + GPU Soft/Fuzzy Graph-PWM contraction over sparse NMS curvelet graphs.
2. **Prediction-Guided Extremum Shifting (`prediction_guided_autoseed.py`):** Verifies synthetic + real-vision math that moving maxima/minima jointly in the residual field of all features & weights beats both frozen unsupervised modes and independent marginal shifting.
3. **True Combined 1-Hop Control (`true_prediction_guided_ur_autoseed.py`):** Revealed the **homophily trap** (9/10 raw 1-hop `permuted_labels` peaks were trivial `c0==c1` smoothness repeats, letting random 1-hop motifs beat unsupervised 1-hop seeds under shifting).
4. **Improved Ur-Autoseed v3 (`ur_autoseed_v3_dyadic_gapped.py`):** Fixes the homophily trap + integrates **isometric log-polar dyadic gapped shells** ($r \in \{15, 30, 60\}\text{px}$, unit-spaced in $\log_2 r$, strictly additive/soft readout) + **Round-2 Residual Structural Rewiring** (prune weakest 25% + `autoseed_graph` local-max residual birth) + **Recursive Compositional Nesting (`L2→L3` competitive max/LSE)** + **Anti-Motif Craters**.
5. **Ur-Autoseed v4 / v4b (`ur_autoseed_v4_pure_geom_rootsift.py`, `ur_autoseed_v4b_clean_fusion.py`):** Tests **purely-geometric fixed edges** (`autoseed_graph.dyadic.screen_dyadic_motifs`, `shell ∈ {1,2,3}` with zero orientation content leaked onto fixed edges) + **exact `Rot90`-invariant (`r = 1.000`, node cosine `0.9998`) canonical local RootSIFT + Curvelet descriptors**. Confirms a **3.25× jump** in `k=3` FWER-significant gapped constellations (`4 → 13`) and a **`+9.7` Test AUC frozen win** over matched random (`V4_M1`: `0.645` vs `0.549`), while also revealing two important vision limits: (a) rotating dense `3×3` SIFT sub-grids by noisy local gradient peaks on textured fur adds rotational jitter that underperforms v3's smooth mirror-symmetric Curvelet+Color (`Val 0.75–0.78` vs `0.816`), and (b) unlike 1D causal sequences/music where a purely geometric shell is complete, purely radial 2D shells lose pairwise angular specificity (`|Δθ|`) once `L1`/shifting is added — leaving **v3 `M5` (`Val 0.816 / Test 0.681 / Rot90 0.680`)** as the strongest overall vision model.
6. **Ur-Autoseed v5 (`ur_autoseed_v5_pure_steerable.py`) — Anti-Rube-Goldberg Stripped-Down Control:** Removes all non-Autoseed add-ons (no `super_proj` neural layer, no craters, no Round-2 rewiring) and uses ONE unified `O(2)`-invariant circular-harmonic wavelet alphabet ($m \in \{0,1,2,3\}$, exact `Rot90 cos = 1.0000`). Pure frozen `k=2,3` (`V5_A1`, `p=58`) still beats both `k=1` monomers (`0.578` vs `0.550`) and matched random (`0.553`), but smooth harmonics yield very few FWER peaks (`0` het `k=2`, `4` `k=3`) and cap full `k=1+2+3` at `0.556` (tying random `0.564`). Together, v1–v5 establish the clean boundary: **pure** Autoseed (`p ≈ 52–54`, `v3 M2` / `v4 M1`) reliably reaches `0.645–0.650` Test & `Rot90` while beating matched random controls, whereas pushing toward 2012 `IFV+SPM` (`0.732`) on upright natural images requires non-Autoseed dense encoders (Fisher vectors / learned layers) rather than sharper motif separation.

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
| **v4 `M1` Frozen Pure-Geom Dyadic `autoseed_graph` `L2+L3`** | **52** | 0.725 | **0.645** | 0.210 | **0.645** (`1.000`) | **0.010** |
| *v4 `M3a` Matched Random Pure-Geom Control (Frozen)* | *52* | *0.675* | *0.549* | *0.120* | *0.549 (`1.000`)* | *0.003* |
| v4 `M7` Canonical RootSIFT-Curvelet `L1` FV Only | 1,569 | 0.781 | 0.652 | **0.540** | 0.652 (`1.000`) | **0.007** |
| v4 `M5` / `M6` Full Pure-Geom RootSIFT (Autoseed / Rand) | 1,882 | 0.773 / 0.763 | 0.608 / 0.641 | 0.440 / 0.440 | 0.608 / 0.641 (`1.000`) | 0.068 / 0.037 |
| v4b `M5` / `M6` Full Unwhitened + `SIM(2)` Macro (Autoseed / Rand) | 964 | 0.747 / 0.735 | 0.630 / 0.633 | 0.340 / 0.310 | 0.630 / 0.633 (`1.000`) | 0.020 / 0.028 |
| v5 `A0` Stripped Steerable Monomers `k=1` Only | 609 | 0.784 | 0.550 | 0.280 | 0.550 (`1.000`) | 0.005 |
| **v5 `A1` / `R1` Stripped Frozen `k=2,3` (Autoseed / Rand)** | **58** | 0.720 / 0.735 | **0.578** / 0.553 | 0.130 / 0.140 | **0.578** / 0.553 (`1.000`) | **0.002** / 0.002 |
| v5 `A4b` / `R4b` Stripped `k=1+2+3` Refined (Autoseed / Rand) | 717 | 0.773 / 0.760 | 0.556 / 0.564 | 0.210 / 0.270 | 0.556 / 0.564 (`1.000`) | 0.020 / 0.027 |
| *Reference: 241k End-to-End CNN* | *241k* | *—* | *0.664* | *0.290* | *0.662* | *0.133* |
| *Reference: 2005 HOG / 2012 IFV+SPM* | *1.6k / 15.4k* | *— / 0.898* | *0.683 / 0.732* | *0.540 / 0.320* | *0.648 / 0.625* | *0.067 / 0.055* |
