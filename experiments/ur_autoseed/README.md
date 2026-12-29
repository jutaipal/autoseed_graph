# Ur-Autoseed & Prediction-Guided Extremum Shifting (Pilot)

Experimental branch testing two generalizations of `autoseed_graph` on continuous visual graphs (strict zero-homology Oxford-IIIT Pets: `Train=2480`, `Val=600` unseen furry breeds, `Test=600` with `100` unseen hairless `Sphynx` + `Rot90` OOD):

1. **Ur-Autoseed v2 (`ur_autoseed_v2_experiment.py`):** Replaces non-spatial edge swaps and brittle exact-isomorphism matching with `autoseed_graph.permuted_labels` (fixed 2D spatial wiring) + GPU Soft/Fuzzy Graph-PWM matrix-trace contraction over smooth `SIM(2)` Gaussian-RBF edge channels.
2. **Prediction-Guided Autoseed (`prediction_guided_autoseed.py`):** Tests the mathematical hypothesis that optimal feature maxima/minima in joint weighted feature space sit at **different positions** than either unsupervised density modes or independent marginal class-contrast peaks:
   $$\nabla_{\mu_m}\mathcal{L} = w_m\,\mathbb{E}\!\Big[(\hat{y}(x) - y)\,\nabla_{\mu_m}\phi(x;\mu_m)\Big] = 0.$$

## Results Summary

### Part A — Exact Synthetic Ground Truth (`prediction_guided_autoseed_summary.json`)
| Method | Test AUC | Test NLL | Same-Sign Peak Distance |
| :--- | :---: | :---: | :---: |
| Unsupervised Density Peaks | 0.8820 | 0.4593 | 1.391 |
| Independent Marginal-Shifted Peaks | 0.8603 *(worse)* | 0.4958 | — |
| **Joint Prediction-Guided Autoseed** | **0.9272** | **0.3443** | **2.725** *(repulsion!)* |

### Part B — Zero-Homology Oxford-IIIT Pets (Same Split Across All Rows)
| Model | Val AUC (furry) | Test Clean (50% Sphynx) | `Rot90` OOD AUC (`logit r`) | `cat85` |
| :--- | :---: | :---: | :---: | :---: |
| Ur-Autoseed v1 (sparse NMS, exact iso, edge-swap) | 0.671 | 0.554 | 0.567 (`r=0.492`) | 0.028 |
| Ur-Autoseed v2 (sparse NMS, spatial null + soft PWM) | 0.753 | 0.586 | 0.552 (`r=0.740`) | 0.060 |
| Dense 8×8 Frozen Unsupervised Ur-Autoseed | 0.781 | 0.612 | 0.619 (`r=0.974`) | 0.043 |
| Dense 8×8 Independent Marginal-Shifted Peaks | 0.777 *(worse)* | 0.611 *(worse)* | 0.618 (`r=0.974`) | 0.043 |
| **Dense 8×8 Joint Prediction-Guided Ur-Autoseed** | **0.806** | **0.649** | **0.651** (`r=0.978`) | **0.033** |
| *Reference: 2005 HOG / 2012 IFV+SPM / 241k E2E CNN* | *— / 0.898 / —* | *0.683 / 0.732 / 0.664* | *0.648 / 0.625 / 0.662* | *0.067 / 0.055 / 0.133* |
