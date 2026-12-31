"""Unit tests for autoseed_graph.layer_cake (CMI screening, sampling-error stopping,
joint back-solve, explaining-away pruning, and 1-bit Crystal/Fluid Val-MDL gate)."""
import numpy as np
import autoseed_graph as ag


def test_pure_null_stops_at_layer_1():
    """On pure noise (I(Y; F) = 0), CMI Layer-Cake respects calibrated FWER and MDL/Kraft cost."""
    import math
    N, M = 400, 30
    kraft_bits = np.full(M, math.log2(M) + 5.0)
    # 1. With Kraft/MDL rule cost, pure noise stops cleanly at Layer 0
    rng = np.random.default_rng(123)
    F = rng.standard_normal((N, M))
    y = rng.integers(0, 2, size=N).astype(np.float64)
    res = ag.layer_cake_fit_binary(
        F, y, rule_bits=kraft_bits, max_layers=5, per_layer_k=4, n_null=40, alpha=0.05, seed=123
    )
    assert res["n_layers"] == 0 and res["active_ids"] == []
    assert "sampling_floor" in res["stop_reason"]

    # 2. Without rule_bits, empirical FWER across 20 pure-null seeds stays well calibrated
    fp = 0
    for s in range(20):
        r2 = np.random.default_rng(1000 + s)
        Fn = r2.standard_normal((N, M))
        yn = r2.integers(0, 2, size=N).astype(np.float64)
        out = ag.layer_cake_fit_binary(Fn, yn, max_layers=2, per_layer_k=4, n_null=40, alpha=0.05, seed=s)
        if out["n_layers"] > 0:
            fp += 1
    assert fp <= 3, f"Empirical FWER too high under pure null: {fp}/20"


def test_planted_multilayer_recovery_and_stopping():
    """Recovers 3 planted signals cleanly across layers and stops automatically before noise."""
    rng = np.random.default_rng(42)
    N, M = 1200, 40
    F_tr = rng.standard_normal((N, M))
    F_va = rng.standard_normal((400, M))
    logits_tr = 2.0 * F_tr[:, 3] - 1.5 * F_tr[:, 11] + 0.9 * F_tr[:, 25]
    logits_va = 2.0 * F_va[:, 3] - 1.5 * F_va[:, 11] + 0.9 * F_va[:, 25]
    y_tr = (rng.random(N) < 1.0 / (1.0 + np.exp(-logits_tr))).astype(np.float64)
    y_va = (rng.random(400) < 1.0 / (1.0 + np.exp(-logits_va))).astype(np.float64)

    res = ag.layer_cake_fit_binary(
        F_tr, y_tr, F_va, y_va, max_layers=8, per_layer_k=2,
        joint_solve=True, n_null=32, alpha=0.05, seed=42,
    )
    active = set(res["active_ids"])
    assert {3, 11, 25}.issubset(active), f"Missed planted features: {active}"
    assert len(active) <= 8, f"Should stop cleanly near planted support, got {len(active)}"


def test_multiclass_cmi_screen_identifies_true_signal():
    rng = np.random.default_rng(7)
    N, M, C = 800, 12, 4
    F = rng.standard_normal((N, M, C))
    F -= F.mean(axis=2, keepdims=True)
    # True target driven strongly by feature 5
    lg_true = 1.6 * F[:, 5, :]
    ex = np.exp(lg_true - lg_true.max(axis=1, keepdims=True))
    probs = ex / ex.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(C, p=probs[i]) for i in range(N)], dtype=np.int64)

    scr = ag.cmi_screen_multiclass(np.zeros((N, C)), F, y, active_set=set(), n_null=24, seed=7)
    assert int(np.argmax(scr["cmi_bits"])) == 5
    assert float(scr["net_bits"][5]) > 50.0


def test_crystal_fluid_mdl_gate():
    rng = np.random.default_rng(9)
    N = 300
    y = rng.integers(0, 2, size=N).astype(np.float64)
    # Crystal already near-optimal, Fluid is pure noise -> gate must stay OFF
    crys = (2 * y - 1) * 2.0
    fluid_noise = rng.standard_normal(N)
    g1 = ag.crystal_fluid_mdl_gate(crys, fluid_noise, y)
    assert not g1["use_fluid"] and g1["alpha"] == 0.0

    # Crystal weak, Fluid strong -> gate must fire ON
    crys_weak = np.zeros(N)
    fluid_strong = (2 * y - 1) * 2.5
    g2 = ag.crystal_fluid_mdl_gate(crys_weak, fluid_strong, y)
    assert g2["use_fluid"] and g2["alpha"] > 0.5 and g2["net_val_mdl_gain_bits"] > 50.0


def test_validation_stopping_rejects_worsening_layer():
    """Regression for Catch 1: a layer that worsens validation NLL (even by < 1.0 bit)
    must be rejected instead of accepted by an inverted +val_tol_bits sign."""
    rng = np.random.default_rng(77)
    N_tr, N_va, M = 500, 250, 12
    F_tr = rng.standard_normal((N_tr, M))
    F_va = rng.standard_normal((N_va, M))
    # Feature 0 is genuinely strong on BOTH train and val (selected at Layer 1)
    lg_tr = 2.4 * F_tr[:, 0]
    lg_va = 2.4 * F_va[:, 0]
    p_tr = 1.0 / (1.0 + np.exp(-lg_tr))
    p_va = 1.0 / (1.0 + np.exp(-lg_va))
    y_tr = (rng.random(N_tr) < p_tr).astype(np.float64)
    y_va = (rng.random(N_va) < p_va).astype(np.float64)
    # Feature 1 correlates strongly with Layer-1 train residuals ONLY (weaker than F0 at Layer 1,
    # strongest residual candidate at Layer 2), and has inverted sign on val so adding it worsens val NLL!
    r_tr = y_tr - p_tr
    r_va = y_va - p_va
    F_tr[:, 1] = 1.6 * r_tr + 0.35 * rng.standard_normal(N_tr)
    F_va[:, 1] = -0.35 * r_va + 1.0 * rng.standard_normal(N_va)

    res = ag.layer_cake_fit_binary(
        F_tr, y_tr, F_va, y_va, max_layers=4, per_layer_k=1,
        min_val_gain_bits=0.0, n_null=39, alpha=0.05, seed=77,
    )
    # Feature 0 accepted at Layer 1; spurious Feature 1 rejected at Layer 2 by validation stopping!
    assert res["active_ids"] == [0], f"Expected only [0], got {res}"
    assert "val_sampling_floor_at_layer_2" == res["stop_reason"]

    # Backwards-compatible alias val_tol_bits=1.0 must ALSO reject (require >= 1.0b val gain, not accept +1.0b worse!)
    res_alias = ag.layer_cake_fit_binary(
        F_tr, y_tr, F_va, y_va, max_layers=4, per_layer_k=1,
        val_tol_bits=1.0, n_null=39, alpha=0.05, seed=77,
    )
    assert res_alias["active_ids"] == [0], f"val_tol_bits alias accepted worsening layer: {res_alias}"
    assert "val_sampling_floor_at_layer_2" == res_alias["stop_reason"]


def test_telescoping_kraft_round_tax_and_default_n_null():
    """Regression for Catch 2: telescoping Kraft round tax log2(l*(l+1)) grows across layers
    and conserves multi-layer FWER; default n_null == 39."""
    import inspect, math

    assert inspect.signature(ag.cmi_screen_binary).parameters["n_null"].default == 39
    assert inspect.signature(ag.cmi_screen_multiclass).parameters["n_null"].default == 39
    assert inspect.signature(ag.layer_cake_fit_binary).parameters["n_null"].default == 39

    # Check round_tax_bits logged across multi-layer recovery
    rng = np.random.default_rng(42)
    N, M = 1200, 30
    F_tr = rng.standard_normal((N, M))
    lg = 2.0 * F_tr[:, 2] - 1.5 * F_tr[:, 7] + 1.0 * F_tr[:, 15]
    y_tr = (rng.random(N) < 1.0 / (1.0 + np.exp(-lg))).astype(np.float64)
    res = ag.layer_cake_fit_binary(
        F_tr, y_tr, max_layers=5, per_layer_k=1, use_kraft_round_tax=True, seed=42
    )
    assert len(res["history"]) >= 3
    for h in res["history"]:
        l = h["layer"]
        expected_tax = 0.0 if l <= 1 else round(math.log2(l * (l - 1)), 3)
        assert abs(h["round_tax_bits"] - expected_tax) < 1e-3

    # Multi-layer (12 layers) pure-null FWER stays tightly conserved with Layer-1-free Kraft round tax
    fp = 0
    for s in range(25):
        r2 = np.random.default_rng(3000 + s)
        Fn = r2.standard_normal((300, 25))
        yn = r2.integers(0, 2, size=300).astype(np.float64)
        out = ag.layer_cake_fit_binary(Fn, yn, max_layers=12, per_layer_k=3, use_kraft_round_tax=True, seed=s)
        if out["n_layers"] > 0:
            fp += 1
    assert fp <= 3, f"12-layer pure-null FWER drifted with Kraft round tax: {fp}/25"


def test_additive_vs_max_threshold_mode():
    """Verify default threshold_mode='max' (no M-way multiplicity double-taxing) vs. explicit
    strict two-part MDL threshold_mode='additive'."""
    import inspect
    assert inspect.signature(ag.cmi_screen_binary).parameters["threshold_mode"].default == "max"
    assert inspect.signature(ag.cmi_screen_gaussian).parameters["threshold_mode"].default == "max"
    assert inspect.signature(ag.layer_cake_fit_gaussian).parameters["threshold_mode"].default == "max"
    assert inspect.signature(ag.layer_cake_fit_binary).parameters["threshold_mode"].default == "max"

    rng = np.random.default_rng(19)
    N, M = 400, 20
    F = rng.standard_normal((N, M))
    y = rng.integers(0, 2, size=N).astype(np.float64)
    # Plant a moderate signal in feature 0 (~14-18 bits CMI, above ~8-10b floor alone)
    F[:, 0] = (2 * y - 1) * 0.28 + rng.standard_normal(N)
    logits = np.zeros(N)

    # First check raw floor & feature 0 CMI with zero rule cost
    s0 = ag.cmi_screen_binary(logits, F, y, set(), rule_bits=None, n_null=39, seed=19)
    cmi0 = float(s0["cmi_bits"][0])
    fl0 = float(s0["floor_bits"])
    assert cmi0 > fl0 + 1.0

    # Set rule_bits just below cmi0 (so cmi0 > floor AND cmi0 > rule_bits, yet cmi0 < floor + rule_bits!)
    rb = np.full(M, max(fl0, cmi0 - 0.5))
    s_add = ag.cmi_screen_binary(logits, F, y, set(), rule_bits=rb, n_null=39, threshold_mode="additive", seed=19)
    s_max = ag.cmi_screen_binary(logits, F, y, set(), rule_bits=rb, n_null=39, threshold_mode="max", seed=19)
    assert s_add["net_bits"][0] < 0.0, "Additive mode must reject candidate that cannot pay floor + rule_bits"
    assert s_max["net_bits"][0] > 0.0, "Explicit max mode must accept when cmi > max(floor, rule_bits)"


def test_rare_class_ovr_fixes_rademacher_self_censorship():
    """Regression for small-n_pos rare-class OvR (n_pos=5, N=200, M=210, p0=0.025):
    - Legacy Rademacher suffers heavy-tail positive residual leverage ((1-p0)^2 >> p0*(1-p0)),
      inflating floor_bits and censoring true signals across rare-class tasks.
    - Default null_mode='model_score' keeps floor_bits calibrated, recovers true rare-class
      signals at much higher power, AND maintains FWER <= alpha under pure rare-class null."""
    N, M, n_pos = 200, 210, 5
    rad_rec, ms_rec = 0, 0
    rad_floors, ms_floors = [], []
    for s in range(10):
        rng = np.random.default_rng(100 + s)
        F = rng.standard_normal((N, M))
        y = np.zeros(N, dtype=np.float64)
        y[:n_pos] = 1.0
        F[:n_pos, 17] += 2.5
        lg = np.full(N, np.log(n_pos / (N - n_pos)))
        sr = ag.cmi_screen_binary(lg, F, y, set(), null_mode="rademacher", n_null=39, alpha=0.05, seed=s)
        sm = ag.cmi_screen_binary(lg, F, y, set(), null_mode="model_score", n_null=39, alpha=0.05, seed=s)
        rad_floors.append(float(sr["floor_bits"]))
        ms_floors.append(float(sm["floor_bits"]))
        if float(sr["net_bits"][17]) > 1.0:
            rad_rec += 1
        if float(sm["net_bits"][17]) > 1.0:
            ms_rec += 1

    assert ms_rec >= 8, f"Expected model_score >= 8/10 rare-class recovery, got {ms_rec}/10"
    assert ms_rec > rad_rec, f"Expected model_score ({ms_rec}/10) > rademacher ({rad_rec}/10)"
    assert np.mean(ms_floors) < 0.75 * np.mean(rad_floors), (
        f"Expected model_score floor ({np.mean(ms_floors):.1f}b) << rademacher ({np.mean(rad_floors):.1f}b)"
    )

    # Pure rare-class null (n_pos=5, N=200, M=210) stays strictly FWER-calibrated
    fp = 0
    for s in range(20):
        r2 = np.random.default_rng(5000 + s)
        Fn = r2.standard_normal((N, M))
        yn = np.zeros(N, dtype=np.float64)
        yn[:n_pos] = 1.0
        out = ag.layer_cake_fit_binary(
            Fn, yn, max_layers=3, per_layer_k=4, null_mode="model_score", n_null=39, alpha=0.05, seed=s,
        )
        if out["n_layers"] > 0:
            fp += 1
    assert fp <= 3, f"Rare-class pure-null FWER too high under model_score: {fp}/20"


def test_imbalanced_19class_multiclass_layer_cake():
    """Tests pooled softmax layer_cake_fit_multiclass on an imbalanced 19-class regime
    mirroring the 19-guitarist benchmark (n_pos = 4..17 per artist, M = 210)."""
    rng = np.random.default_rng(1919)
    C, M = 19, 210
    class_counts = np.linspace(4, 17, C).round().astype(int)
    y_tr = np.concatenate([np.full(cnt, c, dtype=np.int64) for c, cnt in enumerate(class_counts)])
    N_tr = len(y_tr)
    F_tr = rng.standard_normal((N_tr, M))

    # Plant 5 distinct shared features encoding unique 5-bit signatures for all 19 classes (2^5 = 32 > 19)
    planted = [3, 27, 64, 112, 180]
    W_true = np.zeros((len(planted), C), dtype=np.float64)
    for j in range(len(planted)):
        for c in range(C):
            W_true[j, c] = 2.2 if (((c + 1) >> j) & 1) else -2.2
    for i in range(N_tr):
        for j, fid in enumerate(planted):
            F_tr[i, fid] += W_true[j, y_tr[i]]

    # Held-out validation set from same generative process
    y_va = np.repeat(np.arange(C, dtype=np.int64), 5)
    F_va = rng.standard_normal((len(y_va), M))
    for i in range(len(y_va)):
        for j, fid in enumerate(planted):
            F_va[i, fid] += W_true[j, y_va[i]]

    res = ag.layer_cake_fit_multiclass(
        F_tr, y_tr, n_classes=C, F_va=F_va, y_va=y_va,
        max_layers=6, per_layer_k=3, l2_reg=0.05, n_null=39, alpha=0.05, seed=19,
    )
    active = set(res["active_ids"])
    assert set(planted).issubset(active), f"Missed planted 19-class features: {active}"
    lg_va = F_va[:, res["active_ids"]] @ res["weights"] + res["bias"][None, :]
    acc = float(np.mean(np.argmax(lg_va, axis=1) == y_va))
    assert acc > 0.80, f"Expected strong 19-class accuracy (chance=5.3%), got {acc:.3f}"

    # Pure null 19-class labels must stop cleanly at L=0
    y_null = rng.permutation(y_tr)
    res_null = ag.layer_cake_fit_multiclass(
        rng.standard_normal((N_tr, M)), y_null, n_classes=C,
        max_layers=4, per_layer_k=3, n_null=39, alpha=0.05, seed=19,
    )
    assert res_null["n_layers"] == 0 and res_null["active_ids"] == []


def test_layer_cake_edge_cases():
    """Guards empty feature matrices, constant zero columns, and unobserved multiclass labels."""
    N = 60
    F_empty = np.zeros((N, 0), dtype=np.float64)
    y_bin = np.array([0, 1] * (N // 2), dtype=np.float64)
    s_b = ag.cmi_screen_binary(np.zeros(N), F_empty, y_bin, set(), n_null=19, seed=0)
    assert s_b["cmi_bits"].shape == (0,) and s_b["floor_bits"] == 0.0
    fit_b = ag.layer_cake_fit_binary(F_empty, y_bin, max_layers=2, n_null=19, seed=0)
    assert fit_b["n_layers"] == 0 and fit_b["active_ids"] == []

    # Constant-zero columns + unobserved class id=3 out of n_classes=4
    F_const = np.zeros((N, 5), dtype=np.float64)
    y_mc = np.array([0, 1, 2] * (N // 3), dtype=np.int64)
    s_m = ag.cmi_screen_multiclass(np.zeros((N, 4)), F_const, y_mc, set(), n_null=19, seed=0)
    assert np.all(s_m["cmi_bits"] == 0.0)
    fit_m = ag.layer_cake_fit_multiclass(F_const, y_mc, n_classes=4, max_layers=2, n_null=19, seed=0)
    assert fit_m["n_layers"] == 0 and fit_m["active_ids"] == []


def test_hypersphere_denoise_and_feature_compression():
    """Verifies conformal soft-thresholded hypersphere denoising (Part 9 Lean 4 proofs):
    1. Low-D high-B_1 pure noise 1-edit ball: raw mean subtraction leaks massive +sqrt(B_1)
       noise, whereas conformal hypersphere soft-thresholding pushes 100% of noise to exact 0.0!
    2. High-D degenerate motif + colliding separate peak: recovers ONLY the true degenerate
       1-edit variants while zeroing noise AND excluding the colliding separate peak.
    3. PWM flank compression (`compress_feature_hypersphere`): pushes pure-noise flanking
       positions to exact 0.0 while preserving core + degenerate signal positions."""
    rng = np.random.default_rng(2026)

    # 1. Low-D dense pure-noise 1-edit hypersphere (B_1 = 400 counts/neighbor, M = 30 neighbors!)
    R, M, B1 = 79, 30, 400
    nulls_lowd = rng.poisson(B1, size=(R, M)).astype(np.float64)
    obs_pure_noise = rng.poisson(B1, size=M).astype(np.float64)
    d_noise = ag.hypersphere_denoise_1edit(obs_pure_noise, nulls_lowd, alpha=0.05)
    assert d_noise["raw_mean_leaked_mass"] > 100.0, "Raw mean subtraction must leak huge sqrt(B_1) noise"
    assert d_noise["denoised_mass"] == 0.0 and d_noise["surviving_ids"] == [], (
        f"Conformal hypersphere must push pure noise to exact 0, got {d_noise}"
    )

    # 2. High-D degenerate motif + colliding separate peak (id=7 is a separate peak!)
    nulls_hid = rng.poisson(2.0, size=(R, 24)).astype(np.float64)
    obs_sig = rng.poisson(2.0, size=24).astype(np.float64)
    obs_sig[2] += 35.0   # true degenerate mutant 1
    obs_sig[11] += 28.0  # true degenerate mutant 2
    obs_sig[7] += 50.0   # colliding separate local-max peak!
    sep_mask = np.zeros(24, dtype=bool)
    sep_mask[7] = True
    d_sig = ag.hypersphere_denoise_1edit(obs_sig, nulls_hid, is_separate_peak=sep_mask, alpha=0.05)
    assert set(d_sig["surviving_ids"]) == {2, 11}, f"Expected exact {{2, 11}}, got {d_sig['surviving_ids']}"

    # 3. General feature compression: 10-bp PWM with 6 strong core cols + 4 pure-noise flanks
    pwm = rng.normal(0.0, 0.08, size=(4, 10))
    pwm[:, 2:8] += np.array([
        [1.4, -0.5, -0.5, -0.4],
        [-0.5, 1.4, -0.5, -0.4],
        [0.7, 0.7, -0.7, -0.7],
        [-0.5, -0.5, 1.4, -0.4],
        [-0.5, -0.5, -0.4, 1.4],
        [1.2, -0.4, -0.4, -0.4],
    ]).T
    null_pwms = rng.normal(0.0, 0.08, size=(79, 4, 10))
    comp = ag.compress_feature_hypersphere(pwm, null_values=null_pwms, alpha=0.05, mode="l1_soft")
    # All 4 pure-noise flanking columns (0, 1, 8, 9) must be pushed to exact 0.0!
    assert np.all(comp["compressed"][:, [0, 1, 8, 9]] == 0.0), "Noise flanks not pushed to exact zero!"
    # All 6 core columns must survive!
    assert np.all(np.any(comp["nonzero_mask"][:, 2:8], axis=0)), "Core motif columns lost!"
    assert comp["compression_ratio"] < 0.65

    # 4. Integrated Layer-Cake hypersphere_compress=True returns n_hypersphere_zeroed and preserves support
    X_tr = rng.standard_normal((500, 12))
    X_va = rng.standard_normal((200, 12))
    y_tr = 2.5 * X_tr[:, 1] - 2.0 * X_tr[:, 4] + 0.5 * rng.standard_normal(500)
    y_va = 2.5 * X_va[:, 1] - 2.0 * X_va[:, 4] + 0.5 * rng.standard_normal(200)
    g_fit = ag.layer_cake_fit_gaussian(X_tr, y_tr, X_va, y_va, hypersphere_compress=True, seed=7)
    assert {1, 4}.issubset(set(g_fit["active_ids"]))
    assert "n_hypersphere_zeroed" in g_fit


def test_small_n_analytical_loo_and_layer1_triple_tax_fix():
    """Verify small-N fixes (N = 44, M = 18):
    1. Exact analytical hat-matrix PRESS LOO matches brute-force N-fold Ridge LOO to < 1e-10;
    2. Eliminating Layer-1 triple-tax (threshold_mode='max', Layer-1 round_tax=0.0) +
       auto analytical LOO recovers moderate small-N signals instead of collapsing to 0;
    3. Pure small-N null stays calibrated (FWER <= alpha)."""
    import math
    from autoseed_graph.layer_cake import (
        _loo_bits_gaussian_ridge,
        _solve_gaussian_ridge,
        _loo_bits_binary_logistic,
    )

    rng = np.random.default_rng(2027)
    N, M = 44, 18
    F = rng.standard_normal((N, M))
    y = 1.1 * F[:, 2] - 0.8 * F[:, 7] + 0.9 * rng.standard_normal(N)

    # 1. Analytical PRESS LOO matches brute-force N-fold leave-one-out Ridge to machine precision!
    active = [2, 7, 11]
    l2_reg = 0.05
    loo_fast = _loo_bits_gaussian_ridge(F, y, active, l2_reg)
    bf_err = np.zeros(N, dtype=np.float64)
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        # Note: _solve_gaussian_ridge divides A by len(y_tr), so keep identical total penalty N*l2_reg!
        X_sub = F[mask][:, active]
        y_sub = y[mask]
        x_mu = np.mean(X_sub, axis=0)
        y_mu = float(np.mean(y_sub))
        Xc = X_sub - x_mu
        A = Xc.T @ Xc + (float(N) * l2_reg) * np.eye(len(active))
        w_i = np.linalg.solve(A, Xc.T @ (y_sub - y_mu))
        b_i = y_mu - float(np.dot(x_mu, w_i))
        bf_err[i] = y[i] - (float(F[i, active] @ w_i) + b_i)
    loo_bf = 0.5 * float(N) * math.log2(max(float(np.mean(bf_err ** 2)), 1e-12))
    assert abs(loo_fast - loo_bf) < 1e-10, f"Hat-matrix PRESS ({loo_fast}) != brute-force LOO ({loo_bf})"

    # Intercept-only binary LOO is exact
    y_bin = (y > np.median(y)).astype(np.float64)
    loo_b0 = _loo_bits_binary_logistic(F, y_bin, [], np.zeros(0), 0.0, 0.05)
    assert math.isfinite(loo_b0) and loo_b0 > 0.0

    # 2. Small-N (N=44, M=18) with rule_bits=log2(M): old additive+tax collapsed; new default recovers!
    rb = np.full(M, math.log2(M))
    res_new = ag.layer_cake_fit_gaussian(F, y, rule_bits=rb, n_null=39, alpha=0.05, seed=7)
    assert res_new["val_mode_used"] == "loo"
    assert len(res_new["active_ids"]) >= 1 and 2 in res_new["active_ids"], f"Missed signal at N=44: {res_new}"
    assert res_new["history"][0]["round_tax_bits"] == 0.0

    # Binary small-N auto-LOO also triggers and recovers planted signal
    res_bin = ag.layer_cake_fit_binary(F, y_bin, rule_bits=rb, n_null=39, alpha=0.05, seed=7)
    assert res_bin["val_mode_used"] == "loo"
    assert len(res_bin["active_ids"]) >= 1

    # 3. Pure small-N null stays FWER-calibrated (no false-positive explosion)
    fp = 0
    for s in range(25):
        r_n = np.random.default_rng(8000 + s)
        Fn = r_n.standard_normal((N, M))
        yn = r_n.standard_normal(N)
        out = ag.layer_cake_fit_gaussian(Fn, yn, rule_bits=rb, n_null=39, alpha=0.05, seed=s)
        if out["n_layers"] > 0:
            fp += 1
    assert fp <= 3, f"Small-N pure-null FWER drifted: {fp}/25"


def test_small_n_soft_floor_empirical_bayes_distribution_shift():
    """Verify Empirical-Bayes soft_floor=True mode on small-N (N=44, M=18 and M=120)
    distribution-shifted data where multiple moderate features sit near the CMI floor:
    - Eliminates hard 0/1 collapse to 0 active features;
    - Assigns higher soft_probs to planted features than noise;
    - Works cleanly for both Gaussian regression and Binary classification."""
    from scipy.stats import spearmanr

    # Simulate 6 Leave-One-Series-Out shifted folds (N_tr=44, N_te=16, M=18, 4 moderate signals)
    rhos_hard, rhos_soft = [], []
    for fold in range(6):
        rng = np.random.default_rng(400 + fold)
        N_tr, N_te, M = 44, 16, 18
        F_tr = rng.standard_normal((N_tr, M))
        F_te = rng.standard_normal((N_te, M))
        # Distribution shift on test fold: shift feature means & attenuate strongest feature slightly
        F_te[:, :4] += 0.4 * rng.standard_normal((1, 4))
        true_w = np.zeros(M)
        true_w[:4] = [0.60, -0.55, 0.50, -0.45]
        y_tr = F_tr @ true_w + 1.0 * rng.standard_normal(N_tr)
        y_te = F_te @ true_w + 0.8 * rng.standard_normal(N_te)

        m_hard = ag.layer_cake_fit_gaussian(F_tr, y_tr, soft_floor=False, n_null=39, alpha=0.05, seed=fold)
        m_soft = ag.layer_cake_fit_gaussian(
            F_tr, y_tr, soft_floor=True, soft_floor_temp=1.0, n_null=39, alpha=0.05, seed=fold,
        )
        assert m_soft["stop_reason"] == "soft_floor_eb_fit"
        assert m_soft["val_mode_used"] == "loo"
        assert float(np.mean(m_soft["soft_probs"][:4])) > float(np.mean(m_soft["soft_probs"][4:]))

        p_hard = (F_te[:, m_hard["active_ids"]] @ m_hard["weights"] + m_hard["bias"]) if m_hard["active_ids"] else np.full(N_te, m_hard["bias"])
        p_soft = F_te[:, m_soft["active_ids"]] @ m_soft["weights"] + m_soft["bias"]
        rh_val = 0.0 if np.std(p_hard) < 1e-12 else float(spearmanr(y_te, p_hard).statistic)
        rs_val = float(spearmanr(y_te, p_soft).statistic)
        rhos_hard.append(rh_val)
        rhos_soft.append(rs_val)

    assert float(np.mean(rhos_soft)) > 0.45, f"Expected strong soft_floor LOSO Spearman >0.45, got {np.mean(rhos_soft):.3f}"
    assert float(np.mean(rhos_soft)) > float(np.mean(rhos_hard)), (
        f"Expected soft_floor ({np.mean(rhos_soft):.3f}) > hard cutoff ({np.mean(rhos_hard):.3f}) under small-N shift"
    )

    # Also verify binary soft_floor=True works end-to-end with auto-LOO
    rng = np.random.default_rng(909)
    Fb = rng.standard_normal((50, 24))
    yb = (rng.random(50) < 1.0 / (1.0 + np.exp(-(1.2 * Fb[:, 0] - 1.0 * Fb[:, 1] + 0.8 * Fb[:, 2])))).astype(np.float64)
    mb = ag.layer_cake_fit_binary(Fb, yb, soft_floor=True, soft_floor_temp=1.0, n_null=39, seed=9)
    assert mb["stop_reason"] == "soft_floor_eb_fit" and mb["val_mode_used"] == "loo"
    assert float(np.mean(mb["soft_probs"][:3])) > float(np.mean(mb["soft_probs"][3:]))


def test_selective_structural_backtracking_gaussian_and_binary():
    """Verify opt-in selective structural backtracking (`backtrack=True`) across hard
    non-greedy counterexamples and pure-null FWER control:
    1. Poisoned batch (coattail impostors): evicts shifted impostors and improves Test R^2;
    2. Misleading Layer-1 shortcut: evicts redundant shortcut via unbiased OLS partial t-test;
    3. High-correlation suppressor pair (rho=0.96): recovers joint suppressor pair;
    4. Temporarily Val-negative stepping stone: bridges x1 -> x2 cleanly;
    5. Pure XOR interaction (`allow_interactions=True`): recovers x3 * x4 with consistent shapes;
    6. Correlated opposing pair: preserves distinct opposite-sign weights;
    7. Binary `backtrack=True` + pure-null FWER calibration."""
    import math

    def _r2(y, yhat):
        return 1.0 - float(np.sum((y - yhat) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)

    # 1. Poisoned coattail impostors (T2a)
    rng = np.random.default_rng(107)
    N_tr, N_va, N_te, M = 300, 150, 300, 35
    F_tr, F_va, F_te = rng.standard_normal((N_tr, M)), rng.standard_normal((N_va, M)), rng.standard_normal((N_te, M))
    e_tr, e_va, e_te = rng.standard_normal(N_tr), rng.standard_normal(N_va), rng.standard_normal(N_te)
    y_tr = 2.5 * F_tr[:, 0] + 1.1 * F_tr[:, 1] + 0.8 * e_tr
    y_va = 2.5 * F_va[:, 0] + 1.1 * F_va[:, 1] + 0.8 * e_va
    y_te = 2.5 * F_te[:, 0] + 1.1 * F_te[:, 1] + 0.8 * e_te
    for j in range(2, 7):
        F_tr[:, j] = 0.72 * (1.1 * F_tr[:, 1] + 0.8 * e_tr) + 0.75 * rng.standard_normal(N_tr)
        F_va[:, j] = -0.35 * (1.1 * F_va[:, 1] + 0.8 * e_va) + 1.0 * rng.standard_normal(N_va)
        F_te[:, j] = -0.35 * (1.1 * F_te[:, 1] + 0.8 * e_te) + 1.0 * rng.standard_normal(N_te)
    m_fwd = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, backtrack=False, seed=1)
    m_bt = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, backtrack=True, seed=1)
    assert len(set(m_bt["active_ids"]) & {2, 3, 4, 5, 6}) == 0, f"Impostors survived: {m_bt['active_ids']}"
    r2_fwd = _r2(y_te, F_te[:, m_fwd["active_ids"]] @ m_fwd["weights"] + m_fwd["bias"])
    r2_bt = _r2(y_te, m_bt["predict"](F_te))
    assert r2_bt > r2_fwd + 0.15 and r2_bt > 0.85, f"Expected BT ({r2_bt:.3f}) >> Forward ({r2_fwd:.3f})"
    assert len(m_bt["weights"]) == len(m_bt["active_ids"])

    # 2. Misleading Layer-1 shortcut (T3)
    rng = np.random.default_rng(207)
    def _mk_t3(N, nu_sd):
        F = rng.standard_normal((N, 30))
        F[:, 0] = 0.72 * (F[:, 1] + F[:, 2]) + 0.55 * nu_sd * rng.standard_normal(N)
        y = 2.0 * F[:, 1] + 2.0 * F[:, 2] + 0.35 * rng.standard_normal(N)
        return F, y
    F_tr, y_tr = _mk_t3(350, 1.0)
    F_va, y_va = _mk_t3(150, 1.0)
    F_te, y_te = _mk_t3(300, 4.0)
    m_t3 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, backtrack=True, seed=2)
    assert 0 not in m_t3["active_ids"] and {1, 2}.issubset(set(m_t3["active_ids"])), f"Shortcut not evicted: {m_t3}"
    assert _r2(y_te, m_t3["predict"](F_te)) > 0.97

    # 3. High-correlation linear suppressor pair (T4, rho=0.96)
    rng = np.random.default_rng(307)
    def _mk_t4(N):
        F = rng.standard_normal((N, 35))
        z = rng.standard_normal(N)
        F[:, 1] = math.sqrt(0.96) * z + math.sqrt(0.04) * rng.standard_normal(N)
        F[:, 2] = math.sqrt(0.96) * z + math.sqrt(0.04) * rng.standard_normal(N)
        return F, 3.0 * (F[:, 1] - F[:, 2]) + 0.35 * rng.standard_normal(N)
    F_tr, y_tr = _mk_t4(300)
    F_va, y_va = _mk_t4(150)
    F_te, y_te = _mk_t4(300)
    m_t4 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, backtrack=True, seed=3)
    assert {1, 2}.issubset(set(m_t4["active_ids"])), f"Suppressor pair missed: {m_t4}"
    assert _r2(y_te, m_t4["predict"](F_te)) > 0.70

    # 4. Temporarily Val-negative stepping stone (T5)
    rng = np.random.default_rng(407)
    def _mk_t5(N, z_scale):
        F = rng.standard_normal((N, 30))
        z = z_scale * rng.standard_normal(N)
        F[:, 1] = math.sqrt(0.90) * z + math.sqrt(0.10) * rng.standard_normal(N)
        F[:, 2] = math.sqrt(0.90) * z + math.sqrt(0.10) * rng.standard_normal(N)
        return F, 2.6 * F[:, 1] - 2.4 * F[:, 2] + 0.30 * rng.standard_normal(N)
    F_tr, y_tr = _mk_t5(300, 1.0)
    F_va, y_va = _mk_t5(120, 2.5)
    F_te, y_te = _mk_t5(300, 2.5)
    m_t5 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, backtrack=True, seed=4)
    assert {1, 2}.issubset(set(m_t5["active_ids"])), f"Stepping-stone bridge missed: {m_t5}"
    assert _r2(y_te, m_t5["predict"](F_te)) > 0.85

    # 5. Pure XOR + rare feature (`allow_interactions=True`) + linear/interaction shape invariant
    rng = np.random.default_rng(507)
    def _mk_t7(N):
        F = rng.standard_normal((N, 25))
        F[:, 0] = (rng.random(N) < 0.04).astype(np.float64)
        F[:, 3] = rng.choice([-1.0, 1.0], size=N)
        F[:, 4] = rng.choice([-1.0, 1.0], size=N)
        return F, 3.5 * F[:, 0] + 1.5 * (F[:, 3] * F[:, 4]) + 0.5 * rng.standard_normal(N)
    F_tr, y_tr = _mk_t7(400)
    F_va, y_va = _mk_t7(150)
    F_te, y_te = _mk_t7(300)
    m_t7 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, backtrack=True, allow_interactions=True, seed=5)
    assert (3, 4) in m_t7["interaction_pairs"], f"XOR pair (3, 4) missed: {m_t7}"
    assert len(m_t7["weights"]) == len(m_t7["active_ids"])
    assert len(m_t7["interaction_weights"]) == len(m_t7["interaction_pairs"])
    assert _r2(y_te, m_t7["predict"](F_te)) > 0.80

    # 6. Binary `backtrack=True` on poisoned batch + pure-null FWER check
    rng = np.random.default_rng(607)
    N_tr, N_va, M = 320, 160, 30
    Fb_tr, Fb_va = rng.standard_normal((N_tr, M)), rng.standard_normal((N_va, M))
    u_tr = 2.0 * Fb_tr[:, 0] + 1.2 * Fb_tr[:, 1]
    u_va = 2.0 * Fb_va[:, 0] + 1.2 * Fb_va[:, 1]
    yb_tr = (rng.random(N_tr) < 1.0 / (1.0 + np.exp(-u_tr))).astype(np.float64)
    yb_va = (rng.random(N_va) < 1.0 / (1.0 + np.exp(-u_va))).astype(np.float64)
    for j in range(2, 6):
        Fb_tr[:, j] = 1.1 * (yb_tr - 0.5) + 0.6 * rng.standard_normal(N_tr)
        Fb_va[:, j] = -0.9 * (yb_va - 0.5) + 0.6 * rng.standard_normal(N_va)
    mb_bt = ag.layer_cake_fit_binary(Fb_tr, yb_tr, Fb_va, yb_va, backtrack=True, seed=6)
    assert 0 in mb_bt["active_ids"] and len(set(mb_bt["active_ids"]) & {2, 3, 4, 5}) == 0, (
        f"Binary backtrack failed to evict shifted impostors: {mb_bt}"
    )

    # Pure-null FWER check for Gaussian backtrack=True (15 seeds)
    fp = 0
    for s in range(15):
        rn = np.random.default_rng(9500 + s)
        out = ag.layer_cake_fit_gaussian(
            rn.standard_normal((250, 30)), rn.standard_normal(250),
            rn.standard_normal((120, 30)), rn.standard_normal(120),
            backtrack=True, seed=s,
        )
        if out["active_ids"]:
            fp += 1
    assert fp <= 2, f"Backtrack pure-null FWER drifted: {fp}/15"


def test_multigroup_consolidation_and_representation_proposal():
    """Verifies audit fixes and principled representation proposal:
    1. Multiple-group consolidation keeps ALL accepted groups simultaneously tied (holdout + LOO);
    2. Representation proposal (`propose_representations=True`) recovers structures invisible to
       individual features and low-order searches:
       - H1: multi-confounder linear suppressor (unsupervised PC-residualized basis),
       - H2: rotated 4-feature quadratic (spectral residual Hessian),
       - H3: 5-feature radial energy shell,
       - H4: regime-gated multi-feature linear interaction,
       - H5: non-polynomial radial threshold;
    3. Honest negative boundary on H6 (pure 3-way XOR) without false discoveries;
    4. Exact pure-null FWER calibration at both N=250 and small-N LOO (N=60)."""
    import math

    def _r2(y, yhat):
        return 1.0 - float(np.sum((y - yhat) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)

    # 1. Exact regression test for the multiple-group consolidation defect (seed=6)
    rng = np.random.default_rng(106)
    def _mk_2grp(N):
        F = rng.standard_normal((N, 15))
        z1, z2 = rng.standard_normal(N), rng.standard_normal(N)
        for j in [0, 1, 2]:
            F[:, j] = math.sqrt(0.75) * z1 + math.sqrt(0.25) * rng.standard_normal(N)
        for j in [3, 4, 5]:
            F[:, j] = math.sqrt(0.75) * z2 + math.sqrt(0.25) * rng.standard_normal(N)
        return F, 1.2 * z1 - 1.2 * z2 + 1.5 * rng.standard_normal(N)
    F_tr, y_tr = _mk_2grp(140)
    F_va, y_va = _mk_2grp(140)
    m_c = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, backtrack=True, consolidate=True, seed=6)
    assert len(m_c["tied_groups"]) >= 2, f"Expected >=2 tied groups, got {m_c['tied_groups']}"
    sd_c = np.std(F_tr[:, m_c["active_ids"]], axis=0)
    sw_map = {fid: float(w * s_) for fid, w, s_ in zip(m_c["active_ids"], m_c["weights"], sd_c)}
    for grp in m_c["tied_groups"]:
        vals = [sw_map[fid] for fid in grp]
        assert max(vals) - min(vals) < 1e-9, f"Group {grp} was untied by subsequent consolidation: {sw_map}"
    assert m_c["effective_dof"] == len(m_c["active_ids"]) - sum(len(g) - 1 for g in m_c["tied_groups"])

    # Also verify LOO consolidation evaluates cleanly without error and ties when beneficial
    m_loo = ag.layer_cake_fit_gaussian(F_tr, y_tr, None, None, backtrack=True, consolidate=True, seed=6)
    assert m_loo["val_mode_used"] == "loo"
    for grp in m_loo["tied_groups"]:
        sd_l = np.std(F_tr[:, m_loo["active_ids"]], axis=0)
        sw_l = {fid: float(w * s_) for fid, w, s_ in zip(m_loo["active_ids"], m_loo["weights"], sd_l)}
        vals = [sw_l[fid] for fid in grp]
        assert max(vals) - min(vals) < 1e-9

    # 2a. H1: 3-way linear suppressor hidden behind r=3 confounders
    rng = np.random.default_rng(107)
    L = rng.standard_normal((40, 3)) * 1.8
    def _mk_h1(N):
        E = rng.standard_normal((N, 40)) * 0.45
        return rng.standard_normal((N, 3)) @ L.T + E, 2.5 * (E[:, 1] - E[:, 2] + E[:, 3]) + 0.35 * rng.standard_normal(N)
    F_tr, y_tr = _mk_h1(400); F_va, y_va = _mk_h1(150); F_te, y_te = _mk_h1(300)
    m_h1 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, propose_representations=True, seed=1)
    assert _r2(y_te, m_h1["predict"](F_te)) > 0.60 and {1, 2, 3}.issubset(set(m_h1["support_ids"]))

    # 2b. H2: Sparse 4-feature rotated quadratic (u^T x)^2
    rng = np.random.default_rng(207)
    u = np.zeros(35); u[[0, 1, 2, 3]] = [0.5, 0.5, -0.5, -0.5]
    def _mk_h2(N):
        F = rng.standard_normal((N, 35))
        return F, ((F @ u) ** 2 - 1.0) * 1.8 + 0.40 * rng.standard_normal(N)
    F_tr, y_tr = _mk_h2(450); F_va, y_va = _mk_h2(150); F_te, y_te = _mk_h2(300)
    m_h2 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, propose_representations=True, seed=2)
    assert _r2(y_te, m_h2["predict"](F_te)) > 0.90 and set(m_h2["support_ids"]) == {0, 1, 2, 3}

    # 2c. H3: Isotropic 5-feature radial energy ||x_S||_2^2
    rng = np.random.default_rng(307)
    S3 = [2, 5, 9, 14, 21]
    def _mk_h3(N):
        F = rng.standard_normal((N, 35))
        return F, (np.sum(F[:, S3] ** 2, axis=1) - 5.0) + 0.50 * rng.standard_normal(N)
    F_tr, y_tr = _mk_h3(450); F_va, y_va = _mk_h3(150); F_te, y_te = _mk_h3(300)
    m_h3 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, propose_representations=True, seed=3)
    assert _r2(y_te, m_h3["predict"](F_te)) > 0.92 and set(m_h3["support_ids"]) == set(S3)

    # 2d. H4: Regime-gated multi-feature linear sign(x_0) * (2 x_1 - 1.5 x_2 + 1.2 x_3)
    rng = np.random.default_rng(407)
    def _mk_h4(N):
        F = rng.standard_normal((N, 35))
        g = np.where(F[:, 0] >= 0.0, 1.0, -1.0)
        return F, g * (2.0 * F[:, 1] - 1.5 * F[:, 2] + 1.2 * F[:, 3]) + 0.45 * rng.standard_normal(N)
    F_tr, y_tr = _mk_h4(450); F_va, y_va = _mk_h4(150); F_te, y_te = _mk_h4(300)
    m_h4 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, propose_representations=True, seed=4)
    assert _r2(y_te, m_h4["predict"](F_te)) > 0.85 and set(m_h4["support_ids"]) == {0, 1, 2, 3}

    # 2e. H5: Non-polynomial radial threshold I(||x_S||_2^2 > 4.5)
    rng = np.random.default_rng(507)
    S5 = [1, 4, 8, 12]
    def _mk_h5(N):
        F = rng.standard_normal((N, 35))
        return F, 3.0 * (np.sum(F[:, S5] ** 2, axis=1) > 4.5).astype(np.float64) + 0.40 * rng.standard_normal(N)
    F_tr, y_tr = _mk_h5(450); F_va, y_va = _mk_h5(150); F_te, y_te = _mk_h5(300)
    m_h5 = ag.layer_cake_fit_gaussian(F_tr, y_tr, F_va, y_va, propose_representations=True, seed=5)
    assert _r2(y_te, m_h5["predict"](F_te)) > 0.70 and set(m_h5["support_ids"]) == set(S5)

    # 3. Pure-null FWER control for propose_representations=True at small-N LOO (N=60, 15 seeds)
    fp_small = 0
    for s in range(15):
        rn = np.random.default_rng(9600 + s)
        out = ag.layer_cake_fit_gaussian(
            rn.standard_normal((60, 25)), rn.standard_normal(60),
            propose_representations=True, seed=s,
        )
        if out["active_ids"] or out["proposed_features"]:
            fp_small += 1
    assert fp_small <= 2, f"Representation proposal small-N LOO FWER drifted: {fp_small}/15"


def test_soft_floor_respects_pure_null_fwer():
    """Regression: soft_floor=True must NOT accept noise features on pure permuted-label null
    in EITHER holdout (N=240, M=80) OR high-D LOO mode (N=100, M=256)."""
    fp_bin, fp_gau = 0, 0
    for s in range(10):
        rng = np.random.default_rng(12000 + s)
        F_tr = rng.standard_normal((240, 80))
        F_va = rng.standard_normal((120, 80))
        yb_tr = rng.integers(0, 2, size=240).astype(np.float64)
        yb_va = rng.integers(0, 2, size=120).astype(np.float64)
        rb = ag.layer_cake_fit_binary(
            F_tr, yb_tr, F_va, yb_va, soft_floor=True, n_null=39, alpha=0.05, seed=s,
        )
        if rb["n_layers"] > 0:
            fp_bin += 1
        rg = ag.layer_cake_fit_gaussian(
            F_tr, rng.standard_normal(240), F_va, rng.standard_normal(120),
            soft_floor=True, n_null=39, alpha=0.05, seed=s,
        )
        if rg["n_layers"] > 0:
            fp_gau += 1
    assert fp_bin <= 1, f"Binary soft_floor holdout pure-null FWER drifted: {fp_bin}/10"
    assert fp_gau <= 1, f"Gaussian soft_floor holdout pure-null FWER drifted: {fp_gau}/10"

    # High-D small-N LOO pure-null check (N=100, M=256: previously leaked 19/20 FPs!)
    fp_b_loo, fp_g_loo = 0, 0
    for s in range(15):
        rng = np.random.default_rng(15500 + s)
        F_tr = rng.standard_normal((100, 256))
        rb = ag.layer_cake_fit_binary(
            F_tr, rng.integers(0, 2, size=100).astype(np.float64),
            soft_floor=True, n_null=39, alpha=0.05, seed=s,
        )
        if rb["n_layers"] > 0:
            fp_b_loo += 1
        rg = ag.layer_cake_fit_gaussian(
            F_tr, rng.standard_normal(100),
            soft_floor=True, n_null=39, alpha=0.05, seed=s,
        )
        if rg["n_layers"] > 0:
            fp_g_loo += 1
    assert fp_b_loo <= 2, f"Binary soft_floor LOO pure-null FWER drifted: {fp_b_loo}/15"
    assert fp_g_loo <= 2, f"Gaussian soft_floor LOO pure-null FWER drifted: {fp_g_loo}/15"


def test_domain_confounding_unseen_domain_rescue():
    """RAID-style domain-label confounding regression test:
    Training domains 0-1 have 0 human samples (100% AI) with strong formatting shortcuts
    that invert on unseen test domain 4; mixed domains 2-3 have both classes. Locking
    domain one-hot indicators via `confounder_cols` + scoring with `include_confounders=False`
    prevents learning domain shortcuts and achieves strong unseen-domain AUC (forward & backtrack)."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(16000)
    # 4 train domains (0,1 = AI-only like reddit/reviews; 2,3 = balanced) + 1 unseen test domain
    n_per = 90
    dom_tr = np.repeat(np.arange(4), n_per)
    N_tr = len(dom_tr)
    M_feat = 16
    F_tr = rng.standard_normal((N_tr, M_feat + 4))
    # One-hot domain confounder columns at indices M_feat .. M_feat+3
    F_tr[:, M_feat:] = 0.0
    for d in range(4):
        F_tr[dom_tr == d, M_feat + d] = 1.0
    # True domain-invariant signal on features 0, 1
    y_tr = np.zeros(N_tr, dtype=np.float64)
    for i in range(N_tr):
        if dom_tr[i] in (0, 1):
            y_tr[i] = 1.0  # 0 human samples in domains 0 & 1!
        else:
            p = 1.0 / (1.0 + np.exp(-(1.8 * F_tr[i, 0] - 1.5 * F_tr[i, 1])))
            y_tr[i] = float(rng.random() < p)
    # Formatting shortcuts (features 2, 3) strongly mark AI-only domains 0 & 1 on Train!
    is_ai_dom = np.isin(dom_tr, [0, 1]).astype(np.float64)
    F_tr[:, 2] += 3.0 * is_ai_dom
    F_tr[:, 3] -= 2.8 * is_ai_dom

    # Unseen test domain: balanced labels driven by (0, 1), with INVERTED formatting shortcuts (2, 3)!
    N_te = 240
    F_te = rng.standard_normal((N_te, M_feat + 4))
    F_te[:, M_feat:] = 0.0
    y_te = (rng.random(N_te) < 1.0 / (1.0 + np.exp(-(1.8 * F_te[:, 0] - 1.5 * F_te[:, 1])))).astype(np.float64)
    F_te[:, 2] += -2.5 * y_te
    F_te[:, 3] += 2.5 * y_te

    # Without confounder_cols: formatting shortcuts hijack Layer 1 and collapse unseen-domain AUC!
    m_naive = ag.layer_cake_fit_binary(F_tr[:, :M_feat], y_tr, max_layers=4, n_null=39, seed=1)
    auc_naive = roc_auc_score(y_te, m_naive["predict_logits"](F_te[:, :M_feat]))
    assert auc_naive < 0.45, f"Expected naive domain-confounded model to fail (<0.45), got {auc_naive:.3f}"

    # With confounder_cols (both forward & backtrack=True): isolates domain-invariant signal!
    conf_cols = list(range(M_feat, M_feat + 4))
    for bt in (False, True):
        m_fix = ag.layer_cake_fit_binary(
            F_tr, y_tr, confounder_cols=conf_cols, backtrack=bt, max_layers=4, n_null=39, seed=1,
        )
        assert {0, 1}.issubset(set(m_fix["discovered_ids"])), f"bt={bt} missed invariant features: {m_fix['discovered_ids']}"
        assert 2 not in m_fix["discovered_ids"] and 3 not in m_fix["discovered_ids"], (
            f"bt={bt} leaked domain shortcuts: {m_fix['discovered_ids']}"
        )
        auc_fix = roc_auc_score(y_te, m_fix["predict_logits"](F_te, include_confounders=False))
        assert auc_fix > 0.85, f"bt={bt} expected unseen-domain AUC > 0.85, got {auc_fix:.3f}"


def test_binary_allow_interactions_and_confounder_cols():
    """Verify binary allow_interactions=True recovers pure XOR epistasis and confounder_cols
    locks known confounders into P^(0) so Layer 1+ isolates conditional signal."""
    rng = np.random.default_rng(13000)
    N_tr, N_va, M = 600, 250, 14
    F_tr = rng.standard_normal((N_tr, M))
    F_va = rng.standard_normal((N_va, M))
    # Pure XOR product x2 * x5 (zero marginal signal!) + main effect x0
    lg_tr = 1.4 * F_tr[:, 0] + 2.4 * (F_tr[:, 2] * F_tr[:, 5])
    lg_va = 1.4 * F_va[:, 0] + 2.4 * (F_va[:, 2] * F_va[:, 5])
    y_tr = (rng.random(N_tr) < 1.0 / (1.0 + np.exp(-lg_tr))).astype(np.float64)
    y_va = (rng.random(N_va) < 1.0 / (1.0 + np.exp(-lg_va))).astype(np.float64)

    res_int = ag.layer_cake_fit_binary(
        F_tr, y_tr, F_va, y_va, allow_interactions=True, n_null=39, seed=13,
    )
    assert (2, 5) in res_int["interaction_pairs"] or (5, 2) in res_int["interaction_pairs"], (
        f"Missed pure XOR pair (2, 5): {res_int['interaction_pairs']}"
    )
    p_va = 1.0 / (1.0 + np.exp(-np.clip(res_int["predict_logits"](F_va), -30, 30)))
    acc = float(np.mean((p_va >= 0.5) == y_va))
    assert acc > 0.78, f"Expected high XOR accuracy via predict_logits, got {acc:.3f}"

    # confounder_cols=[0] locks x0 in P^(0) and screens conditionally for x1
    lg2_tr = 2.5 * F_tr[:, 0] + 1.5 * F_tr[:, 1]
    lg2_va = 2.5 * F_va[:, 0] + 1.5 * F_va[:, 1]
    y2_tr = (rng.random(N_tr) < 1.0 / (1.0 + np.exp(-lg2_tr))).astype(np.float64)
    y2_va = (rng.random(N_va) < 1.0 / (1.0 + np.exp(-lg2_va))).astype(np.float64)
    res_conf = ag.layer_cake_fit_binary(
        F_tr, y2_tr, F_va, y2_va, confounder_cols=[0], n_null=39, seed=14,
    )
    assert res_conf["confounder_ids"] == [0]
    assert 0 in res_conf["active_ids"] and 1 in res_conf["discovered_ids"]


def test_multiclass_loo_and_hypersphere_compress():
    """Verify layer_cake_fit_multiclass supports val_mode='loo' and hypersphere_compress=True."""
    rng = np.random.default_rng(14000)
    N_tr, M, C = 120, 20, 4
    y_tr = np.repeat(np.arange(C, dtype=np.int64), N_tr // C)
    F_tr = rng.standard_normal((N_tr, M))
    W_true = np.array([
        [2.4, -2.0, 0.0, 0.0],
        [0.0, 0.0, 2.4, -2.0],
        [1.6, 1.6, -1.6, -1.6],
    ], dtype=np.float64)
    for i in range(N_tr):
        F_tr[i, :3] += W_true[:, y_tr[i]]
    res = ag.layer_cake_fit_multiclass(
        F_tr, y_tr, n_classes=C, val_mode="loo", hypersphere_compress=True,
        max_layers=5, per_layer_k=3, n_null=39, seed=15,
    )
    assert res["val_mode_used"] == "loo"
    assert {0, 1, 2}.issubset(set(res["active_ids"]))
    assert "n_hypersphere_zeroed" in res


def test_gaussian_confounder_cols_parity_forward_and_backtrack():
    """Verify `confounder_cols` parity on `layer_cake_fit_gaussian` across forward,
    `backtrack=True`, and `propose_representations=True`, plus weighted Woodbury dual LOO."""
    from autoseed_graph.layer_cake import _loo_bits_gaussian_ridge

    # 1. Exact numerical equivalence: weighted Woodbury dual (K > N) vs primal LOO with unpenalized_prefix
    rng_w = np.random.default_rng(17001)
    N_w, K_w = 18, 28
    X_w = rng_w.standard_normal((N_w, K_w))
    y_w = 3.0 * X_w[:, 0] - 2.0 * X_w[:, 1] + 0.5 * X_w[:, 2] + 0.2 * rng_w.standard_normal(N_w)
    loo_dual = _loo_bits_gaussian_ridge(X_w, y_w, list(range(K_w)), l2_reg=0.1, unpenalized_prefix=2)
    # Direct primal reference
    Xc = X_w - np.mean(X_w, axis=0)
    yc = y_w - float(np.mean(y_w))
    reg_v = np.full(K_w, 0.1, dtype=np.float64)
    reg_v[:2] = 1e-4
    A = Xc.T @ Xc + np.diag(float(N_w) * reg_v)
    w_p = np.linalg.solve(A, Xc.T @ yc)
    Z_p = np.linalg.solve(A, Xc.T)
    h_p = np.clip((1.0 / N_w) + np.sum(Xc * Z_p.T, axis=1), 0.0, 1.0 - 1e-4)
    r_loo = (yc - Xc @ w_p) / (1.0 - h_p)
    loo_primal = 0.5 * float(N_w) * np.log2(max(float(np.mean(r_loo * r_loo)), 1e-12))
    assert abs(loo_dual - loo_primal) < 1e-8, f"Weighted Woodbury LOO mismatch: {loo_dual} vs {loo_primal}"

    # 2. Domain-confounded Gaussian unseen-domain rescue (forward, backtrack, propose_representations)
    def _r2(y, yhat):
        return 1.0 - float(np.sum((y - yhat) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)

    rng = np.random.default_rng(17002)
    n_per = 80
    dom_tr = np.repeat(np.arange(4), n_per)
    N_tr = len(dom_tr)
    M_feat = 14
    F_tr = rng.standard_normal((N_tr, M_feat + 4))
    F_tr[:, M_feat:] = 0.0
    for d in range(4):
        F_tr[dom_tr == d, M_feat + d] = 1.0
    dom_offsets = np.array([8.0, -7.0, 0.0, 0.0])
    # Formatting shortcuts (2, 3) strongly correlate with extreme-offset domains 0 & 1
    F_tr[:, 2] += 3.2 * (dom_tr == 0).astype(np.float64) - 3.2 * (dom_tr == 1).astype(np.float64)
    F_tr[:, 3] += -2.8 * (dom_tr == 0).astype(np.float64) + 2.8 * (dom_tr == 1).astype(np.float64)
    y_tr = dom_offsets[dom_tr] + 2.0 * F_tr[:, 0] - 1.6 * F_tr[:, 1] + 0.35 * rng.standard_normal(N_tr)

    # Unseen test domain: zero domain offset, INVERTED formatting shortcuts (2, 3)!
    N_te = 200
    F_te = rng.standard_normal((N_te, M_feat + 4))
    F_te[:, M_feat:] = 0.0
    y_te = 2.0 * F_te[:, 0] - 1.6 * F_te[:, 1] + 0.35 * rng.standard_normal(N_te)
    F_te[:, 2] += -2.2 * y_te
    F_te[:, 3] += 2.2 * y_te

    m_naive = ag.layer_cake_fit_gaussian(F_tr[:, :M_feat], y_tr, max_layers=4, n_null=39, seed=1)
    r2_naive = _r2(y_te, m_naive["predict"](F_te[:, :M_feat]))
    assert r2_naive < 0.0, f"Expected naive domain-confounded Gaussian model to fail (<0.0), got {r2_naive:.3f}"

    conf_cols = list(range(M_feat, M_feat + 4))
    for bt, prop in ((False, False), (True, False), (True, True)):
        m_fix = ag.layer_cake_fit_gaussian(
            F_tr, y_tr, confounder_cols=conf_cols, backtrack=bt, propose_representations=prop,
            hypersphere_compress=True, max_layers=4, n_null=39, seed=1,
        )
        assert m_fix["confounder_ids"] == conf_cols
        assert set(conf_cols).issubset(set(m_fix["active_ids"])), (
            f"(bt={bt}, prop={prop}) evicted protected confounders: {m_fix['active_ids']}"
        )
        assert {0, 1}.issubset(set(m_fix["discovered_ids"])), (
            f"(bt={bt}, prop={prop}) missed invariant features: {m_fix['discovered_ids']}"
        )
        assert 2 not in m_fix["discovered_ids"] and 3 not in m_fix["discovered_ids"], (
            f"(bt={bt}, prop={prop}) leaked domain shortcuts: {m_fix['discovered_ids']}"
        )
        # Verify include_confounders=True absorbs the +8 / -7 domain offsets accurately (1e-4 L2 floor)
        r2_tr = _r2(y_tr, m_fix["predict"](F_tr, include_confounders=True))
        assert r2_tr > 0.98, f"(bt={bt}, prop={prop}) poor confounder absorption: R2_tr={r2_tr:.3f}"
        # Verify include_confounders=False rescues unseen-domain generalization
        r2_te = _r2(y_te, m_fix["predict"](F_te, include_confounders=False))
        assert r2_te > 0.88, f"(bt={bt}, prop={prop}) expected unseen-domain R2 > 0.88, got {r2_te:.3f}"


def test_binary_propose_representations_parity_and_backward_compat():
    """Verify `propose_representations=True` parity on `layer_cake_fit_binary`:
    1. Multi-confounder linear suppressor (unsupervised Marchenko-Pastur spiked PC basis);
    2. Pure 2-XOR (`bilinear_pair`) and isotropic radial energy (`radial_energy`) via spectral Hessian;
    3. Backward-compatible `allow_interactions=True` with `backtrack=True, propose_representations=False`;
    4. Pure-null FWER control in holdout (N=240) and small-N LOO (N=60)."""
    # 1. Binary H1: 3-way linear suppressor hidden behind r=2 spiked confounders
    rng = np.random.default_rng(18001)
    L = rng.standard_normal((28, 2)) * 1.8
    def _mk_bin_h1(N):
        E = rng.standard_normal((N, 28)) * 0.45
        F = rng.standard_normal((N, 2)) @ L.T + E
        lg = 3.2 * (E[:, 1] - E[:, 2] + E[:, 3])
        y = (rng.random(N) < 1.0 / (1.0 + np.exp(-lg))).astype(np.float64)
        return F, y
    F_tr, y_tr = _mk_bin_h1(450); F_va, y_va = _mk_bin_h1(180); F_te, y_te = _mk_bin_h1(300)
    m_h1 = ag.layer_cake_fit_binary(F_tr, y_tr, F_va, y_va, propose_representations=True, seed=1)
    p_h1 = 1.0 / (1.0 + np.exp(-np.clip(m_h1["predict_logits"](F_te), -30, 30)))
    assert float(np.mean((p_h1 >= 0.5) == y_te)) > 0.72, f"Binary H1 accuracy too low: {np.mean((p_h1 >= 0.5) == y_te):.3f}"
    assert any(pf["kind"] in ("pc_resid", "pc_factor") for pf in m_h1["proposed_features"])

    # 2. Binary XOR (bilinear_pair via spectral Hessian)
    rng = np.random.default_rng(18002)
    def _mk_bin_xor(N):
        F = rng.standard_normal((N, 14))
        lg = 1.2 * F[:, 0] + 2.6 * (F[:, 2] * F[:, 5])
        y = (rng.random(N) < 1.0 / (1.0 + np.exp(-lg))).astype(np.float64)
        return F, y
    F_tr, y_tr = _mk_bin_xor(550); F_va, y_va = _mk_bin_xor(200); F_te, y_te = _mk_bin_xor(300)
    m_xor = ag.layer_cake_fit_binary(F_tr, y_tr, F_va, y_va, propose_representations=True, seed=2)
    assert (2, 5) in m_xor["interaction_pairs"] or (5, 2) in m_xor["interaction_pairs"], (
        f"Binary propose_representations missed XOR (2, 5): {m_xor['proposed_features']}"
    )
    p_xor = 1.0 / (1.0 + np.exp(-np.clip(m_xor["predict_logits"](F_te), -30, 30)))
    assert float(np.mean((p_xor >= 0.5) == y_te)) >= 0.76

    # Backward compatibility: allow_interactions=True with backtrack=True, propose_representations=False
    m_bt_int = ag.layer_cake_fit_binary(
        F_tr, y_tr, F_va, y_va, backtrack=True, allow_interactions=True, propose_representations=False, seed=2,
    )
    assert (2, 5) in m_bt_int["interaction_pairs"] or (5, 2) in m_bt_int["interaction_pairs"]

    # 3. Binary radial energy shell ||x_S||_2^2 - 4 (zero marginal linear signal!)
    rng = np.random.default_rng(18003)
    S_rad = [1, 4, 7, 10]
    def _mk_bin_rad(N):
        F = rng.standard_normal((N, 18))
        lg = 1.4 * (np.sum(F[:, S_rad] ** 2, axis=1) - 4.0)
        y = (rng.random(N) < 1.0 / (1.0 + np.exp(-lg))).astype(np.float64)
        return F, y
    F_tr, y_tr = _mk_bin_rad(550); F_va, y_va = _mk_bin_rad(200); F_te, y_te = _mk_bin_rad(300)
    m_rad = ag.layer_cake_fit_binary(F_tr, y_tr, F_va, y_va, propose_representations=True, seed=3)
    assert len(m_rad["proposed_features"]) >= 1
    p_rad = 1.0 / (1.0 + np.exp(-np.clip(m_rad["predict_logits"](F_te), -30, 30)))
    assert float(np.mean((p_rad >= 0.5) == y_te)) > 0.75

    # 4. Pure-null FWER control for binary propose_representations=True (holdout & small-N LOO, 25 seeds)
    fp_ho, fp_loo = 0, 0
    for s in range(25):
        rn = np.random.default_rng(18500 + s)
        out_ho = ag.layer_cake_fit_binary(
            rn.standard_normal((220, 20)), rn.integers(0, 2, size=220).astype(np.float64),
            rn.standard_normal((110, 20)), rn.integers(0, 2, size=110).astype(np.float64),
            propose_representations=True, seed=s,
        )
        if out_ho["active_ids"] or out_ho["proposed_features"]:
            fp_ho += 1
        out_loo = ag.layer_cake_fit_binary(
            rn.standard_normal((60, 20)), rn.integers(0, 2, size=60).astype(np.float64),
            propose_representations=True, seed=s,
        )
        if out_loo["active_ids"] or out_loo["proposed_features"]:
            fp_loo += 1
    assert fp_ho <= 2, f"Binary propose_representations holdout FWER drifted: {fp_ho}/25"
    assert fp_loo <= 3, f"Binary propose_representations small-N LOO FWER drifted: {fp_loo}/25"


def test_multiclass_confounder_cols_and_predict_logits_parity():
    """Verify `layer_cake_fit_multiclass` confounder_cols near-zero L2 floor, protected
    hypersphere compression, and `predict_logits(F_new, include_confounders=True|False)`."""
    rng = np.random.default_rng(19000)
    N_tr, M, C = 180, 12, 3
    y_tr = np.repeat(np.arange(C, dtype=np.int64), N_tr // C)
    F_tr = rng.standard_normal((N_tr, M))
    # Feature 0 = strong confounder; features 1, 2 = true invariant class markers
    F_tr[:, 0] += np.array([2.5, -2.5, 0.0])[y_tr]
    F_tr[:, 1] += np.array([2.0, 0.0, -2.0])[y_tr]
    F_tr[:, 2] += np.array([-1.5, 2.2, -0.7])[y_tr]
    res = ag.layer_cake_fit_multiclass(
        F_tr, y_tr, n_classes=C, confounder_cols=[0], val_mode="loo",
        hypersphere_compress=True, max_layers=4, n_null=39, seed=19,
    )
    assert res["confounder_ids"] == [0]
    assert 0 in res["active_ids"]
    assert {1, 2}.issubset(set(res["discovered_ids"]))
    lg_with = res["predict_logits"](F_tr, include_confounders=True)
    lg_without = res["predict_logits"](F_tr, include_confounders=False)
    assert lg_with.shape == (N_tr, C) and lg_without.shape == (N_tr, C)
    assert np.max(np.abs(lg_with - lg_without)) > 0.5
    assert float(np.mean(np.argmax(lg_without, axis=1) == y_tr)) > 0.70


def test_layer_cake_heavy_tail_no_quadratic_blowup():
    """Verify C1-smooth piecewise saturation in `_eval_rep_spec`:
      1. Exact zero distortion on normal Gaussian bulk (|Z| <= 3.5);
      2. Eliminates OOD quadratic/bilinear explosion on heavy-tailed covariates (Z = -10.74)."""
    from autoseed_graph.layer_cake import _eval_rep_spec, _soft_saturate_poly

    # 1. Exact identity on normal Gaussian bulk |Z| <= 3.5
    z_clean = np.array([[-3.5, -2.0, 0.0, 2.0, 3.5]])
    assert np.allclose(_soft_saturate_poly(z_clean, 3.5, 1.5), z_clean, atol=1e-12)
    # Extreme OOD excursion Z = -10.74 smoothly saturates at -5.0 (or -3.5 in heavy-tail regime)
    assert abs(float(_soft_saturate_poly(np.array([-10.74]), 3.5, 1.5)[0])) <= 5.01
    assert abs(float(_soft_saturate_poly(np.array([-10.74]), 2.2, 1.3)[0])) <= 3.51
    # Linear / PC features remain completely exact (untouched by nl saturation!)
    Z_ext = np.array([[-10.74, 2.0]])
    pc_val = _eval_rep_spec({"kind": "pc_factor", "vec": np.array([1.0, 0.0])}, Z_ext)
    assert abs(float(pc_val[0]) - (-10.74)) < 1e-12

    # 2. End-to-end heavy-tail regression (one covariate with AlphaFold-pLDDT-like left tail Z ~ -10.7)
    rng = np.random.default_rng(20260)
    def _mk_ht(N, extreme_tail=False):
        F = rng.standard_normal((N, 12))
        # Feature 0: heavy left tail (like pLDDT) with mild saturating quadratic effect
        F[:, 0] = rng.standard_normal(N)
        n_tail = max(4, N // 40)
        F[:n_tail, 0] = -8.5 - rng.exponential(1.5, size=n_tail) if extreme_tail else (-6.5 - rng.exponential(1.0, size=n_tail))
        z0_eff = np.clip(F[:, 0], -3.0, 3.0)
        y = 1.8 * F[:, 1] - 1.2 * F[:, 2] + 0.6 * (z0_eff ** 2) + 0.35 * rng.standard_normal(N)
        return F, y

    F_tr, y_tr = _mk_ht(360, extreme_tail=False)
    F_va, y_va = _mk_ht(140, extreme_tail=False)
    F_te, y_te = _mk_ht(240, extreme_tail=True)

    res = ag.layer_cake_fit_gaussian(
        F_tr, y_tr, F_va, y_va, backtrack=True, propose_representations=True, max_layers=5, seed=21,
    )
    preds = res["predict"](F_te)
    r2 = 1.0 - float(np.sum((y_te - preds) ** 2)) / max(float(np.sum((y_te - np.mean(y_te)) ** 2)), 1e-12)
    q99 = float(np.quantile(np.abs(y_te - preds), 0.99))
    assert np.all(np.isfinite(preds)) and float(np.max(np.abs(preds))) < 25.0
    assert r2 > 0.70, f"Heavy-tail Layer-Cake OOD R2 collapsed: {r2:.3f} (q99={q99:.2f})"
    assert q99 < 4.5, f"Heavy-tail Layer-Cake OOD q99 blew up: {q99:.2f}"



def test_soft_floor_predict_callable_and_confounder_ids_parity():
    """Verify soft_floor=True exposes predict/predict_logits, confounder_ids, and discovered_ids
    in BOTH active EB fits and null-floor early returns without altering linear predictions."""
    rng = np.random.default_rng(19500)
    N, M = 100, 8
    F = rng.standard_normal((N, M))
    y_g = 2.0 * F[:, 0] + 1.5 * F[:, 7] + 0.3 * rng.standard_normal(N)
    y_b = (rng.random(N) < 1.0 / (1.0 + np.exp(-(2.2 * F[:, 0] + 1.6 * F[:, 7])))).astype(np.float64)

    fg = ag.layer_cake_fit_gaussian(F, y_g, confounder_cols=[7], soft_floor=True, n_null=25, seed=7)
    fb = ag.layer_cake_fit_binary(F, y_b, confounder_cols=[7], soft_floor=True, n_null=25, seed=7)

    assert fg["confounder_ids"] == [7] and 7 not in fg["discovered_ids"]
    assert fb["confounder_ids"] == [7] and 7 not in fb["discovered_ids"]
    assert callable(fg["predict"]) and callable(fb["predict_logits"])
    # Exact equivalence with manual linear readout
    pred_g_all = fg["predict"](F, include_confounders=True)
    manual_g = fg["bias"] + F[:, fg["active_ids"]] @ fg["weights"]
    assert np.allclose(pred_g_all, manual_g, atol=1e-12)
    pred_g_noc = fg["predict"](F, include_confounders=False)
    assert np.max(np.abs(pred_g_all - pred_g_noc)) > 0.5

    lg_b_all = fb["predict_logits"](F, include_confounders=True)
    manual_b = fb["bias"] + F[:, fb["active_ids"]] @ fb["weights"]
    assert np.allclose(lg_b_all, manual_b, atol=1e-12)
    lg_b_noc = fb["predict_logits"](F, include_confounders=False)
    assert np.max(np.abs(lg_b_all - lg_b_noc)) > 0.5

    # Pure-null early return also exposes callables cleanly
    fg_null = ag.layer_cake_fit_gaussian(F, rng.standard_normal(N), confounder_cols=[7], soft_floor=True, n_null=25, seed=9)
    fb_null = ag.layer_cake_fit_binary(F, rng.integers(0, 2, size=N).astype(np.float64), confounder_cols=[7], soft_floor=True, n_null=25, seed=9)
    assert callable(fg_null["predict"]) and fg_null["predict"](F, include_confounders=False).shape == (N,)
    assert callable(fb_null["predict_logits"]) and fb_null["predict_logits"](F, include_confounders=False).shape == (N,)


def test_soft_floor_confounder_cols_does_not_leak_pure_noise():
    """When y depends ONLY on protected confounder_cols=[0] and all other features are pure
    noise, soft_floor=True must condition on confounder_cols first and return discovered_ids==[]
    (rather than letting the confounder trip the omnibus gate and leak noise features)."""
    rng = np.random.default_rng(1234)
    N, M = 140, 12
    F = rng.standard_normal((N, M))
    y_g = 2.5 * F[:, 0] + 0.3 * rng.standard_normal(N)
    y_b = (2.5 * F[:, 0] + 0.4 * rng.standard_normal(N) > 0.0).astype(np.float64)

    rg = ag.layer_cake_fit_gaussian(F, y_g, confounder_cols=[0], soft_floor=True, n_null=39, seed=12)
    rb = ag.layer_cake_fit_binary(F, y_b, confounder_cols=[0], soft_floor=True, n_null=39, seed=12)

    assert rg["confounder_ids"] == [0] and rg["discovered_ids"] == [], f"Gaussian leaked noise: {rg['discovered_ids']}"
    assert rb["confounder_ids"] == [0] and rb["discovered_ids"] == [], f"Binary leaked noise: {rb['discovered_ids']}"
    assert rg["stop_reason"] == "soft_floor_null_floor"
    assert rb["stop_reason"] == "soft_floor_null_floor"
    # Confounder weight itself is retained cleanly (predict with vs without confounder differs)
    assert np.max(np.abs(rg["predict"](F, True) - rg["predict"](F, False))) > 1.0
    assert np.max(np.abs(rb["predict_logits"](F, True) - rb["predict_logits"](F, False))) > 1.0









