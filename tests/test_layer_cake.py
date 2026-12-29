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
