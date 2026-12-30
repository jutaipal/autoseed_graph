"""Unit tests for Gaussian Layer-Cake CMI, dyadic mode='pwm'|'kmer' switch, and
the unified Hierarchical PWM Abstractor (`autoseed_graph.hierarchical_pwm`)."""
import numpy as np
import autoseed_graph as ag


def _r2(y, yhat):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def test_gaussian_cmi_null_and_planted():
    rng = np.random.default_rng(11)
    N, M = 400, 30
    F_null = rng.standard_normal((N, M))
    y_null = rng.standard_normal(N)
    # 1. Pure noise with Kraft rule cost stops cleanly at Layer 0
    out_null = ag.layer_cake_fit_gaussian(
        F_null, y_null, rule_bits=np.full(M, 6.0), max_layers=4, per_layer_k=3, n_null=39, seed=11,
    )
    assert out_null["n_layers"] == 0 and out_null["active_ids"] == []

    # 2. Planted sparse continuous regression recovers exact support and stops cleanly
    F_tr = rng.standard_normal((800, 35))
    F_va = rng.standard_normal((300, 35))
    y_tr = 2.0 * F_tr[:, 4] - 1.4 * F_tr[:, 17] + 0.8 * F_tr[:, 29] + 0.5 * rng.standard_normal(800)
    y_va = 2.0 * F_va[:, 4] - 1.4 * F_va[:, 17] + 0.8 * F_va[:, 29] + 0.5 * rng.standard_normal(300)
    res = ag.layer_cake_fit_gaussian(
        F_tr, y_tr, F_va, y_va, max_layers=6, per_layer_k=2, n_null=39, seed=11,
    )
    assert {4, 17, 29}.issubset(set(res["active_ids"])), f"Missed planted cols: {res['active_ids']}"
    assert len(res["active_ids"]) <= 6

    # 3. Regression 1-bit Crystal/Fluid MDL gate
    g_off = ag.crystal_fluid_mdl_gate(y_va, rng.standard_normal(len(y_va)), y_va, regression=True)
    assert not g_off["use_fluid"] and g_off["alpha"] == 0.0
    g_on = ag.crystal_fluid_mdl_gate(np.zeros_like(y_va), y_va + 0.1 * rng.standard_normal(len(y_va)), y_va, regression=True)
    assert g_on["use_fluid"] and g_on["alpha"] > 0.5


def test_dyadic_soft_pwm_vs_kmer_mode():
    gamma = np.array([[0.8, 0.2], [0.1, 0.9], [0.7, 0.3], [0.2, 0.8]], dtype=float)
    W = np.zeros((4, 4, 1), dtype=float)
    W[0, 1, 0] = 0.7
    W[2, 3, 0] = 0.3
    key = ((0, 1), (0, 1, 0, 0))
    s_pwm = ag.soft_graph_pwm_scores(gamma, W, [key], k=2, normalize=False, mode="pwm")
    s_kmer = ag.soft_graph_pwm_scores(gamma, W, [key], k=2, normalize=False, mode="kmer")
    # In exact/kmer mode only edge (0,1) >= 0.5 survives with hard one-hot 1.0 -> exact 1/4 = 0.25
    assert abs(s_kmer[0] - 0.25) < 1e-12
    assert s_pwm[0] != s_kmer[0]


def test_monomer_pwm_scoring_matches_bruteforce():
    rng = np.random.default_rng(5)
    ints = rng.integers(0, 4, size=(6, 18), dtype=np.int32)
    oh = np.eye(4, dtype=np.float32)[ints]
    pwm = rng.standard_normal((5, 4)).astype(np.float32)

    feats, (ef, er) = ag.score_monomer_pwm(oh, pwm, reverse_complement=True, beta=2.0, return_maps=True)
    # Brute-force check at every sequence and position
    pwm_rc = pwm[::-1, ::-1]
    for i in range(6):
        for p in range(18 - 5 + 1):
            bf_f = float(np.sum(oh[i, p:p + 5] * pwm))
            bf_r = float(np.sum(oh[i, p:p + 5] * pwm_rc))
            assert abs(ef[i, p] - bf_f) < 1e-5
            assert abs(er[i, p] - bf_r) < 1e-5


def test_full_pwm_beats_kmer_revert_on_degenerate_motif_and_bipartite_epistasis():
    """Plant a degenerate 8-bp TF motif (allowing flanking & 1-bp degeneracy) plus a Level-2
    bipartite gapped heterodimer: verify default mode='pwm' strictly beats mode='kmer' revert."""
    rng = np.random.default_rng(2026)
    N_tr, N_va, N_te, L = 700, 200, 250, 36
    N_tot = N_tr + N_va + N_te
    ints = rng.integers(0, 4, size=(N_tot, L), dtype=np.int32)
    y = 0.25 * rng.standard_normal(N_tot)

    # Plant degenerate 8-bp motif: core CACGTG with degenerate variants (C/T)ACGT(G/A) + preferred A..T flanks
    for i in range(N_tot):
        if rng.random() < 0.45:
            pos = int(rng.integers(2, L - 10))
            fl_l = 0 if rng.random() < 0.85 else int(rng.integers(0, 4))
            fl_r = 3 if rng.random() < 0.85 else int(rng.integers(0, 4))
            core = [1, 0, 1, 2, 3, 2]  # CACGTG
            # 50% of instances have a degenerate 1-bp substitution at pos 0 or 5
            if rng.random() < 0.50:
                if rng.random() < 0.5:
                    core[0] = 3  # TACGTG
                else:
                    core[5] = 0  # CACGTA
            ints[i, pos:pos + 8] = [fl_l] + core + [fl_r]
            y[i] += 2.2

        # Plant Level-2 bipartite gapped heterodimer: GGA ... (gap 4..6) ... TCC
        if rng.random() < 0.35:
            g = int(rng.integers(4, 7))
            pos = int(rng.integers(2, L - 3 - g - 4))
            ints[i, pos:pos + 3] = [2, 2, 0]                # GGA
            ints[i, pos + 3 + g:pos + 6 + g] = [3, 1, 1]    # TCC
            y[i] += 1.6

    s_tr, y_tr = ints[:N_tr], y[:N_tr]
    s_va, y_va = ints[N_tr:N_tr + N_va], y[N_tr:N_tr + N_va]
    s_te, y_te = ints[N_tr + N_va:], y[N_tr + N_va:]

    m_pwm = ag.fit_hierarchical_pwm(
        s_tr, y_tr, s_va, y_va, mode="pwm", task="regression",
        alphabet_size=4, reverse_complement=True,
        max_l1=6, max_l2_bipartite=4, max_l2_epistasis=4, max_l25_reextract=3,
        include_fluid=True, n_null=39, seed=1,
    )
    m_kmer = ag.fit_hierarchical_pwm(
        s_tr, y_tr, s_va, y_va, mode="kmer", task="regression",
        alphabet_size=4, reverse_complement=True,
        max_l1=6, max_l2_bipartite=4, max_l2_epistasis=0, max_l25_reextract=3,
        include_fluid=True, n_null=39, seed=1,
    )
    r2_pwm = _r2(y_te, ag.predict_hierarchical_pwm(m_pwm, s_te, use_fluid_gate=False))
    r2_kmer = _r2(y_te, ag.predict_hierarchical_pwm(m_kmer, s_te, use_fluid_gate=False))
    assert r2_pwm > 0.70, f"Full PWM should achieve high R2 on planted degenerate+gapped data, got {r2_pwm:.3f}"
    assert r2_pwm > r2_kmer + 0.05, f"Full PWM ({r2_pwm:.3f}) should strictly beat kmer revert ({r2_kmer:.3f})"
    assert len(m_pwm["l1_pwms"]) >= 1 and len(m_pwm["l2_bipartite"]) >= 1


def test_general_alphabet_binary_and_pure_null():
    rng = np.random.default_rng(77)
    # 1. Pure noise -> 0 discoveries in both pwm and kmer modes
    ints_n = rng.integers(0, 4, size=(250, 24), dtype=np.int32)
    y_n = rng.standard_normal(250)
    m_null = ag.fit_hierarchical_pwm(
        ints_n, y_n, mode="pwm", task="regression", alphabet_size=4,
        k=5, half_k=2, max_l1=4, max_l2_bipartite=4, n_null=39, seed=77,
    )
    assert m_null["n_crystal_features"] == 0, f"Expected 0 false features on pure null, got {m_null['n_crystal_features']}"

    # 2. Non-DNA alphabet (A=5, reverse_complement=False, binary classification)
    N, L = 400, 22
    ints_g = rng.integers(0, 5, size=(N, L), dtype=np.int32)
    y_bin = np.zeros(N, dtype=np.float64)
    for i in range(N):
        if i % 2 == 0:
            p = int(rng.integers(1, L - 5))
            ints_g[i, p:p + 4] = [0, 3, 4, 2]
            y_bin[i] = 1.0
    m_bin = ag.fit_hierarchical_pwm(
        ints_g[:300], y_bin[:300], ints_g[300:], y_bin[300:],
        mode="pwm", task="binary", alphabet=None, alphabet_size=5,
        reverse_complement=False, k=4, flank=1, half_k=2,
        max_l1=4, max_l2_bipartite=2, n_null=39, seed=77,
    )
    logits = ag.predict_hierarchical_pwm(m_bin, ints_g[300:])
    acc = float(np.mean((logits > 0.0) == (y_bin[300:] > 0.5)))
    assert acc > 0.90, f"Expected >90% binary acc on planted non-DNA alphabet, got {acc:.3f}"


def test_count_space_hypersphere_subtraction_eliminates_null_f03_and_preserves_signal():
    """Verify count-space matched-background hypersphere subtraction BEFORE log:
    1. Eliminates the F03 seed-conditioning artifact on pure random DNA (exact 0.0 PWM);
    2. Zeros pure-noise flanking columns while preserving strong planted motif core entries;
    3. Audits ``space == 'count'`` inside ``fit_hierarchical_pwm`` without post-log shrinkage."""
    rng = np.random.default_rng(123)
    # 1. Pure uniform null DNA: raw grow_monomer_pwm creates a >1.5 nat F03 artifact;
    #    matched-background count-space subtraction pushes 100% of entries to exact 0.0.
    null_ints = rng.integers(0, 4, size=(1500, 60), dtype=np.int32)
    null_res = rng.standard_normal(1500)
    seed_raw = 0 * 1024 + 1 * 256 + 2 * 64 + 3 * 16 + 0 * 4 + 1  # ACGTAC
    pwm_null_raw = ag.grow_monomer_pwm(null_ints, null_res, seed_raw, k=6, alphabet_size=4, flank=2)
    pwm_null_sub = ag.grow_monomer_pwm(
        null_ints, null_res, seed_raw, k=6, alphabet_size=4, flank=2,
        bg_subtract_scale=1.0, hypersphere_z=2.5,
    )
    assert float(np.max(np.abs(pwm_null_raw))) > 1.5, "Expected F03 seed artifact in raw unsubtracted PWM"
    assert float(np.max(np.abs(pwm_null_sub))) == 0.0, f"Expected exact 0.0 on null DNA, got {np.max(np.abs(pwm_null_sub))}"

    # 2. Planted 6-mer CACGTG with pure random flanks: flanks zeroed cleanly, core strongly preserved!
    ints = rng.integers(0, 4, size=(800, 40), dtype=np.int32)
    y = 0.2 * rng.standard_normal(800)
    core = [1, 0, 1, 2, 3, 2]  # CACGTG
    core_raw = sum(b * (4 ** (5 - j)) for j, b in enumerate(core))
    for i in range(800):
        if i % 2 == 0:
            p = int(rng.integers(3, 31))
            ints[i, p:p + 6] = core
            y[i] += 2.5
    pwm_sig = ag.grow_monomer_pwm(
        ints, y - y.mean(), core_raw, k=6, alphabet_size=4, flank=2,
        bg_subtract_scale=1.0, hypersphere_z=2.5,
    )
    flank_max = float(np.max(np.abs(np.vstack([pwm_sig[:2], pwm_sig[8:]]))))
    core_diag = [float(pwm_sig[2 + j, b]) for j, b in enumerate(core)]
    assert flank_max == 0.0, f"Expected pure-noise flanks zeroed to 0.0, got {flank_max}"
    assert min(core_diag) > 0.9, f"Expected strong unbiased core log-odds >0.9, got {core_diag}"

    # 3. End-to-end fit_hierarchical_pwm uses count-space hypersphere compression
    m = ag.fit_hierarchical_pwm(
        ints[:600], y[:600], ints[600:], y[600:],
        mode="pwm", task="regression", alphabet_size=4, reverse_complement=True,
        max_l1=3, max_l2_bipartite=0, max_l2_epistasis=0, max_l25_reextract=0,
        hypersphere_compress_pwms=True, n_null=39, seed=7,
    )
    assert m["hypersphere_compression"] is not None
    assert m["hypersphere_compression"]["space"] == "count"


def test_multiscale_l0_repprop_and_anchored_3way_dna():
    """Verify opt-in Level-0 multi-scale composition, Level-2b spectral RepProp, and
    Level-3 motif-anchored 3-way composition inside `fit_hierarchical_pwm`:
    1. Pure-null DNA: exact permutation gate keeps L0 inactive and returns 0 features;
    2. Chromatin-gated nonlinear DNA (GC saturation + pioneer motif gating): multiscale_l0 +
       propose_representations beats baseline Crystal PWM by > +0.15 Test R^2;
    3. 3-motif DNA enhanceosome (weak individual motifs + strong 3-way synergy): anchored_3way
       recovers the 3-motif triple and beats 2nd-order-only Crystal."""
    rng = np.random.default_rng(2028)
    _r2 = lambda y, yh: 1.0 - float(np.sum((y - yh) ** 2)) / max(float(np.sum((y - np.mean(y)) ** 2)), 1e-12)

    # 1. Pure-null DNA check (must NOT trigger L0, L1, RepProp, or 3-way!)
    null_seqs = rng.integers(0, 4, size=(400, 50), dtype=np.int32)
    null_y = rng.standard_normal(400)
    m_null = ag.fit_hierarchical_pwm(
        null_seqs[:300], null_y[:300], null_seqs[300:], null_y[300:],
        multiscale_l0=True, propose_representations=True, anchored_3way=True,
        max_l2_bipartite=0, max_l2_epistasis=0, n_null=39, seed=1,
    )
    assert not m_null["l0_active"] and m_null["n_crystal_features"] == 0
    assert m_null["rep_prop_model"] is None and m_null["anchored_3way_model"] is None

    # 2. Nonlinear chromatin-gated pioneer DNA (GC^2 saturation + GC * Reb1 pioneer epistasis!)
    N, L = 1200, 60
    gc_p = rng.uniform(0.20, 0.80, size=N)
    ints = np.empty((N, L), dtype=np.int32)
    for i in range(N):
        p_at = 0.5 * (1.0 - gc_p[i])
        p_gc = 0.5 * gc_p[i]
        ints[i] = rng.choice(4, size=L, p=[p_at, p_gc, p_gc, p_at])
    reb1 = [2, 2, 2, 3, 0, 0]  # GGGTAA
    has_reb1 = np.zeros(N, dtype=np.float64)
    for i in range(N):
        if rng.random() < 0.45:
            pos = int(rng.integers(4, L - 10))
            ints[i, pos:pos + 6] = reb1
            has_reb1[i] = 1.0
    gc_obs = np.mean((ints == 1) | (ints == 2), axis=1)
    gc_z = (gc_obs - 0.5) / 0.17
    y = 2.0 * gc_z - 1.2 * (gc_z ** 2) + 1.8 * has_reb1 - 1.5 * gc_z * has_reb1 + 0.35 * rng.standard_normal(N)

    m_base = ag.fit_hierarchical_pwm(
        ints[:700], y[:700], ints[700:950], y[700:950],
        max_l1=6, max_l2_bipartite=0, max_l2_epistasis=0, max_l25_reextract=2, n_null=39, seed=2,
    )
    m_ms = ag.fit_hierarchical_pwm(
        ints[:700], y[:700], ints[700:950], y[700:950],
        multiscale_l0=True, propose_representations=True, anchored_3way=False,
        max_l1=6, max_l2_bipartite=0, max_l2_epistasis=0, max_l25_reextract=2, n_null=39, seed=2,
    )
    r2_base = _r2(y[950:], ag.predict_hierarchical_pwm(m_base, ints[950:], use_fluid_gate=False))
    r2_ms = _r2(y[950:], ag.predict_hierarchical_pwm(m_ms, ints[950:], use_fluid_gate=False))
    assert m_ms["l0_active"] and m_ms["rep_prop_model"] is not None
    assert r2_ms > r2_base + 0.15 and r2_ms > 0.85, f"Expected multiscale+RepProp ({r2_ms:.3f}) >> base ({r2_base:.3f})"

    # 3. 3-motif DNA enhanceosome (weak individual effects + strong 3-way synergy!)
    N3, L3 = 1400, 60
    ints3 = rng.integers(0, 4, size=(N3, L3), dtype=np.int32)
    m_a, m_b, m_c = [1, 0, 1, 2, 3, 2], [2, 2, 2, 3, 0, 0], [3, 0, 3, 0, 0, 0]  # CACGTG, GGGTAA, TATAAA
    ha, hb, hc = np.zeros(N3), np.zeros(N3), np.zeros(N3)
    for i in range(N3):
        if rng.random() < 0.5:
            ints3[i, 5:11] = m_a; ha[i] = 1.0
        if rng.random() < 0.5:
            ints3[i, 25:31] = m_b; hb[i] = 1.0
        if rng.random() < 0.5:
            ints3[i, 45:51] = m_c; hc[i] = 1.0
    sa, sb, sc = 2.0 * ha - 1.0, 2.0 * hb - 1.0, 2.0 * hc - 1.0
    y3 = 0.7 * sa - 0.7 * sb + 0.7 * sc + 2.4 * (sa * sb * sc) + 0.4 * rng.standard_normal(N3)
    m_2nd = ag.fit_hierarchical_pwm(
        ints3[:800], y3[:800], ints3[800:1100], y3[800:1100],
        propose_representations=True, anchored_3way=False,
        max_l1=6, max_l2_bipartite=0, max_l2_epistasis=0, max_l25_reextract=0, n_null=39, seed=3,
    )
    m_3rd = ag.fit_hierarchical_pwm(
        ints3[:800], y3[:800], ints3[800:1100], y3[800:1100],
        propose_representations=True, anchored_3way=True,
        max_l1=6, max_l2_bipartite=0, max_l2_epistasis=0, max_l25_reextract=0, n_null=39, seed=3,
    )
    r2_2 = _r2(y3[1100:], ag.predict_hierarchical_pwm(m_2nd, ints3[1100:], use_fluid_gate=False))
    r2_3 = _r2(y3[1100:], ag.predict_hierarchical_pwm(m_3rd, ints3[1100:], use_fluid_gate=False))
    assert m_3rd["anchored_3way_model"] is not None
    assert r2_3 > r2_2 + 0.35 and r2_3 > 0.75, f"Expected 3-way enhanceosome ({r2_3:.3f}) >> 2nd-order ({r2_2:.3f})"
