# Music-ASA Audit TODO List (Deferred Fixes)

Tracked from Astra's code audit (2026-12-29):

1. **`music_asa/whole_piece_qa.py` — Unused estimated natural repetition rates & hardcoded recall probabilities (Priority 1):**
   - `fit()` estimates `self.nat_qa_par_rate` (line 204) and `self.nat_recap_rate` (line 205), but neither attribute is referenced anywhere else in the file.
   - `generate_whole_piece()` (lines 340–349) hardcodes `recall_prob = 0.85` (Q→A bars 4–5), `0.90` (recapitulation bars 16–19), and `0.78` (development bars 8–9).
   - **Fix:** Replace hardcoded recall probabilities with the fitted `self.nat_qa_par_rate` and `self.nat_recap_rate`.

2. **`music_asa/whole_piece_qa.py` — Train/eval vs. sampling distribution mismatch (Priority 1):**
   - `generate_whole_piece()` applies hardcoded harmony cadence boosts (`+3.2` / `+3.4`, lines 430–442), melodic cadence boosts (`+2.2` / `+2.8`, lines 473–480), and chromatic voice-leading penalties (`-2.4` / `-2.2`, lines 466–470) that are absent from `eval_structure_function_rung()`.
   - This directly caused the observed Harmony over-engineering (`Q(V) = 98%`, `A(I) = 99%`, Harmony critic AUROC `0.99`).
   - **Fix:** Make `generate_whole_piece()` sample from the **exact** fitted log-odds ratios scored by `eval_structure_function_rung()`, then re-run the Mozart/Haydn whole-piece evaluation.

3. **`music_asa/generators.py` (Pilot v1) — Heuristic affine scaling (Priority 2):**
   - `self.nat_theme_rate` and `self.nat_seq_rate` *are* used consistently in both evaluation and generation (lines 542–546), but via hardcoded affine weights (`1.2 * rate + 0.45`) rather than calibrated log-odds ratios.

4. **`san-scale-hierarchy/scale_hierarchy/run_track_ah_full_asa_concert_piano.py` (Track AH) — Hardcoded `theta_theme_nat = 0.22` (Priority 2):**
   - `theta_2bar_nat`, `theta_tex_nat`, and `theta_rare_nat` are estimated from training scores, while `theta_theme_nat = 0.22` (line 576) was hardcoded. Estimate empirically from corpus recurrence instead.
