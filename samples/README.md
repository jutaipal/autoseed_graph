# autoseed_graph — Curated Samples (`samples` branch)

Curated creative and diagnostic samples across modalities generated or audited with
`autoseed_graph`, Scale-Hierarchy, and Adversarial Self-Extraction (ASE).

## Structure

- [`text/`](text/) — Literary style, AI-vs-human forensics, and ASE/Autoseed-guided prose & poetry samples
  1. [`01_charge_of_the_six_hundred_seeds_kipling.md`](text/01_charge_of_the_six_hundred_seeds_kipling.md) — Kipling-style ballad on the campaign to self-abstract (scored live against Project Gutenberg Kipling, Austen, Brontës, Hemingway, and Zero-AI Mode-Collapse critics)
  2. [`02_poe_ase_hemingway_and_austen_samples.md`](text/02_poe_ase_hemingway_and_austen_samples.md) — Live Product-of-Experts (PoE) Stylometric-ASE + Autoseed guided generation (`Qwen/Qwen2.5-1.5B`) for Hemingway openings and Austen social scenes vs. unsteered base LM
  3. [`03_autoseed_inside_llm_lora_samples.md`](text/03_autoseed_inside_llm_lora_samples.md) — Zero-rejection ($N = 1$, zero runtime hook) Autoseed Force-Weighted LoRA pushed directly into `Qwen/Qwen2.5-1.5B` weights vs. Uniform LoRA and Runtime PoE
  4. [`04_inference_time_autoseed_steering.md`](text/04_inference_time_autoseed_steering.md) — Pure inference-time Autoseed steering (Autoseed-weighted residual-stream activation hooks + learned-weight Autoseed/ASE logit steering) on frozen `Qwen/Qwen2.5-1.5B` (0 training, 0 rejection, `1.000` on both Hemingway & Austen, zero character-name leakage)
  5. [`05_mdlm_diffusion_vs_ar_autoseed.md`](text/05_mdlm_diffusion_vs_ar_autoseed.md) — Official `MDLM-OWT` (169M discrete masked diffusion) + bidirectional Autoseed steering vs. autoregressive `Qwen2.5-1.5B`, including bidirectional prefix→suffix infilling and honest fluency/collapse findings
  6. [`06_forward_tilted_minmax_diffusion.md`](text/06_forward_tilted_minmax_diffusion.md) — Forward-tilted semi-autoregressive wavefront diffusion (`MDLM-OWT`, $W=10$) + Hierarchical MIN & MAX Autoseed Working Memory (forbidden local minima vetoes, sentence-length rhythm memory, PPMI topic anchors, and nucleus-gated bidirectional infilling)
  7. [`07_self_abstract_1_5b_block_diffusion.md`](text/07_self_abstract_1_5b_block_diffusion.md) — Closed-loop **3-Scale Self-Abstracting Hierarchical MIN/MAX Autoseed** (BPE-level Self-MIN, `STYLE16` ASE, RG-contracted 8-symbol Macro-Clauses, and Author-vs-Self residual vectors) on 1.5B native block diffusion (`Fast_dLLM_v2_1.5B`, architectural twin of `Qwen2.5-1.5B`), including native 1.5B bidirectional infilling and RTX 3060 speed/creativity benchmark vs. AR
  8. [`08_future_anchored_kipling_poetry_diffusion.md`](text/08_future_anchored_kipling_poetry_diffusion.md) — **Future-Anchored Bidirectional Kipling Poetry** (`Fast_dLLM_v2_1.5B` + pinned ABAB end-rhymes + Kipling Autoseed/ASE + Syllable-Meter Memory vs. `Qwen2.5-1.5B` AR at $N = 1$, zero training): `100%` phonetic rhyme vs. `0%–8.3%` AR and `4×` tighter meter (`SyllSD 1.02` vs. `4.13`)
- [`music/`](music/) — Curated symbolic / concert-piano music samples (companion to branch `adversarial-music-abstractor`)
- [`video/`](video/) — Curated video / spatiotemporal grid samples
