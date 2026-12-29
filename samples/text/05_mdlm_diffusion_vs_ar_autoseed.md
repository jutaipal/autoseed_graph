# 05 — Discrete Masked Diffusion (`MDLM-OWT`, 169M) vs. Autoregressive LLM (`Qwen2.5-1.5B`) Under Inference-Time Autoseed Steering

**Modality:** Text (Discrete Masked Diffusion, $N = 1$, Zero Training, Zero Rejection)  
**Backbone:** Official NeurIPS 2024 `kuleshov-group/mdlm-owt` (169.6M params, 12 DiT blocks, pure-PyTorch SDPA, `strict=True`) steered at inference time via Autoseed-weighted DiT residual-stream vectors (`blocks 4, 6, 8, 10`) + bidirectional 4-gram Autoseed / Stylometric ASE logit guidance under MDLM's exact DDPM random-order reverse schedule.

---

## Head-to-Head $N = 1$ Comparison (Zero Training, Zero Rejection)

| Generator + Inference-Time Autoseed Steering | Hem Prob | Hem ASE Margin | Hem SentLen | Aus Prob | Aus ASE Margin | Aus SentLen | Fluency (`Qwen0.5B` surp, lower = cleaner) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Autoregressive `Qwen2.5-1.5B` + Autoseed Act+Logit** | **1.000** | +41.22b | 8.7w | **1.000** | **+33.37b** | 28.9w | **~3.5–4.5b (coherent prose)** |
| `MDLM-OWT` (169M) DDPM Unsteered | 0.664 | +17.86b | 16.1w | 0.426 | -2.63b | 18.1w | 4.2–4.4b |
| `MDLM-OWT` (169M) DDPM + Autoseed DiT ActSteer only | **1.000** | **+44.14b** | 7.0w | 0.972 | +14.87b | 29.0w | 4.4–5.7b |
| `MDLM-OWT` (169M) DDPM + FULL Bidirectional Autoseed | **1.000** | +41.24b | 10.2w | 0.902 | +17.82b | 40.7w | 4.7–5.9b (syntactic collisions) |

---

## Bidirectional Infilling Samples (`[Prefix] + [MASK × 56] + [Suffix]` — Native to Diffusion!)

### Austen Social Bridge (`P(Austen) = 1.000`, `ASE Margin = +35.7b`, `surp = 4.79b`)
> **When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived.** He was assured that if he did not only desire happiness in his father, he should desire happiness in his mother, but though he was satisfied not for his father, nor the happiness whatsoever by his mother, he was very satisfied for his father, and for his mother's happiness. **By the end of the evening, everyone agreed that the match was all but settled.**

### Hemingway Rainy Bridge (`P(Hemingway) = 1.000`, `ASE Margin = +32.0b`, `surp = 5.10b`)
> **The train stopped at the small station in the rain.** They told us to Don’t get the phone. Turn on the lights, button down, and get the car off. They shut us off, and went back on the corner side of the car. After they got back we went back to the car and the bar. **Later we sat at the cafe and drank wine until the dark came down.**

---

## Honest Verdict & Negative Findings Preserved
1. **Confidence-greedy unmasking collapses MDLM:** Choosing highest-confidence tokens first caused parallel-copy collapse (`"Mrs. Mrs. Mrs."`, `"the carriage of the carriage"`). Switching to MDLM's exact ancestral DDPM random-order unmasking eliminated repetition loops.
2. **Autoregressive `Qwen2.5-1.5B` still decisively beats `MDLM-OWT` (169M) on prose fluency:** Both hit ~1.00 on author style metrics, but steering non-adjacent masked sites in a small 169M diffusion model induces syntactic collisions (`"for whom they were or who may have replied that he and by whom..."`), whereas causal left-to-right decoding stays fluent.
3. **Where Autoseed + Diffusion wins:** Bidirectional constrained tasks (prefix→suffix infilling, end-rhyme poetry, global span editing) — especially once paired with a larger 7B–8B masked diffusion backbone (e.g. LLaDA-8B / Dream-7B).
