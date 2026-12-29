# Self-Abstracting Hierarchical MIN & MAX Autoseed on 1.5B Native Block Diffusion (`Fast_dLLM_v2_1.5B`)

**Model:** Official `Efficient-Large-Model/Fast_dLLM_v2_1.5B` (1.54B native 32-token forward block-diffusion LM adapted from `Qwen2.5-1.5B-Instruct`; exact architectural twin of our autoregressive `Qwen2.5-1.5B` baseline, loaded natively into `Qwen2ForCausalLM` in `bf16`, `3.09 GB` VRAM, zero training, zero test-time rejection, strictly $N = 1$).
**Script:** `run_self_abstract_block_diffusion.py` (logs: `fast_dllm_1_5b_self_abstract_v2_log.txt` [word-level Self-MIN], `fast_dllm_1_5b_self_abstract_v3_log.txt` [BPE-level Self-MIN, 10 disjoint calibration prompts]).

---

## Closed-Loop 3-Scale Self-Abstraction Architecture (Zero Backprop, Disjoint Calibration)

Instead of static rules, the diffusion model runs **Adversarial Self-Extraction (ASE)** on its *own* calibration drafts (generated on 10 calibration prompts strictly disjoint from the 6 held-out test prompts per author) against the target human author at 3 nested scales + residual stream:

1. **Scale 0 (BPE-Level Self-MIN + Universal Anti-Echo + PPMI Anchors):** Contrasts raw BPE token frequencies in `Fast_dLLM`'s own generated spans ($P_{\text{self}}$) vs. the human author ($P_{\text{author}}$), automatically discovering and vetoing both AI-slop words (`' sip'`, `' movie'`, `' logical'`) and zero-count Instruct/markdown formatting tokens (`'.*\n\n'`, `'*'`, `' \n\n'`, `' final'`) with zero hardcoded lists. Paired with word 2-gram + universal skip-template `(w_{t-2}, *, w_t)` anti-echo MIN memory and immutable prompt/suffix PPMI scene anchors.
2. **Scale 1 (`STYLE16` Syntactic MAX + Static MIN + Self-Abstracted Adversarial MIN/MAX):** Mines `STYLE16` 3/4-grams over-produced by `Fast_dLLM` (`S1_MIN3 = 63–110`) and under-produced author signatures (`S1_MAX3 = 67–145`) via `kmer_nd`, combined with static depleted local minima vetoes and Stylometric ASE.
3. **Scale 2 (RG-Contracted Clause-Shape Macro-Alphabet, $V_{\text{macro}} = 8$):** Coarse-grains finished clauses into `SHORT_DECL`, `MED_DECL`, `LONG_SUBORD`, `DIALOGUE`, `COORD_ADD`, `PRON_ACT`, `PREP_SCENE`, `FRAG_ECHO`, mining author-vs-self macro clause-transition log-likelihood ratios plus 64-token sentence-length rhythm memory.
4. **Residual-Stream Self-Abstraction (Layers 10–22):** Blends Author-vs-Rival and **Author-vs-Self-Drafts** ($\mu_{\text{author}} - \mu_{\text{self}}$) contrastive steering vectors weighted by Autoseed 4-gram salience.
5. **Exact Native `idx // 32` Block Alignment + Forward-Tilted Confidence Unmasking:** Aligns denoising to `Fast_dLLM_v2`'s native 32-token blocks and 8-token sub-blocks with forward-tilted confidence (`score = conf - 0.16 * dist`, parallel unmasking when `conf > 0.90` & `dist <= 2`), cutting fluency surprisal by `-1.6 to -2.8 bits/tok` vs. misaligned random unmasking.

---

## Full Quantitative Progression (6 Held-Out Prompts/Author × $N = 1$, Zero Training)

### Hemingway (Held-Out Prompts)

| Architecture / Mode | TgtProb | ASE Marg | SentLen | Surp (flu) ↓ | MIN-Viol% ↓ | Dist2 ↑ | 0-AI MC |
|---|---:|---:|---:|---:|---:|---:|---:|
| *169M `MDLM-OWT` Random DDPM + MAX* | `1.000` | `+42.84b` | `11.3w` | `4.62b` | `0.35%` | `0.713` | `-1.43` |
| *169M `MDLM-OWT` FwdTilt + Hier MIN/MAX* | `0.983` | `+34.64b` | `9.2w` | `4.61b` | `0.00%` | `0.772` | `-1.00` |
| `1_FastDLLM_Unsteered (1.5B BlockDiff)` | `0.644` | `+15.39b` | `13.4w` | `3.04b` | `0.49%` | `0.845` | `+0.60` |
| `2_FastDLLM_Base_MAX_R0 (1.5B)` | `0.933` | `+41.49b` | `8.6w` | **`2.30b`** | `0.31%` | `0.534` *(loops)* | `+0.14` |
| **`3_FastDLLM_SelfAbs_R1 (v2 Word-MIN)`** | `0.927` | `+27.66b` | `14.7w` | **`2.95b`** | **`0.00%`** | `0.737` | `+0.35` |
| **`3_FastDLLM_SelfAbs_R1 (v3 BPE-MIN)`** | **`0.947`** | `+30.40b` | `14.7w` | **`2.98b`** | `0.80%` | `0.669` | `+0.20` |
| `4_FastDLLM_SelfAbs_R2 (v3 Damped-ASE)` | `0.825` | `+24.55b` | **`10.9w`** | `3.16b` | `0.17%` | `0.768` | `+0.35` |
| *Ref: Frozen AR `Qwen2.5-1.5B` + Autoseed* | *`1.000`* | *`+41.22b`* | *`8.7w`* | *`~3.5–4.5b`* | — | — | *`-0.8`* |

### Austen (Held-Out Prompts)

| Architecture / Mode | TgtProb | ASE Marg | SentLen | Surp (flu) ↓ | MIN-Viol% ↓ | Dist2 ↑ | 0-AI MC |
|---|---:|---:|---:|---:|---:|---:|---:|
| *169M `MDLM-OWT` Random DDPM + MAX* | `0.702` | `+21.39b` | `30.1w` | `5.41b` | `3.18%` | `0.809` | `-1.80` |
| *169M `MDLM-OWT` FwdTilt + Hier MIN/MAX (v1)* | `0.957` | `+23.37b` | `39.2w` | `5.06b` | `0.33%` | — | `-1.35` |
| `1_FastDLLM_Unsteered (1.5B BlockDiff)` | `0.485` | `-5.34b` | `14.5w` | `3.28b` | `0.79%` | `0.714` | `+0.37` |
| `2_FastDLLM_Base_MAX_R0 (1.5B)` | `0.581` | `+8.14b` | `22.2w` | `3.48b` | `0.42%` | `0.760` | `+0.09` |
| **`3_FastDLLM_SelfAbs_R1 (v2 Word-MIN)`** | **`0.983`** | **`+17.95b`** | **`20.2w`** | `4.61b` | **`0.00%`** | **`0.974`** | **`-1.03`** |
| **`3_FastDLLM_SelfAbs_R1 (v3 BPE-MIN)`** | `0.856` | `+14.99b` | **`20.1w`** | **`4.21b`** | `0.32%` | `0.949` | `+0.15` |
| `4_FastDLLM_SelfAbs_R2 (v3 Damped-ASE)` | `0.758` | `+5.60b` | `19.5w` | `4.48b` | `0.52%` | `0.971` | `+0.07` |
| *Ref: Frozen AR `Qwen2.5-1.5B` + Autoseed* | *`1.000`* | *`+33.37b`* | *`28.9w`* | *`~3.5–4.5b`* | — | — | *`-0.40`* |

---

## Held-Out 1.5B Block-Diffusion Samples ($N = 1$, Zero Training)

### 1. Austen Social Scene (`Assembly Rooms`) — Finance-Committee Slop → Genuine Austen Irony
- **Unsteered `Fast_dLLM_v2_1.5B`:** `P(Austen)=0.116 | ASE=-2.9b | Surp=3.99b | 0-AI MC=+1.11`
  > When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived. The man who was supposed to be the new of the year, George Thompson, was nowhere to be seen... the new chairman of the assembly's finance committee.
- **Self-Abstracted `R1` (`v3`):** **`P(Austen)=1.000 | ASE=+14.7b | sl=18.8w | Surp=4.58b | MIN-Viol=0.0% | Dist2=0.937`**
  > When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived. Mrs. Gates, who had always been averse to men and society, was there. She had on her best gown, which she always wore for important occasions, and she looked more than ever as the most extraordinary woman in the assembly. Mrs. Gates spoke to everyone in her carriage, and of her conduct, she found it extremely agreeable. For she was not averse to society, but she rather wished to be of its most excellent company.

### 2. Shared Drawing-Room — Austen vs. Hemingway (Same Prompt, Opposite Self-Abstracted Styles)
- **Austen (`R1`, `v3`):** **`P(Austen)=1.000 | ASE=+17.7b | sl=16.8w | Surp=4.31b | Dist2=0.907 | 0-AI MC=-1.03`**
  > Two old acquaintances met unexpectedly in the drawing-room before dinner. They both had rather extraordinary lives, but they could not help being very fond of each other. The one was a very poor, sickly woman, but she was the most sensible and most-hearted of her sex, and she could not help finding her very agreeable. The other was a very rich, good-looking man, and he could not help making her very sensible. Indeed, they were very happy, for they liked each other so well.
- **Hemingway (`R2`, `v2`):** **`P(Hemingway)=0.999 | ASE=+7.6b | sl=10.8w | Surp=3.71b | MIN-Viol=0.0% | Dist2=0.932 | 0-AI MC=-0.36`**
  > Two old acquaintances met unexpectedly in the drawing-room before dinner. They had known each other for many years and it was a nice surprise to see them together. They talked and laughed, reminiscing about their old days and their funny stories. They were both glad they could see each other alive before dinner. They had a good time, they said. It's always nice to meet people you haven't seen in a years. They went to the living room for dinner. They sat next to each other.

### 3. Native 1.5B Bidirectional Infilling (`[Prefix] + [MASK × 56] + [Suffix]`) — Beyond Autoregressive LLMs
- **Austen 1.5B Bidir-Infill (`v3`):** **`P(Austen)=0.999 | ASE=+9.1b | Surp=4.40b | Dist2=0.976 | 0-AI MC=-0.06`**
  > **When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived.** Among them, there was one person who was particularly pleased, being one of his own, so they expected nothing else than to see him. This man, being of great worth, came in himself, and was followed by his sister, who he had not seen for many years. **By the end of the evening, everyone agreed that the match was all but settled.**
- **Hemingway 1.5B Bidir-Infill (`v2`):** **`P(Hemingway)=1.000 | ASE=+40.8b | Surp=3.82b | Dist2=0.915 | 0-AI MC=-0.44`**
  > **The train stopped at the small station in the rain.** The window was open and I saw the rain outside. It was so beautiful.
  >
  > When we got off the train, I walked down the small street and came across a nice restaurant. I went in and ordered a nice meal. It was very good. We laughed and talked. **Later we sat at the cafe and drank wine until the dark came down.**

---

## Head-to-Head Speed & Creativity Benchmark (`1.5B` Twins on RTX 3060)

Measured directly via `benchmark_ar_vs_diffusion_benefit.py` (KV-cached `Qwen2.5-1.5B` AR vs. Block-KV-cached `Fast_dLLM_v2_1.5B`, `96 tokens`, 5 seeds × 2 prompts, `temp=0.80, top_p=0.92`):

| Model / Mode (`1.5B`, RTX 3060) | Speed | Latency (`96t`) | Fwd Passes | Tok / Fwd | Dist-2 | Dist-3 | Cross-Seed Novelty | Unique Openings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **AR `Qwen2.5-1.5B` (KV-cached)** | `34.4 t/s` | `2.79s` | `96.0` | `1.00` | **`0.888`** | **`0.959`** | **`0.981`** | `5/5, 5/5` |
| **BlockDiff `Fast_dLLM_v2_1.5B` (`th=0.90`)** | `31.5 t/s` | `3.04s` | `87.0` | `1.10` | `0.807` | `0.896` | `0.975` | `5/5, 5/5` |
| **BlockDiff `Fast_dLLM_v2_1.5B` (`th=0.75`)** | `34.6 t/s` | `2.78s` | `75.9` | `1.26` | `0.724` | `0.815` | `0.975` | `5/5, 5/5` |
| **BlockDiff `Fast_dLLM_v2_1.5B` (`th=0.55`)** | **`41.7 t/s`** (`1.21×`) | **`2.30s`** | `68.4` | `1.40` | `0.670` | `0.746` | `0.968` | `5/5, 5/5` |

**Takeaway:** On open-ended creative prose, block diffusion is neither dramatically faster (`0.92×–1.21×`) nor inherently more diverse than AR (lower thresholds trade diversity for parallel speed). Its unique edge is **native bidirectional / future-anchored conditioning** (infilling, end-rhyme/meter pinning, and in-place MIN-violation repair), plus larger speedups on low-entropy structured outputs.

---

## Honest Limitations Observed

1. **Instruct-Checkpoint Reflexes:** Because `Fast_dLLM_v2_1.5B` was adapted from `Qwen2.5-1.5B-Instruct` (rather than `Qwen2.5-1.5B-Base`), raw sentence prefixes occasionally trigger Instruct reflexes (`"the final answer is C."` in `v3 R1` Hemingway Opening; `"(Note: ...)"` in `v3 R2` Austen Drawing-Room; `"These two sentences are equivalent..."` in `v3 R1` Hemingway Drawing-Room). BPE-level Self-Abstraction automatically detected and suppressed `' final'`, `'*'`, and `'.*\n\n'` in `R2`, rescuing both Hemingway prompts (`P = 0.983` and `0.977`, `Surp = 3.29b` and `3.69b`), though a **Base (non-Instruct)** 1.5B block-diffusion checkpoint would eliminate these reflexes cleanly at the root.
2. **Calibration Overfitting in Round 2:** On mean aggregate metrics, **1 round of Self-Abstraction (`R1`)** beat **2 rounds (`R2`)** on both authors (`0.983 → 0.839` Austen in v2; `0.947 → 0.825` Hemingway in v3) because pooling 2 rounds on 6–10 calibration prompts over-penalizes legitimate vocabulary. One clean self-abstraction round is the sweet spot.
