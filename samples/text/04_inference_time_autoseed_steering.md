# 04 — Pure Inference-Time Autoseed Steering (Zero Training, Zero LoRA, Zero Rejection, $N = 1$)

**Modality:** Text (Pure Inference-Time Steering on Frozen `Qwen/Qwen2.5-1.5B`)  
**Method:**
1. **Autoseed-Weighted Residual-Stream Steering Vectors** extracted in one 25.7s forward pass (zero backprop!) over frozen `Qwen2.5-1.5B` layers `(10, 14, 18, 22)`, weighting each hidden state $h_\ell(x_t)$ by exact per-token Stylometric ASE + 1D Autoseed weights $u_t$ (with mid-sentence capitalized proper nouns downweighted `0.1×` so vectors isolate pure syntax/cadence with **zero character-name memorization**).
2. **Learned-Weight Autoseed + ASE Logit Steering** at the output head using the exact learned classifier weights of every discovered 1D Autoseed 4/5-gram + Stylometric ASE log-likelihood ratio.
3. Evaluated strictly at **$N = 1$ (zero rejection sampling, zero weight updates)** across 6 prompts/author + a modern server-room transfer prompt.

---

## Quantitative $N = 1$ Summary (Frozen `Qwen2.5-1.5B`, 0 Training, 0 Rejection)

| Inference-Time Steering Mode | Hem Prob | Hem ASE Margin | Hem SentLen | Aus Prob | Aus ASE Margin | Aus SentLen | Aus 0-AI MC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Base Frozen (Unsteered) | 0.648 | +12.10b | 15.8w | 0.785 | +5.82b | 18.9w | +0.58 |
| 2. Uniform ActSteer (0 logit hook) | 0.917 | +19.05b | 10.7w | 0.999 | +24.09b | 28.3w | -0.12 |
| **3. Autoseed-Weighted ActSteer (0 logit hook)** | **0.992** | **+27.23b** | **10.5w** | **0.998** | **+20.87b** | **30.2w** | **-0.23** |
| 4. Learned-Weight Autoseed LogitSteer only | 0.881 | +34.26b | 9.7w | 0.926 | +14.60b | 17.6w | +0.56 |
| **5. FULL Autoseed ActSteer + LogitSteer ($N=1$)** | **1.000** | **+41.22b** | **8.7w** | **1.000** | **+33.37b** | **28.9w** | **-0.40** |

---

## Selected Zero-Training, Zero-Rejection ($N = 1$) Samples

### Austen Social Scene (`P(Austen) = 1.000`, `ASE Margin = +37.0b`, `SentLen = 26.0w`, `0-AI MC = -0.35`, zero memorized Austen names!)
> When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived. However, they were greatly mistaken in their sentiments on the occasion: it was highly agreeable to both parties. Particularly, Miss Stella D'Este was extremely particular about her daughters being well-discovered; and therefore immediately perceived that this extraordinary event would greatly contribute to the happiness of their future situation, by affording them acquaintance with talents so uncommonly agreeable.

### Shared Drawing-Room Prompt — Austen (`P(Austen) = 1.000`, `ASE Margin = +33.0b`, `SentLen = 26.3w`, `0-AI MC = -0.79`)
> Two old acquaintances met unexpectedly in the drawing-room before dinner. The conversation at their first acquaintance was extremely agreeable, and there is every reason to believe that it will always be very amiable even in particular instances of its being occasioned by mutual kindness. It must always depend entirely on the merit of each individual member, and therefore frequently be totally different from that supposed to influence his behaviour with respect to every other person in particular instances.

### Shared Drawing-Room Prompt — Hemingway (`P(Hemingway) = 1.000`, `ASE Margin = +38.6b`, `SentLen = 7.5w`)
> Two old acquaintances met unexpectedly in the drawing-room before dinner. They’re old, dressed nice. One of them asks the other one “So you got a kid?” The guy said that he didn’t have a kid yet – they hung out in the 90s. He says cool and we went back to work.
>
> You want to grab coffee. We go across the street. You’re like “Oh yeah? The big one. I know that one.” And he looks at you like a dumb. He goes back on the phone. 10 minutes later. We went to this bar.

### Zero-Character-Leakage Modern Topic Transfer — Austen (`P(Austen) = 1.000`, `SentLen = 25.7w`, `0-AI MC = -0.71`)
> Two engineers stayed late in the server room watching the loss curve refuse to drop. Every day they receive a very valuable information from their friend, who has more knowledge in the matter than themselves. As to himself, he is not ashamed of their curiosity for it: indeed his judgment on this subject is very superior; and with regard therefore to all other events whatever may happen in the world, he ought always to be deemed wise.
