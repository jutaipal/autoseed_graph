# 03 — Autoseed Inside the LLM: Zero-Rejection ($N = 1$) Force-Weighted LoRA Samples

**Modality:** Text (Zero-Rejection Single-Pass Generation, $N = 1$)  
**Method:** Rank-8 LoRA (1.78M trainable params on `Qwen/Qwen2.5-1.5B`, 80 steps on RTX 3060) trained with **per-token Autoseed + Stylometric ASE sequence force-weighting**:
$$\mathcal{L}_{\text{Autoseed}}(\theta) = -\frac{\sum_t u_t \log P_\theta(w_t \mid w_{<t})}{\sum_t u_t}, \quad u_t = 1 + \alpha_{\text{ASE}} \max\!\bigl(0, \Delta E_{\text{ASE}}(s_t \mid s_{<t})\bigr) + \alpha_{\text{AS}}\,\mathbb{1}[\text{Autoseed}_{4\text{-gram}}(s_{t-3:t})]$$
Evaluated strictly at **$N = 1$ (zero rejection sampling, zero runtime logit hook)** across 6 prompts per author against Unsteered Base LM, Runtime PoE, and matched Standard Uniform LoRA ($u_t \equiv 1$).

---

## Quantitative $N = 1$ Summary (Mean over 6 Prompts / Author, Zero Cherry-Picking)

| Mode (All $N = 1$, Zero Rejection) | Hemingway Prob | Hemingway ASE Margin | Hemingway SentLen | Austen Prob | Austen ASE Margin | Austen SentLen |
|---|---:|---:|---:|---:|---:|---:|
| 1. Base Unsteered (`Qwen2.5-1.5B`) | 0.661 | +11.81b | 15.6w | 0.675 | +4.56b | 17.0w |
| 2. Runtime PoE (`ASE + Autoseed + Lex`, 0 training) | 0.853 | +29.06b | 10.9w | 0.660 | +14.61b | 16.5w |
| 3. Standard Uniform LoRA ($u_t \equiv 1$, 0 hook) | 0.972 | +19.46b | 16.9w | 0.782 | +12.07b | 19.3w |
| **4. Autoseed Force-Weighted LoRA (0 hook)** | **0.999** | **+26.95b** | **12.6w** | **0.867** | **+16.07b** | **18.5w** |
| **5. Autoseed Weighted LoRA + Light PoE** | **1.000** | **+40.09b** | **12.3w** | **0.994** | **+24.98b** | **24.5w** |

---

## Selected Zero-Rejection ($N = 1$, Zero Runtime Hook) Samples

### Hemingway Opening — Autoseed Force-Weighted LoRA (`P(Hemingway) = 0.996`, `ASE Margin = +31.2b`)
> The train stopped at the small station in the rain. Bill and the two others got down from the train, tied up outside. We went out onto the platform and stood under the overhead wooden roof as it poured down on us. There were a lot of people milling about in the damp rain. Some had wet, brown jackets over their coats, some had no coats at all.
>
> When we came out into the open air it was not raining any more and the town seemed to dry itself off after being drenched. We went across the square toward the inn, passing a lot of people milling about on their way into the inns.

### Austen Social Situation — Autoseed Force-Weighted LoRA (`ASE Margin = +12.9b`, `SentLen = 18.5w`)
> When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived. Lady Catherine, Mrs. Dashwood, her daughters, and Elinor were already seated round the table; but the others also were soon invited to sit down.
>
> On their entrance Colonel Brandon came over with them into the drawing-room. He was not attended, as was usual in such cases, by any of his servants; but he stood before Mrs. Dashwood and Elinor as she entered the room--a man whose countenance often astonished them for its unusual calmness, and whom they had not known to speak in a whole sentence since their first meeting.

### Shared Drawing-Room Prompt — Austen (`P(Austen) = 0.962`, `ASE Margin = +13.5b`, `0-AI MC = -0.41`)
> Two old acquaintances met unexpectedly in the drawing-room before dinner. One of them was Mrs. Bennet, and the other Jane Bingley--I should rather say Mr. Bingley also; for it may be remembered that when he returned to Nash’s Park from town, as I was then there with him, a little girl came into the room and addressed herself directly to him in such affectionate terms of regard for himself that he could not but be much pleased; so they were very nearly acquainted before long.

### Shared Drawing-Room Prompt — Hemingway (`P(Hemingway) = 0.999`, `ASE Margin = +24.5b`, `SentLen = 7.6w`, `0-AI MC = -1.10`)
> Two old acquaintances met unexpectedly in the drawing-room before dinner. They knew each other somewhat well. One was a widow and the other her son. She had been his wife, but no longer.
>
> “Good night,” said Mike. “It’s been nice to meet you.”
>
> “I like wine better than any woman. I wouldn’t touch a female in the street.” She shook hands and went out.
>
> “She oughter be proud of herself,” Mike said. “She’s had one helluva run.”
>
> “We met him at the end of the bull-fight, in this hotel we’re staying at.” Jake got up. Bill brought out a bottle and two glasses.
