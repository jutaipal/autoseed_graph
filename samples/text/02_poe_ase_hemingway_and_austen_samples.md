# 02 — Product-of-Experts (PoE) Stylometric-ASE + Autoseed Guided Prose Samples

**Modality:** Text (Prose Generation)  
**Generator:** `Qwen/Qwen2.5-1.5B` (unfine-tuned base LM) steered token-by-token via Product-of-Experts:
$$\log P_{\text{PoE}}(w_t \mid w_{<t}) = \log P_{\text{LM}}(w_t \mid w_{<t}) + \beta\bigl(\log P_{M_{\text{target}}}(s(w_t)\mid s_{<t}) - \log P_{M_{\text{rivals}}}(s(w_t)\mid s_{<t})\bigr) + \gamma\,\text{Autoseed}_{4\text{-gram}}(s_{<t}, s(w_t))$$
where $M_{\text{author}}$ are compact 10–13 rule (~320-bit) Stylometric ASE causal grammars (`V = 16` character-name-free syntactic classes) trained on Project Gutenberg novels, with $\beta = 1.5, \gamma = 0.6$.

---

## Task A — Hemingway-Style Opening

**Prompt:** *"The train stopped at the small station in the rain."*

### Unsteered Base LM ($\beta = 0, \gamma = 0$)
> The train stopped at the small station in the rain. The driver was waiting on the ground for a minute. Then he ran up to the front door and told the station master that the train had got into water . There were five people on the train. But there was only one man, Mr White in all his clothes. The woman must be poor because there was always nothing to eat and drink in her handbag. She didn't have a shirt or trousers on. Her shoes were so old that she took them off as soon as(只要) they reached the station .She had to take out all her money and kept it in one handbag, but you couldn't see where there was enough.

- `avg_sent_len = 13.7 words` | Stylometric ASE NLLs: Hemingway `216.1b` vs. Austen `217.5b` (margin `1.4b`) | `greedy_top1 = 36.7%`

### PoE ASE-Guided Hemingway ($\beta = 1.5, \gamma = 0.6$)
> The train stopped at the small station in the rain. The weather was foggy, the sky dark. It was around 10 o'clock. He had got on at Carl's Corner and I'd brought a bag of sandwiches. We were heading for Glasgow. The rain came down in sheets. He was excited because it wasn't raining where we lived, so when we got to the station and he heard the news about the flood（洪水）at his home. What could I think of but that same rain at the end of the day at a small town in the north of England.
>
> All day long we'd driven.

- `avg_sent_len = 11.4 words` | Stylometric ASE NLLs: **Hemingway `204.0b`** vs. Austen `230.0b` (**margin jumped `1.4b → 26.0b`!**) | UNIFIED Hemingway: **`1.000`** | `greedy_top1` dropped `36.7% → 28.9%`

---

## Task B — Austen-Style Social Situation

**Prompt:** *"When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived."*

### Unsteered Base LM ($\beta = 0, \gamma = 0$)
> When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived. For a moment, the party looked down to see Mrs. Vandemeyer seated beside them on one of the couches; then they all looked up and saw that she was in fact Mr. Thorne himself.
>
> The man stood there, with his arms hanging empty at his sides. An expression of profound distress passed over his face as he observed the two women who sat so close to him; and a moment later he turned away from them, and walked past Mr. Vorden into the darkness.
>
> "What!" said Mrs. Vandemeyer sharply as she drew breath; "what is it?"

- `avg_sent_len = 13.0 words` | UNIFIED Author Probs: Austen `0.243`, Brontës `0.162`, Hemingway `0.584` | `greedy_top1 = 40.6%`

### PoE ASE-Guided Austen ($\beta = 1.5, \gamma = 0.6$)
> When the carriage drew up before the assembly rooms that evening, everyone in the parlor turned to see who had arrived. No one had yet returned from his errand, but the children were still in their places. In her own little corner she was standing at last; and before she could reach it, two others had been brought to them, none of whom had ever even crossed the threshold of her house.
>
> As soon as they were seated in their places, Mary sat down opposite to Caroline. "I'm sorry, Miss Caroline," Alice said, looking full at her and feeling ashamed for it; but she went on: "to be quite frank with you, I am in as much agony about it as if there were a great fire just waiting to start."

- `avg_sent_len` **doubled** `13.0w → 26.2w` (multi-clause periodic Austenian syntax!) | Stylometric ASE NLLs: **Austen `240.8b`** vs. Hemingway `261.5b` (**20.7-bit Austen margin!**) | UNIFIED Austen Prob jumped **`0.243 → 0.916`** (+67.3 pts!) | `greedy_top1` dropped `40.6% → 31.2%`

---

## Notes on Raw 1.5B Base-LM Limitations Observed
1. Because `Qwen/Qwen2.5-1.5B` is a small bilingual base model (no ASCII filter), occasional Chinese gloss tokens (`flood（洪水）`) leak from the base prior.
2. Pure 16-symbol syntax steering shifts sentence rhythm, clause nesting, and author likelihood dramatically (`+20–26 bits`, `+67 pts` Austen probability), but **semantic coherence and world-model quality remain bounded by the base LM** (on a neutral drawing-room prompt, PoE-Austen once drifted into a multiple-choice handshake puzzle from Qwen's math pretraining). Using an ASCII-filtered 7B+ base LM (or combining PoE syntax steering with a lexical/register prior) resolves both artifacts.
