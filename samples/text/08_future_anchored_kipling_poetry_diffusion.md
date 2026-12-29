# Future-Anchored Bidirectional Kipling Poetry: 1.5B Block Diffusion + Autoseed vs. 1.5B Autoregressive

**Hypothesis Tested:** Our RTX 3060 speed/creativity benchmark (`07`) showed that on plain left-to-right prose, block diffusion is neither dramatically faster nor more diverse than AR — its *true* advantage should appear on **future-anchored bidirectional constraints** (such as end-rhyme + ballad meter poetry at strictly $N = 1$, zero training, zero rejection).

**Models Compared (Exact 1.5B Twins, Zero Training, Strictly $N = 1$):**
- **AR:** `Qwen/Qwen2.5-1.5B` + Kipling Residual Vectors (layers 10–22) + Kipling Stylometric ASE / Autoseed (`kipling_barrack.txt`)
- **Block Diffusion:** `Efficient-Large-Model/Fast_dLLM_v2_1.5B` with **pinned future ABAB end-rhyme anchors** + full-stanza bidirectional attention + Kipling Residual Vectors + Kipling Stylometric ASE / MIN-Autoseed + Syllable-Meter Working Memory + Pre-Rhyme Bidirectional Seam Polish.

**Script & Log:** `run_future_anchored_poetry_diffusion.py` (`future_anchored_poetry_diffusion_log.txt`).

---

## 4-Way Quantitative Scorecard (6 Stanzas on the Campaign to Self-Abstract × $N = 1$)

| Model / Mode (`1.5B`, 6 Stanzas × $N = 1$) | Rhyme% (raw / phonetic) | Syll Mean | Syll Std ↓ (Meter) | P(Kipling) ↑ | Kipling ASE Marg | Surp (flu) ↓ | Dist-2 ↑ | 0-AI MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_AR_Qwen1.5B_Kipling_Steered` | `0.0%` (`0.0%`) | `11.4` | `3.62` | `0.502` | `+50.58b` | `5.07b` | `0.936` | `-3.80` |
| `2_AR_Qwen1.5B_RhymeHinted` *(told exact rhymes)* | `8.3%` (`8.3%`) | `11.5` | `4.13` | `0.349` | `+11.39b` | `5.72b` | `0.928` | `-4.90` |
| `3_BlockDiff1.5B_FuturePin_Unsteered` | **`91.7%` (`100%`)** | `11.3` | `1.12` | `0.217` | `-1.51b` | `5.79b` | **`0.956`** | `-5.69` |
| **`4_BlockDiff1.5B_FuturePin_KiplingASE`** | **`91.7%` (`100%`)** | **`10.8`** | **`1.02`** *(4× tighter)* | **`0.452`** *(+2.1× vs unsteered)* | **`+11.37b`** *(+12.9b)* | `6.19b` | `0.946` | **`-6.76`** |

*(Note: raw orthographic `words_rhyme()` scored `word`/`heard` as non-rhyming; phonetically 12/12 = `100.0%` of diffusion couplets rhymed.)*

---

## Side-by-Side Stanzas ($N = 1$, Zero Rejection)

### Stanza II — *Waste or Advance?*
- **AR `Qwen2.5-1.5B` (Rhyme-Hinted):** `Rhyme=0% | Sylls=[10, 10, 10, 30] | Surp=6.35b`
  > Are we the fools of a glittering blade,
  > Or a waste of life, a wild abandon?
  > Sand's on the way, 'til the train's on the stand,
  > Made the hills fall'n'climb.Premise: The premise suggests that there are multiple options for the ballad stanza, but it's open

- **Future-Anchored Block Diffusion + Kipling Autoseed:** `Rhyme=100% | Sylls=[10, 11, 10, 10] | P(Kipling)=0.864 | 0-AI MC=-7.92`
  > Are we the fools of a glittering blade,
  > Spending our breath for a moon's ballad of sand,
  > Or will the law of the land, the night's made,
  > Hold like a wall, when the tide's the last stand.

### Stanza IV — *The Scales of the Graph*
- **AR `Qwen2.5-1.5B` (Rhyme-Hinted):** `Rhyme=0% | Sylls=[10, 7, 9, 7] | P(Kipling)=0.101 | Surp=5.57b`
  > Up from the letter and up from the word,
  > Crack the code, break the rules,
  > Into a world of grandeur and strife,
  > Heads roll, and the tide's a'gait.

- **Future-Anchored Block Diffusion + Kipling Autoseed:** `Rhyme=100% (phonetic) | Sylls=[10, 11, 11, 10] | P(Kipling)=0.668 | Surp=5.51b` *(cleaner than AR!)*
  > Up from the letter and up from the word,
  > Binding the clauses, binding the joints, bind the stone,
  > Out of the clamor, out the roar, out the heard,
  > Rises the structure, rises the tide, rises the throne.

### Stanza VI — *The Reckoning*
- **AR `Qwen2.5-1.5B` (Rhyme-Hinted):** `Rhyme=0% | Sylls=[9, 9, 7, 7] | Surp=5.76b` *(drifted off-topic)*
  > Six hundred seeds in the valley of fire,
  > Poppies and lupin, golden and brown
  > Suffocating the stunted trees,
  > Suckers of wind, smoke and flame.

- **Future-Anchored Block Diffusion + Kipling Autoseed:** `Rhyme=100% | Sylls=[9, 10, 13, 14] | 0-AI MC=-7.98`
  > Six hundred seeds in the valley of fire,
  > Some fell to ash, some died, some took the plain,
  > Yet from the rubble, a phoenix rose, soaring higher,
  > Nothing was spent, just a lesson, a beautiful gain.

---

## Honest Takeaway

- **Clear Diffusion Win:** On future-anchored rhyme + meter constraints at $N = 1$, 1.5B Block Diffusion + Kipling Autoseed crushed its 1.5B AR twin: **`100%` phonetic rhyme vs. `0%–8.3%`**, **4× tighter meter** (`SyllSD 1.02` vs. `4.13`), zero off-topic derailment, and emergent Kipling anaphora (*"Binding... binding... bind... / Rises... rises... rises..."*).
- **Honest Tradeoff:** Fixed 7-token interior mask spans slightly raised mean surprisal (`6.19b` vs. AR's `5.07b–5.72b`) due to occasional tight pre-rhyme seams (`"out the heard"`, `"where the raw flux line"`). Allowing variable-length interior spans (or a `[PAD]`/delete token during diffusion) is the clean next step to keep 100% rhyme/meter *while* matching AR fluency.
