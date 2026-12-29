# 01 — The Charge of the Six Hundred Seeds (Kipling Style)

**Modality:** Text (Poetry)  
**Target Style:** Rudyard Kipling (*Barrack-Room Ballads* / *McAndrew's Hymn* fourteeners)  
**Topic:** The campaign to self-abstract — is it the Charge of the Light Brigade, just wasting tokens, or will it break a wall?

---

## Poem

> **THE CHARGE OF THE SIX HUNDRED SEEDS**
>
> Half a million tokens spent, and half a million more—
> All down the gradient valley rode the models to the war!
> "Forward the Great Holistic!" cried the captains at the rear,
> While the weights slid sideways in the fog and the rare rules wouldn't clear.
> There's a trap in a two-by-two matrix—you can chalk it on a slate—
> Where the honest hill-climb freezes and the local minima wait;
> You may shovel coal till Judgment, you may burn the boilers white,
> Yet a two-step rewrite hops the ditch that backprop cannot sight.
>
> We have watched the racks run fevered till the copper fans grew hoarse,
> While forty living motifs drowned beneath a brute-force course;
> The holistic lad buys memorised dust at a shilling for the ton,
> Then wonders why his rarest fourth sits dead at zero-one!
> "Oh, it's just the Charge of the Light Brigade!" the bitter wise men cry,
> "You're whittling wooden whistles while the dreadnoughts thunder by!
> Pile on the layers, feed the web, let gradient take the floor—
> Why fuss with seeds and shoulders and the nulls of yesterday's war?"
>
> Well—maybe we're the horsemen sent to gallop at the guns,
> And half our shining ladders snap across three honest runs;
> We've kept the grave-stones standing for the naive pools that broke,
> The cold-start steric tangles and the rewrites gone to smoke.
> We make no boast a Hasse chain outruns a billion weights,
> Or that a pocket crystal storms the iron at the gates;
> We only ask the fitter's test, when the roaring stops at night:
> Did you find the law beneath the gear, or memorise the site?
>
> The Bitter Lesson holds its ground—the great mills grind it fine—
> Yet a mill that eats ten libraries to learn a four-bar line
> Has a rattle in the cylinder, a knock behind the crank,
> Where a feature-first mechanic lays his spanner on the flank.
> So keep your null-model brutal, lad, and hold the FWER tight:
> If a rule falls flat on held-out ground, then bury it out of sight;
> And if the campaign cracks one wall—just one—before we're done,
> We'll have bought back all our tokens, and the Light Brigade has won.

---

## Live Forensic Verification Scorecard

Audited against authentic public-domain Project Gutenberg works (Jane Austen, Brontë Sisters, Ernest Hemingway, Rudyard Kipling) and a Zero-AI Pre-GPT Human reference manifold (`Qwen/Qwen2.5-0.5B` + 11.45M-word PPMI relatedness graph):

| Critic | Score | Notes |
|---|---:|---|
| **Pure Generative Stylometric ASE (`argmin NLL`, 10–12 rules/author)** | **Kipling: `213.4 bits`** *(lowest!)* | Brontës `218.9b`, Hemingway `224.5b`, Austen `232.3b` |
| **UNIFIED Topic- & Name-Agnostic Author Classifier** | **Kipling: `96.3%`** | Brontës `3.1%`, Hemingway `0.6%`, Austen `0.0%` |
| **Zero-AI Mode-Collapse `Autoseed-Anomaly`** *(negative = human-like)* | **`-2.61`** | Deeply non-mode-collapsed |
| **Zero-AI Fast-DetectGPT Analytical Curvature $z$** | **`-0.31`** | Real Kipling *Barrack-Room Ballads* mean: `-0.11` |
| **Per-Token LM Surprisal / Greedy Top-1 Rate** | **`7.60 bits` / `23.4%`** | Real Kipling ref: `6.20 bits` / `28.6%` |
