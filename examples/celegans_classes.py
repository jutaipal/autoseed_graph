"""Neuron class from C. elegans cell name.

Rules: strip a two-digit index (DA01 -> DA); strip trailing L/R only if both the L and
R variant exist (AVAL/AVAR -> AVA, but AVL, AQR stay); then strip D/V only if both
variants exist with equal cell counts (RMED/RMEV -> RME, SMDDL -> SMD; AVD stays;
RID (1 cell) and RIV (2 cells) stay separate).
Muscles, other end organs and lower-case (non-neuronal pharyngeal) cells are labelled
by their node_type.
"""
import re
from collections import Counter


def neuron_classes(names_types):
    names_types = list(names_types)
    keep_type = ("BODYWALL MUSCLES", "OTHER END ORGANS")
    s0 = {n: re.sub(r"\d{2}$", "", n) for n, t in names_types if t not in keep_type and n[0].isupper()}
    S0 = set(s0.values())
    s1 = {n: (s[:-1] if s[-1] in "LR" and s[:-1] + "L" in S0 and s[:-1] + "R" in S0 else s)
          for n, s in s0.items()}
    S1 = set(s1.values())
    size = Counter(s1.values())
    out = {}
    for n, t in names_types:
        if n not in s1:
            out[n] = t.title()
            continue
        s = s1[n]
        if s[-1] in "DV" and s[:-1] + "D" in S1 and s[:-1] + "V" in S1 and size[s[:-1] + "D"] == size[s[:-1] + "V"]:
            s = s[:-1]
        out[n] = s
    return out
