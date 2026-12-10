"""Compare keep-features results of two optic lobes (same cell types): replication of motifs."""
import sys
import pandas as pd

a, b = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
for k in sorted(set(a.k) | set(b.k)):
    A, B = set(a[a.k == k].motif), set(b[b.k == k].motif)
    print(f"k={k}: right {len(A)}, left {len(B)}, in both {len(A & B)} ({len(A & B) / max(1, len(A | B)):.0%} of union)")
both = a.merge(b, on=["k", "motif"], suffixes=("_R", "_L"))
pd.set_option("display.width", 250, "display.max_colwidth", 140)
print("\nmotifs found on both sides (round R/L, z R/L):")
print(both.sort_values(["k", "round_R"])[["k", "round_R", "round_L", "z_R", "z_L", "motif"]].to_string(index=False))
for side, d in (("right", a), ("left", b)):
    t4 = d[d.motif.str.contains(r"=T4")]
    print(f"\n{side}: maxima with T4: {len(t4)}")
    print(t4[["round", "k", "observed", "expected", "z", "motif"]].to_string(index=False))
