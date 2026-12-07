"""Combine every test, Holm-adjust the p-values, write results/all_tests.csv."""
import sys
import pandas as pd
from common import holm

out = sys.argv[1] if len(sys.argv) > 1 else "results"
df = pd.concat([pd.read_csv(f"{out}/si_tests.csv"), pd.read_csv(f"{out}/daily_tests.csv")], ignore_index=True)
df = df[df.periods > 0].copy()
df["p_holm"] = holm(df.p.values).round(4)
df["p"] = df.p.round(4)
df["passes"] = (df.p_holm < 0.05) & (df["ann_excess_%"] > 0)
cols = ["test", "universe", "start", "periods", "ann_excess_%", "ann_gross_excess_%", "ann_cost_%", "t_nw", "p", "p_holm", "passes",
        "avg_names", "ann_return_%", "ann_vol_%", "hit_%"]
df = df[[c for c in cols if c in df.columns]]
df.to_csv(f"{out}/all_tests.csv", index=False)
print(len(df), "tests;", int(df.passes.sum()), "positive and Holm < 0.05;", int((df.p_holm < 0.05).sum()), "significant either sign")
print(df.to_string(index=False))
