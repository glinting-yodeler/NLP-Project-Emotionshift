"""Summarise the most frequent gold emotion changes in saved C predictions."""

from pathlib import Path

import pandas as pd

from analyze_ablations import ensemble, load


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"
pred = ensemble([load("emotionshift", seed) for seed in (17, 29, 43)])
shifts = pred.loc[pred.gold_shift.eq(True)].copy()
shifts["persistence_error"] = shifts.predicted_emotion.eq(shifts.previous_gold_emotion)
summary = (
    shifts.groupby(["previous_gold_emotion", "gold_emotion"], as_index=False)
    .agg(turns=("persistence_error", "size"), persistence_errors=("persistence_error", "sum"))
    .sort_values(["turns", "previous_gold_emotion", "gold_emotion"], ascending=[False, True, True])
)
summary.to_csv(OUT / "transition_pair_summary.csv", index=False)
top = summary.head(6)
rows = [
    r"\begin{table}[t]",
    r"\caption{Frequent gold same-speaker changes in the test set and C ensemble persistence errors. These six pairs cover only part of the 1,003 gold shifts.}",
    r"\label{tab:transition-pairs}",
    r"\centering\small\setlength{\tabcolsep}{4pt}",
    r"\begin{tabular}{lrr}",
    r"\toprule",
    r"Gold change & Turns & C persists \\",
    r"\midrule",
]
for row in top.itertuples():
    rows.append(f"{row.previous_gold_emotion.title()} $\\to$ {row.gold_emotion.title()} & {row.turns} & {row.persistence_errors} \\\\")
rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(ROOT / "final_report" / "transition_table.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(top.to_string(index=False))
