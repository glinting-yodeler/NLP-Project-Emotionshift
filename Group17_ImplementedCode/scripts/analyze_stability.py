"""Measure whether three independently trained seeds give the same test label."""

from pathlib import Path

import numpy as np
import pandas as pd

from analyze_ablations import MODELS, SEEDS, load


ROOT = Path(__file__).resolve().parents[1]
rows = []
for key in MODELS:
    frames = [load(key, seed) for seed in SEEDS]
    reference = frames[0]
    keys = list(zip(reference.dialogue_id, reference.utterance_id))
    for frame in frames[1:]:
        assert keys == list(zip(frame.dialogue_id, frame.utterance_id))
        assert np.array_equal(reference.label.to_numpy(), frame.label.to_numpy())
    labels = np.stack([frame.predicted_emotion.to_numpy() for frame in frames])
    unanimous = (labels == labels[0]).all(axis=0)
    shift = reference.gold_shift.eq(True).to_numpy()
    nonshift = reference.gold_shift.eq(False).to_numpy()
    rows.append({
        "model_key": key,
        "all_unanimous": float(unanimous.mean()),
        "shift_unanimous": float(unanimous[shift].mean()),
        "nonshift_unanimous": float(unanimous[nonshift].mean()),
        "n_all": len(unanimous), "n_shift": int(shift.sum()),
        "n_nonshift": int(nonshift.sum()),
    })

summary = pd.DataFrame(rows)
summary.to_csv(ROOT / "results" / "final" / "prediction_stability.csv", index=False)
tex = [
    r"\begin{table}[t]",
    r"\caption{Three-seed agreement on the test set. Entries are the percentage of turns for which all three seeds predict the same emotion; higher agreement does not imply higher accuracy.}",
    r"\label{tab:stability}",
    r"\centering\small\setlength{\tabcolsep}{4pt}",
    r"\begin{tabular}{lrrr}",
    r"\toprule",
    r"Model & All & Gold shift & Gold non-shift \\",
    r"\midrule",
]
for letter, row in zip("ABCDEF", summary.itertuples()):
    tex.append(f"{letter} & {100*row.all_unanimous:.1f} & {100*row.shift_unanimous:.1f} & {100*row.nonshift_unanimous:.1f} \\\\")
tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
(ROOT / "final_report" / "stability_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
print(summary.to_string(index=False))
