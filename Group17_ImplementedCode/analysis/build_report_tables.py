"""Generate report tables from the verified Desktop final_stats.json."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
stats = json.loads((root / "results/final/extended/final_stats.json").read_text())
out = root / "final_report"
main = {r["model_key"]: r for r in stats["main"]}
classes = {r["letter"]: r for r in stats["per_class"]}
comp = {(r["pair"], r["metric"]): r for r in stats["comparisons"]}
models = [("A","baseline_a","Current"),("B","baseline_b","History"),
          ("C","emotionshift","EmotionShift"),("D","no_bypass","No bypass"),
          ("E","no_speaker","No speaker"),("F","lstm","LSTM")]

def write(name, caption, label, spec, header, rows):
    lines = [r"\begin{table}[!t]", r"\caption{" + caption + "}",
             r"\label{" + label + "}", r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{" + spec + r"}\toprule", header + r"\\\midrule"]
    lines += [row + r"\\" for row in rows]
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    (out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

def pm(row, field):
    return "$" + f"{100*row[field+'_mean']:.2f}" + r"\pm" + f"{100*row[field+'_std']:.2f}" + "$"

lines = [r"\begin{table*}[!t]",
         r"\caption{MELD test results (\%), mean $\pm$ sample SD over three seeds. S/N-MF1 classify gold-shift/non-shift turns; predicted-shift F1 detects change; persistence is lower when better.}",
         r"\label{tab:final-results}", r"\centering\footnotesize\setlength{\tabcolsep}{1.7pt}",
         r"\begin{tabular}{lrrrrrrr}\toprule",
         r"Model & Macro-F1 & Weighted-F1 & Accuracy & S-MF1 & N-MF1 & Pred.-shift F1 & Persistence\\\midrule"]
for letter, key, label in models:
    row = main[key]
    fields = ("macro_f1","weighted_f1","accuracy","shift_macro_f1",
              "nonshift_macro_f1","predicted_shift_f1","persistence_rate")
    lines.append(letter + ": " + label + " & " + " & ".join(pm(row, f) for f in fields) + r"\\")
lines += [r"\bottomrule\end{tabular}\end{table*}"]
(out / "ablation_table.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")

write("per_class_table.tex", "Absolute per-class F1 (\\%), mean over three seeds.",
      "tab:per-class", "lrrrrrrr",
      "Model & Ang & Dis & Fear & Joy & Neu & Sad & Sur",
      [letter + " & " + " & ".join(f"{100*classes[letter][label]:.1f}" for label in
       ("anger","disgust","fear","joy","neutral","sadness","surprise"))
       for letter, _, _ in models])

def ci(row):
    return f"{100*row['ensemble_difference']:+.2f} [{100*row['ci_low']:+.2f},{100*row['ci_high']:+.2f}]"

write("paired_main_table.tex",
      "Overall macro-F1 differences (points). Seed subtracts three-seed means; ensemble averages probabilities first. Brackets show paired 95\\% dialogue-bootstrap intervals.",
      "tab:paired-main", "lrr", "Pair & Seed & Ensemble [95\\% CI]",
      [p + " & " + f"{100*comp[(p,'macro_f1')]['seed_mean_difference']:+.2f}" +
       " & " + ci(comp[(p,"macro_f1")])
       for p in ("B-A","C-B","D-C","E-C","F-C","D-B","F-B")])

write("paired_transition_table.tex",
      "Paired ensemble differences (points), with 95\\% dialogue-bootstrap intervals. S/N classify gold shift/non-shift turns; P-F1 detects predicted shifts.",
      "tab:paired-transition", "lrrr", "Pair & S-MF1 & N-MF1 & P-F1",
      [p + " & " + " & ".join(ci(comp[(p,m)]) for m in
       ("shift_macro_f1","nonshift_macro_f1","predicted_shift_f1"))
       for p in ("B-A","C-B","D-C","E-C","F-C")])

write("transition_table.tex",
      "Persistence errors on the six most common same-speaker gold changes.",
      "tab:transition-pairs", "lrrrrrrr",
      "Gold change & Turns & A & B & C & D & E & F",
      [r["previous_gold"].capitalize()[:3] + r"$\to$" + r["gold"].capitalize()[:3] +
       " & " + " & ".join([str(r["turns"])] + [str(r[x]) for x in "ABCDEF"])
       for r in stats["transition_pairs"]])
print("Generated five tables from verified Desktop outputs.")
