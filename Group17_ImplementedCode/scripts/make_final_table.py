"""Render the six-model IEEE result table from verified analysis CSV only."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "final" / "summary.csv"
DEST = ROOT / "final_report" / "ablation_table.tex"
COST_DEST = ROOT / "final_report" / "cost_table.tex"
ORDER = ["baseline_a", "baseline_b", "emotionshift", "no_bypass", "no_speaker", "lstm"]
LABELS = {
    "baseline_a": "A: Current RoBERTa", "baseline_b": "B: History RoBERTa",
    "emotionshift": "C: EmotionShift", "no_bypass": "D: No bypass",
    "no_speaker": "E: No speaker embedding", "lstm": "F: Matched LSTM",
}
METRICS = ["macro_f1", "weighted_f1", "shift_macro_f1", "nonshift_macro_f1",
           "predicted_shift_f1", "persistence_rate"]


def format_result(row, metric):
    return f"${100*float(row[metric + '_mean']):.2f}\\pm{100*float(row[metric + '_std']):.2f}$"


def main():
    if not SOURCE.exists():
        raise SystemExit(f"Missing {SOURCE}; complete and analyze all Modal runs first")
    with SOURCE.open(newline="", encoding="utf-8") as file:
        rows = {row["model_key"]: row for row in csv.DictReader(file)}
    if set(rows) != set(ORDER):
        raise SystemExit(f"Expected six complete models, found {sorted(rows)}")
    lines = [
        r"\begin{table*}[!t]",
        r"\caption{MELD test results, mean $\pm$ sample SD across three seeds. S/N-MF1 are macro-F1 on gold-shift/non-shift turns. Pred.-shift F1 detects whether the speaker's emotion changed; persistence is the fraction of gold shifts predicted as the prior gold emotion (lower is better). All values are percentages.}",
        r"\label{tab:final-results}", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{lrrrrrr}", r"\toprule",
        r"Model & Macro-F1 & Weighted-F1 & S-MF1 & N-MF1 & Pred.-shift F1 & Persistence \\",
        r"\midrule",
    ]
    for name in ORDER:
        row = rows[name]
        lines.append(LABELS[name] + " & " + " & ".join(format_result(row, metric) for metric in METRICS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(DEST)
    cost = [r"\begin{table}[t]", r"\caption{Model size and forward latency. Original A/B/C and Modal D/E/F were measured in separate T4 sessions, so latency comparisons are descriptive.}",
            r"\label{tab:cost}", r"\centering", r"\small", r"\begin{tabular}{lrr}",
            r"\toprule", r"Model & Parameters (M) & Latency (ms/turn) \\", r"\midrule"]
    for name in ORDER:
        row = rows[name]
        label = LABELS[name].split(":", 1)[0]
        cost.append(f"{label} & {float(row['parameters_mean'])/1e6:.2f} & "
                    f"${float(row['latency_ms_mean']):.2f}\\pm{float(row['latency_ms_std']):.2f}$" + r" \\")
    cost += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    COST_DEST.write_text("\n".join(cost) + "\n", encoding="utf-8")
    print(COST_DEST)


if __name__ == "__main__":
    main()
