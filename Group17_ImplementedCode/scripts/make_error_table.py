"""Build a compact IEEE error-category table from reviewed saved predictions."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "final" / "error_category_counts.csv"
DEST = ROOT / "final_report" / "error_table.tex"
LABELS = [
    ("first appearance", "First appearance"),
    ("missed shift / persistence", "Gold shift: persistence"),
    ("wrong emotion after shift", "Gold shift: other wrong label"),
    ("false predicted shift", "Gold non-shift: false shift"),
    ("wrong emotion without gold shift", "Gold non-shift: other"),
]


def main():
    with SOURCE.open(newline="", encoding="utf-8") as file:
        rows = {row["category"]: row for row in csv.DictReader(file)}
    assert set(rows) == {key for key, _ in LABELS}
    total = sum(int(row["ensemble_error_count"]) for row in rows.values())
    reviewed = sum(int(row["review_sample_count"]) for row in rows.values())
    assert reviewed == 30
    lines = [r"\begin{table}[t]",
             r"\caption{Objective categories among incorrect utterance labels from C's three-seed probability ensemble. The 30 reviewed cases were deliberately stratified, so their shares are not population estimates.}",
             r"\label{tab:error-categories}", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrr}", r"\toprule", r"Category & All errors & Reviewed \\", r"\midrule"]
    for key, label in LABELS:
        row = rows[key]
        lines.append(f"{label} & {int(row['ensemble_error_count'])} & {int(row['review_sample_count'])}" + r" \\")
    lines += [r"\midrule", f"Total & {total} & {reviewed}" + r" \\",
              r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    DEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(DEST)


if __name__ == "__main__":
    main()
