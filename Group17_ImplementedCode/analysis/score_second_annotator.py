"""Compute agreement after an independent reviewer fills the 30-case sheet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
THEMES = {"short_tone", "lexical_mixed", "dialogue_continuity", "pragmatic_irony"}
KEY = ["dialogue_id", "utterance_id"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("completed_sheet", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results/final/second_annotator_agreement.json")
    args = parser.parse_args()
    first = pd.read_csv(ROOT / "results/final/error_review_annotations.csv")
    second = pd.read_csv(args.completed_sheet)
    if len(second) != 30 or second.duplicated(KEY).any():
        raise SystemExit("Expected exactly 30 unique cases")
    merged = first[KEY + ["review_theme"]].merge(second[KEY + ["theme"]], on=KEY, validate="one_to_one")
    if len(merged) != 30 or set(merged.review_theme) - THEMES or set(merged.theme) - THEMES:
        raise SystemExit("Cases or themes are missing or invalid; no agreement score was written")
    score = float(cohen_kappa_score(merged.review_theme, merged.theme, labels=sorted(THEMES)))
    result = {"n_cases": 30, "kappa": score, "exact_agreement": float((merged.review_theme == merged.theme).mean()),
              "themes": sorted(THEMES), "source": str(args.completed_sheet.resolve())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
