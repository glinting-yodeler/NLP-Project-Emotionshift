"""Validate the manually reviewed 30-case sample and count its themes."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"


def load(name):
    with (OUT / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    sample = load("error_review_sample.csv")
    annotations = load("error_review_annotations.csv")
    sample_keys = {(row["dialogue_id"], row["utterance_id"]) for row in sample}
    annotation_keys = {(row["dialogue_id"], row["utterance_id"]) for row in annotations}
    assert len(sample) == len(annotations) == len(sample_keys) == len(annotation_keys) == 30
    assert sample_keys == annotation_keys
    allowed = {"short_tone", "lexical_mixed", "dialogue_continuity", "pragmatic_irony"}
    assert {row["review_theme"] for row in annotations} == allowed
    assert all(row["review_note"].strip() for row in annotations)
    counts = Counter(row["review_theme"] for row in annotations)
    with (OUT / "qualitative_theme_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["review_theme", "sample_count"])
        writer.writeheader()
        for theme in sorted(counts):
            writer.writerow({"review_theme": theme, "sample_count": counts[theme]})
    for theme in sorted(counts):
        print(f"{theme}: {counts[theme]}/30 reviewed errors")


if __name__ == "__main__":
    main()
