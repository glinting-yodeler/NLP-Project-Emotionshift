"""Deterministically sample EmotionShift ensemble errors for human review."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]


def load(seed):
    path = ROOT / "runs" / f"emotionshift_seed{seed}" / "test_predictions.jsonl"
    return {(r["dialogue_id"], r["utterance_id"]): r for line in path.open(encoding="utf-8") if (r := json.loads(line))}


def main():
    seeds = [load(seed) for seed in (17, 29, 43)]
    keys = set(seeds[0])
    assert all(set(rows) == keys for rows in seeds)
    predictions = {}
    for key in keys:
        rows = [seed[key] for seed in seeds]
        assert len({r["label"] for r in rows}) == 1
        probs = [sum(r["probabilities"][i] for r in rows) / 3 for i in range(7)]
        predictions[key] = LABELS[max(range(7), key=lambda i: probs[i])]

    previous = {}
    groups = defaultdict(list)
    for key in sorted(keys):
        r = seeds[0][key]
        speaker_key = (r["dialogue_id"], r["speaker_id"])
        pred = predictions[key]
        prior = previous.get(speaker_key)
        gold = r["gold_emotion"]
        if pred != gold:
            if r["first_appearance"]:
                category = "first appearance"
            elif r["gold_shift"] and pred == r["previous_gold_emotion"]:
                category = "missed shift / persistence"
            elif r["gold_shift"]:
                category = "wrong emotion after shift"
            elif prior is not None and pred != prior:
                category = "false predicted shift"
            else:
                category = "wrong emotion without gold shift"
            item = {
                "dialogue_id": r["dialogue_id"], "utterance_id": r["utterance_id"],
                "speaker_id": r["speaker_id"], "text": r["text"],
                "gold": gold, "ensemble_prediction": pred,
                "previous_gold": r["previous_gold_emotion"] or "",
                "previous_ensemble_prediction": prior or "",
                "category": category,
                "rare_gold_class": gold in ("fear", "disgust"),
                "review_notes": "",
            }
            rank = hashlib.sha256(f"EmotionShift-error-review-2026:{key}".encode()).hexdigest()
            groups[category].append((rank, item))
        previous[speaker_key] = pred

    # Ensure every objective failure type appears; fill the rest from all errors.
    selected = []
    seen = set()
    for category in sorted(groups):
        for _, item in sorted(groups[category])[:4]:
            key = (item["dialogue_id"], item["utterance_id"])
            selected.append(item)
            seen.add(key)
    remaining = sorted((rank, item) for group in groups.values() for rank, item in group
                       if (item["dialogue_id"], item["utterance_id"]) not in seen)
    selected += [item for _, item in remaining[:max(0, 30-len(selected))]]
    assert len(selected) == 30
    out = ROOT / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "error_review_sample.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    category_path = out / "error_category_counts.csv"
    with category_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "ensemble_error_count", "review_sample_count"])
        writer.writeheader()
        for category in sorted(groups):
            writer.writerow({"category": category, "ensemble_error_count": len(groups[category]),
                             "review_sample_count": sum(item["category"] == category for item in selected)})
    print(path)
    for category in sorted(groups):
        print(f"{category}: {len(groups[category])} ensemble errors")


if __name__ == "__main__":
    main()
