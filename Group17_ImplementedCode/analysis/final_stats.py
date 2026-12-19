"""Reproduce Desktop saved results and extend paired dialogue analysis.

Run: py -3.11 analysis/final_stats.py
No model training or checkpoint selection takes place here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_ablations import LABELS, MODELS, SEEDS, ensemble, load, metrics, paired_bootstrap, run_dir

OUT = ROOT / "results" / "final" / "extended"
NAMES = list(MODELS)
LETTERS = dict(zip(NAMES, "ABCDEF"))
PAIRS = {
    "B-A": ("baseline_b", "baseline_a"),
    "C-A": ("emotionshift", "baseline_a"),
    "C-B": ("emotionshift", "baseline_b"),
    "D-C": ("no_bypass", "emotionshift"),
    "E-C": ("no_speaker", "emotionshift"),
    "F-C": ("lstm", "emotionshift"),
    "D-B": ("no_bypass", "baseline_b"),
    "E-B": ("no_speaker", "baseline_b"),
    "F-B": ("lstm", "baseline_b"),
}
MEASURES = ("macro_f1", "shift_macro_f1", "nonshift_macro_f1",
            "predicted_shift_f1", "persistence_rate")


def checked_runs():
    runs, ens, rows = {}, {}, []
    keys = None
    reference = None
    for model in NAMES:
        runs[model] = []
        for seed in SEEDS:
            frame = load(model, seed)
            current_keys = list(zip(frame.dialogue_id, frame.utterance_id))
            if len(current_keys) != len(set(current_keys)):
                raise ValueError(f"Duplicate keys in {model}/{seed}")
            annotation = frame[["label", "speaker_id", "first_appearance", "gold_shift"]]
            if keys is None:
                keys, reference = current_keys, annotation.reset_index(drop=True)
            elif keys != current_keys or not annotation.reset_index(drop=True).equals(reference):
                raise ValueError(f"Key or annotation mismatch in {model}/{seed}")
            probs = np.stack(frame.probabilities)
            if probs.shape != (2610, 7) or not np.isfinite(probs).all():
                raise ValueError(f"Invalid probabilities in {model}/{seed}")
            score = metrics(frame)
            saved = json.loads((run_dir(model, seed) / "test_metrics.json").read_text())
            for name in ("macro_f1", "weighted_f1", "accuracy"):
                if not np.isclose(score[name], saved[name], rtol=0, atol=1e-11):
                    raise ValueError(f"Saved metric mismatch: {model}/{seed}/{name}")
            rows.append({"model_key": model, "seed": seed, **score})
            runs[model].append(frame)
        ens[model] = ensemble(runs[model])
    return runs, ens, pd.DataFrame(rows)


def reproduce(runs, ens, per_seed):
    saved = pd.read_csv(ROOT / "results/final/summary.csv").set_index("model_key")
    for model in NAMES:
        part = per_seed[per_seed.model_key.eq(model)]
        for name in MEASURES + ("weighted_f1", "accuracy"):
            for suffix, value in (("mean", part[name].mean()), ("std", part[name].std(ddof=1))):
                old = saved.loc[model, f"{name}_{suffix}"]
                if not np.isclose(value, old, rtol=0, atol=1e-11):
                    raise ValueError(f"Summary mismatch: {model}/{name}/{suffix}: {value} != {old}")
    old_boot = json.loads((ROOT / "results/final/paired_bootstrap.json").read_text())
    for label, (a, b) in PAIRS.items():
        if a not in ("no_bypass", "no_speaker", "lstm"):
            continue
        old = old_boot[f"{a}_minus_{b}"]
        new = paired_bootstrap(ens[a], ens[b])
        for name in ("macro_f1", "persistence_rate"):
            if not np.isclose(new[name]["estimate"], old[name]["estimate"], rtol=0, atol=1e-11):
                raise ValueError(f"Bootstrap estimate mismatch: {label}/{name}")
            if not np.allclose(new[name]["ci95"], old[name]["ci95"], rtol=0, atol=1e-11):
                raise ValueError(f"Bootstrap interval mismatch: {label}/{name}")
    print("Reproduced all six summary rows and existing paired bootstrap intervals.")


def per_dialogue(frame, dialogue_ids):
    result = {name: [] for name in MEASURES}
    for did in dialogue_ids:
        part = frame[frame.dialogue_id.eq(did)]
        gold = part.label.to_numpy(dtype=int)
        pred = part.predicted_emotion.map({label: i for i, label in enumerate(LABELS)}).to_numpy(dtype=int)
        first = part.first_appearance.astype(bool).to_numpy()
        shift = (~first) & part.gold_shift.eq(True).to_numpy(dtype=bool)
        nonshift = (~first) & ~shift
        for name, mask in (("macro_f1", np.ones(len(part), dtype=bool)),
                           ("shift_macro_f1", shift), ("nonshift_macro_f1", nonshift)):
            cm = np.zeros((7, 7), dtype=np.int64)
            np.add.at(cm, (gold[mask], pred[mask]), 1)
            result[name].append(cm)
        predicted_shift = part.predicted_shift.eq(True).to_numpy(dtype=bool)
        eligible = ~first
        tp = int((shift & predicted_shift).sum())
        fp = int((nonshift & predicted_shift).sum())
        fn = int((shift & ~predicted_shift).sum())
        result["predicted_shift_f1"].append((tp, fp, fn))
        errors = int((part.loc[shift, "predicted_emotion"] == part.loc[shift, "previous_gold_emotion"]).sum())
        result["persistence_rate"].append((errors, int(shift.sum())))
    return {name: np.stack(value) for name, value in result.items()}


def sampled_metrics(per, draws):
    out = {}
    for name, data in per.items():
        if name in ("macro_f1", "shift_macro_f1", "nonshift_macro_f1"):
            cm = np.einsum("nd,dij->nij", draws, data)
            tp = np.diagonal(cm, axis1=1, axis2=2)
            den = cm.sum(axis=1) + cm.sum(axis=2)
            out[name] = np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float),
                                  where=den != 0).mean(axis=1)
        elif name == "predicted_shift_f1":
            counts = draws @ data
            out[name] = 2 * counts[:, 0] / (2 * counts[:, 0] + counts[:, 1] + counts[:, 2])
        else:
            counts = draws @ data
            out[name] = counts[:, 0] / counts[:, 1]
    return out


def make_outputs(runs, ens, per_seed):
    dialogues = np.array(sorted(ens["baseline_a"].dialogue_id.unique()))
    if len(dialogues) != 280:
        raise ValueError("Expected 280 test dialogues")
    draws = np.random.default_rng(2026).multinomial(
        len(dialogues), np.full(len(dialogues), 1 / len(dialogues)), size=5000)
    samples = {model: sampled_metrics(per_dialogue(ens[model], dialogues), draws) for model in NAMES}
    scores = {model: metrics(ens[model]) for model in NAMES}
    comparisons, tests = [], []
    for pair, (a, b) in PAIRS.items():
        for name in MEASURES:
            lo, hi = np.quantile(samples[a][name] - samples[b][name], [.025, .975])
            comparisons.append({
                "pair": pair, "metric": name,
                "seed_mean_difference": float(per_seed.loc[per_seed.model_key.eq(a), name].mean()
                                              - per_seed.loc[per_seed.model_key.eq(b), name].mean()),
                "ensemble_difference": float(scores[a][name] - scores[b][name]),
                "ci_low": float(lo), "ci_high": float(hi),
                "ci_includes_zero": bool(lo <= 0 <= hi),
            })
        ac = ens[a].predicted_emotion.eq(ens[a].gold_emotion).to_numpy()
        bc = ens[b].predicted_emotion.eq(ens[b].gold_emotion).to_numpy()
        a_only, b_only = int((ac & ~bc).sum()), int((bc & ~ac).sum())
        p = float(binomtest(a_only, a_only + b_only, .5).pvalue) if a_only + b_only else 1.0
        tests.append({"pair": pair, "first_only_correct": a_only,
                      "second_only_correct": b_only, "exact_mcnemar_p": p})
    ordered = sorted(range(len(tests)), key=lambda i: tests[i]["exact_mcnemar_p"])
    adjusted = 0.0
    for rank, index in enumerate(ordered):
        adjusted = max(adjusted, min(1.0, (len(tests) - rank) * tests[index]["exact_mcnemar_p"]))
        tests[index]["holm_p"] = adjusted
    classes, chance = [], []
    for model in NAMES:
        row = {"model_key": model, "letter": LETTERS[model]}
        for label in LABELS:
            row[label] = float(np.mean([
                f1_score(frame.label, frame.predicted_emotion.map({x: i for i, x in enumerate(LABELS)}),
                         labels=range(7), average=None, zero_division=0)[LABELS.index(label)]
                for frame in runs[model]]))
        classes.append(row)
        part = ens[model].loc[ens[model].gold_shift.eq(True)]
        predicted = part.predicted_emotion.value_counts(normalize=True).reindex(LABELS, fill_value=0)
        previous = part.previous_gold_emotion.value_counts(normalize=True).reindex(LABELS, fill_value=0)
        chance.append({"model_key": model, "observed": float(scores[model]["persistence_rate"]),
                       "independent_marginals_expected": float((predicted * previous).sum())})
    transitions = []
    base = ens["emotionshift"]
    gold = base.loc[base.gold_shift.eq(True)]
    support = gold.groupby(["previous_gold_emotion", "gold_emotion"]).size().sort_values(ascending=False)
    for (previous, current), n in support.head(6).items():
        keys = set(zip(gold.loc[gold.previous_gold_emotion.eq(previous) & gold.gold_emotion.eq(current)].dialogue_id,
                       gold.loc[gold.previous_gold_emotion.eq(previous) & gold.gold_emotion.eq(current)].utterance_id))
        row = {"previous_gold": previous, "gold": current, "turns": int(n)}
        for model in NAMES:
            part = ens[model].loc[[key in keys for key in zip(ens[model].dialogue_id, ens[model].utterance_id)]]
            row[LETTERS[model]] = int(part.predicted_emotion.eq(part.previous_gold_emotion).sum())
        transitions.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, records in (("comparisons", comparisons), ("mcnemar", tests),
                          ("per_class", classes), ("chance_persistence", chance),
                          ("transition_pairs", transitions)):
        pd.DataFrame(records).to_csv(OUT / f"{name}.csv", index=False)
    confusion = []
    for model in NAMES:
        frame = ens[model]
        for gold_label in ("joy", "sadness", "anger", "neutral"):
            part = frame.loc[frame.gold_emotion.eq(gold_label)]
            confusion.append({"model_key": model, "gold": gold_label, "n": len(part),
                              "predicted_neutral": int(part.predicted_emotion.eq("neutral").sum()),
                              "predicted_joy": int(part.predicted_emotion.eq("joy").sum())})
    source_files = {
        "dataset_summary": json.loads((ROOT / "results/returned/dataset_summary.json").read_text()),
        "training_config": json.loads((ROOT / "results/returned/resolved_config.json").read_text()),
        "recurrent_run_config": json.loads((ROOT / "runs/emotionshift_seed17/run_config.json").read_text()),
        "lstm_run_config": json.loads((ROOT / "results/modal/lstm/runs/lstm_seed17/run_config.json").read_text()),
        "error_category_counts": pd.read_csv(ROOT / "results/final/error_category_counts.csv").to_dict("records"),
        "paired_success_counts": pd.read_csv(ROOT / "results/final/paired_success_counts.csv").to_dict("records"),
        "qualitative_theme_counts": pd.read_csv(ROOT / "results/final/qualitative_theme_counts.csv").to_dict("records"),
    }
    data = {"protocol": {"seeds": list(SEEDS), "dialogues": 280, "draws": 5000,
                         "bootstrap_seed": 2026, "unit": "whole dialogue"},
            "main": pd.read_csv(ROOT / "results/final/summary.csv").to_dict("records"),
            "comparisons": comparisons, "mcnemar": tests, "per_class": classes,
            "chance_persistence": chance, "transition_pairs": transitions,
            "neutral_confusion": confusion, "source_counts": source_files}
    (OUT / "final_stats.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    runs_global, ensembles, seed_results = checked_runs()
    reproduce(runs_global, ensembles, seed_results)
    make_outputs(runs_global, ensembles, seed_results)
