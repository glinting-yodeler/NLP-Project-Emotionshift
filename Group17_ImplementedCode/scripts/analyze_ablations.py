"""Compare completed Modal ablations with the immutable Kaggle A/B/C runs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"
LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
MODELS = {
    "baseline_a": "Current RoBERTa", "baseline_b": "History RoBERTa",
    "emotionshift": "EmotionShift", "no_bypass": "No bypass",
    "no_speaker": "No speaker", "lstm": "Matched LSTM",
}
SEEDS = (17, 29, 43)
MEASURES = ("macro_f1", "weighted_f1", "accuracy", "shift_macro_f1",
            "nonshift_macro_f1", "predicted_shift_precision", "predicted_shift_recall",
            "predicted_shift_f1", "persistence_rate", "parameters", "latency_ms")


def run_dir(model, seed):
    if model in ("no_bypass", "no_speaker", "lstm"):
        return ROOT / "results" / "modal" / model / "runs" / f"{model}_seed{seed}"
    return ROOT / "runs" / f"{model}_seed{seed}"


def load(model, seed):
    directory = run_dir(model, seed)
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    if status["status"] != "complete":
        raise RuntimeError(f"Incomplete run: {directory}")
    frame = pd.read_json(directory / "test_predictions.jsonl", lines=True)
    assert len(frame) == 2610, directory
    return frame.sort_values(["dialogue_id", "utterance_id"]).reset_index(drop=True)


def metrics(frame):
    gold = frame.label.to_numpy(dtype=int)
    pred = frame.predicted_emotion.map({name: i for i, name in enumerate(LABELS)}).to_numpy()
    eligible = frame[~frame.first_appearance.astype(bool)]
    shift = eligible[eligible.gold_shift.astype(bool)]
    nonshift = eligible[~eligible.gold_shift.astype(bool)]

    def subset_f1(part):
        return f1_score(part.label.astype(int),
                        part.predicted_emotion.map({name: i for i, name in enumerate(LABELS)}),
                        labels=range(7), average="macro", zero_division=0)

    precision, recall, binary_f1, _ = precision_recall_fscore_support(
        eligible.gold_shift.astype(int), eligible.predicted_shift.astype(int),
        average="binary", zero_division=0)
    return {
        "macro_f1": f1_score(gold, pred, labels=range(7), average="macro", zero_division=0),
        "weighted_f1": f1_score(gold, pred, labels=range(7), average="weighted", zero_division=0),
        "accuracy": accuracy_score(gold, pred),
        "shift_macro_f1": subset_f1(shift), "nonshift_macro_f1": subset_f1(nonshift),
        "predicted_shift_precision": precision, "predicted_shift_recall": recall,
        "predicted_shift_f1": binary_f1,
        "persistence_rate": (shift.predicted_emotion == shift.previous_gold_emotion).mean(),
    }


def ensemble(frames):
    first = frames[0].copy()
    keys = list(zip(first.dialogue_id, first.utterance_id))
    for frame in frames[1:]:
        assert keys == list(zip(frame.dialogue_id, frame.utterance_id))
        assert np.array_equal(first.label.to_numpy(), frame.label.to_numpy())
    probabilities = np.mean([np.stack(frame.probabilities) for frame in frames], axis=0)
    classes = probabilities.argmax(1)
    first["predicted_emotion"] = [LABELS[i] for i in classes]
    prior = {}
    previous_predicted = []
    predicted_shift = []
    for row in first.itertuples():
        key = (row.dialogue_id, row.speaker_id)
        previous = prior.get(key)
        previous_predicted.append(None if previous is None else LABELS[previous])
        predicted_shift.append(None if previous is None else bool(classes[row.Index] != previous))
        prior[key] = classes[row.Index]
    first["previous_predicted"] = previous_predicted
    first["predicted_shift"] = predicted_shift
    return first


def paired_bootstrap(first, second, n=5000, seed=2026):
    keys_first = list(zip(first.dialogue_id, first.utterance_id))
    assert keys_first == list(zip(second.dialogue_id, second.utterance_id))
    dialogues = np.array(sorted(first.dialogue_id.unique()))
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(dialogues), np.full(len(dialogues), 1/len(dialogues)), size=n)

    def class_matrices(frame):
        output = []
        for dialogue in dialogues:
            part = frame[frame.dialogue_id == dialogue]
            gold = part.label.to_numpy(dtype=int)
            pred = part.predicted_emotion.map({name: i for i, name in enumerate(LABELS)}).to_numpy()
            matrix = np.zeros((7, 7), dtype=np.int64)
            np.add.at(matrix, (gold, pred), 1)
            output.append(matrix)
        return np.stack(output)

    def macro(matrices):
        true_positive = np.diagonal(matrices, axis1=1, axis2=2)
        denominators = matrices.sum(1) + matrices.sum(2)
        scores = np.divide(2*true_positive, denominators,
                           out=np.zeros_like(true_positive, dtype=float), where=denominators != 0)
        return scores.mean(1)

    a = macro(np.einsum("nd,dij->nij", counts, class_matrices(first)))
    b = macro(np.einsum("nd,dij->nij", counts, class_matrices(second)))
    macro_difference = a-b

    def persistence_counts(frame):
        numerator, denominator = [], []
        for dialogue in dialogues:
            part = frame[(frame.dialogue_id == dialogue) & frame.gold_shift.eq(True)]
            numerator.append(int((part.predicted_emotion == part.previous_gold_emotion).sum()))
            denominator.append(len(part))
        return np.array(numerator), np.array(denominator)

    na, da = persistence_counts(first)
    nb, db = persistence_counts(second)
    assert np.array_equal(da, db)
    persistence_difference = (counts @ na)/(counts @ da) - (counts @ nb)/(counts @ db)

    return {
        "macro_f1": {"estimate": float(metrics(first)["macro_f1"]-metrics(second)["macro_f1"]),
                     "ci95": np.quantile(macro_difference, [.025, .975]).tolist()},
        "persistence_rate": {"estimate": float(metrics(first)["persistence_rate"]-metrics(second)["persistence_rate"]),
                             "ci95": np.quantile(persistence_difference, [.025, .975]).tolist()},
        "resamples": n, "unit": "dialogue", "seed": seed,
        "seed_handling": "mean probabilities across three seeds, then predict",
    }


def make_plot(summary, per_seed):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True)
    measures = [("macro_f1", "Macro-F1"), ("shift_macro_f1", "Gold-shift macro-F1"),
                ("persistence_rate", "Persistence error\n(lower better)")]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#72b7b2"]
    for ax, (measure, title) in zip(axes, measures):
        values = summary.set_index("model_key")
        means = [100*values.loc[name, f"{measure}_mean"] for name in MODELS]
        deviations = [100*values.loc[name, f"{measure}_std"] for name in MODELS]
        for i, (mean, sd, color) in enumerate(zip(means, deviations, colors)):
            ax.errorbar(i, mean, yerr=sd, fmt="D", markersize=5, capsize=4,
                        color=color, linewidth=1.5, zorder=4)
        for i, name in enumerate(MODELS):
            points = per_seed.loc[per_seed.model_key == name, measure].to_numpy()*100
            ax.scatter(np.full(3, i)+np.array([-.10, 0, .10]), points,
                       color=colors[i], edgecolor="black", linewidth=.3, s=20, alpha=.7, zorder=3)
        ax.set_title(title)
        ax.set_xticks(range(len(MODELS)), ["A", "B", "C", "D", "E", "F"])
        all_points = per_seed[measure].to_numpy()*100
        low = min(all_points.min(), min(np.array(means)-np.array(deviations)))
        high = max(all_points.max(), max(np.array(means)+np.array(deviations)))
        pad = max(0.6, .15*(high-low))
        ax.set_ylim(low-pad, high+pad)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.set_ylabel("Percent")
    fig.tight_layout()
    fig.savefig(OUT / "ablation_comparison.pdf")
    fig.savefig(OUT / "ablation_comparison.png", dpi=180)
    plt.close(fig)

    column_fig, column_axes = plt.subplots(3, 1, figsize=(3.45, 5.7), sharex=True)
    for ax, (measure, title) in zip(column_axes, measures):
        values = summary.set_index("model_key")
        means = [100*values.loc[name, f"{measure}_mean"] for name in MODELS]
        deviations = [100*values.loc[name, f"{measure}_std"] for name in MODELS]
        for i, (mean, sd, color) in enumerate(zip(means, deviations, colors)):
            ax.errorbar(i, mean, yerr=sd, fmt="D", markersize=4, capsize=3,
                        color=color, linewidth=1.2, zorder=4)
            points = per_seed.loc[per_seed.model_key == list(MODELS)[i], measure].to_numpy()*100
            ax.scatter(np.full(3, i)+np.array([-.09, 0, .09]), points,
                       color=color, edgecolor="black", linewidth=.25, s=14, alpha=.7, zorder=3)
        all_points = per_seed[measure].to_numpy()*100
        low = min(all_points.min(), min(np.array(means)-np.array(deviations)))
        high = max(all_points.max(), max(np.array(means)+np.array(deviations)))
        pad = max(.6, .15*(high-low))
        ax.set_ylim(low-pad, high+pad)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=7)
        ax.set_ylabel("%", fontsize=8)
    column_axes[-1].set_xticks(range(len(MODELS)), ["A", "B", "C", "D", "E", "F"])
    column_fig.tight_layout(h_pad=.8)
    column_fig.savefig(OUT / "ablation_comparison_column.pdf")
    plt.close(column_fig)


def make_class_plot(class_results):
    means = class_results.groupby(["model_key", "class"])["f1"].mean()
    differences = np.array([
        [100*(means.loc[model, label]-means.loc["emotionshift", label]) for label in LABELS]
        for model in ("no_bypass", "no_speaker", "lstm")
    ])
    scale = max(1, float(np.abs(differences).max()))
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    image = ax.imshow(differences, cmap="RdBu", vmin=-scale, vmax=scale, aspect="auto")
    ax.set_xticks(range(7), LABELS, rotation=30, ha="right")
    ax.set_yticks(range(3), ["D minus C", "E minus C", "F minus C"])
    for row in range(3):
        for col in range(7):
            ink = "white" if abs(differences[row, col]) > .6*scale else "black"
            ax.text(col, row, f"{differences[row, col]:+.1f}", ha="center", va="center",
                    fontsize=8, color=ink)
    fig.colorbar(image, ax=ax, label="Class-F1 difference (points)")
    fig.tight_layout()
    fig.savefig(OUT / "ablation_class_delta.pdf")
    fig.savefig(OUT / "ablation_class_delta.png", dpi=180)
    plt.close(fig)

    colfig, colax = plt.subplots(figsize=(3.45, 2.35))
    colimage = colax.imshow(differences, cmap="RdBu", vmin=-scale, vmax=scale, aspect="auto")
    colax.set_xticks(range(7), ["Ang", "Dis", "Fear", "Joy", "Neu", "Sad", "Sur"], fontsize=7)
    colax.set_yticks(range(3), ["D-C", "E-C", "F-C"], fontsize=8)
    for row in range(3):
        for col in range(7):
            ink = "white" if abs(differences[row, col]) > .6*scale else "black"
            colax.text(col, row, f"{differences[row, col]:+.1f}", ha="center", va="center",
                       fontsize=7, color=ink)
    colfig.colorbar(colimage, ax=colax, label="F1 points")
    colfig.tight_layout()
    colfig.savefig(OUT / "ablation_class_delta_column.pdf")
    plt.close(colfig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {}
    rows = []
    for model, name in MODELS.items():
        for seed in SEEDS:
            frame = load(model, seed)
            computed = metrics(frame)
            saved = json.loads((run_dir(model, seed) / "test_metrics.json").read_text(encoding="utf-8"))
            for metric in ("macro_f1", "weighted_f1", "accuracy"):
                assert np.isclose(computed[metric], saved[metric], atol=1e-10), (model, seed, metric)
            run_config = json.loads((run_dir(model, seed) / "run_config.json").read_text(encoding="utf-8"))
            assert run_config["loss"] == "balanced_sqrt"
            rows.append({"model_key": model, "model": name, "seed": seed, **computed,
                         "parameters": run_config["parameters"]["total"],
                         "latency_ms": run_config["inference_latency_ms_per_utterance"]})
            frames.setdefault(model, []).append(frame)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "per_seed_results.csv", index=False)
    differences = []
    for variant in ("no_bypass", "no_speaker", "lstm"):
        for seed in SEEDS:
            variant_row = per_seed[(per_seed.model_key == variant) & (per_seed.seed == seed)].iloc[0]
            hybrid_row = per_seed[(per_seed.model_key == "emotionshift") & (per_seed.seed == seed)].iloc[0]
            differences.append({"variant": variant, "seed": seed,
                                **{f"{metric}_minus_C": variant_row[metric]-hybrid_row[metric]
                                   for metric in MEASURES if metric not in ("parameters", "latency_ms")}})
    pd.DataFrame(differences).to_csv(OUT / "seed_differences.csv", index=False)
    summary = per_seed.groupby(["model_key", "model"], sort=False)[list(MEASURES)].agg(["mean", "std"])
    summary.columns = [f"{measure}_{stat}" for measure, stat in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    ensembles = {model: ensemble(model_frames) for model, model_frames in frames.items()}
    class_rows = []
    for model, model_frames in frames.items():
        for seed, frame in zip(SEEDS, model_frames):
            per_class = f1_score(frame.label.astype(int),
                                  frame.predicted_emotion.map({name: i for i, name in enumerate(LABELS)}),
                                  labels=range(7), average=None, zero_division=0)
            class_rows.extend({"model_key": model, "seed": seed, "class": name, "f1": float(score)}
                              for name, score in zip(LABELS, per_class))
    class_results = pd.DataFrame(class_rows)
    class_results.to_csv(OUT / "per_class_by_seed.csv", index=False)
    make_class_plot(class_results)
    comparison_cases = []
    base = ensembles["emotionshift"]
    for model in ("no_bypass", "no_speaker", "lstm"):
        variant = ensembles[model]
        assert list(zip(base.dialogue_id, base.utterance_id)) == list(zip(variant.dialogue_id, variant.utterance_id))
        for original, ablated in zip(base.itertuples(), variant.itertuples()):
            original_correct = original.predicted_emotion == original.gold_emotion
            ablated_correct = ablated.predicted_emotion == ablated.gold_emotion
            if original_correct != ablated_correct:
                comparison_cases.append({
                    "variant": model, "dialogue_id": original.dialogue_id,
                    "utterance_id": original.utterance_id, "text": original.text,
                    "gold": original.gold_emotion, "C_prediction": original.predicted_emotion,
                    "variant_prediction": ablated.predicted_emotion,
                    "gold_shift": original.gold_shift,
                    "winner_on_turn": model if ablated_correct else "emotionshift",
                })
    case_frame = pd.DataFrame(comparison_cases)
    case_frame.to_csv(OUT / "paired_error_cases.csv", index=False)
    success_rows = []
    for model in ("no_bypass", "no_speaker", "lstm"):
        subset = case_frame[case_frame.variant == model]
        success_rows.append({
            "variant": model,
            "variant_only_correct": int((subset.winner_on_turn == model).sum()),
            "C_only_correct": int((subset.winner_on_turn == "emotionshift").sum()),
        })
    pd.DataFrame(success_rows).to_csv(OUT / "paired_success_counts.csv", index=False)
    comparisons = {}
    for model in ("no_bypass", "no_speaker", "lstm"):
        for reference in ("emotionshift", "baseline_b"):
            comparisons[f"{model}_minus_{reference}"] = paired_bootstrap(ensembles[model], ensembles[reference])
    (OUT / "paired_bootstrap.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    make_plot(summary, per_seed)
    print(summary.to_string(index=False))
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
