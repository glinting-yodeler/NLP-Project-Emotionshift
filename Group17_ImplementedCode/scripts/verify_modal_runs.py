"""Check Modal ablation handoffs before using their test results."""
import csv
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODELS = ("no_bypass", "no_speaker", "lstm")
SEEDS = (17, 29, 43)
EXPECTED_KEYS = {(int(row["Dialogue_ID"]), int(row["Utterance_ID"]))
                 for row in csv.DictReader((ROOT / "data" / "raw" / "test_sent_emo.csv").open(encoding="utf-8"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=EXPECTED_MODELS)
    args = parser.parse_args()
    for model in ((args.model,) if args.model else EXPECTED_MODELS):
        directory = ROOT / "results" / "modal" / model
        config = json.loads((directory / "resolved_config.json").read_text(encoding="utf-8"))
        assert config["models"] == [model]
        assert config["seeds"] == list(SEEDS)
        assert config["fixed_loss"] == "balanced_sqrt"
        assert config["max_previous_turns"] == 8
        assert config["max_utterance_tokens"] == 48
        if model == "lstm":
            assert config["lstm_hidden_dim"] == 202
        data_summary = json.loads((directory / "dataset_summary.json").read_text(encoding="utf-8"))
        assert [data_summary[split]["utterances"] for split in ("train", "validation", "test")] == [9989, 1109, 2610]
        assert data_summary["speaker_policy"]["capacity"] == 10
        for seed in SEEDS:
            run = directory / "runs" / f"{model}_seed{seed}"
            status = json.loads((run / "status.json").read_text(encoding="utf-8"))
            assert status["status"] == "complete", (model, seed, status)
            run_config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
            assert (run_config["model"], run_config["seed"], run_config["loss"]) == (
                model, seed, "balanced_sqrt")
            if model == "lstm":
                assert run_config["parameters"]["total"] == 125463981
            metrics = json.loads((run / "test_metrics.json").read_text(encoding="utf-8"))
            assert all(math.isfinite(metrics[key]) for key in ("macro_f1", "weighted_f1", "accuracy"))
            keys = set()
            with (run / "test_predictions.jsonl").open(encoding="utf-8") as file:
                for line in file:
                    record = json.loads(line)
                    key = (record["dialogue_id"], record["utterance_id"])
                    assert key not in keys, (model, seed, key)
                    keys.add(key)
                    probs = record["probabilities"]
                    assert len(probs) == 7 and all(math.isfinite(p) and 0 <= p <= 1 for p in probs)
                    assert abs(sum(probs)-1) < 1e-5, (model, seed, key)
            assert keys == EXPECTED_KEYS, (model, seed, len(keys), len(EXPECTED_KEYS))
            print(f"{model} seed {seed}: complete, {len(keys)} aligned test predictions")


if __name__ == "__main__":
    main()
