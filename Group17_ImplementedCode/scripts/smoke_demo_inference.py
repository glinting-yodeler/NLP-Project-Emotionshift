"""One-turn live inference smoke check using an available saved checkpoint."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evidence" / "kaggle_executed_source"
sys.path.insert(0, str(SOURCE / "src"))
sys.path.insert(0, str(ROOT))


def main():
    import pandas as pd
    import torch
    import yaml
    from unittest.mock import patch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from emotionshift.data import collate_windows, prepare_split
    from emotionshift.models import build_model

    cfg = yaml.safe_load((SOURCE / "configs" / "core.yaml").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    for i in range(10):
        tokenizer.add_tokens([f"<spk_{i}>"], special_tokens=True)
    checkpoints = {
        "baseline_a": ROOT / "kaggle_existing_output" / "emotionshift_outputs" / "runs" / "baseline_a_seed17" / "best_model.pt",
        "no_bypass": ROOT / "results" / "modal" / "no_bypass" / "runs" / "no_bypass_seed17" / "best_model.pt",
        "no_speaker": ROOT / "results" / "modal" / "no_speaker" / "runs" / "no_speaker_seed17" / "best_model.pt",
    }
    lstm_checkpoint = ROOT / "results" / "modal" / "lstm" / "runs" / "lstm_seed17" / "best_model.pt"
    if lstm_checkpoint.exists():
        checkpoints["lstm"] = lstm_checkpoint
    encoder_config = AutoConfig.from_pretrained(cfg["model_name"])
    frame = pd.DataFrame([
        {"Dialogue_ID": 0, "Utterance_ID": 0, "Speaker": "A", "Utterance": "Are you coming?",
         "Emotion": "neutral", "split": "demo"},
        {"Dialogue_ID": 0, "Utterance_ID": 1, "Speaker": "B", "Utterance": "Yes, I can't wait!",
         "Emotion": "neutral", "split": "demo"},
    ])
    rows = prepare_split(frame, tokenizer, 8, 48)
    for variant, checkpoint in checkpoints.items():
        assert checkpoint.exists(), checkpoint
        with patch.object(AutoModel, "from_pretrained", side_effect=lambda _: AutoModel.from_config(encoder_config)):
            if variant == "lstm":
                from modal_lstm.model import build_lstm
                model = build_lstm({**cfg, "lstm_hidden_dim": 202}, speaker_capacity=10)
            else:
                model = build_model(variant, cfg, tokenizer, speaker_capacity=10)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()
        with torch.inference_mode():
            for row in rows:
                batch = collate_windows([row], tokenizer, variant, 512, 10)
                logits = model(**{key: value for key, value in batch.items() if torch.is_tensor(value)})
                assert logits.shape == (1, 7) and torch.isfinite(logits).all()
        print(f"Live {variant} checkpoint inference passed for two causal turns")


if __name__ == "__main__":
    main()
