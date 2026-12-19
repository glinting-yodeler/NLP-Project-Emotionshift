"""EmotionShift demo: saved MELD comparisons and optional live inference."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evidence" / "kaggle_executed_source"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SOURCE / "src"))

LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
MODEL_NAMES = {
    "baseline_a": "Current RoBERTa", "baseline_b": "History RoBERTa",
    "emotionshift": "EmotionShift", "no_bypass": "EmotionShift without bypass",
    "no_speaker": "EmotionShift without speaker embeddings",
    "lstm": "EmotionShift with matched LSTM",
}


def prediction_path(model, seed):
    if model in ("no_bypass", "no_speaker", "lstm"):
        return ROOT / "results" / "modal" / model / "runs" / f"{model}_seed{seed}" / "test_predictions.jsonl"
    return ROOT / "runs" / f"{model}_seed{seed}" / "test_predictions.jsonl"


@st.cache_data(show_spinner=False)
def saved_predictions(path):
    return pd.read_json(path, lines=True)


@st.cache_resource(show_spinner="Loading model weights...")
def load_live_model(model_name, checkpoint):
    import torch
    import yaml
    from unittest.mock import patch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from emotionshift.models import build_model

    cfg = yaml.safe_load((SOURCE / "configs" / "core.yaml").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    for i in range(10):
        tokenizer.add_tokens([f"<spk_{i}>"], special_tokens=True)
    # The checkpoint contains the full encoder: construct its shape from config,
    # then load weights, without downloading a redundant pretrained weight file.
    encoder_config = AutoConfig.from_pretrained(cfg["model_name"])
    with patch.object(AutoModel, "from_pretrained", side_effect=lambda _: AutoModel.from_config(encoder_config)):
        if model_name == "lstm":
            from modal_lstm.model import build_lstm
            model = build_lstm({**cfg, "lstm_hidden_dim": 202}, speaker_capacity=10)
        else:
            model = build_model(model_name, cfg, tokenizer, speaker_capacity=10)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    return model, tokenizer, cfg


def live_predict(model_name, checkpoint, dialogue):
    import torch
    from emotionshift.data import collate_windows, prepare_split

    model, tokenizer, cfg = load_live_model(model_name, str(checkpoint))
    frame = pd.DataFrame([{
        "Dialogue_ID": 0, "Utterance_ID": i, "Speaker": speaker,
        "Utterance": utterance, "Emotion": "neutral", "split": "demo",
    } for i, (speaker, utterance) in enumerate(dialogue)])
    rows = prepare_split(frame, tokenizer, cfg["max_previous_turns"], cfg["max_utterance_tokens"])
    output = []
    with torch.inference_mode():
        for row in rows:
            batch = collate_windows([row], tokenizer, model_name, cfg["max_history_tokens"], 10)
            logits = model(**{k: v for k, v in batch.items() if torch.is_tensor(v)})
            probabilities = torch.softmax(logits[0], dim=-1)
            index = int(probabilities.argmax())
            output.append({"turn": len(output), "speaker": dialogue[len(output)][0],
                           "utterance": row["text"], "emotion": LABELS[index],
                           "confidence": round(float(probabilities[index]), 3)})
    prior = {}
    for row in output:
        row["shift_from_previous_speaker_turn"] = (
            None if row["speaker"] not in prior else row["emotion"] != prior[row["speaker"]]
        )
        prior[row["speaker"]] = row["emotion"]
    return pd.DataFrame(output)


st.set_page_config(page_title="EmotionShift", layout="wide")
st.title("EmotionShift dialogue demo")
st.caption("Research prototype for MELD emotion labels; predictions are not assessments of a person.")
tab_saved, tab_live = st.tabs(["Saved MELD test predictions", "Custom dialogue inference"])

with tab_saved:
    st.write("These are saved predictions from completed runs, shown as a dialogue timeline.")
    seed = st.selectbox("Seed", [17, 29, 43])
    available = {name: prediction_path(name, seed) for name in MODEL_NAMES
                 if prediction_path(name, seed).exists()}
    if not available:
        st.warning("No saved predictions found.")
    else:
        selected = st.multiselect("Models", list(available), default=list(available)[:3],
                                  format_func=lambda name: MODEL_NAMES[name])
        first = saved_predictions(str(next(iter(available.values()))))
        dialogue_id = st.selectbox("MELD test dialogue ID", sorted(first.dialogue_id.unique()))
        if selected:
            joined = None
            for name in selected:
                frame = saved_predictions(str(available[name]))
                frame = frame[frame.dialogue_id == dialogue_id]
                columns = ["utterance_id", "speaker_id", "text", "gold_emotion",
                           "predicted_emotion", "gold_shift", "predicted_shift"]
                frame = frame[columns].rename(columns={
                    "predicted_emotion": MODEL_NAMES[name],
                    "predicted_shift": MODEL_NAMES[name] + " shift",
                })
                if joined is None:
                    joined = frame
                else:
                    joined = joined.merge(frame[["utterance_id", MODEL_NAMES[name], MODEL_NAMES[name] + " shift"]],
                                          on="utterance_id", validate="one_to_one")
            st.dataframe(joined, width="stretch", hide_index=True)
            st.caption(f"Speaker timeline for {MODEL_NAMES[selected[0]]}")
            st.scatter_chart(joined, x="utterance_id", y="speaker_id", color=MODEL_NAMES[selected[0]])

with tab_live:
    st.write("Enter one turn per line as `Speaker: utterance`. Each prediction uses only that turn and earlier turns.")
    raw = st.text_area("Dialogue", "A: Are you coming?\nB: Yes, I can't wait!\nA: I'm sorry, I can't go now.", height=140)
    checkpoints = {}
    original = ROOT / "kaggle_existing_output" / "emotionshift_outputs" / "runs" / "baseline_a_seed17" / "best_model.pt"
    if original.exists():
        checkpoints["baseline_a"] = original
    for name in ("no_bypass", "no_speaker", "lstm"):
        path = ROOT / "results" / "modal" / name / "runs" / f"{name}_seed17" / "best_model.pt"
        if path.exists():
            checkpoints[name] = path
    if not checkpoints:
        st.info("No live model checkpoint is available locally. The saved MELD view above still works.")
    else:
        name = st.selectbox("Available checkpoint", list(checkpoints), format_func=lambda key: MODEL_NAMES[key])
        if st.button("Predict", type="primary"):
            lines = [line.strip() for line in raw.splitlines() if line.strip()]
            invalid = [line for line in lines if ":" not in line or not line.split(":", 1)[1].strip()]
            if invalid or not lines:
                st.error("Each nonempty line needs a speaker name, a colon, and an utterance.")
            else:
                dialogue = [tuple(part.strip() for part in line.split(":", 1)) for line in lines]
                with st.spinner("Running causal predictions..."):
                    try:
                        output = live_predict(name, checkpoints[name], dialogue)
                        st.dataframe(output, width="stretch", hide_index=True)
                        st.scatter_chart(output, x="turn", y="speaker", color="emotion")
                    except Exception as error:
                        st.error(f"Could not load or run this checkpoint: {error}")
