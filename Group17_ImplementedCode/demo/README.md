# EmotionShift demo

Install `demo/requirements.txt` and run `streamlit run demo/app.py` from the repository root. The first live inference run needs the `roberta-base` tokenizer and configuration files, unless they are already in the local Hugging Face cache. Full pretrained weights are loaded from the selected checkpoint and are not downloaded again.

The first tab replays saved test predictions for a selected MELD dialogue and seed. It does not run model inference. The second tab performs causal inference on a custom dialogue using only checkpoints available locally; unavailable models are omitted. The original archive contains a Current RoBERTa seed-17 checkpoint. Local seed-17 checkpoints for the no-bypass, no-speaker, and matched-LSTM variants are under `results/modal/`. The original B and C checkpoints are not in the local archive, so their saved test predictions are available for playback but they are not offered for custom-text inference.

The demo reports MELD emotion categories for a research exercise. It should not be used to assess a person's mental state.
