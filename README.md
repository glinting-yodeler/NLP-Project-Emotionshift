# EmotionShift — CS 5316 Group 17

This repository contains the implementation for our text-only emotion recognition project on MELD. The code is in [Group17_ImplementedCode](Group17_ImplementedCode/).

We compare six models: current-turn RoBERTa (A), history RoBERTa (B), RoBERTa with a speaker-aware GRU and current-turn bypass (C), C without the bypass (D), C without the speaker embedding (E), and C with a similarly sized LSTM (F). The main question is whether recurrent history helps when a speaker's emotion changes. In our saved three-seed evaluation, C did not beat B.

## Contents

| Path | Purpose |
|---|---|
| `src/` and `emotionshift/` | Data windows, model heads, training, and metrics |
| `modal_lstm/` | Matched LSTM implementation and worker |
| `configs/` | Experiment settings for the core and ablation runs |
| `scripts/` | Data download, experiment launch, result checks, and analysis |
| `analysis/` | Final statistics, table generation, and annotation agreement scorer |
| `notebooks/` | Notebook entry points |
| `demo/` | Streamlit demonstration |
| `tests/` | Implementation checks |
| `data/PROVENANCE.md` | Dataset source notes |

## Setup

Use Python 3.11. From `Group17_ImplementedCode/`:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python -m pytest tests

On Linux or macOS, activate with `source .venv/bin/activate`.

The official MELD annotations are required for training and evaluation. See `data/PROVENANCE.md` and `scripts/download_official_meld.py`. This repository does not contain MELD data, pretrained weights, model checkpoints, or saved per-utterance predictions. The analysis scripts require those saved outputs in the paths documented in their source.

## Reproducing the work

1. Obtain the official MELD files and place them as expected by the configurations.
2. Inspect `configs/` and run the relevant launcher in `scripts/`.
3. Run the tests before training. Checkpoints are selected by validation macro-F1; test labels are used for final evaluation only.
4. With saved predictions available, run `analysis/final_stats.py` to verify the six-model results and compute paired dialogue intervals, then `analysis/build_report_tables.py`.

The demo has additional setup notes in `demo/README.md`. Some scripts expect the project layout used for the course experiments; consult their path constants before running them in a new environment.

## Authors

Muhammad Ibrahim (27100119), Ammar (27100051), Muhammad Hassan Musa Gondal (27100456), and Iyan Amir Aslam (27100269).