<div align="center">

# EmotionShift

### What Helps a Text-Only Model Recognise Speaker Emotion Changes?

**CS 5316, Fall 2026, Group 17**

[Report](../Group17_Report.pdf) &nbsp;|&nbsp; [Repository](https://github.com/glinting-yodeler/NLP-Project-Emotionshift) &nbsp;|&nbsp; Dataset: [MELD](https://aclanthology.org/P19-1050/)

</div>

---

## Team

| Name | Roll Number |
|:-----|:-----------:|
| Muhammad Ibrahim | 27100119 |
| Ammar | 27100051 |
| Muhammad Hassan Musa Gondal | 27100456 |
| Iyan Amir Aslam | 27100269 |

---

## Overview

In conversation, the same short utterance can carry a different emotion depending on what came before it. A model that reads the dialogue history may resolve that ambiguity, but it may also carry a speaker's earlier emotion forward at exactly the moment it changes.

This project asks a single question on the seven-class, text-only MELD benchmark:

> **Does recurrent history help a text-only model recognise when a speaker's emotion changes?**

Our hypothesis was that a RoBERTa–GRU hybrid with a direct path for the current utterance would outperform a RoBERTa model that reads the concatenated history, specifically on emotion-shift turns. We tested this through a controlled comparison of six models under matched input windows, matched seeds and validation-only checkpoint selection.

**Main finding.** The hypothesis was not supported. The hybrid reached 47.16% test macro-F1 against 48.02% for history RoBERTa, and every paired overall interval between models includes zero. Dialogue history did help on turns where the speaker's emotion stayed the same, but not on turns where it changed.

---

## Models

All six models use RoBERTa-base and see the same causal window: the current utterance and at most eight earlier turns from the same dialogue. No model sees future turns or gold emotion history.

| ID | Model | Description |
|:--:|:------|:------------|
| **A** | Current RoBERTa | Classifies the current utterance only. |
| **B** | History RoBERTa | Encodes the retained window as one RoBERTa sequence with speaker markers and pools the target turn. |
| **C** | EmotionShift (hybrid) | Encodes each turn with a shared RoBERTa encoder (mean-pooled, 768-D), adds a 32-D speaker embedding, reads the turns with a causal GRU (256 units) and fuses the GRU state with the current turn through a direct bypass. |
| **D** | C without bypass | Classifies from the GRU state alone. |
| **E** | C without speaker embedding | Removes the speaker embedding from the recurrent input. |
| **F** | C with matched LSTM | Replaces the GRU with a one-layer LSTM of 202 units. |

The recurrent parameter counts of C and F are matched: **812,544** for the GRU against **811,232** for the LSTM, a difference of 0.16%.

---

## Experimental Setup

| Setting | Value |
|:--------|:------|
| Dataset | MELD, official splits: 9,989 train / 1,109 validation / 2,610 test utterances |
| Test composition | 1,003 gold-shift turns, 861 gold non-shift turns, 746 first appearances |
| Input window | Current turn plus at most 8 prior turns; 48 RoBERTa tokens per utterance |
| Encoder | `roberta-base` |
| Optimiser | AdamW; encoder learning rate 2 × 10⁻⁵, new layers 10⁻⁴ |
| Regularisation | Dropout 0.2, 10% warmup, gradient clipping at 1.0 |
| Batch size | Effective 16 (micro-batch 4, accumulated over 4 steps) |
| Schedule | At most 4 epochs, early stopping after 2 epochs without improvement |
| Loss | Cross-entropy with square-root inverse-frequency class weights |
| Seeds | 17, 29, 43 for every model |
| Model selection | Validation macro-F1 only; the test set is scored once, after selection |
| Hardware | NVIDIA Tesla T4 |

An emotion shift is a turn whose gold emotion differs from the same speaker's previous gold emotion. Besides overall scores, we report seven-class macro-F1 separately on gold-shift and gold non-shift turns, and a **persistence error**: the share of gold shifts on which the model repeats the speaker's previous emotion.

---

## Results

### Test performance

Mean ± sample standard deviation over three seeds (%).

| Model | Macro-F1 | Weighted-F1 | Shift Macro-F1 | Non-shift Macro-F1 | Persistence Error ↓ |
|:------|:--------:|:-----------:|:--------------:|:------------------:|:-------------------:|
| A: Current RoBERTa | 47.05 ± 0.36 | 62.96 ± 0.38 | 47.89 ± 1.38 | 41.56 ± 1.16 | 12.20 ± 0.40 |
| B: History RoBERTa | 48.02 ± 1.84 | **63.97 ± 0.72** | 48.08 ± 2.88 | **45.94 ± 0.91** | 13.46 ± 1.30 |
| C: EmotionShift | 47.16 ± 0.66 | 63.08 ± 0.56 | 47.33 ± 1.06 | 42.91 ± 0.85 | 13.66 ± 0.46 |
| D: No bypass | **48.24 ± 0.51** | 63.29 ± 0.47 | 48.46 ± 0.26 | 44.05 ± 2.43 | 13.99 ± 0.12 |
| E: No speaker | 47.19 ± 0.37 | 62.91 ± 0.63 | 47.76 ± 0.48 | 43.17 ± 0.60 | 12.99 ± 0.83 |
| F: Matched LSTM | 47.83 ± 0.53 | 63.53 ± 0.01 | **48.59 ± 0.90** | 42.46 ± 1.78 | **12.06 ± 0.70** |

The spread across B's seeds (SD 1.84) is larger than the entire gap between B and C. Each variant leads on one measure and trails on another, so no single model is best overall.

### Paired comparisons

Each model's three seeds are averaged into an ensemble, and differences are estimated with a paired bootstrap over 5,000 resamples of whole test dialogues (95% intervals, in macro-F1 points).

| Comparison | All turns | Gold-shift turns | Gold non-shift turns |
|:-----------|:---------:|:----------------:|:--------------------:|
| B − A | +0.86 [−1.46, +3.17] | −0.74 [−4.00, +2.53] | **+4.91 [+1.53, +8.18]** |
| C − B | +0.20 [−2.04, +2.42] | +1.68 [−1.85, +5.29] | −2.36 [−5.35, +0.81] |
| D − C | +0.82 [−0.84, +2.53] | +0.03 [−2.55, +2.58] | +1.41 [−1.02, +3.82] |
| E − C | −0.96 [−2.51, +0.57] | −1.41 [−3.98, +1.07] | +0.07 [−2.15, +2.30] |
| F − C | −0.12 [−1.55, +1.34] | −1.18 [−3.76, +1.45] | +0.63 [−2.35, +3.31] |

- All overall intervals include zero.
- The only interval in the table that excludes zero is **B − A on non-shift turns**: history improves recognition when the emotion stays the same, but gives no clear gain when it changes.
- Exact McNemar tests on per-turn correctness for nine model pairs, with Holm correction, found no significant difference (smallest adjusted *p* = 0.808).

### Error analysis

The three-seed ensemble of model C makes **931** test errors:

| Category | Errors |
|:---------|:------:|
| First appearance of a speaker | 258 |
| Gold shift, previous emotion repeated (persistence) | 134 |
| Gold shift, other wrong label | 276 |
| Gold non-shift, false shift | 207 |
| Gold non-shift, other | 56 |

- **Persistence is asymmetric.** Neutral → joy and joy → neutral each occur 119 times in the test set. Model C repeats the previous emotion on 30 of the neutral → joy changes but on only 9 of the joy → neutral changes.
- **Neutral is the frequent competing label.** The ensemble predicts neutral for 81 of 402 gold joy turns, 69 of 208 gold sadness turns and 64 of 345 gold anger turns.
- **Short and tone-dependent turns are hard from text alone.** For example, *"Wow!"* (gold joy) is predicted as surprise, and *"Noo way, Kevin."* (gold joy) is predicted as disgust.

A stratified sample of 30 errors was reviewed manually. Because the sample was drawn to cover each error category, its proportions describe the sample and are not estimates for the full test set.

---

## Limitations

- **One dataset.** MELD is English sitcom dialogue; text alone omits the prosody and visual cues that could settle ambiguous short turns.
- **Three seeds.** Seed-to-seed variation is large relative to the differences between models.
- **Uncertainty estimates.** The dialogue bootstrap covers test-set sampling, not variation from retraining.
- **Small classes.** Fear (50 test turns) and disgust (68 test turns) are too small for per-class differences to be reliable.
- **Annotation review.** The second independent review of the 30 sampled errors has not yet been completed, so no inter-annotator agreement is reported.

---

## Repository Structure

```
Group17_ImplementedCode/
├── src/                 Data windows, datasets, models, training loop and metrics
├── emotionshift/        Packaged versions of the data, model, training and evaluation code
├── modal_lstm/          Matched-size LSTM variant (model F) and its training worker
├── configs/             Experiment configurations for the core and ablation runs
├── scripts/             Data download, experiment launchers, run checks and analysis
├── analysis/            Final statistics, report tables and the second-annotator scorer
├── notebooks/           Kaggle notebooks used to run the core experiments
├── demo/                Streamlit demonstration
├── tests/               Unit tests for data handling, metrics and models
├── data/PROVENANCE.md   Source and verification notes for the MELD annotations
└── requirements.txt
```

---

## Getting Started

### Requirements

- Python 3.11
- A CUDA-capable GPU for training (all reported runs used a Tesla T4)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest tests
```

### Data

MELD is not redistributed in this repository. Download the official annotation files (`train_sent_emo.csv`, `dev_sent_emo.csv`, `test_sent_emo.csv`) from the dataset authors' repository, [`declare-lab/MELD`](https://github.com/declare-lab/MELD), or use `scripts/download_official_meld.py`. Source details and expected row counts are recorded in `data/PROVENANCE.md`.

The repository also does not include pretrained weights, trained checkpoints or saved per-utterance predictions.

### Running the experiments

The core models (A, B, C) were trained through the Kaggle notebooks in `notebooks/`, which call the experiment launcher:

```bash
python scripts/run_experiments.py --data-root <path-to-MELD> --output <output-dir> --models A,B,C
```

Add `--smoke` for a short end-to-end check on a few examples. The ablations (D, E) and the matched LSTM (F) were run on Modal with `scripts/modal_ablations.py` and `scripts/modal_lstm.py`, using the configurations in `configs/modal_*.yaml`; see `modal_lstm/README.md` for details. Completed runs can be checked with `scripts/verify_modal_runs.py`.

### Reproducing the analysis

With the saved predictions in place, the following reproduce the six-model results, the paired dialogue intervals and the report tables:

```bash
python analysis/final_stats.py
python analysis/build_report_tables.py
```

### Demo

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

The demo replays saved test predictions for a chosen MELD dialogue and seed, and runs causal inference on a custom dialogue with any checkpoints available locally. See `demo/README.md`. It is a research demonstration of MELD emotion categories and is not intended for assessing a person's emotional state.

---

## References

1. S. Poria, D. Hazarika, N. Majumder, G. Naik, E. Cambria and R. Mihalcea, "MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations," in *Proc. ACL*, 2019.
2. Y. Liu, M. Ott, N. Goyal, J. Du, M. Joshi, D. Chen, O. Levy, M. Lewis, L. Zettlemoyer and V. Stoyanov, "RoBERTa: A Robustly Optimized BERT Pretraining Approach," arXiv:1907.11692, 2019.

The full list of references is given in the project report.

---

<div align="center">
<sub>CS 5316, Fall 2026, Group 17</sub>
</div>
