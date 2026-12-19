# Second review of the 30 EmotionShift errors

Open `results/final/second_annotator_blank.csv`. For each case, read the target utterance and up to two earlier turns. The gold label and C ensemble prediction are shown to explain the error. Choose **one primary theme** in the empty `theme` column, using exactly one of the codes below. Do not look at `results/final/error_review_annotations.csv` until all 30 labels are finished.

| Code | Use when the main obstacle is... |
|---|---|
| `short_tone` | A brief or generic utterance whose emotion depends mainly on voice, facial expression, or delivery absent from the text. |
| `lexical_mixed` | Emotion-bearing words point toward the prediction, or the utterance contains mixed cues, while the gold label is different. |
| `dialogue_continuity` | The preceding exchange is needed to understand the target's emotional meaning or who/what it answers. |
| `pragmatic_irony` | A joke, sarcasm, teasing, politeness, or implied intent changes the literal reading. |

Some cases fit more than one theme. Pick the **single strongest** explanation based on the visible text; do not infer the model's internal reasoning or decide that an annotation is wrong. Preserve the `dialogue_id` and `utterance_id` columns. Save a completed copy, then run:

```powershell
py -3.11 analysis/score_second_annotator.py path/to/completed_sheet.csv
```

The scorer refuses blank or unknown themes and writes Cohen's kappa only after a teammate has labelled all 30 cases. The first annotator's theme counts are descriptive of this category-balanced sample, not MELD-wide frequencies.
