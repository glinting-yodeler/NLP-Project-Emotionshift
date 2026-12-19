# Matched-size LSTM control

`model.py` changes only the recurrent unit in EmotionShift C from a one-layer, unidirectional GRU to a one-layer, unidirectional LSTM. It retains the same RoBERTa utterance encoder, 32-D speaker embedding, current-text bypass, dropout, seven-class head, causal window, and loss. The LSTM classifier uses the final hidden state `h`, not cell state `c`.

The GRU's recurrent parameter count at input width 800 and hidden width 256 is 812,544. The nearest LSTM width is 202, with 811,232 recurrent parameters (0.16% fewer); total model parameters are 125,463,981 versus C's 125,465,671. `model.py` checks this match at construction. `tests/test_modal_lstm.py` checks dimensions, valid-turn packing, speaker and encoder gradients, and padding invariance.

`worker.py` imports the exact executed Kaggle experiment runner and overrides only its `build_model` hook for model key `lstm`. The executed source under `evidence/kaggle_executed_source/` is not edited. The fixed run config is `configs/modal_lstm.yaml`, with seeds 17, 29, and 43 and the preselected `balanced_sqrt` loss. Start or resume with:

```powershell
$env:PYTHONIOENCODING='utf-8'
modal run --detach scripts/modal_lstm.py
```

The output path in Modal volume `emotionshift-ablation-results` is `/lstm/`, separate from D and E. Download its compact handoff into `results/modal/lstm/`, extract it there, and retrieve `/lstm/runs/lstm_seed17/best_model.pt` for the live demo. Validate all three seeds with `scripts/verify_modal_runs.py` before regenerating the final analysis and report.
