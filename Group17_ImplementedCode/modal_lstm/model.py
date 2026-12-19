"""Parameter-matched LSTM replacement for the executed EmotionShift GRU."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

from emotionshift.models import masked_mean


def recurrent_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def matched_hidden_dim(input_dim: int, gru_hidden_dim: int) -> int:
    reference = 3 * gru_hidden_dim * (input_dim + gru_hidden_dim + 2)
    candidates = range(1, gru_hidden_dim + 1)
    return min(candidates, key=lambda size: abs(4 * size * (input_dim + size + 2) - reference))


class EmotionShiftLSTM(nn.Module):
    def __init__(self, name: str, speaker_capacity: int, n_labels: int = 7,
                 speaker_dim: int = 32, hidden_dim: int = 202, dropout: float = .2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        text_dim = self.encoder.config.hidden_size
        self.speaker = nn.Embedding(speaker_capacity, speaker_dim)
        self.lstm = nn.LSTM(text_dim + speaker_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(text_dim + hidden_dim, n_labels)

    def forward(self, input_ids, attention_mask, speaker_ids, turn_mask, **_):
        batch_size, turns, tokens = input_ids.shape
        flat_ids = input_ids.reshape(batch_size * turns, tokens)
        flat_mask = attention_mask.reshape(batch_size * turns, tokens)
        valid = flat_mask.any(1)
        vectors = torch.zeros((batch_size * turns, self.encoder.config.hidden_size), device=input_ids.device)
        if valid.any():
            states = self.encoder(input_ids=flat_ids[valid], attention_mask=flat_mask[valid]).last_hidden_state
            vectors[valid] = masked_mean(states, flat_mask[valid])
        vectors = vectors.reshape(batch_size, turns, -1)
        lengths = turn_mask.sum(1)
        target = vectors[torch.arange(batch_size, device=input_ids.device), lengths - 1]
        inputs = torch.cat([vectors, self.speaker(speaker_ids)], -1)
        packed = nn.utils.rnn.pack_padded_sequence(inputs, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        features = torch.cat([target, hidden[-1]], -1)
        return self.classifier(self.dropout(features))


def build_lstm(cfg: dict, speaker_capacity: int) -> EmotionShiftLSTM:
    input_dim = 768 + cfg["speaker_embedding_dim"]
    selected = matched_hidden_dim(input_dim, cfg["gru_hidden_dim"])
    if selected != cfg["lstm_hidden_dim"]:
        raise ValueError(f"Configured LSTM hidden size {cfg['lstm_hidden_dim']} differs from nearest match {selected}")
    model = EmotionShiftLSTM(cfg["model_name"], speaker_capacity, 7, cfg["speaker_embedding_dim"],
                             selected, cfg["dropout"])
    if model.encoder.config.hidden_size != 768:
        raise ValueError("The matched-size specification assumes a 768-D RoBERTa-base encoder")
    reference = recurrent_parameters(nn.GRU(input_dim, cfg["gru_hidden_dim"], batch_first=True))
    actual = recurrent_parameters(model.lstm)
    if abs(reference - actual) / reference > .01:
        raise ValueError(f"LSTM recurrent size is not matched: GRU {reference}, LSTM {actual}")
    return model
