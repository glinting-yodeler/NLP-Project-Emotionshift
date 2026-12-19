import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evidence" / "kaggle_executed_source" / "src"))
from modal_lstm import model as lstm_model


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=768)
        self.embedding = nn.Embedding(20, 768)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_matched_lstm_uses_speakers_bypass_and_valid_turns(monkeypatch):
    monkeypatch.setattr(lstm_model.AutoModel, "from_pretrained", lambda _: TinyEncoder())
    config = {"model_name": "roberta-base", "speaker_embedding_dim": 32,
              "gru_hidden_dim": 256, "lstm_hidden_dim": 202, "dropout": 0.2}
    model = lstm_model.build_lstm(config, speaker_capacity=10)
    assert model.classifier.in_features == 768 + 202
    assert lstm_model.recurrent_parameters(model.lstm) == 811232
    assert lstm_model.recurrent_parameters(nn.GRU(800, 256, batch_first=True)) == 812544
    ids = torch.tensor([[[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                        [[2, 3, 4], [5, 6, 7], [0, 0, 0]]])
    masks = torch.tensor([[[1, 1, 1], [1, 1, 1], [1, 1, 1]],
                          [[1, 1, 1], [1, 1, 1], [0, 0, 0]]])
    speakers = torch.tensor([[0, 1, 0], [0, 1, 0]])
    turns = torch.tensor([[True, True, True], [True, True, False]])
    model.eval()
    logits = model(ids, masks, speakers, turns)
    assert logits.shape == (2, 7) and torch.isfinite(logits).all()
    changed_padding = ids.clone()
    changed_padding[1, 2] = torch.tensor([9, 8, 7])
    assert torch.allclose(logits[1], model(changed_padding, masks, speakers, turns)[1])
    logits.sum().backward()
    assert model.encoder.embedding.weight.grad is not None
    assert model.speaker.weight.grad is not None
    assert model.lstm.weight_ih_l0.grad is not None
