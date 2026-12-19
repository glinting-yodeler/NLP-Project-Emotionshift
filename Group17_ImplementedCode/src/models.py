from __future__ import annotations
import torch
from torch import nn
from transformers import AutoModel

def masked_mean(x, mask):
    m = mask.to(x.dtype).unsqueeze(-1)
    return (x*m).sum(1) / m.sum(1).clamp_min(1)

class EmotionModel(nn.Module):
    def __init__(self, kind, model_name="roberta-base", vocab_size=None, dropout=.1, speaker_dim=32, hidden=256, max_speakers=16, no_speaker=False, no_bypass=False):
        super().__init__(); self.kind=kind; self.no_speaker=no_speaker; self.no_bypass=no_bypass
        self.encoder = AutoModel.from_pretrained(model_name)
        if vocab_size is not None: self.encoder.resize_token_embeddings(vocab_size)
        d = self.encoder.config.hidden_size; self.drop = nn.Dropout(dropout)
        if kind == "C":
            self.speaker = nn.Embedding(max_speakers+1, speaker_dim)
            self.gru = nn.GRU(d + (0 if no_speaker else speaker_dim), hidden, batch_first=True)
            self.classifier = nn.Linear(hidden if no_bypass else d+hidden, 7)
        else: self.classifier = nn.Linear(d, 7)

    def enable_gradient_checkpointing(self): self.encoder.gradient_checkpointing_enable()
    def forward(self, input_ids, attention_mask, target_mask=None, turn_mask=None, speaker_ids=None):
        if self.kind in ("A", "B"):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            pool_mask = attention_mask if self.kind == "A" else target_mask
            return self.classifier(self.drop(masked_mean(h, pool_mask)))
        b,t,l = input_ids.shape; valid = turn_mask.bool(); flat_ids=input_ids[valid]; flat_att=attention_mask[valid]
        enc = self.encoder(input_ids=flat_ids, attention_mask=flat_att).last_hidden_state
        utter = masked_mean(enc, flat_att)
        seq = utter.new_zeros((b,t,utter.shape[-1])); seq[valid]=utter
        x = seq if self.no_speaker else torch.cat([seq, self.speaker(speaker_ids)], -1)
        lengths = turn_mask.sum(1).cpu(); packed=nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, hn = self.gru(packed); target_u = seq[torch.arange(b, device=seq.device), lengths.to(seq.device)-1]
        features = hn[-1] if self.no_bypass else torch.cat([target_u, hn[-1]], -1)
        return self.classifier(self.drop(features))

def parameter_counts(model):
    return {"total": sum(p.numel() for p in model.parameters()), "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}

