from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel


def masked_mean(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)


class BaselineA(nn.Module):
    def __init__(self, name, n_labels=7, dropout=.2):
        super().__init__(); self.encoder=AutoModel.from_pretrained(name)
        self.dropout=nn.Dropout(dropout); self.classifier=nn.Linear(self.encoder.config.hidden_size,n_labels)
    def forward(self,input_ids,attention_mask,**_):
        h=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(masked_mean(h,attention_mask)))


class BaselineB(nn.Module):
    def __init__(self,name,n_labels=7,dropout=.2,vocab_size=None):
        super().__init__(); self.encoder=AutoModel.from_pretrained(name)
        if vocab_size is not None: self.encoder.resize_token_embeddings(vocab_size)
        self.dropout=nn.Dropout(dropout); self.classifier=nn.Linear(self.encoder.config.hidden_size,n_labels)
    def forward(self,input_ids,attention_mask,target_mask,**_):
        h=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(masked_mean(h,target_mask)))


class EmotionShift(nn.Module):
    def __init__(self,name,speaker_capacity,n_labels=7,speaker_dim=32,hidden_dim=256,dropout=.2,
                 use_speakers=True,use_bypass=True):
        super().__init__(); self.encoder=AutoModel.from_pretrained(name); d=self.encoder.config.hidden_size
        self.use_speakers=use_speakers; self.use_bypass=use_bypass
        self.speaker=nn.Embedding(speaker_capacity,speaker_dim) if use_speakers else None
        self.gru=nn.GRU(d+(speaker_dim if use_speakers else 0),hidden_dim,batch_first=True)
        self.dropout=nn.Dropout(dropout); self.classifier=nn.Linear(hidden_dim+(d if use_bypass else 0),n_labels)
    def forward(self,input_ids,attention_mask,speaker_ids,turn_mask,**_):
        b,t,l=input_ids.shape; flat_ids=input_ids.reshape(b*t,l); flat_mask=attention_mask.reshape(b*t,l)
        # Avoid all-padding encoder rows, then zero them after pooling.
        valid=flat_mask.any(1); vectors=torch.zeros((b*t,self.encoder.config.hidden_size),device=input_ids.device)
        if valid.any():
            h=self.encoder(input_ids=flat_ids[valid],attention_mask=flat_mask[valid]).last_hidden_state
            vectors[valid]=masked_mean(h,flat_mask[valid])
        vectors=vectors.reshape(b,t,-1); lengths=turn_mask.sum(1)
        target=vectors[torch.arange(b,device=input_ids.device),lengths-1]
        x=torch.cat([vectors,self.speaker(speaker_ids)],-1) if self.use_speakers else vectors
        packed=nn.utils.rnn.pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,hn=self.gru(packed); state=hn[-1]
        features=torch.cat([target,state],-1) if self.use_bypass else state
        return self.classifier(self.dropout(features))


def build_model(model_type,cfg,tokenizer,speaker_capacity):
    common=(cfg["model_name"],7,cfg["dropout"])
    if model_type=="baseline_a": return BaselineA(*common)
    if model_type=="baseline_b": return BaselineB(*common,vocab_size=len(tokenizer))
    if model_type in ("emotionshift","no_speaker","no_bypass"):
        return EmotionShift(cfg["model_name"],speaker_capacity,7,cfg["speaker_embedding_dim"],
            cfg["gru_hidden_dim"],cfg["dropout"],model_type!="no_speaker",model_type!="no_bypass")
    raise ValueError(model_type)


def parameter_counts(model):
    return {"total":sum(p.numel() for p in model.parameters()),
            "trainable":sum(p.numel() for p in model.parameters() if p.requires_grad)}

