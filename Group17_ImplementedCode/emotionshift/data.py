from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
import torch
from torch.utils.data import Dataset

LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
LABEL2ID = {x: i for i, x in enumerate(LABELS)}
EXPECTED = {"train": 9989, "validation": 1109, "test": 2610}
FILENAMES = {"train": "train_sent_emo.csv", "validation": "dev_sent_emo.csv", "test": "test_sent_emo.csv"}
REQUIRED = {"Utterance", "Speaker", "Emotion", "Dialogue_ID", "Utterance_ID"}
OFFICIAL_RAW = "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/"


def discover_meld(search_roots: Iterable[Path]) -> Dict[str, Path]:
    found = {}
    for split, filename in FILENAMES.items():
        matches = []
        for root in search_roots:
            if root.exists():
                matches.extend(root.rglob(filename))
        if matches:
            found[split] = sorted(matches, key=lambda p: (len(p.parts), str(p)))[0]
    return found


def download_official(dest: Path) -> Dict[str, Path]:
    import urllib.request
    dest.mkdir(parents=True, exist_ok=True)
    result = {}
    for split, filename in FILENAMES.items():
        out = dest / filename
        if not out.exists():
            urllib.request.urlretrieve(OFFICIAL_RAW + filename, out)
        result[split] = out
    return result


def load_meld(paths: Dict[str, Path], strict_counts: bool = True) -> Dict[str, pd.DataFrame]:
    frames = {}
    for split in ("train", "validation", "test"):
        if split not in paths:
            raise FileNotFoundError(f"Missing official MELD file: {FILENAMES[split]}")
        df = pd.read_csv(paths[split])
        missing = REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"{paths[split]} missing columns: {sorted(missing)}")
        if strict_counts and len(df) != EXPECTED[split]:
            raise ValueError(f"{split}: expected {EXPECTED[split]} rows, found {len(df)}")
        emotions = set(df.Emotion.astype(str).str.lower())
        if not emotions <= set(LABELS):
            raise ValueError(f"Unexpected emotions in {split}: {sorted(emotions - set(LABELS))}")
        df = df.copy()
        df["split"] = split
        df["Emotion"] = df.Emotion.str.lower()
        # Dialogue IDs are deliberately never combined across splits.
        df = df.sort_values(["Dialogue_ID", "Utterance_ID"], kind="stable").reset_index(drop=True)
        if df.duplicated(["Dialogue_ID", "Utterance_ID"]).any():
            raise ValueError(f"Duplicate dialogue/utterance identifiers in {split}")
        frames[split] = df
    return frames


def prepare_split(df: pd.DataFrame, tokenizer, max_previous: int = 8, max_utt_tokens: int = 48):
    rows: List[dict] = []
    for dialogue_id, group in df.groupby("Dialogue_ID", sort=False):
        speaker_map = {}
        previous_by_speaker = {}
        history = []
        for _, r in group.iterrows():
            speaker = str(r.Speaker)
            if speaker not in speaker_map:
                speaker_map[speaker] = len(speaker_map)
            local_speaker = speaker_map[speaker]
            # Content tokens exclude RoBERTa special tokens and are never decoded/re-tokenized.
            content_ids = tokenizer(str(r.Utterance), add_special_tokens=False, truncation=True,
                                    max_length=max_utt_tokens)["input_ids"]
            previous = previous_by_speaker.get(local_speaker)
            first = previous is None
            gold = LABEL2ID[str(r.Emotion)]
            retained = history[-max_previous:] + [{"content_ids": content_ids, "speaker_id": local_speaker,
                                                     "utterance_id": int(r.Utterance_ID)}]
            prev_retained = (not first and any(x["utterance_id"] == previous["utterance_id"] for x in retained[:-1]))
            rows.append({
                "split": r["split"], "dialogue_id": int(dialogue_id), "utterance_id": int(r.Utterance_ID),
                "speaker_id": local_speaker, "text": str(r.Utterance), "label": gold,
                "content_ids": content_ids, "turns": retained, "first_appearance": first,
                "previous_gold": None if first else previous["label"],
                "previous_same_speaker_retained": prev_retained,
            })
            item = {"content_ids": content_ids, "speaker_id": local_speaker,
                    "utterance_id": int(r.Utterance_ID), "label": gold}
            history.append(item)
            previous_by_speaker[local_speaker] = item
    return rows


def prepare_splits(frames, tokenizer, max_previous=8, max_utt_tokens=48):
    return {k: prepare_split(v, tokenizer, max_previous, max_utt_tokens) for k, v in frames.items()}


def summarize(rows_by_split):
    out = {}
    for split, rows in rows_by_split.items():
        counts = {name: 0 for name in LABELS}
        shifts = nonshifts = first = outside = 0
        for r in rows:
            counts[LABELS[r["label"]]] += 1
            if r["first_appearance"]:
                first += 1
            elif r["label"] != r["previous_gold"]:
                shifts += 1
                outside += int(not r["previous_same_speaker_retained"])
            else:
                nonshifts += 1
        out[split] = {"utterances": len(rows), "class_counts": counts, "first_appearances": first,
                      "eligible_shifts": shifts, "eligible_nonshifts": nonshifts,
                      "shift_previous_outside_window": outside}
    return out


class WindowDataset(Dataset):
    def __init__(self, rows, model_type):
        self.rows, self.model_type = rows, model_type
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def collate_windows(batch, tokenizer, model_type: str, max_history_tokens=512, speaker_capacity=32):
    pad = tokenizer.pad_token_id
    labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
    meta = [{k: v for k, v in x.items() if k not in ("turns", "content_ids")} for x in batch]
    if model_type == "baseline_a":
        seqs = [[tokenizer.bos_token_id] + x["content_ids"] + [tokenizer.eos_token_id] for x in batch]
        maxlen = max(map(len, seqs)); ids = torch.full((len(batch), maxlen), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs): ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels, "meta": meta}
    if model_type == "baseline_b":
        seqs, targets = [], []
        for x in batch:
            seq, tm = [tokenizer.bos_token_id], [0]
            for j, turn in enumerate(x["turns"]):
                sid = min(turn["speaker_id"], speaker_capacity - 1)
                marker = tokenizer.convert_tokens_to_ids(f"<spk_{sid}>")
                part = [marker] + turn["content_ids"] + [tokenizer.eos_token_id]
                seq.extend(part); tm.extend(([0] + [int(j == len(x["turns"])-1)] * len(turn["content_ids"]) + [0]))
            # Eight*48 plus markers is below 512, but enforce the invariant defensively from the left.
            if len(seq) > max_history_tokens:
                seq, tm = [seq[0]] + seq[-(max_history_tokens-1):], [0] + tm[-(max_history_tokens-1):]
            seqs.append(seq); targets.append(tm)
        maxlen=max(map(len,seqs)); ids=torch.full((len(batch),maxlen),pad,dtype=torch.long)
        mask=torch.zeros_like(ids); target_mask=torch.zeros_like(ids)
        for i,s in enumerate(seqs):
            ids[i,:len(s)]=torch.tensor(s); mask[i,:len(s)]=1; target_mask[i,:len(s)]=torch.tensor(targets[i])
        assert (target_mask.sum(1) > 0).all()
        return {"input_ids":ids,"attention_mask":mask,"target_mask":target_mask,"labels":labels,"meta":meta}
    # Hybrid: one rectangular [batch, turns, tokens] tensor plus valid-turn mask.
    maxturn=max(len(x["turns"]) for x in batch); maxtok=max(len(t["content_ids"])+2 for x in batch for t in x["turns"])
    ids=torch.full((len(batch),maxturn,maxtok),pad,dtype=torch.long); am=torch.zeros_like(ids)
    speakers=torch.zeros((len(batch),maxturn),dtype=torch.long); turn_mask=torch.zeros((len(batch),maxturn),dtype=torch.bool)
    for i,x in enumerate(batch):
        offset=0
        for j,t in enumerate(x["turns"]):
            seq=[tokenizer.bos_token_id]+t["content_ids"]+[tokenizer.eos_token_id]; jj=offset+j
            ids[i,jj,:len(seq)]=torch.tensor(seq); am[i,jj,:len(seq)]=1
            speakers[i,jj]=min(t["speaker_id"],speaker_capacity-1); turn_mask[i,jj]=True
    return {"input_ids":ids,"attention_mask":am,"speaker_ids":speakers,"turn_mask":turn_mask,
            "labels":labels,"meta":meta}


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
