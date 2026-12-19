from __future__ import annotations
import hashlib, json
from pathlib import Path
import pandas as pd

LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
LABEL2ID = {v: i for i, v in enumerate(LABELS)}
EXPECTED = {"train": 9989, "validation": 1109, "test": 2610}
FILE_NAMES = {"train": "train_sent_emo.csv", "validation": "dev_sent_emo.csv", "test": "test_sent_emo.csv"}
OFFICIAL_SHA256 = {"train":"d2fa2d6529cf03cac2989efec05c9b27d8fd2f4c8fc5974c7ae88aa537fa02db","validation":"2e89c6f8aa182d6f62f8c6331aece905ac7273ca4999660bfb5213e1d0370c1c","test":"8d37103938f7067600839fe29d5a114a6cd1bcdafb75bec101e06464c5006888"}
REQUIRED = {"Utterance", "Speaker", "Emotion", "Dialogue_ID", "Utterance_ID"}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def discover_meld(root: Path) -> dict[str, Path]:
    found = {}
    for split, name in FILE_NAMES.items():
        matches = list(root.rglob(name))
        if not matches: raise FileNotFoundError(f"Missing {name} under {root}")
        if len(matches) > 1:
            exact = [p for p in matches if "MELD" in str(p).upper()]
            matches = exact or matches
        found[split] = sorted(matches, key=lambda p: (len(p.parts), str(p)))[0]
    return found

def load_meld(paths: dict[str, Path]) -> tuple[dict[str, pd.DataFrame], dict]:
    frames, summary = {}, {"source": "declare-lab/MELD official annotation CSVs", "splits": {}}
    for split, path in paths.items():
        digest=sha256(path)
        if digest != OFFICIAL_SHA256[split]: raise ValueError(f"{split}: SHA-256 {digest} does not match verified declare-lab/MELD annotation {OFFICIAL_SHA256[split]}")
        df = pd.read_csv(path)
        missing = REQUIRED - set(df.columns)
        if missing: raise ValueError(f"{path}: missing columns {sorted(missing)}")
        if len(df) != EXPECTED[split]: raise ValueError(f"{split}: expected {EXPECTED[split]}, got {len(df)}")
        if not set(df.Emotion.unique()) <= set(LABELS): raise ValueError(f"Unexpected emotions: {set(df.Emotion)-set(LABELS)}")
        df = df.copy()
        df["split"] = split
        df["dialogue_id"] = pd.to_numeric(df.Dialogue_ID, errors="raise").astype(int)
        df["utterance_id"] = pd.to_numeric(df.Utterance_ID, errors="raise").astype(int)
        df = df.sort_values(["dialogue_id", "utterance_id"], kind="stable").reset_index(drop=True)
        if df.duplicated(["dialogue_id", "utterance_id"]).any(): raise ValueError(f"Duplicate keys in {split}")
        local, prev_gold, prev_uid, first = [], [], [], []
        for _, g in df.groupby("dialogue_id", sort=False):
            speaker_map, last = {}, {}
            for row in g.itertuples():
                if row.Speaker not in speaker_map: speaker_map[row.Speaker] = len(speaker_map)
                sid = speaker_map[row.Speaker]; local.append(sid)
                prior = last.get(sid); first.append(prior is None)
                prev_gold.append(None if prior is None else prior[0]); prev_uid.append(None if prior is None else prior[1])
                last[sid] = (row.Emotion, row.utterance_id)
        df["local_speaker_id"] = local; df["previous_gold_emotion"] = prev_gold
        df["previous_same_speaker_utterance_id"] = prev_uid; df["first_appearance"] = first
        df["gold_shift"] = (~df.first_appearance) & (df.Emotion != df.previous_gold_emotion)
        frames[split] = df
        eligible = df[~df.first_appearance]
        summary["splits"][split] = {"path": str(path), "sha256": digest, "rows": len(df),
            "dialogues": int(df.dialogue_id.nunique()), "class_counts": df.Emotion.value_counts().reindex(LABELS, fill_value=0).to_dict(),
            "eligible": len(eligible), "shifts": int(eligible.gold_shift.sum()), "non_shifts": int((~eligible.gold_shift).sum()),
            "max_local_speakers": int(df.groupby("dialogue_id").local_speaker_id.max().max()+1)}
    return frames, summary

class WindowBuilder:
    def __init__(self, tokenizer, max_turns=9, max_turn_tokens=48, max_packed=512, max_speakers=16):
        self.tok, self.max_turns, self.max_turn_tokens, self.max_packed, self.max_speakers = tokenizer, max_turns, max_turn_tokens, max_packed, max_speakers
        self.markers = [f"<spk{i}>" for i in range(max_speakers)] + ["<spk_unk>", "<turn>", "<target>"]
        tokenizer.add_special_tokens({"additional_special_tokens": self.markers})
        self.marker_ids = {m: tokenizer.convert_tokens_to_ids(m) for m in self.markers}

    def _content(self, text): return self.tok(str(text), add_special_tokens=False, truncation=True, max_length=self.max_turn_tokens)["input_ids"]
    def windows(self, df):
        out = []
        for did, g in df.groupby("dialogue_id", sort=False):
            rows = list(g.itertuples())
            for i, target in enumerate(rows):
                chosen = rows[max(0, i-self.max_turns+1):i+1]
                turns = [{"ids": self._content(r.Utterance), "speaker": min(int(r.local_speaker_id), self.max_speakers), "utterance_id": int(r.utterance_id)} for r in chosen]
                packed, target_mask = [self.tok.cls_token_id], [0]
                for j, turn in enumerate(turns):
                    sp = f"<spk{turn['speaker']}>" if turn["speaker"] < self.max_speakers else "<spk_unk>"
                    prefix = [self.marker_ids["<target>" if j == len(turns)-1 else "<turn>"], self.marker_ids[sp]]
                    packed += prefix + turn["ids"] + [self.tok.sep_token_id]
                    target_mask += [0]*len(prefix) + ([1]*len(turn["ids"]) if j == len(turns)-1 else [0]*len(turn["ids"])) + [0]
                if len(packed) > self.max_packed: raise AssertionError(f"Packed length {len(packed)} > {self.max_packed}")
                prior_uid = target.previous_same_speaker_utterance_id
                out.append({"key": (target.split, int(did), int(target.utterance_id)), "text": str(target.Utterance),
                    "label": LABEL2ID[target.Emotion], "turns": turns, "packed_ids": packed, "target_mask": target_mask,
                    "previous_retained": False if pd.isna(prior_uid) else int(prior_uid) in {t["utterance_id"] for t in turns[:-1]},
                    "meta": target._asdict()})
        return out

def write_summary(summary, path):
    Path(path).write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
