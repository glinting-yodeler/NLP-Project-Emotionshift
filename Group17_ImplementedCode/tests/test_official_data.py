from pathlib import Path
import pytest
from src.data import discover_meld, load_meld

def test_official_counts_when_present():
    root=Path("data/raw")
    if not (root/"train_sent_emo.csv").exists(): pytest.skip("Official CSVs not downloaded locally")
    frames,summary=load_meld(discover_meld(root))
    assert {k:len(v) for k,v in frames.items()}=={"train":9989,"validation":1109,"test":2610}
    assert all(not f.duplicated(["dialogue_id","utterance_id"]).any() for f in frames.values())
