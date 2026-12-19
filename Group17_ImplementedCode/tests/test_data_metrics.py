import pandas as pd
from src.data import LABELS, WindowBuilder
from src.metrics import add_transition_fields, evaluate

class TinyTokenizer:
    cls_token_id=0; sep_token_id=2; pad_token_id=1
    def __init__(self): self.v={}; self.n=10
    def add_special_tokens(self,d):
        for x in d["additional_special_tokens"]: self.v[x]=self.n; self.n+=1
    def convert_tokens_to_ids(self,x): return self.v[x]
    def __call__(self,text,**kw): return {"input_ids":[100+ord(c)%20 for c in text][:kw.get("max_length",999)]}

def fixture():
    return pd.DataFrame([
      dict(split="train",dialogue_id=0,utterance_id=0,Utterance="first",Emotion="neutral",local_speaker_id=0,previous_same_speaker_utterance_id=None,first_appearance=True,previous_gold_emotion=None,gold_shift=False),
      dict(split="train",dialogue_id=0,utterance_id=1,Utterance="other",Emotion="joy",local_speaker_id=1,previous_same_speaker_utterance_id=None,first_appearance=True,previous_gold_emotion=None,gold_shift=False),
      dict(split="train",dialogue_id=0,utterance_id=2,Utterance="shift",Emotion="anger",local_speaker_id=0,previous_same_speaker_utterance_id=0,first_appearance=False,previous_gold_emotion="neutral",gold_shift=True)])

def test_shared_causal_windows_and_target_mask():
    w=WindowBuilder(TinyTokenizer(),max_turns=2,max_turn_tokens=3).windows(fixture())
    assert [x["utterance_id"] for x in w[2]["turns"]]==[1,2]
    assert w[2]["previous_retained"] is False
    assert sum(w[2]["target_mask"])==3
    assert all(len(t["ids"])<=3 for x in w for t in x["turns"])
    assert w[0]["key"]==("train",0,0)

def test_alternating_speaker_predicted_shift_uses_previous_prediction():
    d=fixture().rename(columns={"Emotion":"gold_emotion","Utterance":"text"})
    d["predicted_emotion"]=["neutral","joy","sadness"]
    out=add_transition_fields(d)
    assert out.iloc[2].previous_predicted_emotion=="neutral"
    assert bool(out.iloc[2].predicted_shift)
    m,_=evaluate(d)
    assert m["binary_shift"]["support"]==1
    assert m["persistence_error"]["support"]==1

