import sys
from pathlib import Path
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("transformers")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"evidence"/"kaggle_executed_source"/"src"))

def test_no_bypass_uses_only_gru_state(monkeypatch):
    from transformers import RobertaConfig, RobertaModel
    import emotionshift.models as mm
    cfg=RobertaConfig(vocab_size=40,hidden_size=24,num_hidden_layers=1,num_attention_heads=4,intermediate_size=32,max_position_embeddings=64)
    monkeypatch.setattr(mm.AutoModel,"from_pretrained",lambda *_a,**_k:RobertaModel(cfg))
    model=mm.EmotionShift("fake",speaker_capacity=4,speaker_dim=4,hidden_dim=8,use_bypass=False)
    assert model.classifier.in_features==8
    ids=torch.randint(3,30,(2,3,5)); att=torch.ones_like(ids); turn=torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool); speakers=torch.tensor([[0,1,0],[0,1,0]])
    att[1,2]=0; logits=model(ids,att,speakers,turn)
    assert logits.shape==(2,7) and torch.isfinite(logits).all()
    logits.sum().backward()
    assert model.encoder.embeddings.word_embeddings.weight.grad is not None
    assert model.speaker.weight.grad is not None and model.gru.weight_ih_l0.grad is not None
