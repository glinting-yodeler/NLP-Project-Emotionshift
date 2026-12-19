import pytest
torch=pytest.importorskip("torch")
transformers=pytest.importorskip("transformers")
from src.models import masked_mean

def test_masked_mean_padding_invariant():
    x=torch.tensor([[[1.,2.],[3.,4.],[99.,99.]]]); m=torch.tensor([[1,1,0]])
    assert torch.allclose(masked_mean(x,m),torch.tensor([[2.,3.]]))

def test_all_model_shapes_and_hybrid_gradients(monkeypatch):
    from transformers import RobertaConfig, RobertaModel
    import src.models as mm
    cfg=RobertaConfig(vocab_size=40,hidden_size=24,num_hidden_layers=1,num_attention_heads=4,intermediate_size=32,max_position_embeddings=64)
    monkeypatch.setattr(mm.AutoModel,"from_pretrained",lambda *_a,**_k:RobertaModel(cfg))
    ids=torch.randint(3,30,(2,5)); att=torch.ones_like(ids); target=torch.tensor([[0,0,1,1,1],[0,0,1,1,1]])
    assert mm.EmotionModel("A","fake")(ids,att).shape==(2,7)
    assert mm.EmotionModel("B","fake")(ids,att,target_mask=target).shape==(2,7)
    c=mm.EmotionModel("C","fake",speaker_dim=4,hidden=8,max_speakers=3)
    wi=torch.randint(3,30,(2,3,5)); wa=torch.ones_like(wi); turn=torch.tensor([[1,1,1],[1,1,0]]); speakers=torch.tensor([[0,1,0],[0,1,0]])
    wa[1,2]=0; loss=c(wi,wa,turn_mask=turn,speaker_ids=speakers).sum(); assert loss.isfinite(); loss.backward()
    assert c.encoder.embeddings.word_embeddings.weight.grad is not None
    assert c.speaker.weight.grad is not None and c.gru.weight_ih_l0.grad is not None and c.classifier.weight.grad is not None

