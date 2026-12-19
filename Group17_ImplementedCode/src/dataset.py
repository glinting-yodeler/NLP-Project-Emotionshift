import torch
from torch.utils.data import Dataset

class WindowDataset(Dataset):
    def __init__(self, windows, kind): self.windows=windows; self.kind=kind
    def __len__(self): return len(self.windows)
    def __getitem__(self, i): return self.windows[i]

class Collator:
    def __init__(self, tokenizer, kind): self.tok=tokenizer; self.kind=kind
    def _pad(self, seqs):
        n=max(map(len,seqs)); ids=torch.full((len(seqs),n),self.tok.pad_token_id,dtype=torch.long); att=torch.zeros_like(ids)
        for i,s in enumerate(seqs): ids[i,:len(s)]=torch.tensor(s); att[i,:len(s)]=1
        return ids,att
    def __call__(self,batch):
        labels=torch.tensor([x["label"] for x in batch]); keys=[x["key"] for x in batch]
        if self.kind=="A":
            seqs=[[self.tok.cls_token_id]+x["turns"][-1]["ids"]+[self.tok.sep_token_id] for x in batch]
            ids,att=self._pad(seqs); return {"input_ids":ids,"attention_mask":att,"labels":labels,"keys":keys}
        if self.kind=="B":
            ids,att=self._pad([x["packed_ids"] for x in batch]); tm=torch.zeros_like(ids)
            for i,x in enumerate(batch): tm[i,:len(x["target_mask"])]=torch.tensor(x["target_mask"])
            return {"input_ids":ids,"attention_mask":att,"target_mask":tm,"labels":labels,"keys":keys}
        turns=[x["turns"] for x in batch]; T=max(map(len,turns)); L=max(len(y["ids"]) for x in turns for y in x)+2
        ids=torch.full((len(batch),T,L),self.tok.pad_token_id,dtype=torch.long); att=torch.zeros_like(ids); sm=torch.zeros((len(batch),T),dtype=torch.long); tm=torch.zeros_like(sm)
        for i,ts in enumerate(turns):
            for j,tr in enumerate(ts):
                z=[self.tok.cls_token_id]+tr["ids"]+[self.tok.sep_token_id]; ids[i,j,:len(z)]=torch.tensor(z); att[i,j,:len(z)]=1; sm[i,j]=tr["speaker"]; tm[i,j]=1
        return {"input_ids":ids,"attention_mask":att,"speaker_ids":sm,"turn_mask":tm,"labels":labels,"keys":keys}

