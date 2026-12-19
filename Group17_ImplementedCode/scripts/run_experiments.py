from __future__ import annotations
import argparse, json, os, platform, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import pandas as pd, torch, yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from src.data import discover_meld, load_meld, WindowBuilder, write_summary
from src.dataset import WindowDataset, Collator
from src.models import EmotionModel, parameter_counts
from src.train import train_run

def environment():
    import transformers, sklearn
    return {"python":sys.version,"platform":platform.platform(),"torch":torch.__version__,"transformers":transformers.__version__,"sklearn":sklearn.__version__,"cuda":torch.cuda.is_available(),"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

def package_outputs(out):
    out=Path(out); target=out/"emotionshift_handoff.zip"
    allowed={".json",".csv",".png",".log",".yaml",".txt"}
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob("*"):
            if p.is_file() and p!=target and p.suffix.lower() in allowed: z.write(p,p.relative_to(out))
    return target

def write_summary(out):
    rows=[]
    for p in Path(out).glob("runs/*/test_metrics.json"):
        m=json.loads(p.read_text()); s=json.loads((p.parent/"status.json").read_text())
        rows.append({"run_id":p.parent.name,"model":s["model"],"seed":s["seed"],"macro_f1":m["macro_f1"],"weighted_f1":m["weighted_f1"],"shift_macro_f1":m["shift"]["macro_f1"],"predicted_shift_f1":m["binary_shift"]["f1"],"persistence_rate":m["persistence_error"]["rate"]})
    pd.DataFrame(rows).to_csv(Path(out)/"results_summary.csv",index=False)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data-root",type=Path,default=Path("/kaggle/input")); ap.add_argument("--output",type=Path,default=Path("/kaggle/working/emotionshift_outputs")); ap.add_argument("--config",type=Path,default=Path("configs/common.yaml")); ap.add_argument("--models",default="A,B,C"); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--no-speaker",action="store_true",help="C ablation only"); ap.add_argument("--no-bypass",action="store_true",help="C ablation only"); a=ap.parse_args()
    cfg=yaml.safe_load(a.config.read_text()); a.output.mkdir(parents=True,exist_ok=True); (a.output/"environment.json").write_text(json.dumps(environment(),indent=2)); shutil.copy2(a.config,a.output/"resolved_config.yaml")
    paths=discover_meld(a.data_root); frames,summary=load_meld(paths); write_summary(summary,a.output/"dataset_summary.json")
    tokenizer=AutoTokenizer.from_pretrained(cfg["model_name"],revision=cfg["model_revision"]); wb=WindowBuilder(tokenizer,cfg["max_turns"],cfg["max_turn_tokens"],cfg["max_packed_tokens"],cfg["max_speakers"]); windows={s:wb.windows(f) for s,f in frames.items()}
    if a.smoke:
        windows={s:w[:min(16,len(w))] for s,w in windows.items()}; frames={s:f[f.apply(lambda r:(s,int(r.dialogue_id),int(r.utterance_id)) in {x["key"] for x in windows[s]},axis=1)] for s,f in frames.items()}; cfg.update(max_epochs=1,effective_batch_size=2)
    schedule=[(m,seed) for m in a.models.split(",") for seed in (cfg["seeds"][:1] if cfg["first_seed_only"] else cfg["seeds"])]
    start=time.time(); manifest={"schedule":schedule,"runs":[],"runtime_budget_hours":cfg["runtime_budget_hours"]}
    for kind,seed in schedule:
        remaining=cfg["runtime_budget_hours"]*3600-(time.time()-start)
        if remaining<cfg["min_start_minutes"]*60: manifest["runs"].append({"model":kind,"seed":seed,"state":"skipped_budget"}); break
        run_id=f"{kind}_seed{seed}"; rd=a.output/"runs"/run_id
        if (rd/"status.json").exists() and json.loads((rd/"status.json").read_text()).get("state")=="complete": manifest["runs"].append(json.loads((rd/"status.json").read_text())); continue
        batch=cfg["micro_batch_sizes"][kind]
        while batch>=1:
            try:
                loaders={s:DataLoader(WindowDataset(windows[s],kind),batch_size=batch,shuffle=(s=="train"),num_workers=cfg["num_workers"],collate_fn=Collator(tokenizer,kind),pin_memory=torch.cuda.is_available()) for s in windows}
                model=EmotionModel(kind,cfg["model_name"],len(tokenizer),cfg["dropout"],cfg["speaker_dim"],cfg["gru_hidden"],cfg["max_speakers"],a.no_speaker,a.no_bypass)
                if cfg["gradient_checkpointing"]: model.enable_gradient_checkpointing()
                rd.mkdir(parents=True,exist_ok=True); (rd/"run_config.json").write_text(json.dumps({**cfg,"model":kind,"seed":seed,"micro_batch_size":batch,"no_speaker":a.no_speaker,"no_bypass":a.no_bypass,"parameters":parameter_counts(model)},indent=2))
                status=train_run(model,loaders,frames,windows,cfg,rd,seed,kind); manifest["runs"].append(status); del model; torch.cuda.empty_cache(); break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); batch//=2
                if batch<1: manifest["runs"].append({"model":kind,"seed":seed,"state":"failed_oom"})
            except Exception as e: manifest["runs"].append({"model":kind,"seed":seed,"state":"failed","error":repr(e)}); break
        (a.output/"manifest.json").write_text(json.dumps(manifest,indent=2))
        write_summary(a.output); package_outputs(a.output)
    write_summary(a.output); package_outputs(a.output); print(json.dumps(manifest,indent=2)); print(f"HANDOFF: {a.output/'emotionshift_handoff.zip'}")
if __name__=="__main__": main()

