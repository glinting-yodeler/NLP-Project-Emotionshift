from pathlib import Path
import json, pandas as pd
root=Path("runs")
rows=[]
for p in root.rglob("test_metrics.json"):
    m=json.loads(p.read_text()); status=json.loads((p.parent/"status.json").read_text())
    rows.append({"run_id":p.parent.name,"model":status["model"],"seed":status["seed"],"macro_f1":m["macro_f1"],"weighted_f1":m["weighted_f1"],"shift_macro_f1":m["shift"]["macro_f1"],"shift_binary_f1":m["binary_shift"]["f1"],"persistence_rate":m["persistence_error"]["rate"]})
Path("results").mkdir(exist_ok=True); pd.DataFrame(rows).to_csv("results/summary.csv",index=False)
