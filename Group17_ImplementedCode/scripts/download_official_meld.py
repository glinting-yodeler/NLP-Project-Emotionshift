from pathlib import Path
from urllib.request import urlopen
import hashlib, ssl, certifi
BASE="https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/"
FILES=["train_sent_emo.csv","dev_sent_emo.csv","test_sent_emo.csv"]
out=Path("data/raw"); out.mkdir(parents=True,exist_ok=True)
context=ssl.create_default_context(cafile=certifi.where())
for name in FILES:
    p=out/name
    if not p.exists(): p.write_bytes(urlopen(BASE+name,timeout=120,context=context).read())
    print(name,len(p.read_bytes()),hashlib.sha256(p.read_bytes()).hexdigest())

