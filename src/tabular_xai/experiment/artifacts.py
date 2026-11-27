"""Private run directories and strict JSON output."""
from pathlib import Path
from datetime import datetime, timezone
import uuid, json
import numpy as np

def new_run(root):
    path=Path(root)/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:10])
    path.mkdir(parents=True,exist_ok=False)
    return path

def write_json(path, value):
    def convert(x):
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=convert),encoding='utf-8')
