from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

class FeatureStandardizer:
    def __init__(self, columns): self.columns=list(columns); self.mean_={}; self.std_={}
    def fit(self, data):
        for c in self.columns:
            values=pd.to_numeric(data[c],errors="coerce").astype(float); m=float(values.mean()); s=float(values.std(ddof=0));
            if not np.isfinite(m): raise ValueError(f"Nonfinite mean for {c}")
            self.mean_[c]=m; self.std_[c]=s if np.isfinite(s) and s>1e-12 else 1.0
        return self
    def transform(self,data):
        if set(self.columns)-set(self.mean_): raise RuntimeError("Scaler is not fitted")
        out=data.copy()
        for c in self.columns: out[c]=(pd.to_numeric(out[c],errors="coerce")-self.mean_[c])/self.std_[c]
        return out
    def save(self,path):
        p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps({"columns":self.columns,"mean":self.mean_,"std":self.std_},indent=2),encoding="utf_8"); return p
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text(encoding="utf_8")); obj=cls(d["columns"]); obj.mean_=d["mean"]; obj.std_=d["std"]; return obj
