
from __future__ import annotations
import tempfile
from pathlib import Path
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from .modeling import prioritize_tests

app = FastAPI(title="Explainable Test Prioritization API", version="1.0.0")

class PrioritizeRequest(BaseModel):
    records: list[dict]
    top_k: int | None = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/prioritize")
def prioritize(request: PrioritizeRequest):
    df = pd.DataFrame(request.records)
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "request.csv"
        df.to_csv(in_path, index=False)
        ranked, summary = prioritize_tests(in_path, top_k=request.top_k)
    return {"summary": summary, "results": ranked.to_dict(orient="records")}
