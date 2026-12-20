"""FastAPI app for the analyst dashboard."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from surveillance import investigator, store
from surveillance.rules import RULES

ROOT = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.ensure_built()
    yield


app = FastAPI(title="Trade Surveillance", version="1.0", lifespan=lifespan)


class Feedback(BaseModel):
    verdict: Literal["true_positive", "false_positive"]
    note: str = ""


class Rebuild(BaseModel):
    seed: int = 42


@app.get("/")
def dashboard():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/summary")
def summary():
    s = store.summary()
    ev = ROOT / "results" / "evaluation.json"
    s["evaluation"] = json.loads(ev.read_text()) if ev.exists() else None
    return s


@app.get("/api/rules")
def rules():
    w = store.get_settings().rule_weights
    return [{"id": r.id, "description": r.description, "severity": r.severity, "weight": w.get(r.id, 1.0)}
            for r in RULES]


@app.get("/api/alerts")
def alerts(status: Literal["open", "reviewed"] = "open"):
    return store.alerts(status)


@app.get("/api/accounts/{account_id}")
def account(account_id: str):
    d = store.account_detail(account_id)
    if not d:
        raise HTTPException(404, "account not found")
    return d


@app.post("/api/accounts/{account_id}/report")
def report(account_id: str):
    d = store.account_detail(account_id)
    if not d:
        raise HTTPException(404, "account not found")
    pack = investigator.evidence_pack(d["scores"], store.compact_events(d["events"]))
    rep = investigator.write_report(pack)
    store.save_report(account_id, rep)
    return rep


@app.post("/api/accounts/{account_id}/feedback")
def feedback(account_id: str, body: Feedback):
    if not store.account_detail(account_id):
        raise HTTPException(404, "account not found")
    store.save_feedback(account_id, body.verdict, body.note)
    return {"ok": True}


@app.post("/api/retrain")
def retrain():
    return store.retrain()


@app.post("/api/rebuild")
def rebuild(body: Rebuild):
    return store.build(body.seed)
