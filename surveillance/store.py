"""SQLite storage for the dashboard: events, scores, analyst feedback, reports, settings."""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from surveillance import config
from surveillance.pipeline import DetectorSettings, _rescore, detect, learn_from_feedback
from surveillance.simulator import SimConfig, generate

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (account_id TEXT PRIMARY KEY, label TEXT, group_id TEXT, country TEXT);
CREATE TABLE IF NOT EXISTS events (account_id TEXT, ts INTEGER, type TEXT, country TEXT, device TEXT,
    amount REAL, method TEXT, symbol TEXT, direction TEXT, duration_ticks INTEGER, pnl REAL);
CREATE INDEX IF NOT EXISTS idx_events_acc ON events(account_id);
CREATE TABLE IF NOT EXISTS scores (account_id TEXT PRIMARY KEY, risk REAL, rule_score REAL, ml_score REAL,
    alert INTEGER, data TEXT);
CREATE TABLE IF NOT EXISTS feedback (account_id TEXT PRIMARY KEY, verdict TEXT, note TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS reports (account_id TEXT PRIMARY KEY, report TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY CHECK (id = 1), data TEXT);
"""


@contextmanager
def conn():
    Path(config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _clean(rec: dict) -> dict:
    """NaN is not valid JSON for browsers; store missing values as null."""
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in rec.items()}


def _save_scores(c, scored: pd.DataFrame) -> None:
    c.execute("DELETE FROM scores")
    rows = []
    for rec in scored.to_dict("records"):
        rec = _clean(rec)
        rows.append((rec["account_id"], rec["risk"], rec["rule_score"], rec["ml_score"], int(rec["alert"]),
                     json.dumps(rec, default=_json_default)))
    c.executemany("INSERT INTO scores VALUES (?,?,?,?,?,?)", rows)


def build(seed: int = 42) -> dict:
    """Simulate a fresh 14-day period, run detection and store everything (wipes previous data)."""
    accounts, events = generate(SimConfig(seed=seed))
    settings = get_settings()
    scored = detect(accounts, events, settings)
    with conn() as c:
        c.executescript(SCHEMA)
        for t in ("accounts", "events", "feedback", "reports"):
            c.execute(f"DELETE FROM {t}")
        c.executemany("INSERT INTO accounts VALUES (?,?,?,?)",
                      accounts[["account_id", "label", "group_id", "country"]].values.tolist())
        cols = ["account_id", "ts", "type", "country", "device", "amount", "method", "symbol", "direction",
                "duration_ticks", "pnl"]
        c.executemany(f"INSERT INTO events VALUES ({','.join('?' * len(cols))})", events[cols].values.tolist())
        _save_scores(c, scored)
    return {"accounts": len(accounts), "events": len(events), "alerts": int(scored["alert"].sum()), "seed": seed}


def ensure_built() -> None:
    with conn() as c:
        c.executescript(SCHEMA)
        n = c.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
    if n == 0:
        build()


def get_settings() -> DetectorSettings:
    with conn() as c:
        c.executescript(SCHEMA)
        row = c.execute("SELECT data FROM settings WHERE id=1").fetchone()
    if not row:
        return DetectorSettings()
    d = json.loads(row["data"])
    return DetectorSettings(d["rule_weights"], d["rule_share"], d["threshold"])


def save_settings(s: DetectorSettings) -> None:
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO settings VALUES (1, ?)", (json.dumps(s.to_dict()),))


def scored_frame() -> pd.DataFrame:
    with conn() as c:
        rows = c.execute("SELECT data FROM scores").fetchall()
    return pd.DataFrame([json.loads(r["data"]) for r in rows])


def alerts(status: str = "open", limit: int = 200) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT s.account_id, s.risk, s.rule_score, s.ml_score, s.data, f.verdict "
            "FROM scores s LEFT JOIN feedback f USING(account_id) WHERE s.alert=1 ORDER BY s.risk DESC"
        ).fetchall()
    out = []
    for r in rows:
        if (status == "open") == (r["verdict"] is not None):
            continue
        data = json.loads(r["data"])
        hits = sorted(data["rule_hits"], key=lambda h: -h["severity"])
        out.append({"account_id": r["account_id"], "risk": r["risk"], "rule_score": r["rule_score"],
                    "ml_score": r["ml_score"], "verdict": r["verdict"], "n_rules": len(hits),
                    "top_signal": hits[0]["evidence"] if hits else
                    "anomaly model: unusual " + ", ".join(f["feature"] for f in data["ml_top_features"][:2])})
    return out[:limit]


def account_detail(account_id: str) -> dict | None:
    with conn() as c:
        s = c.execute("SELECT data FROM scores WHERE account_id=?", (account_id,)).fetchone()
        if not s:
            return None
        ev = c.execute("SELECT * FROM events WHERE account_id=? ORDER BY ts", (account_id,)).fetchall()
        fb = c.execute("SELECT verdict, note FROM feedback WHERE account_id=?", (account_id,)).fetchone()
        rep = c.execute("SELECT report FROM reports WHERE account_id=?", (account_id,)).fetchone()
        lab = c.execute("SELECT label FROM accounts WHERE account_id=?", (account_id,)).fetchone()
    return {
        "scores": json.loads(s["data"]),
        "events": [dict(e) for e in ev],
        "feedback": dict(fb) if fb else None,
        "report": json.loads(rep["report"]) if rep else None,
        "simulation_label": lab["label"] if lab else None,
    }


def compact_events(events: list[dict]) -> list[dict]:
    """Events in a short form for the LLM: drop empty fields, show time as day+hh:mm."""
    out = []
    for e in events:
        d = {k: v for k, v in e.items() if v not in ("", None, 0, 0.0) and k != "account_id"}
        t = int(e["ts"])
        d["ts"] = f"day {t // 1440 + 1} {t % 1440 // 60:02d}:{t % 60:02d}"
        out.append(d)
    return out


def save_report(account_id: str, report: dict) -> None:
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO reports VALUES (?,?,?)", (account_id, json.dumps(report), time.time()))


def save_feedback(account_id: str, verdict: str, note: str = "") -> None:
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO feedback VALUES (?,?,?,?)", (account_id, verdict, note, time.time()))


def all_feedback() -> list[dict]:
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT account_id, verdict FROM feedback")]


def retrain() -> dict:
    """Learn rule weights from analyst feedback and re-score every account."""
    scored = scored_frame()
    fb = all_feedback()
    new, report = learn_from_feedback(scored, fb, get_settings())
    rescored = _rescore(scored, new)
    with conn() as c:
        _save_scores(c, rescored)
    save_settings(new)
    report["alerts_after"] = int(rescored["alert"].sum())
    report["alerts_before"] = int(scored["alert"].sum())
    return report


def summary() -> dict:
    with conn() as c:
        n_acc = c.execute("SELECT COUNT(*) FROM scores").fetchone()[0]
        n_alert = c.execute("SELECT COUNT(*) FROM scores WHERE alert=1").fetchone()[0]
        n_events = c.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        fb = c.execute("SELECT verdict, COUNT(*) n FROM feedback GROUP BY verdict").fetchall()
    fbd = {r["verdict"]: r["n"] for r in fb}
    reviewed = sum(fbd.values())
    return {
        "accounts": n_acc, "events": n_events, "alerts": n_alert, "reviewed": reviewed,
        "confirmed": fbd.get("true_positive", 0), "dismissed": fbd.get("false_positive", 0),
        "reviewed_precision": round(fbd.get("true_positive", 0) / reviewed, 3) if reviewed else None,
        "settings": get_settings().to_dict(),
        "llm": config.llm_enabled(), "model": config.LLM_MODEL if config.llm_enabled() else None,
    }
