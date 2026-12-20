from fastapi.testclient import TestClient

from surveillance import store
from surveillance.api import app


def test_dashboard_flow(monkeypatch):
    # use a small world to keep the test fast
    from surveillance import simulator
    orig = simulator.SimConfig
    monkeypatch.setattr(store, "SimConfig", lambda seed=42: orig(n_normal=120, n_heavy=5, seed=seed))
    with TestClient(app) as c:
        s = c.get("/api/summary").json()
        assert s["accounts"] > 100 and s["alerts"] > 0
        alerts = c.get("/api/alerts").json()
        top = alerts[0]["account_id"]
        d = c.get(f"/api/accounts/{top}").json()
        assert d["scores"]["account_id"] == top and d["events"]
        rep = c.post(f"/api/accounts/{top}/report").json()
        assert rep["generated_by"] == "template"
        for a in alerts[:6]:
            c.post(f"/api/accounts/{a['account_id']}/feedback", json={"verdict": "true_positive"})
        assert c.post(f"/api/accounts/{top}/feedback", json={"verdict": "maybe"}).status_code == 422
        assert len(c.get("/api/alerts?status=reviewed").json()) == 6
        r = c.post("/api/retrain").json()
        assert r["reviewed"] == 6
        assert c.get("/api/accounts/NOPE").status_code == 404
