"""Layer 3: LLM investigator that writes the case report for an analyst.

The LLM never decides anything. It turns the evidence pack (features, rule
hits, ML top features, recent events) into a readable report and suggests one
action from a fixed list. A human approves or rejects.

Guardrails on the LLM output:
  1. It must be valid JSON with the expected fields.
  2. `typology` and `recommended_action` must come from fixed lists.
  3. Every number in the report must appear in the evidence pack. If the model
     invents a number (a classic hallucination), the report is rejected and a
     template report built from the evidence is used instead.
"""
import json
import re

import httpx

from surveillance import config

TYPOLOGIES = ["account_takeover", "multi_accounting", "collusive_trading", "latency_arbitrage",
              "money_laundering", "unclear"]
ACTIONS = ["no_action", "monitor", "request_documents", "restrict_withdrawals", "escalate_to_compliance"]

SYSTEM = f"""You are a fraud investigator at an online trading platform. You write case notes for a human analyst.
Use ONLY the evidence provided. Do not invent numbers, dates, names or facts.
Reply with JSON only, with these keys:
  "summary": 2-3 sentences on what the account did and why it is suspicious (or not),
  "typology": one of {TYPOLOGIES},
  "key_evidence": list of 2-5 short bullet strings, each quoting numbers from the evidence,
  "innocent_explanation": one sentence on the most likely innocent explanation,
  "recommended_action": one of {ACTIONS},
  "confidence": "low", "medium" or "high"."""

RULE_TO_TYPOLOGY = {
    "R1_new_device_fast_withdrawal": "account_takeover",
    "R2_password_change_withdrawal": "account_takeover",
    "R3_shared_device": "multi_accounting",
    "R8_bonus_withdrawal": "multi_accounting",
    "R7_mirrored_trades": "collusive_trading",
    "R6_short_contract_win_rate": "latency_arbitrage",
    "R4_in_and_out": "money_laundering",
    "R5_new_withdrawal_method": "money_laundering",
}


def evidence_pack(row: dict, recent_events: list[dict]) -> dict:
    keys = ["account_id", "risk", "rule_score", "ml_score", "n_logins", "n_countries", "n_devices",
            "accounts_on_device", "deposit_total", "withdrawal_total", "bonus_total", "n_trades", "turnover",
            "net_pnl", "n_short_trades", "short_win_rate", "win_rate", "withdraw_to_deposit",
            "turnover_to_deposit", "new_withdrawal_method", "mirrored_trades", "mirror_partner",
            "min_new_device_to_withdrawal", "min_pwchange_to_withdrawal", "min_deposit_to_withdrawal"]
    pack = {}
    for k in keys:
        v = row.get(k)
        if isinstance(v, float):
            if v != v:  # NaN
                continue
            v = round(v, 3)
        pack[k] = v
    pack["rule_hits"] = row.get("rule_hits", [])
    pack["ml_top_features"] = row.get("ml_top_features", [])
    pack["recent_events"] = recent_events[-15:]
    return pack


# ------------------------------------------------------------------ validation

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def _numbers_in(text: str) -> set[str]:
    return {n.lstrip("-") for n in _NUM.findall(text)}


def _evidence_numbers(pack: dict) -> set[str]:
    text = json.dumps(pack, default=str)
    nums = _numbers_in(text)
    extra = set()
    for n in nums:  # allow the obvious re-formattings: 0.83 -> 83 (percent), 1520.0 -> 1520, rounding
        try:
            f = float(n)
        except ValueError:
            continue
        extra |= {str(int(f)), str(round(f)), f"{f:.1f}", f"{f:.2f}", str(round(f * 100)), f"{f * 100:.1f}"}
    return nums | extra | {"1", "2", "3", "4", "5"}  # small counting words are fine


def validate_report(report: dict, pack: dict) -> list[str]:
    problems = []
    for key in ("summary", "typology", "key_evidence", "recommended_action", "confidence"):
        if key not in report:
            problems.append(f"missing field {key}")
    if report.get("typology") not in TYPOLOGIES:
        problems.append(f"invalid typology {report.get('typology')}")
    if report.get("recommended_action") not in ACTIONS:
        problems.append(f"invalid action {report.get('recommended_action')}")
    allowed = _evidence_numbers(pack)
    text = " ".join([str(report.get("summary", ""))] + [str(x) for x in report.get("key_evidence", [])])
    invented = sorted(n for n in _numbers_in(text) if n not in allowed)
    if invented:
        problems.append(f"numbers not in evidence: {invented[:5]}")
    return problems


# ------------------------------------------------------------------ report writers

def template_report(pack: dict) -> dict:
    hits = sorted(pack.get("rule_hits", []), key=lambda h: -h["severity"])
    # typology with the most total rule severity (a shared device + bonus abuse beats one in-and-out rule)
    votes: dict[str, float] = {}
    for h in hits:
        t = RULE_TO_TYPOLOGY.get(h["rule"], "unclear")
        votes[t] = votes.get(t, 0) + h["severity"]
    typ = max(votes, key=votes.get) if votes else "unclear"
    risk = pack.get("risk", 0)
    action = ("escalate_to_compliance" if risk >= 0.8 else "restrict_withdrawals" if risk >= 0.65
              else "request_documents" if risk >= 0.55 else "monitor")
    evidence = [h["evidence"] for h in hits[:4]]
    for f in pack.get("ml_top_features", [])[:2]:
        evidence.append(f"unusual {f['feature']} (z-score {f['z']})")
    return {
        "summary": f"Account {pack['account_id']} has risk score {risk}. "
                   + (f"Strongest signal: {hits[0]['evidence']}." if hits else "No rule fired; flagged by the anomaly model."),
        "typology": typ,
        "key_evidence": evidence or ["anomaly model score only"],
        "innocent_explanation": "Could be a legitimate user with unusual but honest behaviour; check with the customer.",
        "recommended_action": action,
        "confidence": "medium" if hits else "low",
        "generated_by": "template",
    }


def llm_report(pack: dict) -> dict:
    resp = httpx.post(
        f"{config.LLM_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
        json={"model": config.LLM_MODEL, "temperature": 0.1,
              "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": json.dumps(pack, default=str)}]},
        timeout=40,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    content = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    return json.loads(content)


def write_report(pack: dict, use_llm: bool | None = None) -> dict:
    """Try the LLM; validate; fall back to the template if anything is wrong."""
    use_llm = config.llm_enabled() if use_llm is None else use_llm
    if not use_llm:
        return template_report(pack)
    try:
        report = llm_report(pack)
    except Exception as exc:
        rep = template_report(pack)
        rep["fallback_reason"] = f"LLM call failed: {type(exc).__name__}"
        return rep
    problems = validate_report(report, pack)
    if problems:
        rep = template_report(pack)
        rep["fallback_reason"] = "LLM report rejected: " + "; ".join(problems)
        return rep
    report["generated_by"] = f"llm:{config.LLM_MODEL}"
    return report
