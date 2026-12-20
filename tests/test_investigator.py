from surveillance import investigator as inv

PACK = {"account_id": "A00012", "risk": 0.81, "deposit_total": 500.0, "withdrawal_total": 460.0,
        "min_new_device_to_withdrawal": 12.0,
        "rule_hits": [{"rule": "R1_new_device_fast_withdrawal", "severity": 0.9,
                       "evidence": "withdrawal 12 min after first login from a new country and device"}],
        "ml_top_features": [{"feature": "n_countries", "z": 3.1}], "recent_events": []}


def test_template_report_is_valid():
    r = inv.template_report(PACK)
    assert r["typology"] == "account_takeover"
    assert r["recommended_action"] == "escalate_to_compliance"
    assert inv.validate_report(r, PACK) == []


def test_validator_catches_invented_numbers():
    r = {"summary": "Withdrew 460 of 500 just 12 minutes after a new login.", "typology": "account_takeover",
         "key_evidence": ["new login to withdrawal took 12 min"], "recommended_action": "restrict_withdrawals",
         "confidence": "high"}
    assert inv.validate_report(r, PACK) == []
    # Strict on purpose: even a number the model calculated itself (460/500 = 92%) is rejected unless it
    # is in the evidence. The real evidence pack includes withdraw_to_deposit, so 0.92 -> 92 would pass there.
    r["key_evidence"] = ["withdrew 92% of deposits"]
    assert inv.validate_report(r, PACK) != []
    r["key_evidence"] = ["customer has 7 linked accounts"]
    problems = inv.validate_report(r, PACK)
    assert any("numbers not in evidence" in p and "7" in p for p in problems)


def test_validator_catches_bad_enums():
    r = {"summary": "x", "typology": "hacker", "key_evidence": [], "recommended_action": "ban_forever",
         "confidence": "high"}
    problems = inv.validate_report(r, PACK)
    assert any("typology" in p for p in problems) and any("action" in p for p in problems)


def test_llm_hallucination_falls_back_to_template(monkeypatch):
    monkeypatch.setattr(inv, "llm_report", lambda pack: {
        "summary": "Account lost 9999 USD to fraud.", "typology": "account_takeover",
        "key_evidence": ["9999"], "recommended_action": "monitor", "confidence": "high"})
    r = inv.write_report(PACK, use_llm=True)
    assert r["generated_by"] == "template" and "9999" in r["fallback_reason"]


def test_llm_good_report_is_kept(monkeypatch):
    good = {"summary": "Withdrew 460 after depositing 500, 12 minutes after a new-device login.",
            "typology": "account_takeover", "key_evidence": ["12 min from new login to withdrawal"],
            "innocent_explanation": "Customer travelling.", "recommended_action": "restrict_withdrawals",
            "confidence": "high"}
    monkeypatch.setattr(inv, "llm_report", lambda pack: dict(good))
    r = inv.write_report(PACK, use_llm=True)
    assert r["generated_by"].startswith("llm:")
