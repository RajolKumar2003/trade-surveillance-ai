"""Offline evaluation: how good is each detection layer, and does analyst feedback help?

For each split, settings are learned on one simulated period (train seed) and
measured on a different one (test seed), so nothing is scored on the data it
was tuned on.

    python -m surveillance.evaluate
writes results/evaluation.md and results/evaluation.json
"""
import json
import time
from pathlib import Path

from surveillance.pipeline import DetectorSettings, _prf, detect, learn_from_feedback, simulate_analyst
from surveillance.simulator import SimConfig, generate

SPLITS = [(42, 7), (7, 42), (42, 123)]
OUT = Path(__file__).resolve().parent.parent / "results"


def run_split(train_seed: int, test_seed: int) -> dict:
    acc_tr, ev_tr = generate(SimConfig(seed=train_seed))
    acc_te, ev_te = generate(SimConfig(seed=test_seed))
    base = DetectorSettings()

    scored_tr = detect(acc_tr, ev_tr, base)
    feedback = simulate_analyst(scored_tr, acc_tr)
    learned, report = learn_from_feedback(scored_tr, feedback, base)

    res = {"train_seed": train_seed, "test_seed": test_seed, "feedback_reviews": len(feedback),
           "learned_rule_weights": learned.rule_weights}
    t = base.threshold
    before = detect(acc_te, ev_te, base).merge(acc_te[["account_id", "label", "is_abuse"]], on="account_id")
    after = detect(acc_te, ev_te, learned).merge(acc_te[["account_id", "label", "is_abuse"]], on="account_id")
    y = before["is_abuse"]
    res["test_accounts"] = len(before)
    res["test_abusive"] = int(y.sum())
    res["rules_only"] = _prf(before["rule_score"] >= t, y)
    res["ml_only"] = _prf(before["ml_score"] >= t, y)
    res["combined"] = _prf(before["risk"] >= t, y)
    res["combined_after_feedback"] = _prf(after["risk"] >= t, after["is_abuse"])
    res["precision_at_50_before"] = round(float(before.nlargest(50, "risk")["is_abuse"].mean()), 3)
    res["precision_at_50_after"] = round(float(after.nlargest(50, "risk")["is_abuse"].mean()), 3)
    res["recall_by_typology_after"] = {
        lab: f"{int((g['risk'] >= t).sum())}/{len(g)}" for lab, g in after[after["is_abuse"]].groupby("label")
    }
    return res


def main() -> None:
    OUT.mkdir(exist_ok=True)
    results = [run_split(a, b) for a, b in SPLITS]
    (OUT / "evaluation.json").write_text(json.dumps(results, indent=2))

    def avg(key, metric):
        return round(sum(r[key][metric] for r in results) / len(results), 3)

    lines = [
        "# Detection evaluation", "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Alert threshold {DetectorSettings().threshold}. "
        f"Each split: feedback learned on the train period, metrics measured on the unseen test period.", "",
        "## Average over splits", "",
        "| Layer | Precision | Recall | F1 |", "|---|---|---|---|",
    ]
    for key, name in [("rules_only", "Rules only"), ("ml_only", "Isolation Forest only"),
                      ("combined", "Rules + ML"), ("combined_after_feedback", "Rules + ML + analyst feedback")]:
        lines.append(f"| {name} | {avg(key, 'precision')} | {avg(key, 'recall')} | {avg(key, 'f1')} |")
    p50b = round(sum(r["precision_at_50_before"] for r in results) / len(results), 3)
    p50a = round(sum(r["precision_at_50_after"] for r in results) / len(results), 3)
    lines += ["", f"Precision of the top 50 alerts: {p50b} before feedback, {p50a} after.", "", "## Per split", ""]
    for r in results:
        lines += [f"### train seed {r['train_seed']} → test seed {r['test_seed']} "
                  f"({r['test_accounts']} accounts, {r['test_abusive']} abusive)", "",
                  "| Layer | Precision | Recall | F1 | Alerts | False pos | Missed |", "|---|---|---|---|---|---|---|"]
        for key in ("rules_only", "ml_only", "combined", "combined_after_feedback"):
            m = r[key]
            lines.append(f"| {key} | {m['precision']} | {m['recall']} | {m['f1']} | {m['alerts']} | {m['false_pos']} | {m['missed']} |")
        lines += ["", f"Detected by typology (after feedback): {r['recall_by_typology_after']}", "",
                  f"Learned rule weights: {r['learned_rule_weights']}", ""]
    (OUT / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
