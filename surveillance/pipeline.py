"""Detection pipeline: features -> rules + ML -> combined risk score -> alerts.

Also contains the evaluation and the feedback loop:

  learn_from_feedback(): analysts mark alerts as true or false positives. Rules
  whose alerts are mostly false positives get a lower weight. The learned
  weights are then applied to NEW data;
  evaluation is always done on a different simulated period (another seed) so
  the numbers aren't measured on the same data the settings were learned from.
"""
from dataclasses import dataclass, field

import pandas as pd

from surveillance.features import build_features
from surveillance.model import score_anomalies
from surveillance.rules import RULES, apply_rules


@dataclass
class DetectorSettings:
    rule_weights: dict[str, float] = field(default_factory=dict)
    rule_share: float = 0.5        # risk = rule_share * rule_score + (1 - rule_share) * ml_score
    threshold: float = 0.55

    def to_dict(self) -> dict:
        return {"rule_weights": self.rule_weights, "rule_share": self.rule_share, "threshold": self.threshold}


def detect(accounts: pd.DataFrame, events: pd.DataFrame, settings: DetectorSettings | None = None) -> pd.DataFrame:
    settings = settings or DetectorSettings()
    feats = build_features(accounts, events)
    rules = apply_rules(feats, settings.rule_weights)
    ml = score_anomalies(feats)
    out = feats.merge(rules, on="account_id").merge(ml, on="account_id")
    out["risk"] = (settings.rule_share * out["rule_score"] + (1 - settings.rule_share) * out["ml_score"]).round(3)
    out["alert"] = out["risk"] >= settings.threshold
    return out.sort_values("risk", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- evaluation

def _prf(pred: pd.Series, truth: pd.Series) -> dict:
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
            "alerts": tp + fp, "true_pos": tp, "false_pos": fp, "missed": fn}


def evaluate(scored: pd.DataFrame, accounts: pd.DataFrame, settings: DetectorSettings) -> dict:
    d = scored.merge(accounts[["account_id", "label", "is_abuse"]], on="account_id")
    truth = d["is_abuse"]
    t = settings.threshold
    layers = {
        "rules_only": _prf(d["rule_score"] >= t, truth),
        "ml_only": _prf(d["ml_score"] >= t, truth),
        "combined": _prf(d["risk"] >= t, truth),
    }
    top50 = d.nlargest(50, "risk")
    by_type = {}
    for label, grp in d[d["is_abuse"]].groupby("label"):
        by_type[label] = f"{int((grp['risk'] >= t).sum())}/{len(grp)}"
    fp = d[(d["risk"] >= t) & ~d["is_abuse"]]
    return {
        "accounts": len(d),
        "abusive_accounts": int(truth.sum()),
        "threshold": t,
        "layers": layers,
        "precision_at_50": round(float(top50["is_abuse"].mean()), 3),
        "detected_by_typology": by_type,
        "false_positives_by_rule": _count_rules(fp),
    }


def _count_rules(rows: pd.DataFrame) -> dict:
    counts: dict[str, int] = {}
    for hits in rows["rule_hits"]:
        for h in hits:
            counts[h["rule"]] = counts.get(h["rule"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------- feedback loop

def simulate_analyst(scored: pd.DataFrame, accounts: pd.DataFrame, k_top: int = 40, k_sample: int = 30,
                     seed: int = 0) -> list[dict]:
    """Stand-in for a human analyst, using the ground-truth labels.

    Reviews the top `k_top` accounts by risk plus a random sample of `k_sample` accounts
    from the borderline band (risk 0.3-0.7). Reviewing only the top would teach us nothing
    about where the threshold should be, because almost everything at the top is abuse.
    """
    truth = accounts.set_index("account_id")["is_abuse"]
    top = scored.nlargest(k_top, "risk")
    rest = scored[~scored["account_id"].isin(top["account_id"]) & scored["risk"].between(0.3, 0.7)]
    sample = rest.sample(min(k_sample, len(rest)), random_state=seed)
    reviewed = pd.concat([top, sample])["account_id"]
    return [{"account_id": a, "verdict": "true_positive" if truth[a] else "false_positive"} for a in reviewed]


def learn_from_feedback(scored: pd.DataFrame, feedback: list[dict], base: DetectorSettings,
                        min_reviews: int = 3) -> tuple[DetectorSettings, dict]:
    """Re-weight each rule by its precision on analyst-reviewed alerts.

    A rule whose alerts analysts keep closing as false positives gets a lower weight
    (floored at 0.3, so no rule is switched off silently). The alert threshold is NOT
    learned here: an earlier version picked it from the reviewed alerts, but those are
    mostly top-ranked (mostly real abuse), so it learned a threshold that was far too
    low and doubled false positives on new data. The threshold is an analyst-capacity
    decision and stays a setting.
    """
    fb = pd.DataFrame(feedback)
    if fb.empty:
        return base, {"message": "no feedback yet"}
    d = scored.merge(fb, on="account_id")
    d["tp"] = d["verdict"] == "true_positive"

    weights, rule_report = dict(base.rule_weights), {}
    for rule in RULES:
        mask = d["rule_hits"].apply(lambda hs: any(h["rule"] == rule.id for h in hs))
        n = int(mask.sum())
        if n >= min_reviews:
            prec = float(d.loc[mask, "tp"].mean())
            weights[rule.id] = round(max(0.3, prec), 2)
            rule_report[rule.id] = {"reviewed": n, "precision": round(prec, 2), "new_weight": weights[rule.id]}
    new = DetectorSettings(weights, base.rule_share, base.threshold)
    return new, {"reviewed": len(fb), "rules": rule_report}


def _rescore(scored: pd.DataFrame, settings: DetectorSettings) -> pd.DataFrame:
    """Recompute rule_score/risk from the stored rule hits without re-running the model."""
    out = scored.copy()
    by_id = {r.id: r for r in RULES}

    def score(hits):
        p = 1.0
        for h in hits:
            p *= 1 - by_id[h["rule"]].severity * settings.rule_weights.get(h["rule"], 1.0)
        return round(1 - p, 3)

    out["rule_score"] = out["rule_hits"].apply(score)
    out["risk"] = (settings.rule_share * out["rule_score"] + (1 - settings.rule_share) * out["ml_score"]).round(3)
    out["alert"] = out["risk"] >= settings.threshold
    return out
