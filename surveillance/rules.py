"""Layer 1: deterministic rules.

Each rule encodes one piece of analyst knowledge, has a severity between 0 and
1, and returns the evidence that triggered it. Rules are precise for patterns
we already know about, but blind to anything new; that gap is what the ML
layer is for.
"""
import math
from dataclasses import dataclass
from typing import Callable

import pandas as pd


@dataclass
class Rule:
    id: str
    description: str
    severity: float
    check: Callable[[pd.Series], bool]
    evidence: Callable[[pd.Series], str]


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


RULES: list[Rule] = [
    Rule("R1_new_device_fast_withdrawal",
         "Withdrawal within 60 minutes of a login from a new country AND new device",
         0.9,
         lambda r: _ok(r.min_new_device_to_withdrawal) and r.min_new_device_to_withdrawal <= 60,
         lambda r: f"withdrawal {int(r.min_new_device_to_withdrawal)} min after first login from a new country and device"),
    Rule("R2_password_change_withdrawal",
         "Withdrawal within 24 hours of a password change",
         0.6,
         lambda r: _ok(r.min_pwchange_to_withdrawal) and r.min_pwchange_to_withdrawal <= 1440,
         lambda r: f"withdrawal {int(r.min_pwchange_to_withdrawal)} min after a password change"),
    Rule("R3_shared_device",
         "Device shared by 3 or more accounts",
         0.6,
         lambda r: r.accounts_on_device >= 3,
         lambda r: f"main device used by {int(r.accounts_on_device)} accounts"),
    Rule("R4_in_and_out",
         "Withdrew 80%+ of deposits while trading less than 1x the deposit",
         0.7,
         lambda r: r.deposit_total > 0 and r.withdraw_to_deposit >= 0.8 and r.turnover_to_deposit < 1,
         lambda r: f"withdrew {r.withdraw_to_deposit:.0%} of deposits, turnover only {r.turnover_to_deposit:.2f}x deposits"),
    Rule("R5_new_withdrawal_method",
         "Withdrawal to a payment method never used for a deposit",
         0.4,
         lambda r: r.new_withdrawal_method == 1,
         lambda r: "withdrawal method differs from all deposit methods"),
    Rule("R6_short_contract_win_rate",
         "Win rate of 70%+ over 30+ short (1-5 tick) contracts",
         0.7,
         lambda r: r.n_short_trades >= 30 and r.short_win_rate >= 0.70,
         lambda r: f"won {r.short_win_rate:.0%} of {int(r.n_short_trades)} short contracts (typical is ~47%)"),
    Rule("R7_mirrored_trades",
         "5+ trades mirrored by one other account (same symbol and stake, opposite side, within 1 minute)",
         0.9,
         lambda r: r.mirrored_trades >= 5,
         lambda r: f"{int(r.mirrored_trades)} trades mirrored by account {r.mirror_partner}"),
    Rule("R8_bonus_withdrawal",
         "Claimed a bonus and withdrew while trading less than 1x the deposit",
         0.5,
         lambda r: r.bonus_total > 0 and r.withdrawal_total > 0 and r.turnover_to_deposit < 1,
         lambda r: f"bonus {r.bonus_total:.0f} claimed, then withdrew {r.withdrawal_total:.0f}"),
]

RULES_BY_ID = {r.id: r for r in RULES}


def apply_rules(features: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Return one row per account: rule_score (max severity hit) and the list of hits with evidence.

    `weights` lets the feedback loop scale down rules that analysts keep marking as false positives.
    """
    weights = weights or {}
    rows = []
    for r in features.itertuples(index=False):
        hits = []
        for rule in RULES:
            if rule.check(r):
                sev = round(rule.severity * weights.get(rule.id, 1.0), 3)
                hits.append({"rule": rule.id, "severity": sev, "evidence": rule.evidence(r)})
        # Combine hits like independent signals: 1 - prod(1 - s). Two medium hits > one medium hit.
        p_clean = 1.0
        for h in hits:
            p_clean *= 1 - h["severity"]
        rows.append({"account_id": r.account_id, "rule_score": round(1 - p_clean, 3), "rule_hits": hits})
    return pd.DataFrame(rows)
