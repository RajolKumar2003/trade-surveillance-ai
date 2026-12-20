import pandas as pd

from surveillance.features import build_features, mirrored_trades
from surveillance.pipeline import DetectorSettings, detect, learn_from_feedback, simulate_analyst
from surveillance.rules import apply_rules


def test_simulator_is_reproducible(small_world):
    from surveillance.simulator import SimConfig, generate
    a1, e1 = generate(SimConfig(seed=11))
    a2, e2 = generate(SimConfig(seed=11))
    pd.testing.assert_frame_equal(e1, e2)
    assert a1["is_abuse"].sum() == a2["is_abuse"].sum() > 0


def test_features_one_row_per_account(small_world):
    acc, ev = small_world
    f = build_features(acc, ev)
    assert len(f) == len(acc) and f["account_id"].is_unique


def test_mirrored_trades_detects_opposite_same_stake():
    ev = pd.DataFrame([
        {"account_id": "A", "ts": 100, "type": "trade", "symbol": "R_100", "direction": "CALL", "amount": 50.0},
        {"account_id": "B", "ts": 101, "type": "trade", "symbol": "R_100", "direction": "PUT", "amount": 50.0},
        {"account_id": "C", "ts": 100, "type": "trade", "symbol": "R_100", "direction": "PUT", "amount": 49.0},
        {"account_id": "D", "ts": 300, "type": "trade", "symbol": "R_100", "direction": "PUT", "amount": 50.0},
    ])
    m = mirrored_trades(ev)
    assert set(map(tuple, m[["account_id", "account_id_other"]].values)) == {("A", "B"), ("B", "A")}


def test_rules_fire_on_their_typology(small_world):
    acc, ev = small_world
    f = build_features(acc, ev)
    hits = apply_rules(f).merge(acc[["account_id", "label"]], on="account_id")
    fired = lambda label, rule: hits[hits.label == label]["rule_hits"].apply(lambda hs: any(h["rule"] == rule for h in hs)).mean()
    assert fired("collusive_trading", "R7_mirrored_trades") >= 0.5  # careful pairs (few, slower trades) evade by design
    assert fired("multi_accounting", "R3_shared_device") == 1.0
    assert fired("normal", "R7_mirrored_trades") < 0.02


def test_abusers_score_higher_than_normal(small_world):
    acc, ev = small_world
    d = detect(acc, ev).merge(acc[["account_id", "is_abuse"]], on="account_id")
    assert d[d.is_abuse]["risk"].mean() > 3 * d[~d.is_abuse]["risk"].mean()


def test_feedback_lowers_weight_of_noisy_rule(small_world):
    acc, ev = small_world
    scored = detect(acc, ev)
    # analyst dismisses every alert where R4 fired on a normal account
    fb = simulate_analyst(scored, acc, k_top=60, k_sample=40)
    new, report = learn_from_feedback(scored, fb, DetectorSettings())
    for rule, info in report["rules"].items():
        assert 0.3 <= info["new_weight"] <= 1.0
    assert new.threshold == DetectorSettings().threshold
