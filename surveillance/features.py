"""Turn the raw event stream into one row of behaviour features per account.

Every feature is something an analyst would look at by hand, so both the rules
and the ML model work on numbers a human can check.
"""
import numpy as np
import pandas as pd

SHORT_CONTRACT_TICKS = 5      # contracts of 1-5 ticks count as "short"
MIRROR_WINDOW_MIN = 1         # opposite trades within 1 minute count as mirrored


def mirrored_trades(events: pd.DataFrame) -> pd.DataFrame:
    """Pairs of trades by different accounts: same symbol and stake, opposite direction, ~same time."""
    t = events[events["type"] == "trade"][["account_id", "ts", "symbol", "direction", "amount"]]
    m = t.merge(t, on=["symbol", "amount"], suffixes=("", "_other"))
    m = m[(m["account_id"] != m["account_id_other"])
          & (m["direction"] != m["direction_other"])
          & ((m["ts"] - m["ts_other"]).abs() <= MIRROR_WINDOW_MIN)]
    return m[["account_id", "account_id_other", "ts", "symbol", "amount"]]


def build_features(accounts: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    ev = events
    g = ev.groupby("account_id")
    f = pd.DataFrame(index=accounts["account_id"])

    logins = ev[ev["type"] == "login"]
    f["n_logins"] = logins.groupby("account_id").size()
    f["n_countries"] = logins.groupby("account_id")["country"].nunique()
    f["n_devices"] = logins.groupby("account_id")["device"].nunique()

    # how many accounts share this account's most-used device
    dev_accounts = logins.groupby("device")["account_id"].nunique()
    main_device = logins.groupby("account_id")["device"].agg(lambda s: s.value_counts().index[0])
    f["accounts_on_device"] = main_device.map(dev_accounts)

    dep = ev[ev["type"] == "deposit"]
    wd = ev[ev["type"] == "withdrawal"]
    trades = ev[ev["type"] == "trade"]
    f["deposit_total"] = dep.groupby("account_id")["amount"].sum()
    f["withdrawal_total"] = wd.groupby("account_id")["amount"].sum()
    f["bonus_total"] = ev[ev["type"] == "bonus"].groupby("account_id")["amount"].sum()
    f["n_trades"] = trades.groupby("account_id").size()
    f["turnover"] = trades.groupby("account_id")["amount"].sum()
    f["net_pnl"] = trades.groupby("account_id")["pnl"].sum()

    short = trades[trades["duration_ticks"] <= SHORT_CONTRACT_TICKS]
    f["n_short_trades"] = short.groupby("account_id").size()
    f["short_win_rate"] = short.assign(win=short["pnl"] > 0).groupby("account_id")["win"].mean()
    f["win_rate"] = trades.assign(win=trades["pnl"] > 0).groupby("account_id")["win"].mean()

    f = f.fillna(0)
    f["withdraw_to_deposit"] = f["withdrawal_total"] / f["deposit_total"].replace(0, np.nan)
    f["turnover_to_deposit"] = f["turnover"] / f["deposit_total"].replace(0, np.nan)

    # withdrawal to a method never used for deposits
    dep_methods = dep.groupby("account_id")["method"].agg(set)
    wd_methods = wd.groupby("account_id")["method"].agg(set)
    f["new_withdrawal_method"] = [
        int(bool(wd_methods.get(a, set()) - dep_methods.get(a, set()))) for a in f.index
    ]

    # minutes from first-ever (country, device) login to the next withdrawal
    f["min_new_device_to_withdrawal"] = _new_device_to_withdrawal(ev).reindex(f.index)
    # minutes from a password change to the next withdrawal
    f["min_pwchange_to_withdrawal"] = _gap_to_next(ev, "password_change", "withdrawal").reindex(f.index)
    # minutes from deposit to first withdrawal (fast in-and-out)
    f["min_deposit_to_withdrawal"] = _gap_to_next(ev, "deposit", "withdrawal").reindex(f.index)

    # Count mirrored trades with the SAME partner account. Counting across all partners
    # flagged busy traders whose common 1.00 stakes randomly lined up with strangers.
    mt = mirrored_trades(ev)
    pair_counts = mt.groupby(["account_id", "account_id_other"]).size().reset_index(name="n")
    top_pair = pair_counts.sort_values("n", ascending=False).drop_duplicates("account_id").set_index("account_id")
    f["mirrored_trades"] = top_pair["n"].reindex(f.index).fillna(0)
    f["mirror_partner"] = top_pair["account_id_other"].reindex(f.index).fillna("")

    f["withdraw_to_deposit"] = f["withdraw_to_deposit"].fillna(0)
    f["turnover_to_deposit"] = f["turnover_to_deposit"].fillna(0)
    return f.reset_index().rename(columns={"index": "account_id"})


def _gap_to_next(ev: pd.DataFrame, first: str, then: str) -> pd.Series:
    a = ev[ev["type"] == first][["account_id", "ts"]]
    b = ev[ev["type"] == then][["account_id", "ts"]]
    m = a.merge(b, on="account_id", suffixes=("_a", "_b"))
    m = m[m["ts_b"] >= m["ts_a"]]
    return (m["ts_b"] - m["ts_a"]).groupby(m["account_id"]).min()


def _new_device_to_withdrawal(ev: pd.DataFrame) -> pd.Series:
    logins = ev[ev["type"] == "login"].sort_values("ts")
    first_seen = logins.groupby("account_id").head(1)[["account_id", "country", "device"]]
    # logins from a country+device combination different from the account's first one
    lg = logins.merge(first_seen, on="account_id", suffixes=("", "_home"))
    new = lg[(lg["country"] != lg["country_home"]) & (lg["device"] != lg["device_home"])]
    new = new.assign(type="new_login")[["account_id", "ts", "type"]]
    wd = ev[ev["type"] == "withdrawal"][["account_id", "ts", "type"]]
    return _gap_to_next(pd.concat([new, wd]), "new_login", "withdrawal")


# columns used by the ML model (numeric, no ids)
MODEL_FEATURES = [
    "n_logins", "n_countries", "n_devices", "accounts_on_device", "deposit_total", "withdrawal_total",
    "bonus_total", "n_trades", "turnover", "net_pnl", "n_short_trades", "short_win_rate", "win_rate",
    "withdraw_to_deposit", "turnover_to_deposit", "new_withdrawal_method", "mirrored_trades",
]
