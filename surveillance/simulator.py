"""Synthetic trading-platform activity with labelled abuse patterns.

Real fraud data is private, so we generate realistic activity for ~600 accounts
over 14 days and inject five known abuse typologies. Because we know which
accounts are abusive (`label`), we can measure how well each detection layer
works. The data deliberately contains "innocent but suspicious-looking"
accounts (travellers, families sharing a laptop, lucky traders) so the
detectors produce realistic false positives.

Typologies injected:
  account_takeover   new country + new device login, password change, fast withdrawal to a new method
  multi_accounting   a ring of accounts on one device, each claims a sign-up bonus, barely trades, withdraws
  collusive_trading  two linked accounts take opposite sides of the same trade to move money between them
  latency_arbitrage  abnormally high win rate on very short (1-5 tick) contracts
  money_laundering   large deposit, almost no trading, withdrawal to a different payment method
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

DAYS = 14
MINUTES = DAYS * 24 * 60
SYMBOLS = ["R_10", "R_25", "R_50", "R_75", "R_100", "frxEURUSD", "cryBTCUSD"]
COUNTRIES = ["IN", "AE", "BR", "NG", "ID", "VN", "ZA", "MY", "PK", "KE", "GB", "DE"]
DEPOSIT_METHODS = ["card", "e-wallet", "bank_transfer"]
PAYOUT = 0.95  # a winning contract pays 95% of the stake as profit


@dataclass
class SimConfig:
    n_normal: int = 500
    n_heavy: int = 40          # legitimate high-volume traders
    n_travellers: int = 25     # legitimate users who log in from 2 countries
    n_families: int = 4        # groups of 3 legitimate accounts sharing one device
    n_lucky: int = 6           # legitimate users with a hot streak on short contracts
    n_quitters: int = 20       # legitimate users who deposit, try a few trades, and withdraw
    n_pw_resetters: int = 15   # legitimate users who change password and then withdraw
    n_ato: int = 12
    n_multi_rings: int = 3     # x 5 accounts each
    n_collusion_pairs: int = 4
    n_latency: int = 8
    n_laundering: int = 10
    seed: int = 42


class _Builder:
    def __init__(self, cfg: SimConfig):
        self.rng = np.random.default_rng(cfg.seed)
        self.cfg = cfg
        self.accounts: list[dict] = []
        self.events: list[dict] = []
        self._n = 0

    # ---------- helpers ----------
    def new_account(self, label: str, group: str = "", country: str | None = None,
                    device: str | None = None, signup: int | None = None) -> dict:
        self._n += 1
        acc = {
            "account_id": f"A{self._n:05d}",
            "label": label,
            "group_id": group,
            "country": country or str(self.rng.choice(COUNTRIES)),
            "device": device or f"D{self.rng.integers(10**7, 10**8)}",
            "signup_ts": int(signup if signup is not None else self.rng.integers(0, MINUTES // 3)),
            "deposit_method": str(self.rng.choice(DEPOSIT_METHODS, p=[0.5, 0.35, 0.15])),
        }
        self.accounts.append(acc)
        return acc

    def ev(self, acc: dict, ts: float, etype: str, **kw) -> None:
        e = {"account_id": acc["account_id"], "ts": int(min(max(ts, 0), MINUTES - 1)), "type": etype,
             "country": kw.pop("country", acc["country"]), "device": kw.pop("device", acc["device"])}
        e.update(kw)
        self.events.append(e)

    def logins(self, acc: dict, start: int, end: int, per_day: float, **kw) -> list[int]:
        n = max(1, self.rng.poisson(per_day * max(end - start, 1) / 1440))
        times = sorted(self.rng.integers(start, max(end, start + 1), n).tolist())
        for t in times:
            self.ev(acc, t, "login", **kw)
        return times

    def trades(self, acc: dict, start: int, end: int, n: int, stake_mean: float,
               win_p: float = 0.47, short_share: float = 0.3, symbols=None, **kw) -> float:
        pnl_total = 0.0
        for t in sorted(self.rng.integers(start, max(end, start + 1), n).tolist()):
            short = self.rng.random() < short_share
            duration = int(self.rng.integers(1, 6)) if short else int(self.rng.choice([10, 30, 60, 300, 900]))
            stake = round(float(max(1.0, self.rng.lognormal(np.log(stake_mean), 0.5))), 2)
            win = self.rng.random() < win_p
            pnl = round(stake * PAYOUT if win else -stake, 2)
            pnl_total += pnl
            self.ev(acc, t, "trade", symbol=str(self.rng.choice(symbols or SYMBOLS)),
                    direction=str(self.rng.choice(["CALL", "PUT"])), duration_ticks=duration,
                    amount=stake, pnl=pnl, **kw)
        return pnl_total

    # ---------- account archetypes ----------
    def normal(self, label="normal", heavy=False, traveller=False, device=None, group="", lucky=False,
               quitter=False, pw_reset=False):
        acc = self.new_account(label, group=group, device=device)
        s = acc["signup_ts"]
        self.logins(acc, s, MINUTES, per_day=1.5 if not heavy else 4)
        if quitter:
            dep = float(self.rng.choice([20, 50, 100, 300]))
            self.ev(acc, s + 5, "deposit", amount=dep, method=acc["deposit_method"])
            pnl = self.trades(acc, s + 10, s + 3000, int(self.rng.integers(1, 5)), stake_mean=dep / 20)
            self.ev(acc, s + int(self.rng.integers(3000, 9000)), "withdrawal",
                    amount=round(dep + pnl, 2), method=acc["deposit_method"])
            return
        if pw_reset:
            t = int(self.rng.integers(s + 100, MINUTES - 2000))
            self.ev(acc, t, "password_change")
        if traveller:
            other = str(self.rng.choice([c for c in COUNTRIES if c != acc["country"]]))
            trip = int(self.rng.integers(s, MINUTES - 2000))
            self.logins(acc, trip, trip + 2880, per_day=2, country=other,
                        device=acc["device"] if self.rng.random() < 0.7 else f"D{self.rng.integers(10**7, 10**8)}")
        dep = float(self.rng.choice([20, 50, 100, 200, 500])) * (5 if heavy else 1)
        self.ev(acc, s + 5, "deposit", amount=dep, method=acc["deposit_method"])
        n_trades = int(self.rng.integers(150, 400)) if heavy else int(self.rng.integers(5, 80))
        pnl = self.trades(acc, s + 10, MINUTES, n_trades, stake_mean=dep / 25,
                          win_p=0.74 if lucky else 0.47, short_share=0.6 if lucky else 0.3)
        balance = dep + pnl
        if pw_reset and balance > 10:
            self.ev(acc, t + int(self.rng.integers(30, 1400)), "withdrawal",
                    amount=round(balance * 0.5, 2), method=acc["deposit_method"])
        elif balance > 20 and self.rng.random() < 0.35:
            t = int(self.rng.integers(s + 2000, MINUTES)) if s + 2000 < MINUTES else MINUTES - 1
            self.ev(acc, t, "withdrawal", amount=round(balance * float(self.rng.uniform(0.2, 0.9)), 2),
                    method=acc["deposit_method"])

    def account_takeover(self):
        acc = self.new_account("account_takeover", signup=int(self.rng.integers(0, 3000)))
        s = acc["signup_ts"]
        hijack = int(self.rng.integers(MINUTES * 0.6, MINUTES * 0.95))
        self.logins(acc, s, hijack, per_day=1.5)
        dep = float(self.rng.choice([200, 500, 1000, 2000]))
        self.ev(acc, s + 5, "deposit", amount=dep, method=acc["deposit_method"])
        pnl = self.trades(acc, s + 10, hijack, int(self.rng.integers(10, 60)), stake_mean=dep / 30)
        balance = dep + pnl
        bad_country = str(self.rng.choice([c for c in COUNTRIES if c != acc["country"]]))
        bad_device = f"D{self.rng.integers(10**7, 10**8)}"
        self.ev(acc, hijack, "login", country=bad_country, device=bad_device)
        # Real takeovers vary: some attackers are careful (wait hours, skip the password change,
        # keep the victim's payout method), which makes them harder to catch.
        if self.rng.random() < 0.7:
            self.ev(acc, hijack + self.rng.integers(1, 5), "password_change", country=bad_country, device=bad_device)
        delay = int(self.rng.integers(5, 40)) if self.rng.random() < 0.7 else int(self.rng.integers(90, 600))
        new_method = "crypto" if self.rng.random() < 0.6 else acc["deposit_method"]
        self.ev(acc, hijack + delay, "withdrawal", amount=round(max(balance, 50) * float(self.rng.uniform(0.5, 0.95)), 2),
                method=new_method, country=bad_country, device=bad_device)

    def multi_ring(self, ring: int):
        device = f"D{self.rng.integers(10**7, 10**8)}"
        country = str(self.rng.choice(COUNTRIES))
        start = int(self.rng.integers(0, MINUTES // 2))
        for _ in range(5):
            acc = self.new_account("multi_accounting", group=f"ring{ring}", country=country, device=device,
                                   signup=start + int(self.rng.integers(0, 600)))
            s = acc["signup_ts"]
            self.logins(acc, s, s + 4000, per_day=2)
            self.ev(acc, s + 3, "deposit", amount=10.0, method="e-wallet")
            self.ev(acc, s + 4, "bonus", amount=30.0)
            pnl = self.trades(acc, s + 10, s + 600, int(self.rng.integers(2, 6)), stake_mean=2)
            self.ev(acc, s + int(self.rng.integers(700, 3000)), "withdrawal",
                    amount=round(max(10 + 30 + pnl, 15), 2), method="e-wallet")

    def collusion_pair(self, pair: int):
        country = str(self.rng.choice(COUNTRIES))
        ip_group = f"pair{pair}"
        winner = self.new_account("collusive_trading", group=ip_group, country=country)
        loser = self.new_account("collusive_trading", group=ip_group, country=country)
        for acc in (winner, loser):
            self.logins(acc, acc["signup_ts"], MINUTES, per_day=2)
            self.trades(acc, acc["signup_ts"] + 10, MINUTES, int(self.rng.integers(10, 30)), stake_mean=10)
        dep = float(self.rng.choice([500, 1000, 1500]))
        start = max(winner["signup_ts"], loser["signup_ts"]) + 60
        self.ev(loser, start - 30, "deposit", amount=dep, method=loser["deposit_method"])
        # mirrored trades: same symbol, same stake, opposite direction, seconds apart; loser always loses
        n = int(self.rng.integers(4, 20))
        stake = round(dep / n, 2)
        for t in sorted(self.rng.integers(start, MINUTES - 3000, n).tolist()):
            sym = str(self.rng.choice(SYMBOLS))
            d = str(self.rng.choice(["CALL", "PUT"]))
            other = "PUT" if d == "CALL" else "CALL"
            self.ev(winner, t, "trade", symbol=sym, direction=d, duration_ticks=5, amount=stake,
                    pnl=round(stake * PAYOUT, 2))
            self.ev(loser, t + int(self.rng.integers(0, 3)), "trade", symbol=sym, direction=other,
                    duration_ticks=5, amount=stake, pnl=-stake)
        self.ev(winner, MINUTES - int(self.rng.integers(100, 2000)), "withdrawal",
                amount=round(dep * 0.85, 2), method=winner["deposit_method"])

    def latency_arb(self):
        acc = self.new_account("latency_arbitrage")
        s = acc["signup_ts"]
        self.logins(acc, s, MINUTES, per_day=3)
        dep = float(self.rng.choice([100, 200, 500]))
        self.ev(acc, s + 5, "deposit", amount=dep, method=acc["deposit_method"])
        pnl = self.trades(acc, s + 10, MINUTES, int(self.rng.integers(60, 200)), stake_mean=dep / 15,
                          win_p=float(self.rng.uniform(0.62, 0.85)), short_share=float(self.rng.uniform(0.6, 0.95)), symbols=["R_100", "R_75", "frxEURUSD"])
        self.ev(acc, MINUTES - int(self.rng.integers(10, 1500)), "withdrawal",
                amount=round(max(dep + pnl, 50) * 0.9, 2), method=acc["deposit_method"])

    def laundering(self):
        acc = self.new_account("money_laundering")
        s = acc["signup_ts"]
        self.logins(acc, s, s + 4000, per_day=1)
        dep = float(self.rng.choice([3000, 5000, 8000, 12000]))
        method_in = acc["deposit_method"]
        self.ev(acc, s + 5, "deposit", amount=dep, method=method_in)
        # some launderers trade a little to look normal ("light layering")
        n_tr, stake = (int(self.rng.integers(1, 4)), 5) if self.rng.random() < 0.6 else (int(self.rng.integers(20, 60)), dep / 30)
        pnl = self.trades(acc, s + 20, s + 2000, n_tr, stake_mean=stake, win_p=0.5)
        out = "crypto" if self.rng.random() < 0.7 else method_in
        self.ev(acc, s + int(self.rng.integers(800, 3000)), "withdrawal", amount=round((dep + pnl) * 0.97, 2),
                method=out)


def generate(cfg: SimConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = cfg or SimConfig()
    b = _Builder(cfg)
    for _ in range(cfg.n_normal):
        b.normal()
    for _ in range(cfg.n_heavy):
        b.normal(heavy=True)
    for _ in range(cfg.n_travellers):
        b.normal(traveller=True)
    for f in range(cfg.n_families):
        dev = f"D{b.rng.integers(10**7, 10**8)}"
        for _ in range(3):
            b.normal(device=dev, group=f"family{f}")
    for _ in range(cfg.n_lucky):
        b.normal(lucky=True)
    for _ in range(cfg.n_quitters):
        b.normal(quitter=True)
    for _ in range(cfg.n_pw_resetters):
        b.normal(pw_reset=True)
    for _ in range(cfg.n_ato):
        b.account_takeover()
    for r in range(cfg.n_multi_rings):
        b.multi_ring(r)
    for p in range(cfg.n_collusion_pairs):
        b.collusion_pair(p)
    for _ in range(cfg.n_latency):
        b.latency_arb()
    for _ in range(cfg.n_laundering):
        b.laundering()

    accounts = pd.DataFrame(b.accounts)
    accounts["is_abuse"] = ~accounts["label"].isin(["normal"])
    events = pd.DataFrame(b.events).sort_values(["ts", "account_id"]).reset_index(drop=True)
    for col in ("symbol", "direction", "method"):
        events[col] = events[col].fillna("") if col in events else ""
    for col in ("amount", "pnl", "duration_ticks"):
        events[col] = events[col].fillna(0.0) if col in events else 0.0
    return accounts, events
