"""Realistic synthetic data generators (the 5-lot sample is too small for Units II-V)."""
import numpy as np
import pandas as pd

import config as cfg


def make_lots_for_accounts(account_ids, lots_per_account=4, seed=42, as_of=cfg.AS_OF_DATE, label_ids=True):
    """Vectorised tax-lot generator. Deterministic for a given (seed, first account id)."""
    ids = np.asarray(account_ids, dtype=np.int64)
    n = len(ids) * lots_per_account
    rng = np.random.default_rng([seed, int(ids[0]) if len(ids) else 0])
    classes = list(cfg.CLASS_TICKERS)
    tick_tbl = np.array([cfg.CLASS_TICKERS[c] for c in classes], dtype=object)
    ref = np.array([cfg.CLASS_REF_PRICE[c] for c in classes])
    ci = rng.integers(0, len(classes), n)
    ti = rng.integers(0, 2, n)
    price = ref[ci] * (1 + rng.normal(0, 0.01, n))
    as_of_ts = pd.Timestamp(as_of)
    recent = rng.random(n) < 0.15
    sale = pd.Series(as_of_ts - pd.to_timedelta(rng.integers(1, 45, n), unit="D")).where(recent)
    acc = np.repeat(ids, lots_per_account)
    df = pd.DataFrame({
        "account_id": acc,
        "ticker": tick_tbl[ci, ti],
        "asset_class": np.array(classes, dtype=object)[ci],
        "quantity": rng.integers(10, 400, n).astype(float),
        "cost_basis": price * rng.lognormal(0.03, 0.15, n),
        "current_price": price,
        "liquidity_score": np.clip(rng.beta(8, 1.2, n), 0.3, 1.0),
        "purchase_date": as_of_ts - pd.to_timedelta(rng.integers(20, 700, n), unit="D"),
        "last_sale_date": sale,
    })
    if label_ids:
        df["lot_id"] = ["LOT-%06d-%d" % (a, k) for a in ids for k in range(lots_per_account)]
        df["account_id"] = ["ACC-%06d" % a for a in acc]
        cols = ["lot_id", "account_id", "ticker", "asset_class", "quantity", "cost_basis",
                "current_price", "liquidity_score", "purchase_date", "last_sale_date"]
        df = df[cols]
    return df


def make_returns(tickers, n_days=252, seed=7):
    """Daily returns per ticker: market + class factor + idiosyncratic noise.
    Twin ETFs in one class end up ~0.95+ correlated; different classes much less."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.008, n_days)
    beta = {"US_EQUITY": 1.0, "INTL_EQUITY": 0.9, "FIXED_INCOME": 0.1, "DIVIDEND_EQUITY": 0.8}
    cls_of = {t: c for c, ts in cfg.CLASS_TICKERS.items() for t in ts}
    factor = {c: rng.normal(0, 0.006, n_days) for c in cfg.CLASS_TICKERS}
    out = {}
    for t in dict.fromkeys(tickers):
        c = cls_of[t]
        out[t] = beta[c] * market + factor[c] + rng.normal(0, 0.0015, n_days)
    return out
