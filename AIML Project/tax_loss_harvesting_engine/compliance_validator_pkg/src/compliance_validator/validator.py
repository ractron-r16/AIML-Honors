"""Vectorised order-compliance checks (pandas only, safe to run inside Spark workers)."""
import pandas as pd

REQUIRED = ["account_id", "ticker", "action", "shares", "harvested_loss"]
COLUMNS = ["account_id", "ticker", "rule", "detail"]


class ComplianceViolationError(Exception):
    """Raised by assert_compliant() when any order breaks a compliance rule."""


def _v(rows: pd.DataFrame, rule: str, detail: str) -> pd.DataFrame:
    return pd.DataFrame({"account_id": rows["account_id"].to_numpy(), "ticker": rows["ticker"].to_numpy(),
                         "rule": rule, "detail": detail})


def validate_orders(orders: pd.DataFrame, as_of: str = "2026-12-02", wash_days: int = 30) -> pd.DataFrame:
    """Return a DataFrame of violations (empty if compliant)."""
    missing = [c for c in REQUIRED if c not in orders.columns]
    if missing:
        raise ValueError(f"orders missing required columns: {missing}")
    if orders.empty:
        return pd.DataFrame(columns=COLUMNS)
    o = orders
    ref = pd.Timestamp(as_of)
    last = pd.to_datetime(o["last_sale_date"], errors="coerce") if "last_sale_date" in o else pd.Series(pd.NaT, index=o.index)
    harvest = (o["action"] == "SELL") & (o["harvested_loss"] > 0)

    wash = o[harvest & last.notna() & ((ref - last).dt.days.abs() <= wash_days)]
    harvested = o.loc[harvest, ["account_id", "ticker"]].drop_duplicates()
    repurchase = o[o["action"] == "BUY"].merge(harvested, on=["account_id", "ticker"], how="inner")
    bad_shares = o[o["action"].isin(["BUY", "SELL"]) & ~(o["shares"] > 0)]
    bad_loss = o[(o["action"] != "SELL") & (o["harvested_loss"] > 0)]

    parts = [_v(wash, "WASH_SALE_WINDOW", f"loss harvested within {wash_days} days of a prior sale"),
             _v(repurchase, "REPURCHASE_IN_WINDOW", "bought back a security whose loss was harvested"),
             _v(bad_shares, "NON_POSITIVE_SHARES", "BUY/SELL order with shares <= 0"),
             _v(bad_loss, "LOSS_ON_NON_SELL", "harvested loss claimed on a non-SELL order")]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def assert_compliant(orders: pd.DataFrame, as_of: str = "2026-12-02", wash_days: int = 30) -> None:
    v = validate_orders(orders, as_of, wash_days)
    if len(v):
        raise ComplianceViolationError(f"{len(v)} compliance violation(s); first: {v.iloc[0].to_dict()}")
