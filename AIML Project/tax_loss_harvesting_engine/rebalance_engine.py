"""Vectorised rebalancing core (Unit I). Pure pandas/numpy so Spark workers can import it cheaply."""
from functools import lru_cache

import numpy as np
import pandas as pd

import config as cfg

ORDER_COLS = ["account_id", "ticker", "asset_class", "action", "shares", "trade_value",
              "harvested_loss", "wash_sale_flagged", "last_sale_date", "reason"]


@lru_cache(maxsize=2)
def load_benchmark(path=str(cfg.WEIGHTS_CSV)):
    return pd.read_csv(path)


@lru_cache(maxsize=2)
def load_dividends(path=str(cfg.DIVIDEND_CSV)):
    return pd.read_csv(path, parse_dates=["ex_dividend_date"])


def attach_dividends(df, dividends, as_of=cfg.AS_OF_DATE, lookahead=cfg.DIV_LOOKAHEAD_DAYS):
    """Join the dividend schedule (next ex-date per ticker) and compute dividend forfeited if sold now."""
    as_of_ts = pd.Timestamp(as_of)
    nxt = (dividends[dividends["ex_dividend_date"] >= as_of_ts]
           .sort_values("ex_dividend_date").drop_duplicates("ticker"))
    out = df.drop(columns=[c for c in ("ex_dividend_date", "dividend_per_share") if c in df], errors="ignore")
    out = out.merge(nxt[["ticker", "ex_dividend_date", "dividend_per_share"]], on="ticker", how="left", validate="m:1")
    days = (pd.to_datetime(out["ex_dividend_date"]) - as_of_ts).dt.days
    out["days_to_ex_dividend"] = days
    out["dividend_at_risk"] = np.where(days.between(0, lookahead), out["dividend_per_share"] * out["quantity"], 0.0)
    return out


def evaluate_lots(df, as_of=cfg.AS_OF_DATE, wash_days=cfg.WASH_DAYS, tax_rate=cfg.TAX_RATE):
    """Vectorised wash-sale check + harvest decision. A loss is harvested only if it is outside the
    wash-sale window AND tax saved exceeds the dividend forfeited by selling before the ex-date."""
    out = df.copy()
    as_of_ts = pd.Timestamp(as_of)
    last = pd.to_datetime(out["last_sale_date"], errors="coerce")
    out["wash_sale_risk"] = (last.notna() & ((as_of_ts - last).dt.days.abs() <= wash_days)).to_numpy()
    out["market_value"] = out["quantity"] * out["current_price"]
    out["unrealized_pnl"] = out["market_value"] - out["quantity"] * out["cost_basis"]
    out["unrealized_loss"] = np.minimum(out["unrealized_pnl"], 0.0)
    if "dividend_at_risk" not in out:
        out["dividend_at_risk"] = 0.0
    out["harvest_net_benefit"] = -out["unrealized_loss"] * tax_rate - out["dividend_at_risk"]
    ok = (~out["wash_sale_risk"]) & (out["unrealized_loss"] < 0) & (out["harvest_net_benefit"] > 0)
    out["harvestable_loss"] = np.where(ok, -out["unrealized_loss"], 0.0)
    out["tax_saving"] = out["harvestable_loss"] * tax_rate
    return out


def generate_orders(lots, weights=None, min_trade=cfg.MIN_TRADE_VALUE):
    """Create harvest SELLs, replacement BUYs and drift-correcting rebalance trades per account.

    1. SELL every harvestable lot.  2. Per account/asset class compute target value (target weight x
    account value) minus what is still held.  3. BUY the shortfall, using the *other* ticker of the class
    if that class was harvested (avoids repurchasing a substantially identical security -> wash sale).
    4. Scale buys to available cash. 5. SELL overweight classes (gain/neutral lots first; wash-blocked lots are never sold).  Wash-blocked loss lots become HOLD records."""
    if weights is None:
        w = load_benchmark()
        weights = dict(zip(w["asset_class"], w["target_weight"]))
    d = lots.copy()
    harvested = (d["harvestable_loss"] > 0).to_numpy()
    prim = d["asset_class"].map(cfg.PRIMARY_TICKER)
    d["mv_kept"] = np.where(harvested, 0.0, d["market_value"])
    d["has_loss"] = (d["unrealized_loss"] < 0).astype(int)
    d["h0"] = harvested & (d["ticker"] == prim).to_numpy()
    d["h1"] = harvested & (d["ticker"] != prim).to_numpy()

    h = d[harvested]
    harvest = pd.DataFrame({
        "account_id": h["account_id"], "ticker": h["ticker"], "asset_class": h["asset_class"],
        "action": "SELL", "shares": h["quantity"], "trade_value": h["market_value"],
        "harvested_loss": h["harvestable_loss"], "wash_sale_flagged": 0,
        "last_sale_date": h["last_sale_date"], "reason": "TAX_LOSS_HARVEST"})
    b = d[(d["unrealized_loss"] < 0) & d["wash_sale_risk"]]
    blocked = pd.DataFrame({
        "account_id": b["account_id"], "ticker": b["ticker"], "asset_class": b["asset_class"],
        "action": "HOLD", "shares": 0.0, "trade_value": 0.0, "harvested_loss": 0.0,
        "wash_sale_flagged": 1, "last_sale_date": b["last_sale_date"], "reason": "WASH_SALE_BLOCKED"})

    totals = d.groupby("account_id", sort=False, as_index=False).agg(total=("market_value", "sum"))
    cur = d.groupby(["account_id", "asset_class"], sort=False, as_index=False).agg(
        current=("mv_kept", "sum"), h0=("h0", "max"), h1=("h1", "max"), px=("current_price", "mean"))
    kept = (d[(d["mv_kept"] > 0) & ~d["wash_sale_risk"]].sort_values(["has_loss", "mv_kept"], ascending=[True, False])
            .drop_duplicates(["account_id", "asset_class"])[["account_id", "asset_class", "ticker"]]
            .rename(columns={"ticker": "top_ticker"}))
    tw = pd.DataFrame({"asset_class": list(weights), "target_weight": list(weights.values())})
    g = (totals.merge(tw, how="cross").merge(cur, on=["account_id", "asset_class"], how="left")
         .merge(kept, on=["account_id", "asset_class"], how="left"))
    g["current"] = g["current"].fillna(0.0)
    g["h0"] = g["h0"].eq(True)
    g["h1"] = g["h1"].eq(True)
    g["px"] = g["px"].fillna(g["asset_class"].map(cfg.CLASS_REF_PRICE))
    g["trade"] = g["target_weight"] * g["total"] - g["current"]
    gp, gs = g["asset_class"].map(cfg.PRIMARY_TICKER), g["asset_class"].map(cfg.SECONDARY_TICKER)
    none = np.full(len(g), None, dtype=object)
    buy_t = np.select([(g["h0"] & g["h1"]).to_numpy(), g["h0"].to_numpy(), g["h1"].to_numpy()],
                      [none, gs.to_numpy(object), gp.to_numpy(object)],
                      default=g["top_ticker"].fillna(gp).to_numpy(object))
    g["buy_ticker"] = buy_t

    buys = g[(g["trade"] >= min_trade) & g["buy_ticker"].notna()]
    stuck = g[(g["trade"] >= min_trade) & g["buy_ticker"].isna()]
    sells = g[(g["trade"] <= -min_trade) & g["top_ticker"].notna()]
    # Cash discipline: buys are funded only by executed sells (harvests + overweight trims). If wash-locked lots
    # prevent a trim, scale the buys down pro-rata so the account never spends cash it does not have.
    proceeds = d.assign(_h=np.where(harvested, d["market_value"], 0.0)).groupby("account_id")["_h"].sum()
    trimmed = (-sells["trade"]).groupby(sells["account_id"]).sum()
    wanted = buys["trade"].groupby(buys["account_id"]).sum()
    cash = proceeds.add(trimmed, fill_value=0.0)
    factor = (cash.reindex(wanted.index).fillna(0.0) / wanted).clip(upper=1.0)
    scale = buys["account_id"].map(factor).to_numpy()
    buys = buys.assign(trade=buys["trade"].to_numpy() * scale)
    buys = buys[buys["trade"] >= min_trade]
    buy_o = pd.DataFrame({
        "account_id": buys["account_id"], "ticker": buys["buy_ticker"], "asset_class": buys["asset_class"],
        "action": "BUY", "shares": buys["trade"] / buys["px"], "trade_value": buys["trade"],
        "harvested_loss": 0.0, "wash_sale_flagged": 0, "last_sale_date": pd.NaT, "reason": "REBALANCE_TO_TARGET"})
    stuck_o = pd.DataFrame({
        "account_id": stuck["account_id"], "ticker": stuck["asset_class"].map(cfg.PRIMARY_TICKER),
        "asset_class": stuck["asset_class"], "action": "HOLD", "shares": 0.0, "trade_value": 0.0,
        "harvested_loss": 0.0, "wash_sale_flagged": 1, "last_sale_date": pd.NaT,
        "reason": "NO_REPLACEMENT_IN_WASH_WINDOW"})
    sell_o = pd.DataFrame({
        "account_id": sells["account_id"], "ticker": sells["top_ticker"], "asset_class": sells["asset_class"],
        "action": "SELL", "shares": -sells["trade"] / sells["px"], "trade_value": -sells["trade"],
        "harvested_loss": 0.0, "wash_sale_flagged": 0, "last_sale_date": pd.NaT, "reason": "REBALANCE_OVERWEIGHT"})
    parts = [p for p in (harvest, blocked, buy_o, stuck_o, sell_o) if len(p)]
    if not parts:
        return pd.DataFrame(columns=ORDER_COLS)
    orders = pd.concat(parts, ignore_index=True)[ORDER_COLS]
    orders["last_sale_date"] = pd.to_datetime(orders["last_sale_date"])
    return orders.sort_values(["account_id", "action", "ticker"], kind="stable").reset_index(drop=True)
