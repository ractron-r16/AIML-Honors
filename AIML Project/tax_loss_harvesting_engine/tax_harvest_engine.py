"""Unit I - OOP, File I/O, Exceptions & Pandas.

Preserved from the original project: WashSaleViolationError, immutable TaxLot, audit_step decorator,
BaseTaxEngine ABC, TaxLossHarvestEngine (SQLite init, load_and_join, check_wash_sale, evaluate).
Added: input validation, dividend-schedule join, rebalancing/order generation, SQLite persistence."""
from abc import ABC, abstractmethod
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
import sqlite3
import time
import warnings

import numpy as np
import pandas as pd

import config as cfg
from rebalance_engine import attach_dividends, evaluate_lots, generate_orders


class WashSaleViolationError(Exception):
    """Raised when a harvested loss violates the 30-day wash-sale window."""


class DataValidationError(ValueError):
    """Raised when an input file is missing columns, empty, or contains invalid records."""


@dataclass(frozen=True)
class TaxLot:
    lot_id: str
    account_id: str
    ticker: str
    asset_class: str
    quantity: float
    cost_basis: float
    current_price: float
    liquidity_score: float
    purchase_date: str
    last_sale_date: str = ""

    def __post_init__(self):
        if self.quantity <= 0 or self.cost_basis <= 0 or self.current_price <= 0:
            raise DataValidationError(f"{self.lot_id}: quantity, cost_basis and price must be positive")
        if not 0 < self.liquidity_score <= 1:
            raise DataValidationError(f"{self.lot_id}: liquidity_score must be in (0, 1]")

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def unrealized_pnl(self) -> float:
        return (self.current_price - self.cost_basis) * self.quantity

    @classmethod
    def from_row(cls, row) -> "TaxLot":
        def iso(v):
            return "" if pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m-%d")
        return cls(str(row["lot_id"]), str(row["account_id"]), str(row["ticker"]), str(row["asset_class"]),
                   float(row["quantity"]), float(row["cost_basis"]), float(row["current_price"]),
                   float(row["liquidity_score"]), iso(row["purchase_date"]), iso(row["last_sale_date"]))


def audit_step(label: str):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            print(f"[{label}] completed in {time.perf_counter() - start:.4f}s")
            return result
        return wrapper
    return decorator


HOLDING_COLS = ["lot_id", "account_id", "ticker", "asset_class", "quantity", "cost_basis",
                "current_price", "liquidity_score", "purchase_date", "last_sale_date"]
NUMERIC_COLS = ["quantity", "cost_basis", "current_price", "liquidity_score"]


def _read_csv(path, what):
    try:
        return pd.read_csv(path)
    except FileNotFoundError as exc:
        raise DataValidationError(f"{what} file not found: {path}") from exc
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"{what} file is empty: {path}") from exc


def validate_weights(weights: pd.DataFrame) -> pd.DataFrame:
    need = {"asset_class", "target_weight", "dividend_yield"}
    if need - set(weights.columns):
        raise DataValidationError(f"benchmark weights missing columns: {sorted(need - set(weights.columns))}")
    if weights["target_weight"].isna().any() or (weights["target_weight"] < 0).any():
        raise DataValidationError("target_weight must be non-negative and non-null")
    if abs(weights["target_weight"].sum() - 1.0) > 1e-6:
        raise DataValidationError(f"target weights must sum to 1, got {weights['target_weight'].sum():.4f}")
    if weights["asset_class"].duplicated().any():
        raise DataValidationError("duplicate asset_class in benchmark weights")
    return weights


def validate_holdings(df: pd.DataFrame, valid_classes, on_error: str = "raise") -> pd.DataFrame:
    """Check columns / types / ranges. on_error='raise' fails fast; 'drop' quarantines bad rows with a warning."""
    missing = [c for c in HOLDING_COLS if c not in df.columns]
    if missing:
        raise DataValidationError(f"holdings missing columns: {missing}")
    if df.empty:
        raise DataValidationError("holdings file has no rows")
    d = df.copy()
    for c in NUMERIC_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    raw_sale = d["last_sale_date"]
    d["purchase_date"] = pd.to_datetime(d["purchase_date"], errors="coerce")
    d["last_sale_date"] = pd.to_datetime(raw_sale, errors="coerce")
    bad = (d[NUMERIC_COLS].isna().any(axis=1) | (d["quantity"] <= 0) | (d["cost_basis"] <= 0)
           | (d["current_price"] <= 0) | ~d["liquidity_score"].between(0, 1, inclusive="right")
           | d["purchase_date"].isna() | (raw_sale.notna() & d["last_sale_date"].isna())
           | ~d["asset_class"].isin(set(valid_classes)) | d["lot_id"].duplicated(keep="first")
           | d["lot_id"].isna())
    if bad.any():
        ids = d.loc[bad, "lot_id"].astype(str).tolist()
        if on_error == "raise":
            raise DataValidationError(f"{len(ids)} invalid holding record(s): {ids[:10]}")
        warnings.warn(f"Dropping {len(ids)} invalid holding record(s): {ids[:10]}")
        d = d[~bad]
    return d.reset_index(drop=True)


class BaseTaxEngine(ABC):
    @abstractmethod
    def evaluate(self, lots_df: pd.DataFrame) -> pd.DataFrame:
        pass


class TaxLossHarvestEngine(BaseTaxEngine):
    def __init__(self, db_path=str(cfg.OUT_DIR / "tax_engine.db"), schema_path=str(cfg.SCHEMA_PATH),
                 wash_days: int = cfg.WASH_DAYS, as_of: str = cfg.AS_OF_DATE):
        self.db_path, self.schema_path = str(db_path), str(schema_path)
        self.wash_days, self.as_of = wash_days, as_of
        self.weights = None
        self._init_db()

    # ---------- SQLite ----------
    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        try:
            script = Path(self.schema_path).read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise DataValidationError(f"schema file not found: {self.schema_path}") from exc
        with closing(self._connect()) as conn, conn:
            conn.executescript(script)

    @staticmethod
    def _iso(v):
        return None if pd.isna(v) else pd.Timestamp(v).strftime("%Y-%m-%d")

    def persist_lots(self, lots_df: pd.DataFrame) -> int:
        rows = [(l.lot_id, l.account_id, l.ticker, l.asset_class, l.quantity, l.cost_basis, l.current_price,
                 l.liquidity_score, l.purchase_date, l.last_sale_date or None)
                for l in (TaxLot.from_row(r) for _, r in lots_df.iterrows())]
        with closing(self._connect()) as conn, conn:
            conn.executemany("INSERT OR REPLACE INTO tax_lots VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def persist_orders(self, orders: pd.DataFrame) -> int:
        cols = ["account_id", "ticker", "asset_class", "action", "shares", "trade_value",
                "harvested_loss", "wash_sale_flagged", "reason"]
        rows = [tuple(r) for r in orders[cols].astype(object).where(orders[cols].notna(), None).itertuples(index=False)]
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM rebalance_orders")
            conn.executemany(f"INSERT INTO rebalance_orders ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", rows)
        return len(rows)

    def fetch_orders(self, account_id: str = None) -> pd.DataFrame:
        q, p = "SELECT * FROM rebalance_orders", ()
        if account_id:
            q, p = q + " WHERE account_id = ?", (account_id,)
        with closing(self._connect()) as conn:
            return pd.read_sql_query(q, conn, params=p)

    def fetch_lots(self) -> pd.DataFrame:
        with closing(self._connect()) as conn:
            return pd.read_sql_query("SELECT * FROM tax_lots", conn)

    # ---------- Pandas pipeline ----------
    def load_and_join(self, holdings_csv, weights_csv, dividends_csv=None, on_error: str = "raise") -> pd.DataFrame:
        """Join client holdings + benchmark weights + dividend schedule with a Pandas method chain."""
        weights = validate_weights(_read_csv(weights_csv, "benchmark weights"))
        self.weights = dict(zip(weights["asset_class"], weights["target_weight"]))
        dividends = (pd.read_csv(dividends_csv, parse_dates=["ex_dividend_date"]) if dividends_csv
                     else pd.DataFrame({"ticker": [], "ex_dividend_date": pd.to_datetime([]), "dividend_per_share": []}))
        return (
            _read_csv(holdings_csv, "holdings")
            .pipe(validate_holdings, valid_classes=weights["asset_class"], on_error=on_error)
            .merge(weights, on="asset_class", how="left", validate="m:1")
            .pipe(attach_dividends, dividends=dividends, as_of=self.as_of)
            .assign(
                market_value=lambda d: d["quantity"] * d["current_price"],
                cost_total=lambda d: d["quantity"] * d["cost_basis"],
                unrealized_loss=lambda d: np.minimum(0.0, (d["current_price"] - d["cost_basis"]) * d["quantity"]),
                expected_dividend=lambda d: d["quantity"] * d["current_price"] * d["dividend_yield"],
            )
            .sort_values(["account_id", "lot_id"])
            .reset_index(drop=True)
        )

    def check_wash_sale(self, last_sale_str, ref_date_str: str = None, strict: bool = False) -> bool:
        if last_sale_str is None or pd.isna(last_sale_str) or str(last_sale_str).strip() == "":
            return False
        ref_date_str = ref_date_str or self.as_of
        last_sale = datetime.strptime(str(last_sale_str).strip()[:10], "%Y-%m-%d")
        in_window = abs((datetime.strptime(ref_date_str, "%Y-%m-%d") - last_sale).days) <= self.wash_days
        if in_window and strict:
            raise WashSaleViolationError(f"Wash-sale window active from {last_sale_str} (as of {ref_date_str})")
        return in_window

    def harvest_lot(self, lot: TaxLot) -> float:
        """Realise one lot's loss. Raises WashSaleViolationError if the lot is inside the wash-sale window."""
        if lot.unrealized_pnl >= 0:
            return 0.0
        self.check_wash_sale(lot.last_sale_date, strict=True)
        return -lot.unrealized_pnl

    @audit_step("Tax Lot & Wash-Sale Evaluation")
    def evaluate(self, lots_df: pd.DataFrame) -> pd.DataFrame:
        return evaluate_lots(lots_df, as_of=self.as_of, wash_days=self.wash_days)

    @audit_step("Rebalance Order Generation")
    def rebalance(self, evaluated: pd.DataFrame) -> pd.DataFrame:
        return generate_orders(evaluated, weights=self.weights)
