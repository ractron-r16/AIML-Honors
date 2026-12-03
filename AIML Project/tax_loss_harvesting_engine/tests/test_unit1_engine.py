import dataclasses

import numpy as np
import pandas as pd
import pytest

import config as cfg
from tax_harvest_engine import DataValidationError, TaxLossHarvestEngine, TaxLot, WashSaleViolationError, validate_holdings


@pytest.fixture
def engine(tmp_path):
    return TaxLossHarvestEngine(db_path=tmp_path / "t.db")


@pytest.fixture
def evaluated(engine):
    return engine.evaluate(engine.load_and_join(cfg.HOLDINGS_CSV, cfg.WEIGHTS_CSV, cfg.DIVIDEND_CSV))


def test_taxlot_is_immutable_and_validated():
    lot = TaxLot("L1", "A", "VTI", "US_EQUITY", 10, 100, 90, 0.9, "2026-01-01")
    with pytest.raises(dataclasses.FrozenInstanceError):
        lot.quantity = 5
    assert lot.unrealized_pnl == -100
    with pytest.raises(DataValidationError):
        TaxLot("L2", "A", "VTI", "US_EQUITY", -1, 100, 90, 0.9, "2026-01-01")


def test_join_has_weights_and_dividends(evaluated):
    assert {"target_weight", "dividend_yield", "dividend_per_share", "dividend_at_risk"} <= set(evaluated.columns)
    assert evaluated.loc[evaluated.ticker == "VXUS", "dividend_at_risk"].iloc[0] == pytest.approx(150 * 1.05)


def test_wash_sale_detection_dates(evaluated):
    flagged = evaluated.set_index("lot_id")["wash_sale_risk"]
    assert flagged["LOT-004"] and not flagged["LOT-001"]
    assert evaluated.set_index("lot_id").loc["LOT-004", "harvestable_loss"] == 0


def test_dividend_reduces_harvest_decision(engine):
    df = pd.DataFrame({"lot_id": ["a"], "account_id": ["x"], "ticker": ["VXUS"], "asset_class": ["INTL_EQUITY"],
                       "quantity": [100.0], "cost_basis": [10.0], "current_price": [9.9], "liquidity_score": [0.9],
                       "purchase_date": [pd.Timestamp("2026-01-01")], "last_sale_date": [pd.NaT],
                       "dividend_at_risk": [500.0]})  # $10 loss*0.3 = $3 saving < $500 dividend forgone
    assert engine.evaluate(df)["harvestable_loss"].iloc[0] == 0


def test_strict_wash_sale_raises(engine, evaluated):
    lot = TaxLot.from_row(evaluated[evaluated.lot_id == "LOT-004"].iloc[0])
    with pytest.raises(WashSaleViolationError):
        engine.harvest_lot(lot)
    ok = TaxLot.from_row(evaluated[evaluated.lot_id == "LOT-001"].iloc[0])
    assert engine.harvest_lot(ok) == pytest.approx(2650.0)
    assert engine.check_wash_sale("2026-10-01") is False
    assert engine.check_wash_sale("2026-11-15") is True


def test_orders_balance_and_hit_targets(engine, evaluated):
    orders = engine.rebalance(evaluated)
    for acc, o in orders.groupby("account_id"):
        buys = o.loc[o.action == "BUY", "trade_value"].sum()
        sells = o.loc[o.action == "SELL", "trade_value"].sum()
        assert abs(buys - sells) <= 4 * cfg.MIN_TRADE_VALUE
    assert (orders.loc[orders.action == "SELL", "harvested_loss"] >= 0).all()
    assert set(orders.loc[orders.reason == "WASH_SALE_BLOCKED", "ticker"]) == {"VTI"}
    # never repurchase a harvested ticker in the same account
    h = orders[orders.harvested_loss > 0][["account_id", "ticker"]]
    b = orders[orders.action == "BUY"][["account_id", "ticker"]]
    assert h.merge(b, on=["account_id", "ticker"]).empty


def test_sqlite_persistence_roundtrip(engine, evaluated):
    orders = engine.rebalance(evaluated)
    assert engine.persist_lots(evaluated) == 5
    assert engine.persist_orders(orders) == len(orders)
    back = engine.fetch_orders()
    assert len(back) == len(orders) and back["harvested_loss"].sum() == pytest.approx(orders["harvested_loss"].sum())
    assert len(engine.fetch_orders("ACC-102")) == (orders.account_id == "ACC-102").sum()
    assert engine.persist_orders(orders) == len(orders) and len(engine.fetch_orders()) == len(orders)  # idempotent


def test_validation_errors(tmp_path, engine):
    good = pd.read_csv(cfg.HOLDINGS_CSV)
    w = pd.read_csv(cfg.WEIGHTS_CSV)
    with pytest.raises(DataValidationError):
        engine.load_and_join(tmp_path / "missing.csv", cfg.WEIGHTS_CSV)
    with pytest.raises(DataValidationError):
        validate_holdings(good.drop(columns=["ticker"]), w.asset_class)
    bad = good.copy()
    bad.loc[0, "current_price"] = np.nan
    bad.loc[1, "liquidity_score"] = 1.7
    bad.loc[2, "last_sale_date"] = "not-a-date"
    with pytest.raises(DataValidationError):
        validate_holdings(bad, w.asset_class)
    with pytest.warns(UserWarning):
        cleaned = validate_holdings(bad, w.asset_class, on_error="drop")
    assert len(cleaned) == 2
    (tmp_path / "w.csv").write_text("asset_class,target_weight,dividend_yield\nUS_EQUITY,0.7,0.01\n")
    with pytest.raises(DataValidationError):
        engine.load_and_join(cfg.HOLDINGS_CSV, tmp_path / "w.csv")
