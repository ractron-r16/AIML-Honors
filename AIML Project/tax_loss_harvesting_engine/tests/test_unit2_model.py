import numpy as np
import pytest

import config as cfg
import numpy_optimization as npo
import statistical_model as sm
from rebalance_engine import attach_dividends, evaluate_lots, load_dividends
from synthetic_data import make_lots_for_accounts, make_returns


def _features(n_accounts):
    lots = evaluate_lots(attach_dividends(make_lots_for_accounts(np.arange(n_accounts), 4, seed=1), load_dividends()))
    return npo.replacement_features(lots, make_returns(cfg.ALL_TICKERS))[0]


def test_model_fits_with_patsy_wls_and_gridsearch():
    out, info = sm.fit_tax_alpha_model(_features(75))
    assert info["status"] == "fitted" and info["wls_r2"] > 0.5
    assert "tax_saving:liquidity_score" in info["wls_params"]           # Patsy interaction term
    assert info["wls_params"]["tracking_cost"] < 0                       # tracking error is penalised
    assert set(info["grid_search"]) == {"Ridge", "ElasticNet"}
    assert out["predicted_tax_alpha"].notna().all()


def test_insufficient_data_is_handled_gracefully():
    out, info = sm.fit_tax_alpha_model(_features(3))
    assert info["status"] == "skipped" and "predicted_tax_alpha" in out


def test_wls_weights_decrease_with_illiquidity():
    import pandas as pd
    w = sm.liquidity_weights(pd.Series([0.95, 0.5, 0.3]))
    assert w[0] > w[1] > w[2]


def test_frontier_is_monotone_and_attribution_adds_up():
    out, _ = sm.fit_tax_alpha_model(_features(75))
    fr = sm.tradeoff_frontier(out)
    assert (np.diff(fr["tax_alpha"]) <= 1e-9).all() and (np.diff(fr["tracking_error"]) <= 1e-12).all()
    at = sm.alpha_attribution(out)
    net = at.gross_tax_saving - at.dividends_forgone - at.liquidity_cost - at.tracking_penalty
    assert np.allclose(net, at.net_tax_alpha)
