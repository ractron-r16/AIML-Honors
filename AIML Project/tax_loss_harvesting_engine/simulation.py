"""Unit IV - @njit after-tax return simulator.

Model (per lot, deterministic, n_years):
  * Harvesting at t=0 realises the loss L. Tax saved = L * tax_cg, reinvested in the position.
    The replacement lot's cost basis is RESET to market value (so future gains are larger).
  * Each year: price grows by price_ret; dividends (div_yield * value) are taxed at tax_div and reinvested
    (reinvested after-tax dividends add to cost basis).
  * At the horizon the position is liquidated; gains are taxed at tax_cg.
Hence harvesting is a tax *deferral*: benefit ~ L * tax_cg * g * (1 - tax_cg) where g is cumulative growth."""
import numpy as np
from numba import njit

import config as cfg


@njit(cache=True)
def after_tax_simulator(values, basis, price_ret, div_yield, harvest_loss, tax_cg, tax_div, n_years):
    n = values.shape[0]
    after = np.empty(n)
    pre = np.empty(n)
    for i in range(n):
        v = values[i]
        b = basis[i]
        if harvest_loss[i] > 0.0:
            saving = harvest_loss[i] * tax_cg
            b = v + saving          # basis reset to market value; saving reinvested at its own cost
            v = v + saving
        pv = values[i]
        for _ in range(n_years):
            div = v * div_yield[i]
            v = v * (1.0 + price_ret[i]) + div * (1.0 - tax_div)
            b = b + div * (1.0 - tax_div)
            pv = pv * (1.0 + price_ret[i] + div_yield[i])
        gain = v - b
        after[i] = v - (tax_cg * gain if gain > 0.0 else 0.0)
        pre[i] = pv
    return after, pre


EXPECTED_PRICE_RET = {"US_EQUITY": 0.060, "INTL_EQUITY": 0.045, "FIXED_INCOME": 0.010, "DIVIDEND_EQUITY": 0.040}


def simulate_portfolio(df, n_years: int = 5) -> dict:
    """Compare after-tax terminal wealth with vs without harvesting."""
    vals = df["market_value"].to_numpy(np.float64)
    basis = df["cost_total"].to_numpy(np.float64) if "cost_total" in df else (df["quantity"] * df["cost_basis"]).to_numpy(np.float64)
    pret = df["asset_class"].map(EXPECTED_PRICE_RET).to_numpy(np.float64)
    dy = df["dividend_yield"].to_numpy(np.float64)
    h = df["harvestable_loss"].to_numpy(np.float64)
    a1, pre = after_tax_simulator(vals, basis, pret, dy, h, cfg.TAX_RATE, cfg.DIV_TAX_RATE, n_years)
    a0, _ = after_tax_simulator(vals, basis, pret, dy, np.zeros_like(h), cfg.TAX_RATE, cfg.DIV_TAX_RATE, n_years)
    return {"n_years": n_years, "initial_value": float(vals.sum()), "pre_tax_terminal": float(pre.sum()),
            "after_tax_no_harvest": float(a0.sum()), "after_tax_with_harvest": float(a1.sum()),
            "tax_alpha_from_harvest": float(a1.sum() - a0.sum()),
            "after_tax_return_no_harvest": float((a0.sum() / vals.sum()) ** (1 / n_years) - 1),
            "after_tax_return_with_harvest": float((a1.sum() / vals.sum()) ** (1 / n_years) - 1)}
