import numpy as np
import pytest

import config as cfg
import simulation as sim
import storage_manager as st
import statistical_model as sm
import visualization as viz
from rebalance_engine import attach_dividends, evaluate_lots, load_benchmark, load_dividends
from synthetic_data import make_lots_for_accounts


@pytest.fixture(scope="module")
def lots():
    d = evaluate_lots(attach_dividends(make_lots_for_accounts(np.arange(10), 4, seed=3), load_dividends()))
    return d.merge(load_benchmark(), on="asset_class")


def test_ledger_roundtrips_all_formats(lots, tmp_path):
    ledger = st.build_ledger_snapshots(lots, n_snapshots=6)
    r = st.persist_and_verify(ledger, tmp_path)
    assert r["rows"] == 6 * len(lots)
    assert r["pytables_roundtrip"] and r["h5py_roundtrip"] and r["memmap_roundtrip"] and r["pytables_readable_by_h5py"]
    assert r["pytables_query_rows"] == r["pytables_query_expected"]
    last = ledger[ledger["snapshot_date"] == np.sort(np.unique(ledger["snapshot_date"]))[-1]]
    assert np.allclose(last["market_value"], lots["market_value"])      # final snapshot == today's values


def test_simulator_matches_closed_form_without_harvest():
    v, b = np.array([1000.0]), np.array([800.0])
    pr, dy = np.array([0.05]), np.array([0.02])
    after, pre = sim.after_tax_simulator(v, b, pr, dy, np.zeros(1), 0.2, 0.15, 3)
    val, basis = 1000.0, 800.0
    for _ in range(3):
        div = val * 0.02
        val = val * 1.05 + div * 0.85
        basis += div * 0.85
    assert after[0] == pytest.approx(val - 0.2 * (val - basis))
    assert pre[0] == pytest.approx(1000 * 1.07 ** 3)


def test_harvest_benefit_positive_for_growth_and_for_still_underwater_lots():
    args = (np.array([1000.0]), np.array([1500.0]), np.array([0.06]), np.array([0.01]))
    base, _ = sim.after_tax_simulator(*args, np.zeros(1), 0.3, 0.15, 5)
    harv, _ = sim.after_tax_simulator(*args, np.array([500.0]), 0.3, 0.15, 5)
    assert harv[0] > base[0]
    neg = (np.array([1000.0]), np.array([1500.0]), np.array([-0.05]), np.array([0.0]))
    # lot still underwater at the horizon: no future gain tax, so the harvested saving is kept in full
    assert sim.after_tax_simulator(*neg, np.array([500.0]), 0.3, 0.15, 5)[0][0] > sim.after_tax_simulator(*neg, np.zeros(1), 0.3, 0.15, 5)[0][0]


def test_simulate_portfolio_runs(lots):
    r = sim.simulate_portfolio(lots)
    assert r["tax_alpha_from_harvest"] > 0 and r["after_tax_with_harvest"] < r["pre_tax_terminal"]


def test_plots_are_saved(tmp_path):
    import pandas as pd
    fr = pd.DataFrame({"lambda": [0, 1, 2], "tax_alpha_pct": [.02, .01, .005], "tracking_error": [.002, .001, .0005]})
    at = pd.DataFrame({"asset_class": ["A", "B"], "gross_tax_saving": [3, 2], "net_tax_alpha": [1, 1]})
    for p in (viz.plot_efficient_frontier(fr, tmp_path / "f.png"), viz.plot_attribution(at, tmp_path / "a.png")):
        assert (tmp_path / p.split("/")[-1]).stat().st_size > 5000
