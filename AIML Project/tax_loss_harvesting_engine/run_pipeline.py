
"""End-to-end pipeline for the Algorithmic Tax-Loss Harvesting & Rebalancing Engine.

Usage:  python run_pipeline.py [--spark-accounts 100000] [--skip-spark] [--epochs 60]
        python run_pipeline.py --full        # 1,000,000 simulated accounts through Spark (takes a few minutes)"""
import argparse
import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
from tax_harvest_engine import DataValidationError, TaxLossHarvestEngine, TaxLot, WashSaleViolationError

warnings.filterwarnings("ignore", category=FutureWarning)


def banner(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spark-accounts", type=int, default=100_000)
    ap.add_argument("--full", action="store_true", help="run 1,000,000 accounts through Spark")
    ap.add_argument("--skip-spark", action="store_true")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="auto", help="auto | cpu | mps")
    args = ap.parse_args(argv)
    out = cfg.OUT_DIR
    out.mkdir(exist_ok=True)
    summary = {}
    db = out / "tax_engine.db"
    if db.exists():
        db.unlink()

    # ----------------
    banner("OOP, File I/O, Exceptions & Pandas")
    engine = TaxLossHarvestEngine(db_path=db)
    joined = engine.load_and_join(cfg.HOLDINGS_CSV, cfg.WEIGHTS_CSV, cfg.DIVIDEND_CSV)
    evaluated = engine.evaluate(joined)
    orders = engine.rebalance(evaluated)
    engine.persist_lots(evaluated)
    engine.persist_orders(orders)
    print(orders.drop(columns="last_sale_date").round(2).to_string())
    print("SQLite round-trip: lots =", len(engine.fetch_lots()), "| orders =", len(engine.fetch_orders()),
          "| orders for ACC-101 =", len(engine.fetch_orders("ACC-101")))
    lots = [TaxLot.from_row(r) for _, r in evaluated.iterrows()]
    try:
        engine.harvest_lot(next(l for l in lots if l.lot_id == "LOT-004"))
    except WashSaleViolationError as exc:
        print("WashSaleViolationError correctly raised for LOT-004 ->", exc)
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.csv"
        pd.read_csv(cfg.HOLDINGS_CSV).assign(quantity=lambda d: d["quantity"] * [1, -1, 1, 1, 1]).to_csv(bad, index=False)
        try:
            engine.load_and_join(bad, cfg.WEIGHTS_CSV, cfg.DIVIDEND_CSV)
        except DataValidationError as exc:
            print("DataValidationError correctly raised ->", exc)
    evaluated.to_csv(out / "rebalance_report.csv", index=False)
    orders.to_csv(out / "rebalance_orders.csv", index=False)
    summary["pandas_engine"] = {"lots": len(evaluated), "orders": len(orders), "harvestable_loss": float(evaluated["harvestable_loss"].sum())}

    # Larger synthetic portfolio (the 5-lot sample cannot support the later stages)
    from synthetic_data import make_lots_for_accounts, make_returns
    make_lots_for_accounts(np.arange(75), 4, seed=1).to_csv(cfg.SYNTH_HOLDINGS_CSV, index=False)
    big = engine.evaluate(engine.load_and_join(cfg.SYNTH_HOLDINGS_CSV, cfg.WEIGHTS_CSV, cfg.DIVIDEND_CSV))
    print(f"\nSynthetic portfolio: {len(big)} lots, {big['account_id'].nunique()} accounts, "
          f"{int((big['harvestable_loss'] > 0).sum())} harvestable, {int(big['wash_sale_risk'].sum())} wash-sale blocked")

    # ----------------
    banner("Advanced NumPy, strides, ufuncs & Numba")
    import numpy_optimization as npo
    returns = make_returns(cfg.ALL_TICKERS)
    feat, corr, elig = npo.replacement_features(big, returns)
    ref = np.corrcoef(np.vstack([returns[t] for t in big["ticker"]]))
    mask = npo.wash_mask(big["last_sale_date"])
    mask_ref = npo.wash_window_mask_reference(big["last_sale_date"])
    buckets = npo.bucket_lots(big["harvestable_loss"].to_numpy())
    roll = npo.rolling_windows(returns["VTI"], 21).std(axis=1)
    print(f"Replacement correlation matrix {corr.shape} (ufunc.outer) matches np.corrcoef: {np.allclose(corr, ref)}")
    print(f"Replacement-eligible pairs: {int(elig.sum())}; mean best replacement correlation: {feat['best_replacement_corr'].mean():.3f}")
    print(f"Numba @guvectorize wash mask matches reference: {bool((mask == mask_ref).all())} ({int(mask.sum())} lots flagged)")
    print("Loss buckets (array_split + take):", [(b["bucket"], len(b["lot_idx"]), round(float(b["losses"].sum()), 0)) for b in buckets])
    print(f"Strided 21-day rolling vol windows (as_strided view): {roll.shape}")
    assert np.allclose(corr, ref) and (mask == mask_ref).all()
    summary["numpy_numba"] = {"corr_matches_numpy": True, "numba_matches_reference": True, "flagged": int(mask.sum())}

    # ----------------
    banner("Patsy, statsmodels WLS & scikit-learn")
    import statistical_model as sm_
    small_feat, _, _ = npo.replacement_features(evaluated, returns)
    _, small_info = sm_.fit_tax_alpha_model(small_feat)
    print("5-lot sample ->", small_info["status"], "-", small_info.get("reason", ""))
    modeled, info = sm_.fit_tax_alpha_model(feat)
    print(f"Formula: {info['formula']}\nOLS R2={info['ols_r2']:.4f}  WLS R2={info['wls_r2']:.4f}  n={info['n_obs']}")
    print("WLS params:", {k: round(v, 4) for k, v in info["wls_params"].items()})
    print("GridSearchCV:", json.dumps(info["grid_search"]), "-> selected", info["selected_model"])
    frontier = sm_.tradeoff_frontier(modeled)
    attr = sm_.alpha_attribution(modeled)
    print(frontier.round(5).to_string(index=False))
    frontier.to_csv(out / "tradeoff_frontier.csv", index=False)
    summary["statistical_model"] = {k: v for k, v in info.items() if k != "wls_pvalues"}

    # ----------------
    banner("Structured arrays, @njit, HDF5/PyTables & visualisation")
    import storage_manager as st
    import simulation as sim
    import visualization as viz
    ledger = st.build_ledger_snapshots(modeled)
    store = st.persist_and_verify(ledger, out)
    print("Ledger dtype:", ledger.dtype.names, "| rows:", len(ledger))
    print("Storage verification:", json.dumps(store))
    simres = sim.simulate_portfolio(modeled.assign(dividend_yield=modeled["dividend_yield"]))
    print("@njit after-tax simulation:", json.dumps({k: round(v, 4) for k, v in simres.items()}))
    p1 = viz.plot_efficient_frontier(frontier)
    p2 = viz.plot_attribution(attr)
    print("Saved:", p1, p2)
    assert all(v for k, v in store.items() if k.endswith("roundtrip") or k.endswith("h5py")) and store["pytables_query_rows"] == store["pytables_query_expected"]
    summary["storage_sim_viz"] = {"storage": store, "simulation": simres, "plots": [Path(p1).name, Path(p2).name]}

    # ----------------
    banner("PySpark mapInPandas, compliance .whl & PyTorch network")
    try:
        from compliance_validator import validate_orders, __version__ as cv_version
    except ImportError:
        sys.exit("compliance_validator is not installed. Run: pip install dist/compliance_validator-1.0.0-py3-none-any.whl")
    viol = validate_orders(orders, cfg.AS_OF_DATE)
    bad_orders = orders[orders["action"] == "SELL"].head(1).assign(harvested_loss=100.0, last_sale_date=pd.Timestamp("2026-11-20"))
    bad_buy = bad_orders.assign(action="BUY", harvested_loss=0.0)
    caught = validate_orders(pd.concat([bad_orders, bad_buy]), cfg.AS_OF_DATE)
    print(f"compliance_validator v{cv_version}: engine orders -> {len(viol)} violations; injected bad orders -> {sorted(caught['rule'])}")
    summary["compliance_validator"] = {"version": cv_version, "engine_violations": len(viol), "injected_caught": sorted(caught["rule"])}

    if not args.skip_spark:
        from distributed_processing import run_distributed
        n = 1_000_000 if args.full else args.spark_accounts
        print(f"Spark mapInPandas over {n:,} simulated accounts (generated per batch, never fully in memory)...")
        spark_res = run_distributed(n)
        print(json.dumps(spark_res, indent=2))
        (out / ("spark_1m_run.json" if args.full else "spark_run.json")).write_text(json.dumps(spark_res, indent=2))
        summary["spark"] = spark_res
    import allocation_network as an
    print("Training PyTorch allocation network...")
    res = an.train_and_evaluate(epochs=args.epochs, device=args.device)
    print(json.dumps(res["metrics"], indent=2))
    viz.plot_training_curve(res["history"])
    summary["pytorch_network"] = res["metrics"]

    (out / "pipeline_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    banner(f"DONE - outputs written to {out}")


if __name__ == "__main__":
    main()
