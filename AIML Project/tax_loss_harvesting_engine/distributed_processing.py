"""Unit V - parallel portfolio rebalancing with PySpark mapInPandas.

Accounts are NOT loaded into memory: spark.range(n) yields only integer ids; each worker batch generates
that batch's tax lots, evaluates wash-sales, builds orders, runs the compliance validator (installed from the
.whl) and emits a one-row-per-account summary. Only a few aggregates return to the driver."""
import os
import sys
import time

import config as cfg

SCHEMA = ("account_id long, n_lots long, n_orders long, harvested_loss double, "
          "trade_value double, wash_blocked long, violations long")


def _batch_fn(lots_per_account: int, seed: int, as_of: str):
    def process(batches):
        import numpy as np
        import pandas as pd
        from compliance_validator import validate_orders
        from rebalance_engine import attach_dividends, evaluate_lots, generate_orders, load_benchmark, load_dividends
        from synthetic_data import make_lots_for_accounts
        bench = load_benchmark()
        weights = dict(zip(bench["asset_class"], bench["target_weight"]))
        for ids in batches:
            acc = ids["id"].to_numpy()
            lots = make_lots_for_accounts(acc, lots_per_account, seed, as_of, label_ids=False)
            lots = evaluate_lots(attach_dividends(lots, load_dividends(), as_of), as_of)
            orders = generate_orders(lots, weights)
            viol = validate_orders(orders, as_of)
            by = orders.groupby("account_id").agg(
                n_orders=("action", "size"), harvested_loss=("harvested_loss", "sum"),
                trade_value=("trade_value", "sum"), wash_blocked=("wash_sale_flagged", "sum"))
            vc = viol.groupby("account_id").size().rename("violations") if len(viol) else pd.Series(dtype="int64", name="violations")
            res = pd.DataFrame({"account_id": acc, "n_lots": lots_per_account}).set_index("account_id")
            res = res.join(by).join(vc).fillna(0).reset_index()
            for c in ("n_lots", "n_orders", "wash_blocked", "violations", "account_id"):
                res[c] = res[c].astype("int64")
            yield res[["account_id", "n_lots", "n_orders", "harvested_loss", "trade_value", "wash_blocked", "violations"]]
    return process


def run_distributed(n_accounts: int = 100_000, lots_per_account: int = 4, seed: int = 7,
                    partitions: int = None, master: str = "local[*]", batch_rows: int = 25_000) -> dict:
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError as exc:
        raise ImportError("PySpark is required for Unit V: pip install pyspark (and install Java 17+)") from exc
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(cfg.ROOT), os.environ.get("PYTHONPATH")]))
    spark = (SparkSession.builder.master(master).appName("TaxHarvestRebalance")
             .config("spark.ui.enabled", "false").config("spark.driver.memory", "2g")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.sql.execution.arrow.maxRecordsPerBatch", str(batch_rows)).getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    try:
        partitions = partitions or max(8, n_accounts // 62_500)
        t0 = time.perf_counter()
        sdf = spark.range(0, n_accounts, 1, partitions).mapInPandas(_batch_fn(lots_per_account, seed, cfg.AS_OF_DATE), SCHEMA)
        row = sdf.agg(F.count("*").alias("accounts"), F.sum("n_lots").alias("lots"), F.sum("n_orders").alias("orders"),
                      F.sum("harvested_loss").alias("harvested_loss"), F.sum("trade_value").alias("trade_value"),
                      F.sum("wash_blocked").alias("wash_blocked"), F.sum("violations").alias("violations"),
                      F.max("harvested_loss").alias("max_account_harvest")).first().asDict()
        row = {k: (float(v) if isinstance(v, float) else int(v)) for k, v in row.items()}
        row.update(elapsed_seconds=round(time.perf_counter() - t0, 2), partitions=partitions,
                   master=master, spark_version=spark.version, requested_accounts=n_accounts)
        return row
    finally:
        spark.stop()
