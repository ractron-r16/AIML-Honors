import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import allocation_network as an
import config as cfg
from compliance_validator import ComplianceViolationError, assert_compliant, validate_orders
from rebalance_engine import attach_dividends, evaluate_lots, generate_orders, load_dividends
from synthetic_data import make_lots_for_accounts


def _orders(action="SELL", loss=100.0, last="2026-11-20", ticker="VTI"):
    return pd.DataFrame({"account_id": ["A"], "ticker": [ticker], "action": [action], "shares": [10.0],
                         "harvested_loss": [loss], "last_sale_date": [pd.Timestamp(last)]})


def test_validator_rules():
    assert validate_orders(_orders(last="2026-06-01")).empty
    assert validate_orders(_orders())["rule"].tolist() == ["WASH_SALE_WINDOW"]
    both = pd.concat([_orders(last="2026-06-01"), _orders("BUY", 0.0, "2026-06-01")])
    assert validate_orders(both)["rule"].tolist() == ["REPURCHASE_IN_WINDOW"]
    assert validate_orders(_orders("BUY", 50.0))["rule"].tolist() == ["LOSS_ON_NON_SELL"]
    assert "NON_POSITIVE_SHARES" in validate_orders(_orders(last="2026-06-01").assign(shares=0.0))["rule"].tolist()
    with pytest.raises(ComplianceViolationError):
        assert_compliant(_orders())
    with pytest.raises(ValueError):
        validate_orders(pd.DataFrame({"x": [1]}))


def test_generated_orders_are_compliant_at_scale():
    lots = evaluate_lots(attach_dividends(make_lots_for_accounts(np.arange(2000), 4, seed=9, label_ids=False), load_dividends()))
    assert validate_orders(generate_orders(lots)).empty


def test_wheel_installs_and_runs(tmp_path):
    wheels = list((cfg.ROOT / "dist").glob("compliance_validator-*.whl"))
    assert len(wheels) == 1, "run: python -m pip wheel ./compliance_validator_pkg --no-deps -w dist"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(tmp_path), str(wheels[0])],
                   check=True, capture_output=True)
    code = ("import compliance_validator as c, pandas as pd;"
            "o=pd.DataFrame({'account_id':['A'],'ticker':['VTI'],'action':['SELL'],'shares':[1.0],'harvested_loss':[5.0],"
            "'last_sale_date':[pd.Timestamp('2026-11-20')]});"
            "print(c.__version__, c.__file__, list(c.validate_orders(o)['rule']))")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={"PYTHONPATH": str(tmp_path), "PATH": ""}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert str(tmp_path) in r.stdout and "WASH_SALE_WINDOW" in r.stdout


def test_simplex_projection_and_teacher():
    p = an.project_simplex(np.random.default_rng(0).normal(size=(100, 4)))
    assert np.allclose(p.sum(1), 1) and (p >= 0).all()


def test_network_trains_and_beats_baselines(tmp_path):
    res = an.train_and_evaluate(n_train=3000, n_test=1000, epochs=15, device="cpu", out_dir=tmp_path)
    m = res["metrics"]
    assert m["final_val_mse"] < 0.2 * m["initial_val_mse"]
    assert m["mean_utility_network"] > m["mean_utility_hold_target"] > m["mean_utility_hold_current"]
    assert (tmp_path / "allocation_net.pt").exists()


def test_spark_mapinpandas_small_run():
    pytest.importorskip("pyspark")
    from distributed_processing import run_distributed
    r = run_distributed(2000, partitions=2)
    assert r["accounts"] == 2000 and r["lots"] == 8000 and r["violations"] == 0 and r["orders"] > 2000
