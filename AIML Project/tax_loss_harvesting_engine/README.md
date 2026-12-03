# Algorithmic Tax-Loss Harvesting & Automated Rebalancing Engine

## 1. Project Overview
This project is an algorithmic tax-loss harvesting and automated portfolio-rebalancing engine for the WealthTech domain. It reads client tax lots, benchmark asset-class weights and dividend schedules, flags wash-sale risk using the 30-day IRS window, and decides which losing lots are worth harvesting once forfeited dividends are taken into account. Harvested positions are swapped into highly correlated replacement securities, and each account is rebalanced back to its target weights with a full set of BUY, SELL and HOLD orders that are validated and stored in SQLite.

On top of the core engine, the project models the trade-off between tax alpha and tracking error with Patsy interaction formulas, liquidity-weighted least squares and penalty tuning in scikit-learn. It uses advanced NumPy and Numba for correlation matrices and fast wash-sale masks, and stores historical ledger snapshots in PyTables/HDF5, memory-mapped arrays and structured arrays. It also provides an after-tax return simulator, efficient-frontier and tax-alpha attribution plots, PySpark `mapInPandas` rebalancing across 1,000,000 accounts, a compliance validator packaged as a `.whl`, and a PyTorch allocation network.

## 2. Folder Layout

```text
tax_loss_harvesting_engine/
├── schema.sql                  # SQLite DDL for tax_lots & rebalance_orders
├── config.py                   # Shared constants (tax rate, wash-sale window, paths, tickers)
├── tax_harvest_engine.py       # OOP engine, TaxLot dataclass, exceptions, Pandas joins & SQLite I/O
├── rebalance_engine.py         # Vectorised harvest, replacement & rebalance order generation
├── synthetic_data.py           # Synthetic tax-lot and return-series generators
├── statistical_model.py        # Patsy formulas, Statsmodels WLS & Scikit-learn GridSearchCV
├── numpy_optimization.py       # ufunc.outer correlation matrix, strides, array_split, @guvectorize
├── storage_manager.py          # Structured arrays, memmap, PyTables & h5py ledger storage
├── simulation.py               # @njit after-tax return simulator
├── visualization.py            # Efficient frontier, tax-alpha attribution & training plots
├── distributed_processing.py   # PySpark mapInPandas 1M-account rebalancing
├── allocation_network.py       # PyTorch allocation network (training & evaluation)
├── run_pipeline.py             # End-to-end execution orchestrator
├── requirements.txt            # Python package dependencies
├── pytest.ini                  # Pytest configuration
├── README.md                   # Project documentation
├── data/
│   ├── holdings.csv                # Client tax-lot holdings
│   ├── benchmark_weights.csv       # Asset-class target weights & dividend yields
│   ├── dividend_schedule.csv       # Ex-dividend dates & dividend per share
│   └── holdings_synthetic.csv      # 300-lot synthetic portfolio used for modelling
├── compliance_validator_pkg/       # Compliance validator package (source for the .whl)
│   ├── pyproject.toml
│   ├── README.md
│   └── src/compliance_validator/
│       ├── __init__.py
│       ├── validator.py            # Wash-sale / repurchase / order compliance rules
│       └── cli.py                  # compliance-validator command-line tool
├── dist/
│   └── compliance_validator-1.0.0-py3-none-any.whl   # Built wheel distribution
├── tests/
│   ├── conftest.py
│   ├── test_unit1_engine.py
│   ├── test_unit2_model.py
│   ├── test_unit3_numpy.py
│   ├── test_unit4_storage_sim.py
│   └── test_unit5_distributed_ml.py
└── outputs/                        # Reference run results
    ├── ledger_snapshot.dat             # Binary memory-mapped structured ledger
    ├── ledger_h5py.h5                  # Compressed HDF5 structured array store
    ├── ledger_pytables.h5              # PyTables historical ledger table
    ├── tax_engine.db                   # SQLite database (lots & orders)
    ├── efficient_frontier.png          # Tax alpha vs tracking error frontier
    ├── tax_alpha_attribution.png       # Tax-alpha attribution bar chart
    ├── allocation_training_curve.png   # PyTorch training curve
    ├── allocation_net.pt               # Trained allocation network
    ├── allocation_metrics.json         # Network evaluation metrics
    ├── rebalance_report.csv            # Lot-level evaluation report
    ├── rebalance_orders.csv            # Generated rebalance orders
    ├── tradeoff_frontier.csv           # Frontier data points
    ├── spark_1m_run.json               # 1,000,000-account Spark run result
    ├── spark_run.json                  # Smaller Spark run result
    ├── pipeline_summary.json           # Pipeline summary
    └── pipeline_log.txt                # Full pipeline console log
```

## 3. Setup
```bash
cd tax_loss_harvesting_engine
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt              # also installs dist/compliance_validator-1.0.0-py3-none-any.whl
# Java 17 or 21 is needed ONLY for PySpark (e.g. set JAVA_HOME to your JDK 17/21 install)
```

## 4. Run
```bash
python run_pipeline.py                       # full pipeline, Spark on 100,000 accounts (~1 min)
python run_pipeline.py --full                # Spark on 1,000,000 accounts
python run_pipeline.py --skip-spark          # everything except Spark (no Java needed)
python run_pipeline.py --device cpu          # force CPU (default 'auto' uses Apple MPS when available)
python allocation_network.py                 # train/evaluate only the PyTorch network
```
Outputs go to `outputs/` (a reference run is already included: plots, HDF5/PyTables files, SQLite DB,
`pipeline_log.txt`, `pipeline_summary.json`, `spark_1m_run.json`).

## 5. Tests
```bash
python -m pytest -q                          # 29 tests (~25 s, includes a small Spark job and a wheel-install test)
```

## 6. Rebuild the .whl (optional - a built copy is in dist/)
```bash
python -m pip wheel ./compliance_validator_pkg --no-deps -w dist
pip install --force-reinstall dist/compliance_validator-1.0.0-py3-none-any.whl
compliance-validator outputs/rebalance_orders.csv     # CLI installed by the wheel
```

## 7. Where each requirement is implemented
| Unit | Requirement | Implementation |
|---|---|---|
| I | Rebalancing engine, `WashSaleViolationError`, immutable `TaxLot`, Pandas chains joining holdings + benchmark weights + dividend schedule | `tax_harvest_engine.py` (`load_and_join` method chain, `TaxLot` frozen dataclass, `harvest_lot` raises `WashSaleViolationError`, validation, SQLite persist/fetch), `rebalance_engine.py` (harvest + replacement + drift orders, dividend-forfeit logic) |
| II | Patsy interactions, WLS with liquidity variance, sklearn penalty tuning | `statistical_model.py`: formula `realised_alpha ~ tax_saving * liquidity_score + tracking_cost + dividend_at_risk`; WLS weights = 1/(1-liquidity+0.05)^2; `GridSearchCV` over Ridge `alpha` and ElasticNet `alpha`/`l1_ratio`; tracking-error vs tax-alpha frontier; skips gracefully when < 30 loss lots |
| III | `ufunc.outer` correlation matrix, `array_split` + `take`, Numba `@guvectorize` | `numpy_optimization.py`: `np.multiply.outer` correlation (checked vs `np.corrcoef`), `np.not_equal.outer`/`equal.outer` eligibility, `as_strided` rolling windows, `bucket_lots`, `@guvectorize` wash mask (checked vs pure-Python reference) |
| IV | PyTables/HDF5 structured arrays, `@njit` simulator, efficient frontier + attribution bars | `storage_manager.py` (PyTables table + in-kernel query, h5py, `np.memmap`, round-trip verification), `simulation.py` (`@njit after_tax_simulator`), `visualization.py` (Matplotlib + Seaborn) |
| V | PySpark `mapInPandas` over 1M accounts, `.whl`, PyTorch network | `distributed_processing.py`, `compliance_validator_pkg/` -> `dist/*.whl`, `allocation_network.py` |
