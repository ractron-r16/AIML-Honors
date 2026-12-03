# Algorithmic Tax-Loss Harvesting & Automated Rebalancing Engine
Assignment 08 - WealthTech - 30 marks (Units I-V). Python 3.12 / macOS (Apple Silicon) ready.

The original 6-file project was kept as the starting point and extended: `tax_harvest_engine.py`,
`run_pipeline.py`, `schema.sql`, `holdings.csv`, `benchmark_weights.csv`, `README.md` all still exist
(data files moved to `data/`).

## Setup (macOS, Apple Silicon)
```bash
brew install python@3.12 openjdk@17          # Java is needed ONLY for PySpark (Unit V)
export JAVA_HOME="$(/usr/libexec/java_home -v 17)"
cd tax_loss_harvesting_engine
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt              # also installs dist/compliance_validator-1.0.0-py3-none-any.whl
```

## Run
```bash
python run_pipeline.py                       # full pipeline, Spark on 100,000 accounts (~1 min)
python run_pipeline.py --full                # Spark on 1,000,000 accounts
python run_pipeline.py --skip-spark          # everything except Spark (no Java needed)
python run_pipeline.py --device cpu          # force CPU (default 'auto' uses Apple MPS when available)
python allocation_network.py                 # train/evaluate only the PyTorch network
```
Outputs go to `outputs/` (a reference run is already included: plots, HDF5/PyTables files, SQLite DB,
`pipeline_log.txt`, `pipeline_summary.json`, `spark_1m_run.json`).

## Tests
```bash
python -m pytest -q                          # 29 tests (~25 s, includes a small Spark job and a wheel-install test)
```

## Rebuild the .whl (optional - a built copy is in dist/)
```bash
python -m pip wheel ./compliance_validator_pkg --no-deps -w dist
pip install --force-reinstall dist/compliance_validator-1.0.0-py3-none-any.whl
compliance-validator outputs/rebalance_orders.csv     # CLI installed by the wheel
```

## Where each requirement is implemented
| Unit | Requirement | Implementation |
|---|---|---|
| I | Rebalancing engine, `WashSaleViolationError`, immutable `TaxLot`, Pandas chains joining holdings + benchmark weights + dividend schedule | `tax_harvest_engine.py` (`load_and_join` method chain, `TaxLot` frozen dataclass, `harvest_lot` raises `WashSaleViolationError`, validation, SQLite persist/fetch), `rebalance_engine.py` (harvest + replacement + drift orders, dividend-forfeit logic) |
| II | Patsy interactions, WLS with liquidity variance, sklearn penalty tuning | `statistical_model.py`: formula `realised_alpha ~ tax_saving * liquidity_score + tracking_cost + dividend_at_risk`; WLS weights = 1/(1-liquidity+0.05)^2; `GridSearchCV` over Ridge `alpha` and ElasticNet `alpha`/`l1_ratio`; tracking-error vs tax-alpha frontier; skips gracefully when < 30 loss lots |
| III | `ufunc.outer` correlation matrix, `array_split` + `take`, Numba `@guvectorize` | `numpy_optimization.py`: `np.multiply.outer` correlation (checked vs `np.corrcoef`), `np.not_equal.outer`/`equal.outer` eligibility, `as_strided` rolling windows, `bucket_lots`, `@guvectorize` wash mask (checked vs pure-Python reference) |
| IV | PyTables/HDF5 structured arrays, `@njit` simulator, efficient frontier + attribution bars | `storage_manager.py` (PyTables table + in-kernel query, h5py, `np.memmap`, round-trip verification), `simulation.py` (`@njit after_tax_simulator`), `visualization.py` (Matplotlib + Seaborn) |
| V | PySpark `mapInPandas` over 1M accounts, `.whl`, PyTorch network | `distributed_processing.py`, `compliance_validator_pkg/` -> `dist/*.whl`, `allocation_network.py` |




