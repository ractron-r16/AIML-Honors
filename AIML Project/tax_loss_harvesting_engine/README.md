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

## Verified reference results (see `outputs/`)
* Spark: **1,000,000 accounts / 4,000,000 lots / 5,965,528 orders in 27 s**, 0 compliance violations (`outputs/spark_1m_run.json`, local[*] in the build sandbox).
* Numba wash mask == reference; `ufunc.outer` correlation == `np.corrcoef`; PyTables/h5py/memmap round-trips exact.
* PyTorch: validation MSE 2e-4 -> 2e-6; utility 0.01749 (network) vs 0.01749 (teacher) vs 0.01531 (hold target) vs -0.0496 (hold current).

## Design notes / assumptions
* **Wash sale** = last sale within +/-30 days of 2026-12-02 (`config.AS_OF_DATE`, fixed for reproducibility).
* **Harvest rule**: harvest a loss only if outside the window AND tax saved (30%) exceeds dividend forfeited by selling before an ex-date within 10 days.
* **Replacement**: harvested ETF is replaced by its twin (e.g. VTI -> ITOT); the same ticker is never bought back. If both twins were harvested, the buy is held as cash (`NO_REPLACEMENT_IN_WASH_WINDOW`). Buys are scaled to available cash. Replacement price = class mean price (simplification).
* **Tracking error** of a swap = vol * sqrt(2(1-rho)) using the Unit III correlation; the "efficient frontier" is **tax alpha vs tracking error** (one point per penalty lambda).
* **Simulator**: harvesting is a tax *deferral* (basis resets to market value) - documented in `simulation.py`.
* **Neural net**: supervised "amortised optimiser" learning the tax-tilted allocation; labels come from a closed-form teacher (simplex projection), not real trade outcomes.

## Limitations (honest)
* Built and tested on Linux x86-64 / Python 3.12 (pandas 2.3, numpy 2.5, torch 2.15, pyspark 4.3, Java 21). It was **not run on macOS/Apple Silicon**; the MPS code path (`--device auto`) is untested, the CPU path is tested. Use `--device cpu` if MPS misbehaves.
* All data beyond the 5 sample lots is synthetic (`synthetic_data.py`); "realised alpha" in Unit II is simulated because no real outcomes exist.
* The 5-sample-lot file is too small for Unit II; the model correctly reports `skipped` there and is fitted on the 300-lot synthetic file `data/holdings_synthetic.csv` (regenerated by the pipeline).
* Spark batch contents are deterministic for a given partitioning, not across different partition counts.
