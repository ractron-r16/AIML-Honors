# Algorithmic Tax-Loss Harvesting & Automated Rebalancing Engine

## Overview
A modular Python pipeline implementing an algorithmic tax-loss harvesting and portfolio rebalancing workflow across Units I–V:
- **Unit I:** Immutable `TaxLot` dataclass, `WashSaleViolationError`, `TaxLossHarvestEngine` ABC/class hierarchy, SQLite schema persistence (`schema.sql`), and Pandas joins/chaining on `holdings.csv` and `benchmark_weights.csv`.
- **Unit II:** Formula-driven feature modeling (`patsy`), weighted least squares (`statsmodels` WLS), and regularized scoring (`scikit-learn`), with safe fallbacks.
- **Unit III:** NumPy strided views, `np.subtract.outer`, bucket splitting/indexing, and wash-sale window masking.
- **Unit IV:** Structured NumPy arrays, `np.memmap` / HDF5 persistence, after-tax portfolio simulation, and summary visualization.
- **Unit V:** Distributed batch hook (`PySpark`) and pipeline orchestration.

## Repository Structure
- `schema.sql` — SQLite table definitions for tax lots and rebalancing orders
- `holdings.csv` — Sample client tax-lot holdings
- `benchmark_weights.csv` — Target asset-class weights and dividend yields
- `tax_harvest_engine.py` — Core engine modules across Units I–V
- `run_pipeline.py` — End-to-end execution script
- `README.md` — Documentation and setup commands

## Quick Start & Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy pandas
