"""Central configuration constants for the tax-loss harvesting project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
SCHEMA_PATH = ROOT / "schema.sql"
HOLDINGS_CSV = DATA_DIR / "holdings.csv"
WEIGHTS_CSV = DATA_DIR / "benchmark_weights.csv"
DIVIDEND_CSV = DATA_DIR / "dividend_schedule.csv"
SYNTH_HOLDINGS_CSV = DATA_DIR / "holdings_synthetic.csv"

AS_OF_DATE = "2026-12-02"        # fixed valuation date => reproducible results
WASH_DAYS = 30                   # IRS wash-sale window (+/- 30 days)
TAX_RATE = 0.30                  # rate at which realised losses save tax
DIV_TAX_RATE = 0.15              # tax on reinvested dividends (simulator)
DIV_LOOKAHEAD_DAYS = 10          # selling before ex-dividend forfeits the dividend
MIN_TRADE_VALUE = 100.0          # ignore rebalancing trades smaller than this ($)
MIN_MODEL_ROWS = 30              # minimum observations for the Unit II model
LIQ_COST_COEF = 0.05             # liquidity cost = MV * (1 - liquidity) * coef
RISK_AVERSION = 1.0              # lambda: penalty on tracking error in $ terms
REPLACEMENT_CORR_MIN = 0.90      # min correlation for a replacement security

# two near-substitute ETFs per asset class (different tickers, highly correlated)
CLASS_TICKERS = {
    "US_EQUITY": ("VTI", "ITOT"),
    "INTL_EQUITY": ("VXUS", "IXUS"),
    "FIXED_INCOME": ("BND", "AGG"),
    "DIVIDEND_EQUITY": ("SCHD", "VYM"),
}
CLASS_REF_PRICE = {"US_EQUITY": 218.5, "INTL_EQUITY": 58.2, "FIXED_INCOME": 75.1, "DIVIDEND_EQUITY": 77.4}
PRIMARY_TICKER = {c: t[0] for c, t in CLASS_TICKERS.items()}
SECONDARY_TICKER = {c: t[1] for c, t in CLASS_TICKERS.items()}
ALL_TICKERS = [t for pair in CLASS_TICKERS.values() for t in pair]
