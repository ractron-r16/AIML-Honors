import argparse
import sys

import pandas as pd

from .validator import validate_orders


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="compliance-validator", description="Validate a rebalance orders CSV")
    p.add_argument("orders_csv")
    p.add_argument("--as-of", default="2026-12-02")
    p.add_argument("--wash-days", type=int, default=30)
    a = p.parse_args(argv)
    v = validate_orders(pd.read_csv(a.orders_csv, parse_dates=["last_sale_date"]), a.as_of, a.wash_days)
    if v.empty:
        print("COMPLIANT: no violations found")
        return 0
    print(v.to_string(index=False))
    return 1


if __name__ == "__main__":
    sys.exit(main())
