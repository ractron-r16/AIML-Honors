# compliance-validator
Validates rebalancing orders against wash-sale rules.

Rules: `WASH_SALE_WINDOW` (loss harvested within +/-30 days of a prior sale), `REPURCHASE_IN_WINDOW`
(BUY of a ticker harvested in the same account), `NON_POSITIVE_SHARES`, `LOSS_ON_NON_SELL`.

```python
from compliance_validator import validate_orders, assert_compliant
violations = validate_orders(orders_df, as_of="2026-12-02")
```
CLI: `compliance-validator orders.csv --as-of 2026-12-02` (exit code 1 if violations exist).
