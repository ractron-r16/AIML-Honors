CREATE TABLE IF NOT EXISTS tax_lots (
    lot_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    quantity REAL NOT NULL,
    cost_basis REAL NOT NULL,
    current_price REAL NOT NULL,
    liquidity_score REAL NOT NULL,
    purchase_date TEXT NOT NULL,
    last_sale_date TEXT
);

CREATE TABLE IF NOT EXISTS rebalance_orders (
    order_id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    asset_class TEXT,
    action TEXT NOT NULL,
    shares REAL NOT NULL,
    trade_value REAL,
    harvested_loss REAL NOT NULL,
    wash_sale_flagged INTEGER NOT NULL,
    reason TEXT
);

CREATE INDEX IF NOT EXISTS idx_orders_account ON rebalance_orders(account_id);
