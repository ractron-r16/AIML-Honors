"""Unit IV (storage) - structured ledger snapshots in PyTables/HDF5, h5py and np.memmap."""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tables

import config as cfg

LEDGER_DTYPE = np.dtype([
    ("snapshot_date", "S10"), ("account_id", "S12"), ("lot_id", "S16"),
    ("market_value", "f8"), ("harvestable_loss", "f8"), ("tax_alpha", "f8"), ("wash_flag", "i1"),
])


def build_ledger_snapshots(df: pd.DataFrame, n_snapshots: int = 12, seed: int = 11, as_of=cfg.AS_OF_DATE) -> np.ndarray:
    """Historical month-end ledger snapshots (synthetic price path that ends at today's actual price)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp(as_of), periods=n_snapshots, freq="30D")
    n = len(df)
    z = np.cumsum(rng.normal(0.0, 0.03, (n_snapshots, n)), axis=0)
    price_factor = np.exp(z - z[-1])                      # last snapshot == actual prices
    out = np.zeros(n_snapshots * n, dtype=LEDGER_DTYPE)
    qty, basis, price = (df[c].to_numpy(float) for c in ("quantity", "cost_basis", "current_price"))
    wash = df["wash_sale_risk"].to_numpy()
    for t in range(n_snapshots):
        sl = slice(t * n, (t + 1) * n)
        mv = qty * price * price_factor[t]
        loss = np.maximum(qty * basis - mv, 0.0)
        out["snapshot_date"][sl] = dates[t].strftime("%Y-%m-%d")
        out["account_id"][sl] = df["account_id"].astype(str).to_numpy()
        out["lot_id"][sl] = df["lot_id"].astype(str).to_numpy()
        out["market_value"][sl] = mv
        out["harvestable_loss"][sl] = np.where(wash, 0.0, loss)
        out["tax_alpha"][sl] = np.where(wash, 0.0, loss) * cfg.TAX_RATE
        out["wash_flag"][sl] = wash
    return out


def write_pytables(path, ledger: np.ndarray) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with tables.open_file(str(path), "w", title="Client ledger snapshots",
                          filters=tables.Filters(complevel=5, complib="zlib")) as f:
        grp = f.create_group("/", "ledger", "Historical snapshots")
        tbl = f.create_table(grp, "snapshots", description=LEDGER_DTYPE, expectedrows=len(ledger))
        tbl.append(ledger)
        tbl.cols.account_id.create_index()
        tbl.flush()
        return int(tbl.nrows)


def query_pytables(path, account_id: str, min_loss: float = 0.0) -> np.ndarray:
    """In-kernel PyTables query - only matching rows are read from disk."""
    with tables.open_file(str(path), "r") as f:
        cond = "(account_id == acc) & (harvestable_loss > lo)"
        return f.root.ledger.snapshots.read_where(cond, condvars={"acc": account_id.encode(), "lo": min_loss})


def write_h5py(path, ledger: np.ndarray) -> None:
    with h5py.File(str(path), "w") as h5:
        ds = h5.create_dataset("structured_ledger", data=ledger, compression="gzip", chunks=True)
        ds.attrs["description"] = "Historical client ledger snapshots (structured array)"


def read_h5py(path, dataset="structured_ledger") -> np.ndarray:
    with h5py.File(str(path), "r") as h5:
        return h5[dataset][...]


def write_memmap(path, ledger: np.ndarray) -> None:
    mm = np.memmap(str(path), dtype=LEDGER_DTYPE, mode="w+", shape=ledger.shape)
    mm[:] = ledger
    mm.flush()
    del mm


def read_memmap(path, n_rows: int) -> np.ndarray:
    return np.memmap(str(path), dtype=LEDGER_DTYPE, mode="r", shape=(n_rows,))


def persist_and_verify(ledger: np.ndarray, out_dir=cfg.OUT_DIR) -> dict:
    """Write all three formats and verify each round-trips exactly (incl. PyTables file read by h5py)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pt, h5, mm = out / "ledger_pytables.h5", out / "ledger_h5py.h5", out / "ledger_snapshot.dat"
    n = write_pytables(pt, ledger)
    write_h5py(h5, ledger)
    write_memmap(mm, ledger)
    with tables.open_file(str(pt), "r") as f:
        pt_back = f.root.ledger.snapshots.read()
    cross = read_h5py(pt, "/ledger/snapshots")          # PyTables files are plain HDF5
    first = ledger["account_id"][0].decode()
    q = query_pytables(pt, first)
    return {
        "rows": n,
        "pytables_roundtrip": bool(np.array_equal(pt_back, ledger)),
        "h5py_roundtrip": bool(np.array_equal(read_h5py(h5), ledger)),
        "memmap_roundtrip": bool(np.array_equal(np.asarray(read_memmap(mm, len(ledger))), ledger)),
        "pytables_readable_by_h5py": bool(np.array_equal(cross, ledger)),
        "pytables_query_rows": int(len(q)),
        "pytables_query_expected": int(((ledger["account_id"] == first.encode()) & (ledger["harvestable_loss"] > 0)).sum()),
        "files": [str(p.name) for p in (pt, h5, mm)],
    }
