"""Unit V - PyTorch supervised allocation network ("amortised optimiser").

Teacher: for each account the optimal tilt  w* = argmax_w  w.g - (lam/2)||w - target||^2  on the simplex, where
g_c = harvestable tax saving per $ in asset class c (a tax-alpha signal). A neural net learns account features
-> w*, so allocations can be produced in one forward pass for millions of accounts.
Device: Apple-Silicon MPS if available, else CPU (CUDA is never assumed)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import config as cfg
from rebalance_engine import attach_dividends, evaluate_lots, load_benchmark, load_dividends
from synthetic_data import make_lots_for_accounts

CLASSES = list(cfg.CLASS_TICKERS)
LAMBDA = 0.5


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def account_features(lots: pd.DataFrame) -> np.ndarray:
    """9 features/account: current class weights (4), tax-saving per $ by class (4), mv-weighted liquidity (1)."""
    d = lots.assign(liq_mv=lots["liquidity_score"] * lots["market_value"])
    tot = d.groupby("account_id")["market_value"].sum()
    mv = d.pivot_table(index="account_id", columns="asset_class", values="market_value", aggfunc="sum", fill_value=0.0).reindex(columns=CLASSES, fill_value=0.0)
    ts = d.pivot_table(index="account_id", columns="asset_class", values="tax_saving", aggfunc="sum", fill_value=0.0).reindex(columns=CLASSES, fill_value=0.0)
    w = mv.div(tot, axis=0)
    g = (ts / mv.replace(0, np.nan)).fillna(0.0)
    liq = (d.groupby("account_id")["liq_mv"].sum() / tot).to_frame("liq")
    return np.hstack([w.to_numpy(), g.to_numpy(), liq.to_numpy()]).astype(np.float32)


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Row-wise Euclidean projection onto the probability simplex."""
    u = -np.sort(-v, axis=1)
    css = np.cumsum(u, axis=1) - 1.0
    k = np.arange(1, v.shape[1] + 1)
    rho = (u - css / k > 0).sum(axis=1)
    theta = css[np.arange(len(v)), rho - 1] / rho
    return np.maximum(v - theta[:, None], 0.0)


def teacher_allocation(features: np.ndarray, target: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    g = features[:, 4:8].astype(np.float64)
    return project_simplex(target[None, :] + g / lam).astype(np.float32)


def utility(w: np.ndarray, features: np.ndarray, target: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    g = features[:, 4:8]
    return (w * g).sum(1) - 0.5 * lam * ((w - target[None, :]) ** 2).sum(1)


class AllocationNet(nn.Module):
    def __init__(self, n_in: int = 9, hidden: int = 64, n_out: int = 4):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        return torch.softmax(self.body(x), dim=-1)


def make_dataset(n_accounts: int, seed: int, start_id: int = 0):
    ids = np.arange(start_id, start_id + n_accounts)
    lots = evaluate_lots(attach_dividends(make_lots_for_accounts(ids, 4, seed, label_ids=False), load_dividends()))
    X = account_features(lots)
    bench = load_benchmark()
    target = bench.set_index("asset_class").loc[CLASSES, "target_weight"].to_numpy(np.float32)
    return X, teacher_allocation(X, target), target


def train_and_evaluate(n_train=20_000, n_test=5_000, epochs=60, batch_size=256, lr=3e-3, seed=0,
                       device="auto", out_dir=cfg.OUT_DIR) -> dict:
    torch.manual_seed(seed)
    dev = pick_device(device)
    Xtr, Ytr, target = make_dataset(n_train, seed=101)
    Xte, Yte, _ = make_dataset(n_test, seed=202, start_id=1_000_000)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    norm = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    xtr, ytr, xte, yte = norm(Xtr), torch.tensor(Ytr), norm(Xte), torch.tensor(Yte)
    model = AllocationNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    hist = {"train_loss": [], "val_loss": []}
    xte_d, yte_d = xte.to(dev), yte.to(dev)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        total = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = xtr[idx].to(dev), ytr[idx].to(dev)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            hist["train_loss"].append(total / len(xtr))
            hist["val_loss"].append(loss_fn(model(xte_d), yte_d).item())
    model.eval()
    with torch.no_grad():
        pred = model(xte_d).cpu().numpy()
    uni = lambda w: float(utility(w, Xte, target).mean())
    metrics = {
        "device": str(dev), "epochs": epochs, "n_train_accounts": n_train, "n_test_accounts": n_test,
        "initial_val_mse": hist["val_loss"][0], "final_train_mse": hist["train_loss"][-1],
        "final_val_mse": hist["val_loss"][-1], "test_mae_weights": float(np.abs(pred - Yte).mean()),
        "mean_utility_network": uni(pred), "mean_utility_teacher": uni(Yte),
        "mean_utility_hold_target": uni(np.tile(target, (len(Xte), 1))),
        "mean_utility_hold_current": uni(Xte[:, :4]),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd}, out / "allocation_net.pt")
    (out / "allocation_metrics.json").write_text(json.dumps(metrics, indent=2))
    return {"metrics": metrics, "history": hist}


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate()["metrics"], indent=2))
