"""Unit IV - Matplotlib/Seaborn visualisations (headless backend, saved to outputs/)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import config as cfg


def plot_efficient_frontier(frontier, path=cfg.OUT_DIR / "efficient_frontier.png", chosen_lambda=cfg.RISK_AVERSION):
    """Tax-alpha vs tracking-error frontier (each point = one penalty lambda)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(frontier["tracking_error"] * 100, frontier["tax_alpha_pct"] * 100, "-", color="grey", zorder=1)
    sc = ax.scatter(frontier["tracking_error"] * 100, frontier["tax_alpha_pct"] * 100,
                    c=frontier["lambda"], cmap="viridis", s=60, zorder=2)
    pick = frontier.iloc[(frontier["lambda"] - chosen_lambda).abs().argmin()]
    ax.scatter([pick["tracking_error"] * 100], [pick["tax_alpha_pct"] * 100], s=220, facecolors="none",
               edgecolors="red", linewidths=2, label=f"chosen lambda = {pick['lambda']:.1f}", zorder=3)
    fig.colorbar(sc, ax=ax, label="tracking-error penalty (lambda)")
    ax.set(xlabel="Tracking error (% of portfolio)", ylabel="Tax alpha (% of portfolio)",
           title="Efficient frontier: tax alpha vs tracking error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def plot_attribution(attr, path=cfg.OUT_DIR / "tax_alpha_attribution.png"):
    """Seaborn bars: gross saving and each cost component per asset class, plus net tax alpha."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    long = attr.melt(id_vars="asset_class", var_name="component", value_name="usd")
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=long, x="asset_class", y="usd", hue="component", ax=ax)
    ax.set(xlabel="Asset class", ylabel="USD", title="Tax-alpha attribution by asset class")
    ax.axhline(0, color="black", lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def plot_training_curve(history, path=cfg.OUT_DIR / "allocation_training_curve.png"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["train_loss"], label="train")
    ax.plot(history["val_loss"], label="validation")
    ax.set(xlabel="Epoch", ylabel="MSE", title="Allocation network training", yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)
