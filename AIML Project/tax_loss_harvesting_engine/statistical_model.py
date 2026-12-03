"""Unit II - Patsy interaction formulas, statsmodels WLS (liquidity variance), scikit-learn penalty tuning."""
import warnings

import numpy as np
import pandas as pd

import config as cfg

FORMULA = "realised_alpha ~ tax_saving * liquidity_score + tracking_cost + dividend_at_risk"


def add_tradeoff_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Tracking error of swapping lot i into its best replacement:
         te_i = ann_vol_i * sqrt(2 * (1 - rho_i))           (relative, annual)
         tracking_cost_i = te_i * market_value_i             ($ of active risk)
    plus liquidity cost and expected (pre-penalty) tax alpha."""
    rho = df["best_replacement_corr"].clip(0, 1)
    out = df.copy()
    out["tracking_error"] = df["ann_vol"] * np.sqrt(2.0 * (1.0 - rho))
    out["tracking_cost"] = out["tracking_error"] * df["market_value"]
    out["liquidity_cost"] = df["market_value"] * (1.0 - df["liquidity_score"]) * cfg.LIQ_COST_COEF
    out["expected_alpha"] = df["tax_saving"] - df["dividend_at_risk"] - out["liquidity_cost"]
    return out


def simulate_realised_alpha(df: pd.DataFrame, seed: int = 0, risk_aversion: float = cfg.RISK_AVERSION) -> pd.Series:
    """Synthetic 'observed' after-cost alpha (no real outcome data exists). Noise variance grows as liquidity
    falls -> heteroskedastic errors, which is exactly why WLS is used."""
    rng = np.random.default_rng(seed)
    sd = (1.0 - df["liquidity_score"] + 0.05) * df["market_value"] * 0.02
    return df["expected_alpha"] - risk_aversion * df["tracking_cost"] + rng.normal(0, 1, len(df)) * sd


def liquidity_weights(liq: pd.Series) -> np.ndarray:
    """Var(eps_i) ~ (1 - liquidity_i + 0.05)^2  =>  WLS weight = 1 / variance."""
    return 1.0 / (1.0 - liq.to_numpy() + 0.05) ** 2


def _grid_search(name, estimator, grid, X, y, w, seed):
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    pipe = Pipeline([("scale", StandardScaler()), ("model", estimator)])
    cv = KFold(n_splits=max(3, min(5, len(y) // 10)), shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, {f"model__{k}": v for k, v in grid.items()}, cv=cv,
                      scoring="neg_mean_squared_error", n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs.fit(X, y, model__sample_weight=w)
    return name, gs


def fit_tax_alpha_model(df: pd.DataFrame, seed: int = 0):
    """Returns (df_with_predictions, info). Skips gracefully (status='skipped') if data is insufficient."""
    out = add_tradeoff_columns(df) if "tracking_cost" not in df else df.copy()
    out["predicted_tax_alpha"] = out["expected_alpha"]  # analytic fallback / baseline
    cand = out[out["unrealized_loss"] < 0].copy()
    if len(cand) < cfg.MIN_MODEL_ROWS:
        return out, {"status": "skipped", "reason": f"only {len(cand)} loss-making lots (< {cfg.MIN_MODEL_ROWS} needed)"}
    import patsy
    import statsmodels.api as sm
    from sklearn.linear_model import ElasticNet, Ridge

    cand["realised_alpha"] = simulate_realised_alpha(cand, seed)
    y, X = patsy.dmatrices(FORMULA, data=cand, return_type="dataframe")
    if np.linalg.matrix_rank(X.to_numpy()) < X.shape[1]:
        return out, {"status": "skipped", "reason": "design matrix is rank deficient"}
    w = liquidity_weights(cand["liquidity_score"])
    ols = sm.OLS(y, X).fit()
    wls = sm.WLS(y, X, weights=w).fit()
    Xn, yv = X.drop(columns="Intercept"), y.to_numpy().ravel()
    scale = float(yv.std()) or 1.0
    searches = [
        _grid_search("Ridge", Ridge(), {"alpha": np.logspace(-3, 3, 13)}, Xn, yv / scale, w, seed),
        _grid_search("ElasticNet", ElasticNet(max_iter=20000), {"alpha": np.logspace(-4, 0, 9), "l1_ratio": [0.1, 0.5, 0.9]},
                     Xn, yv / scale, w, seed),
    ]
    best_name, best = max(searches, key=lambda s: s[1].best_score_)
    out.loc[cand.index, "predicted_tax_alpha"] = best.predict(Xn) * scale
    info = {
        "status": "fitted", "n_obs": int(len(cand)), "formula": FORMULA,
        "ols_r2": float(ols.rsquared), "wls_r2": float(wls.rsquared),
        "wls_params": {k: float(v) for k, v in wls.params.items()},
        "wls_pvalues": {k: float(v) for k, v in wls.pvalues.items()},
        "grid_search": {n: {"best_params": {k.replace("model__", ""): float(v) for k, v in g.best_params_.items()},
                            "cv_rmse": float(np.sqrt(-g.best_score_) * scale)} for n, g in searches},
        "selected_model": best_name,
    }
    return out, info


def tradeoff_frontier(df: pd.DataFrame, lambdas=None) -> pd.DataFrame:
    """Tax-alpha vs tracking-error frontier. For each penalty lambda harvest lot i iff
         expected_alpha_i - lambda * tracking_cost_i > 0 (and no wash-sale risk).
    Portfolio TE assumes independent replacement residuals: sqrt(sum (te_i * mv_i)^2) / total MV."""
    lambdas = np.linspace(0, 3, 16) if lambdas is None else lambdas
    cand = (df["unrealized_loss"] < 0) & (~df["wash_sale_risk"])
    total_mv = df["market_value"].sum()
    rows = []
    for lam in lambdas:
        sel = cand & (df["expected_alpha"] - lam * df["tracking_cost"] > 0)
        alpha = float(df.loc[sel, "expected_alpha"].sum())
        te = float(np.sqrt((df.loc[sel, "tracking_cost"] ** 2).sum()) / total_mv)
        rows.append({"lambda": float(lam), "n_lots": int(sel.sum()), "tax_alpha": alpha,
                     "tax_alpha_pct": alpha / total_mv, "tracking_error": te})
    return pd.DataFrame(rows)


def alpha_attribution(df: pd.DataFrame, lam: float = cfg.RISK_AVERSION) -> pd.DataFrame:
    """Per-asset-class attribution of selected harvests: gross saving - dividends - liquidity cost - TE penalty."""
    cand = (df["unrealized_loss"] < 0) & (~df["wash_sale_risk"])
    sel = df[cand & (df["expected_alpha"] - lam * df["tracking_cost"] > 0)]
    g = sel.assign(penalty=lam * sel["tracking_cost"]).groupby("asset_class").agg(
        gross_tax_saving=("tax_saving", "sum"), dividends_forgone=("dividend_at_risk", "sum"),
        liquidity_cost=("liquidity_cost", "sum"), tracking_penalty=("penalty", "sum"))
    g["net_tax_alpha"] = g["gross_tax_saving"] - g["dividends_forgone"] - g["liquidity_cost"] - g["tracking_penalty"]
    return g.reset_index()
