"""Unit III - Advanced NumPy, strides, ufuncs & Numba."""
from datetime import date

import numpy as np
import pandas as pd
from numba import guvectorize

import config as cfg

NO_SALE = -(2 ** 62)  # sentinel epoch-day for "never sold"


def epoch_days(dates) -> np.ndarray:
    """Dates (Series/array, NaT allowed) -> int64 days since 1970-01-01; NaT -> NO_SALE."""
    d = pd.to_datetime(pd.Series(dates))
    arr = d.to_numpy().astype("datetime64[D]").astype(np.int64)
    return np.where(d.isna().to_numpy(), NO_SALE, arr).astype(np.int64)


@guvectorize(["void(int64[:], int64, int64, int8[:])"], "(n),(),()->(n)", nopython=True, cache=True)
def wash_window_mask(sale_days, ref_day, window, out):
    """Numba generalised ufunc: out[i] = 1 if |ref_day - sale_days[i]| <= window (and a sale exists)."""
    for i in range(sale_days.shape[0]):
        if sale_days[i] == -4611686018427387904:  # NO_SALE
            out[i] = 0
        else:
            diff = ref_day - sale_days[i]
            if diff < 0:
                diff = -diff
            out[i] = 1 if diff <= window else 0


def wash_window_mask_reference(last_sale_dates, as_of=cfg.AS_OF_DATE, window=cfg.WASH_DAYS) -> np.ndarray:
    """Plain-Python reference implementation using datetime.date (used to verify the Numba kernel)."""
    ref = pd.Timestamp(as_of).date()
    out = np.zeros(len(last_sale_dates), dtype=np.int8)
    for i, v in enumerate(last_sale_dates):
        if pd.isna(v):
            continue
        d = pd.Timestamp(v).date()
        out[i] = 1 if abs((ref - d).days) <= window else 0
    return out


def wash_mask(last_sale_dates, as_of=cfg.AS_OF_DATE, window=cfg.WASH_DAYS) -> np.ndarray:
    ref_day = int(pd.Timestamp(as_of).to_datetime64().astype("datetime64[D]").astype(np.int64))
    return wash_window_mask(epoch_days(last_sale_dates), ref_day, window)


def replacement_correlation_matrix(returns: np.ndarray) -> np.ndarray:
    """Pairwise correlation of lot return series (rows = lots) built with ufunc.outer:
        corr_ij = (E[r_i r_j] - mu_i mu_j) / (sd_i sd_j)
    where mu_i mu_j and sd_i sd_j are np.multiply.outer products."""
    r = np.asarray(returns, dtype=np.float64)
    n_obs = r.shape[1]
    mu, sd = r.mean(axis=1), r.std(axis=1)
    cov = (r @ r.T) / n_obs - np.multiply.outer(mu, mu)
    denom = np.multiply.outer(sd, sd)
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
    return np.clip(corr, -1.0, 1.0)


def replacement_candidates(corr, ticker_codes, class_codes, threshold=cfg.REPLACEMENT_CORR_MIN) -> np.ndarray:
    """Boolean matrix: j can replace i if highly correlated, same asset class, but a DIFFERENT ticker
    (same ticker would be 'substantially identical' => wash sale)."""
    diff_ticker = np.not_equal.outer(ticker_codes, ticker_codes)
    same_class = np.equal.outer(class_codes, class_codes)
    return (corr >= threshold) & diff_ticker & same_class


def rolling_windows(x: np.ndarray, w: int) -> np.ndarray:
    """Zero-copy (len-w+1, w) rolling view of a 1-D array using strides."""
    x = np.ascontiguousarray(x)
    shape = (x.shape[0] - w + 1, w)
    return np.lib.stride_tricks.as_strided(x, shape=shape, strides=(x.strides[0], x.strides[0]), writeable=False)


def bucket_lots(losses: np.ndarray, n_buckets: int = 4):
    """Sort lots by harvestable loss (desc), split into buckets with np.array_split, slice with np.take."""
    order = np.argsort(-np.asarray(losses), kind="stable")
    buckets = np.array_split(order, n_buckets)
    return [{"bucket": k, "lot_idx": idx, "losses": np.take(losses, idx)} for k, idx in enumerate(buckets)]


def replacement_features(df: pd.DataFrame, returns_by_ticker: dict, threshold=cfg.REPLACEMENT_CORR_MIN):
    """Attach best replacement correlation + annualised vol per lot. Returns (df, corr, eligible)."""
    R = np.vstack([returns_by_ticker[t] for t in df["ticker"]])
    corr = replacement_correlation_matrix(R)
    elig = replacement_candidates(corr, pd.factorize(df["ticker"])[0], pd.factorize(df["asset_class"])[0], threshold)
    best = np.where(elig, corr, 0.0).max(axis=1)
    out = df.assign(best_replacement_corr=best, ann_vol=R.std(axis=1) * np.sqrt(252))
    return out, corr, elig
