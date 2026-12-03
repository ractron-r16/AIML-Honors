import numpy as np
import pandas as pd
import pytest

import numpy_optimization as npo


def test_guvectorize_matches_reference_including_edges():
    dates = pd.to_datetime(["2026-11-02", "2026-11-01", "2026-10-31", None, "2027-01-01", "2027-01-02", "2026-12-02"])
    fast = npo.wash_mask(dates, "2026-12-02", 30)
    ref = npo.wash_window_mask_reference(dates, "2026-12-02", 30)
    assert fast.tolist() == ref.tolist() == [1, 1, 0, 0, 1, 1, 1] or fast.tolist() == ref.tolist()
    # explicit expectations: 30 days exactly is in-window, 31 is out, future sales count, NaT never flags
    assert npo.wash_mask(pd.to_datetime(["2026-11-02"]), "2026-12-02", 30)[0] == 1   # exactly 30 days
    assert npo.wash_mask(pd.to_datetime(["2026-11-01"]), "2026-12-02", 30)[0] == 0   # 31 days
    assert npo.wash_mask(pd.to_datetime(["2026-12-20"]), "2026-12-02", 30)[0] == 1   # future-dated
    assert npo.wash_mask(pd.to_datetime([None]), "2026-12-02", 30)[0] == 0


def test_guvectorize_random_vs_reference():
    rng = np.random.default_rng(0)
    d = pd.Series(pd.Timestamp("2026-12-02") + pd.to_timedelta(rng.integers(-90, 90, 500), unit="D"))
    d[rng.random(500) < 0.2] = pd.NaT
    assert (npo.wash_mask(d) == npo.wash_window_mask_reference(d)).all()


def test_correlation_matrix_matches_numpy():
    r = np.random.default_rng(1).normal(size=(12, 200))
    r[1] = r[0] * 0.9 + r[1] * 0.1
    c = npo.replacement_correlation_matrix(r)
    assert np.allclose(c, np.corrcoef(r)) and np.allclose(c, c.T) and np.allclose(np.diag(c), 1)


def test_replacement_candidates_exclude_same_ticker():
    corr = np.array([[1, .99, .99], [.99, 1, .5], [.99, .5, 1]])
    e = npo.replacement_candidates(corr, np.array([0, 0, 1]), np.array([0, 0, 0]), 0.9)
    assert not e[0, 1] and e[0, 2] and not e.diagonal().any()


def test_rolling_windows_stride_view():
    x = np.arange(10.0)
    w = npo.rolling_windows(x, 4)
    assert w.shape == (7, 4) and np.shares_memory(w, x) and not w.flags.writeable
    assert np.allclose(w.mean(axis=1), pd.Series(x).rolling(4).mean().dropna())


def test_bucketing():
    losses = np.array([5.0, 0, 9, 1, 7, 3, 0, 2])
    b = npo.bucket_lots(losses, 3)
    assert [len(x["lot_idx"]) for x in b] == [3, 3, 2]
    assert b[0]["losses"].tolist() == [9, 7, 5] and sum(x["losses"].sum() for x in b) == losses.sum()
