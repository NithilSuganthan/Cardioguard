import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
from lib import ANFIS, ga_select, Prep

def toy(n=200, seed=0):
    rng = np.random.RandomState(seed); X = rng.randn(n, 6)
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.randn(n) > 0).astype(int); return X, y

def test_anfis_output_range_and_rules():
    X, y = toy(); m = ANFIS().fit(X[:, :3], y); p = m.predict(X[:, :3])
    assert p.shape == (200,) and p.min() >= 0 and p.max() <= 1 and len(m.rules) == 8

def test_ga_returns_valid_subset():
    X, y = toy(); sel, _ = ga_select(X, y, seed=0, pop=6, gens=2)
    assert 1 <= len(sel) <= 6 and set(sel) <= set(range(6))

def test_prep_no_nan():
    X, _ = toy(); X[0, 0] = np.nan; assert not np.isnan(Prep().fit(X).t(X)).any()
