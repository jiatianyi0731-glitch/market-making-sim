"""M4 自检：AvellanedaStoikov.quote 实现之前，这些测试会显示为 skipped。"""
import numpy as np
import pytest

from mm_sim import AvellanedaStoikov, FixedSpread, MarketParams

P = MarketParams()


def _quote(strat, t, q):
    S = np.full(len(q), P.S0)
    try:
        return strat.quote(t, S, np.asarray(q), P)
    except NotImplementedError:
        pytest.skip("M4: AvellanedaStoikov.quote 还没实现")


def test_fixed_spread_is_constant():
    db, da = FixedSpread(1.0).quote(0, np.full(4, 100.0), np.array([-5, 0, 3, 9]), P)
    assert np.all(db == 1.0) and np.all(da == 1.0)


def test_as_symmetric_at_zero_inventory_and_matches_formula():
    g = 0.1
    db, da = _quote(AvellanedaStoikov(g), 0, [0])
    tau = P.time_left(0)
    expected = g * P.sigma ** 2 * tau + 2 / g * np.log(1 + g / P.k)
    assert np.isclose(db[0], da[0])
    assert np.isclose(db[0] + da[0], expected)


def test_as_long_inventory_skews_quotes_down():
    """多头时报价整体下移：买单更远（少买），卖单更近（多卖）。"""
    db, da = _quote(AvellanedaStoikov(0.1), 0, [5])
    assert db[0] > da[0]
    db, da = _quote(AvellanedaStoikov(0.1), 0, [-5])
    assert db[0] < da[0]


def test_as_spread_narrows_toward_end():
    s = AvellanedaStoikov(0.1)
    db0, da0 = _quote(s, 0, [0])
    db1, da1 = _quote(s, P.n_steps - 1, [0])
    assert db1[0] + da1[0] < db0[0] + da0[0]


def test_as_inventory_limit():
    db, da = _quote(AvellanedaStoikov(0.1, q_max=5), 0, [5, -5, 0])
    assert np.isnan(db[0]) and not np.isnan(da[0])
    assert np.isnan(da[1]) and not np.isnan(db[1])
