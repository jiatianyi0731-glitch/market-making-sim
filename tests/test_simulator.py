"""M3 自检：会计恒等式、零波动下的精确盈亏、库存上限."""
from dataclasses import replace

import numpy as np

from mm_sim import FixedSpread, MarketParams, run


def test_accounting_identity():
    res = run(FixedSpread(0.8), n_paths=200, seed=0)
    assert np.allclose(res.pnl, res.cash + res.q * res.S)
    assert np.array_equal(res.q[:, -1], res.n_bid_fills - res.n_ask_fills)


def test_zero_vol_pnl_equals_spread_times_fills():
    """价格不动时，每笔成交恰好赚 δ，库存不贡献盈亏。"""
    p = replace(MarketParams(), sigma=0.0)
    d = 0.8
    res = run(FixedSpread(d), p, n_paths=200, seed=0)
    assert np.allclose(res.pnl[:, -1], d * (res.n_bid_fills + res.n_ask_fills))


def test_wider_spread_fewer_fills_more_per_fill():
    """M2/M3：价差越宽，成交越少，但单笔赚得越多。"""
    p = replace(MarketParams(), sigma=0.0)
    narrow = run(FixedSpread(0.5), p, n_paths=500, seed=0)
    wide = run(FixedSpread(2.0), p, n_paths=500, seed=0)
    fills = lambda r: (r.n_bid_fills + r.n_ask_fills).sum()
    assert fills(wide) < fills(narrow)
    assert wide.pnl[:, -1].sum() / fills(wide) > narrow.pnl[:, -1].sum() / fills(narrow)


def test_inventory_limit_respected():
    res = run(FixedSpread(0.5, q_max=3), n_paths=300, seed=0)
    assert np.abs(res.q).max() <= 3
    at_long_limit = res.q[:, :-1] >= 3
    assert np.isnan(res.delta_bid[at_long_limit]).all()
