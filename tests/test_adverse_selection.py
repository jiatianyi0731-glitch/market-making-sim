"""M6 自检：知情交易者的价格冲击、PnL 拆分、"加宽 c 就能扭亏"。"""
from dataclasses import replace

import numpy as np

from mm_sim import AvellanedaStoikov, FixedSpread, InformedMarket, MarketParams, Widened, run

P0 = replace(MarketParams(), sigma=0.0)  # 去掉扩散，只剩知情冲击，便于精确检验


def test_all_informed_price_moves_exactly_against_inventory():
    """π=1、σ=0 时，每步价格变化恰好是 -κ·Δq：你买进价格就跌，卖出价格就涨。"""
    kappa = 0.3
    res = run(FixedSpread(0.5), P0, n_paths=300, seed=0,
              market=InformedMarket.factory(1.0, kappa))
    assert np.allclose(np.diff(res.S, axis=1), -kappa * np.diff(res.q, axis=1))


def test_pnl_split_identity():
    """终点 PnL = 价差收入 Σδ + 持仓盯市 Σ q_{t+1}·ΔS（对任何市场都成立）。"""
    res = run(AvellanedaStoikov(0.1), n_paths=300, seed=1,
              market=InformedMarket.factory(0.5, 2.0))
    inv = (res.q[:, 1:] * np.diff(res.S, axis=1)).sum(axis=1)
    assert np.allclose(res.inventory_pnl, inv)
    assert np.allclose(res.pnl[:, -1], res.spread_pnl + inv)


def test_no_informed_flow_means_no_impact():
    res = run(FixedSpread(0.5), P0, n_paths=200, seed=2,
              market=InformedMarket.factory(0.0, 5.0))
    assert np.allclose(res.S, P0.S0)


def test_fixed_spread_loses_when_cost_exceeds_spread_and_widening_fixes_it():
    pi, kappa = 0.5, 2.0          # c = πκ = 1.0 > δ = 0.75
    mkt = InformedMarket.factory(pi, kappa)
    loser = run(FixedSpread(0.75), n_paths=2000, seed=3, market=mkt)
    fixed = run(Widened(FixedSpread(0.75), pi * kappa), n_paths=2000, seed=3, market=mkt)
    assert loser.pnl[:, -1].mean() < 0
    assert fixed.pnl[:, -1].mean() > 0
    assert (loser.spread_pnl > 0).all()   # 价差照样赚到了，亏在持仓盯市上
