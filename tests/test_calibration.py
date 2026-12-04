"""校准代码的自检：用参数已知的合成成交数据，检验估计量能还原 A、k，markout 符号正确。"""
import numpy as np

from mm_sim.calibration import (Trades, excursions, fill_intensity_curve, fit_exponential,
                                markout, realized_vol_bps)

MID = 10_000.0


def synthetic_trades(A=0.3, k=1.2, hours=6.0, noise_rate=20.0, sigma_bps=0.0, seed=0):
    """主动单按强度 A 到达（买卖各一半方向各自强度 A），每笔扫到中间价外 D~Exp(k) bps；
    另有大量"打在盘口"的噪声成交（价格 = 中间价），让最近成交价 ≈ 中间价。
    sigma_bps > 0 时中间价做布朗运动（bps/√秒）。"""
    rng = np.random.default_rng(seed)
    T = hours * 3600
    parts = []
    for side in (True, False):
        n = rng.poisson(A * T)
        t = np.sort(rng.uniform(0, T, n))
        d = rng.exponential(1 / k, n)
        parts.append((t, d, np.full(n, side)))
    n_noise = rng.poisson(noise_rate * T)
    parts.append((np.sort(rng.uniform(0, T, n_noise)), np.zeros(n_noise), rng.random(n_noise) < 0.5))
    t = np.concatenate([p[0] for p in parts])
    d = np.concatenate([p[1] for p in parts])
    side = np.concatenate([p[2] for p in parts])
    o = np.argsort(t, kind="stable")
    t, d, side = t[o], d[o], side[o]
    if sigma_bps > 0:
        grid = np.arange(0, T + 1)
        path = np.cumsum(np.r_[0, rng.normal(0, sigma_bps, len(grid) - 1)])
        mid = MID * (1 + np.interp(t, grid, path) * 1e-4)
    else:
        mid = np.full(len(t), MID)
    price = mid * (1 + np.where(side, d, -d) * 1e-4)
    return Trades(t=t + 1e9, price=price, qty=np.ones(len(t)), buyer_taker=side)


def test_recovers_A_and_k():
    tr = synthetic_trades(A=0.3, k=1.2)
    deltas = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
    up, down = excursions(tr, 0.2)
    p, lam = fill_intensity_curve(np.r_[up, down], 0.2, deltas)
    fit = fit_exponential(deltas, lam, p)
    assert abs(fit.k - 1.2) / 1.2 < 0.1
    assert abs(fit.A - 0.3) / 0.3 < 0.15


def test_markout_without_information_earns_delta():
    """中间价不动、成交不带信息：成交后盯市每笔正好赚 δ（符号约定正确）。"""
    tr = synthetic_trades(A=0.3, k=1.2, hours=2)
    deltas = np.array([0.5, 1.0, 2.0])
    prof, cnt = markout(tr, deltas, np.array([1.0, 10.0]), window=1.0)
    assert (cnt > 100).all()
    assert np.allclose(prof, deltas[:, None], atol=0.02)


def test_realized_vol_matches_brownian_input():
    tr = synthetic_trades(A=0.3, k=1.2, hours=6, sigma_bps=0.8, seed=1)
    assert abs(realized_vol_bps(tr, 5.0) - 0.8) < 0.08


def test_no_taker_on_one_side_means_no_fill():
    t = np.arange(0, 100, 0.01) + 1e9
    tr = Trades(t=t, price=np.full(len(t), MID), qty=np.ones(len(t)),
                buyer_taker=np.zeros(len(t), bool))       # 只有主动卖单
    up, down = excursions(tr, 1.0)
    assert np.isneginf(up).all()
    assert (down == 0).all()
