"""M1 / M2 自检."""
import numpy as np

from mm_sim import Market, MarketParams, fill_probability, simulate_mid_paths


def test_terminal_variance_matches_sigma2_T():
    """M1：1000 条路径，终点方差 ≈ σ²·(n_steps·Δt)。

    1000 个样本的方差估计相对误差约 √(2/999) ≈ 4.5%，用 15%（约 3 个标准误）做容差。
    """
    p = MarketParams()
    paths = simulate_mid_paths(p.S0, p.sigma, p.dt, p.n_steps, 1000, np.random.default_rng(1))
    expected = p.sigma ** 2 * p.n_steps * p.dt
    assert paths.shape == (1000, p.n_steps + 1)
    assert np.allclose(paths[:, 0], p.S0)
    assert abs(paths[:, -1].mean() - p.S0) < 4 * np.sqrt(expected / 1000)
    assert np.isclose(paths[:, -1].var(ddof=1), expected, rtol=0.15)


def test_fill_probability_decreases_with_distance():
    """M2：δ 越大，成交率越低。"""
    p = MarketParams()
    deltas = np.linspace(0.1, 5, 50)
    probs = fill_probability(deltas, p.A, p.k, p.dt)
    assert np.all(np.diff(probs) < 0)
    assert np.all((probs >= 0) & (probs <= 1))


def test_empirical_fill_rate_matches_model():
    p = MarketParams()
    market = Market(p, np.random.default_rng(2))
    for d in [0.25, 1.0, 2.0]:
        delta = np.full(200_000, d)
        bid, ask = market.sample_fills(delta, delta)
        expected = p.A * np.exp(-p.k * d) * p.dt
        assert np.isclose(bid.mean(), expected, rtol=0.05)
        assert np.isclose(ask.mean(), expected, rtol=0.05)


def test_unquoted_side_never_fills():
    market = Market(MarketParams(), np.random.default_rng(3))
    bid, ask = market.sample_fills(np.full(10_000, np.nan), np.zeros(10_000))
    assert not bid.any()
    assert ask.any()
