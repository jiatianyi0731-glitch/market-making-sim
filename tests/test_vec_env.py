"""RL 线：向量化环境和原环境逐步一致."""
import numpy as np
import pytest

from mm_sim import InformedMarket, MarketMakingEnv, run, AvellanedaStoikov
from mm_sim.vec_env import VecMarketMakingEnv


@pytest.mark.parametrize("market,q_max", [(None, None), (InformedMarket.factory(0.5, 2.0), 3)])
def test_vec_env_n1_matches_env_step_by_step(market, q_max):
    kw = {} if market is None else {"market": market}
    env = MarketMakingEnv(inventory_penalty=0.01, q_max=q_max, **kw)
    venv = VecMarketMakingEnv(1, inventory_penalty=0.01, q_max=q_max, **kw)
    obs, vobs = env.reset(seed=7), venv.reset(seed=7)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        assert np.allclose(obs, vobs[0])
        a = rng.uniform(0, 2, size=2)
        if rng.random() < 0.1:
            a[rng.integers(2)] = np.nan
        obs, r, done = env.step(a)
        vobs, vr, vdone, _ = venv.step(a[:1], a[1:])
        assert np.isclose(r, vr[0]) and done == vdone
        assert env.q == venv.q[0] and np.isclose(env.pnl, venv.pnl[0])
    assert np.allclose(obs, vobs[0])


def test_vec_env_batch_matches_simulator():
    """n_envs 条路径一起跑 A-S，和 simulator.run(n_paths) 的终点 PnL 完全一样。"""
    strat = AvellanedaStoikov(0.1)
    n = 64
    venv = VecMarketMakingEnv(n)
    venv.reset(seed=3)
    done = False
    while not done:
        db, da = strat.quote(venv.t, venv.S, venv.q, venv.params)
        _, _, done, _ = venv.step(db, da)
    sim = run(strat, n_paths=n, seed=3)
    assert np.allclose(venv.pnl, sim.pnl[:, -1])
    assert np.array_equal(venv.q, sim.q[:, -1])
