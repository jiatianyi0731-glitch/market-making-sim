"""M7 自检：接口形状、奖励累加、和 simulator.run 逐步一致."""
import numpy as np
import pytest

from mm_sim import (AvellanedaStoikov, FixedSpread, InformedMarket, MarketMakingEnv,
                    MarketParams, rollout, run)


def test_reset_and_step_shapes():
    env = MarketMakingEnv(seed=0)
    obs = env.reset()
    assert obs.shape == (3,)
    assert obs[0] == 0 and obs[1] == 1.0 and obs[2] == env.params.sigma
    obs, r, done = env.step([0.7, 0.7])
    assert obs.shape == (3,) and isinstance(r, float) and done is False
    assert np.isclose(obs[1], 1 - 1 / env.params.n_steps)


def test_episode_ends_and_requires_reset():
    env = MarketMakingEnv(seed=0)
    env.reset()
    for i in range(env.params.n_steps):
        _, _, done = env.step([1.0, 1.0])
        assert done == (i == env.params.n_steps - 1)
    with pytest.raises(RuntimeError):
        env.step([1.0, 1.0])


@pytest.mark.parametrize("strategy,market", [
    (FixedSpread(0.75), None),
    (AvellanedaStoikov(0.1, q_max=5), None),
    (AvellanedaStoikov(0.1), InformedMarket.factory(0.5, 2.0)),
])
def test_env_matches_simulator_path_by_path(strategy, market):
    """同一个 seed，env 用策略跑一个 episode 要和 run(n_paths=1) 完全一致；
    无库存惩罚时总奖励 = 终点 PnL。"""
    kw = {} if market is None else {"market": market}
    q_max = getattr(strategy, "q_max", None)
    env = MarketMakingEnv(q_max=q_max, **kw)
    out = rollout(env, strategy, seed=123)
    sim = run(strategy, n_paths=1, seed=123, **kw)
    assert np.isclose(out["final_pnl"], sim.pnl[0, -1])
    assert out["final_q"] == sim.q[0, -1]
    assert np.isclose(out["total_reward"], out["final_pnl"])


def test_inventory_penalty_reduces_reward():
    p = MarketParams()
    plain = rollout(MarketMakingEnv(p), FixedSpread(0.5), seed=1)
    penal = rollout(MarketMakingEnv(p, inventory_penalty=0.01), FixedSpread(0.5), seed=1)
    assert np.isclose(plain["final_pnl"], penal["final_pnl"])  # 惩罚只影响奖励，不影响交易
    assert penal["total_reward"] < plain["total_reward"]


def test_q_max_enforced_in_env():
    env = MarketMakingEnv(q_max=2, seed=4)
    env.reset()
    done, max_q = False, 0
    while not done:
        _, _, done = env.step([0.0, 5.0])  # 拼命买、几乎不卖
        max_q = max(max_q, env.q)
    assert max_q == 2


def test_nan_side_never_fills():
    env = MarketMakingEnv(seed=5)
    env.reset()
    done = False
    while not done:
        _, _, done = env.step([np.nan, 0.5])
        assert not env.last_info["bid_fill"]
    assert env.q <= 0
