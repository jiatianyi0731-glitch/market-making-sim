"""RL 线：DP 上限、表格 Q-learning agent 的自检."""
import numpy as np
import pytest

from mm_sim import (AvellanedaStoikov, FixedSpread, InformedMarket, MarketMakingEnv,
                    MarketParams, rollout)
from mm_sim.dp import DPPolicy, policy_value
from mm_sim.rl import DEFAULT_LEVELS, TabularQAgent, TrainConfig, train_q_learning
from mm_sim.vec_env import VecMarketMakingEnv

P = MarketParams()


def _mc_mean(quote_fn, env_kwargs, n=20_000, seed=0):
    venv = VecMarketMakingEnv(n, **env_kwargs)
    venv.reset(seed=seed)
    total, done = np.zeros(n), False
    while not done:
        db, da = quote_fn(venv.q, venv.t)
        _, r, done, _ = venv.step(db, da)
        total += r
    return total.mean(), total.std(ddof=1) / np.sqrt(n)


@pytest.mark.parametrize("pi", [0.0, 0.5])
def test_policy_value_matches_monte_carlo(pi):
    """精确期望奖励（解析）和蒙特卡洛在 4 个标准误以内一致：两种市场、库存会漂移的非对称报价。"""
    kw = {"inventory_penalty": 0.01}
    if pi:
        kw["market"] = InformedMarket.factory(pi, 2.0)
    strat = AvellanedaStoikov(0.1)

    def as_quotes(q, t):
        return strat.quote(t, np.full(np.shape(q), P.S0), np.asarray(q), P)

    exact = policy_value(as_quotes, inventory_penalty=0.01, informed_share=pi, impact=2.0)[0, 30]
    mc, se = _mc_mean(as_quotes, kw)
    assert abs(exact - mc) < 4 * se


@pytest.mark.parametrize("pi", [0.0, 0.5])
def test_dp_is_an_upper_bound_on_its_action_grid(pi):
    """DP 最优值 = 它自己策略的精确值，并且不低于同一网格上的任何固定报价。"""
    dp = DPPolicy(DEFAULT_LEVELS, DEFAULT_LEVELS, informed_share=pi, impact=2.0)
    assert np.isclose(dp.value, policy_value(dp.quotes, informed_share=pi, impact=2.0)[0, 30])
    for b in DEFAULT_LEVELS:
        for a in DEFAULT_LEVELS:
            v = policy_value(lambda q, t: (b, a), informed_share=pi, impact=2.0)[0, 30]
            assert v <= dp.value + 1e-9


def test_dp_quotes_skew_with_inventory():
    """多头时卖单更近、买单更远；知情市场里空仓的价差更宽。"""
    plain = DPPolicy(DEFAULT_LEVELS, DEFAULT_LEVELS)
    informed = DPPolicy(DEFAULT_LEVELS, DEFAULT_LEVELS, informed_share=0.5, impact=2.0)
    db, da = plain.quotes(np.array([3]), 0)
    assert db[0] > da[0]
    db, da = plain.quotes(np.array([-3]), 0)
    assert db[0] < da[0]
    assert sum(informed.quotes(np.array([0]), 0)) > sum(plain.quotes(np.array([0]), 0))


def test_agent_action_decoding_and_rollout_interface():
    agent = TabularQAgent()
    assert agent.n_actions == len(DEFAULT_LEVELS) ** 2
    a = 2 * len(DEFAULT_LEVELS) + 4
    agent.Q[:, :, a] = 1.0                      # 所有状态都选动作 a
    assert agent.bid_of[a] == DEFAULT_LEVELS[2] and agent.ask_of[a] == DEFAULT_LEVELS[4]
    env = MarketMakingEnv(inventory_penalty=0.01)
    obs = env.reset(seed=0)
    assert np.allclose(agent(obs), [DEFAULT_LEVELS[2], DEFAULT_LEVELS[4]])
    out_agent = rollout(env, agent, seed=5)
    out_fixed = rollout(env, lambda o: np.array([DEFAULT_LEVELS[2], DEFAULT_LEVELS[4]]), seed=5)
    assert np.isclose(out_agent["total_reward"], out_fixed["total_reward"])


def test_agent_reads_time_and_inventory_from_obs():
    agent = TabularQAgent(n_time_buckets=20)
    env = MarketMakingEnv()
    env.reset(seed=1)
    for _ in range(137):
        obs, _, _ = env.step([0.3, 0.3])
    t = int(round((1 - obs[1]) * P.n_steps))
    assert t == 137
    assert agent.state_index(obs[0], t) == agent.state_index(env.q, 137)
    assert agent.state_index(0, 137)[0] == 13 and agent.state_index(0, 199)[0] == 19
    assert agent.state_index(50, 0)[1] == 2 * agent.q_clip   # 超出范围的库存截断


def test_save_load_roundtrip(tmp_path):
    agent = TabularQAgent()
    agent.Q = np.random.default_rng(0).normal(size=agent.Q.shape)
    agent.save(tmp_path / "a.npz")
    back = TabularQAgent.load(tmp_path / "a.npz")
    assert np.array_equal(back.Q, agent.Q) and back.n_tb == agent.n_tb


def test_short_training_learns_something():
    """几秒钟的训练就应该远好于全零表（全零表 = 永远挂最近的 0.2/0.2）和随机报价。"""
    kw = {"inventory_penalty": 0.01}
    cfg = TrainConfig(n_iters=60, n_envs=200, eval_every=1000)
    agent, curve = train_q_learning(kw, cfg, seed=0, val_episodes=200)
    v_untrained = policy_value(TabularQAgent().quotes)[0, 30]
    v_trained = policy_value(agent.quotes)[0, 30]
    assert v_trained > 25 > 0 > v_untrained
    assert curve[0][:2] == (1, 200)   # eval_every > n_iters 时只记第一个点


def test_flat_cost_control_model_recovers_c_plus_one_over_k():
    """对照模型（每笔固定成本 c，与库存方向无关）：DP 的空仓半价差接近 c + 1/k，
    A-S + c 接近最优；原环境的模型里同侧跳动会帮剩余库存，所以最优值更高。"""
    kw = dict(informed_share=0.5, impact=2.0)
    flat = DPPolicy(DEFAULT_LEVELS, DEFAULT_LEVELS, flat_cost=True, **kw)
    env_model = DPPolicy(DEFAULT_LEVELS, DEFAULT_LEVELS, **kw)
    db, da = flat.quotes(np.array([0]), 100)
    assert abs((db[0] + da[0]) / 2 - (1.0 + 1 / P.k)) < 0.1
    assert flat.value < env_model.value
    strat = AvellanedaStoikov(0.1)
    from mm_sim import Widened
    as_c = Widened(strat, 1.0)
    v = policy_value(lambda q, t: as_c.quote(t, np.full(q.shape, P.S0), q, P), flat_cost=True, **kw)[0, 30]
    assert flat.value - 1.0 < v <= flat.value
