"""RL 线：离散动作 + 表格 double Q-learning.

- 动作：买卖两侧各从 `levels` 里选一个距离，共 len(levels)² = 36 个动作。
- 状态：(时间桶, 库存)。库存截断到 ±q_clip 作为表格下标（环境本身不截断）。
  观测里的近期波动不进状态：普通市场里它恒在 σ 附近；知情市场里它反映的是已经发生的
  永久跳动，对未来没有预测力。
- 训练：n_envs 个 episode 同步推进（VecMarketMakingEnv），每一步对这一批转移做一次
  Q-learning 更新。四个选择都是调出来的，原因见 README「RL 做市」一节：
    1. double Q-learning（两张表 QA、QB，每条转移随机更新其中一张，用这张表选 argmax、
       另一张估值）：单表 Q-learning 在知情市场里被 max 的高估拖垮，奖励一直为负；
    2. 训练折扣 γ=0.95：评估目标是不打折的奖励之和，但最优报价在收盘前约 15 步之前几乎
       不随时间变（dp.py 可以验证），γ<1 让值估计只看几十步，噪声和自举滞后都小得多；
    3. 步长按样本数：同一个 (s,a) 在这批里出现 cnt 次，步长 = cnt/(cnt+k)，
       伪计数 k 从 k_start 线性升到 k_end。样本多的格子直接接近批均值，样本少的格子小步走；
       k_end 大（1000）时后期的噪声被压住，这是提升最大的一项；
    4. 时间分 20 桶（每桶 10 步）。
- 策略对象可以直接传给 `rollout(env, agent)`：agent(obs) -> (delta_bid, delta_ask)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import MarketParams
from .vec_env import VecMarketMakingEnv

DEFAULT_LEVELS = (0.2, 0.5, 0.8, 1.2, 1.7, 2.4)


class TabularQAgent:
    def __init__(self, levels=DEFAULT_LEVELS, q_clip: int = 12, n_time_buckets: int = 20,
                 params: MarketParams = MarketParams()):
        self.levels = np.asarray(levels, dtype=float)
        self.q_clip = q_clip
        self.n_tb = n_time_buckets
        self.params = params
        L = len(self.levels)
        self.n_actions = L * L
        # 动作 a → (买单距离, 卖单距离)：a = i·L + j 表示买单 levels[i]、卖单 levels[j]
        self.bid_of = self.levels[np.arange(self.n_actions) // L]
        self.ask_of = self.levels[np.arange(self.n_actions) % L]
        self.Q = np.zeros((self.n_tb, 2 * q_clip + 1, self.n_actions))
        self.visits = np.zeros(self.Q.shape, dtype=np.int64)

    def state_index(self, q, t):
        """q, t 可以是标量或数组；返回 (时间桶, 库存下标)。"""
        tb = np.minimum(np.asarray(t) * self.n_tb // self.params.n_steps, self.n_tb - 1)
        qi = np.clip(np.asarray(q), -self.q_clip, self.q_clip).astype(np.int64) + self.q_clip
        return tb, qi

    def quotes(self, q, t):
        """贪心报价。q 可以是数组（t 为标量），返回 (delta_bid, delta_ask)。"""
        tb, qi = self.state_index(q, t)
        a = self.Q[tb, qi].argmax(axis=-1)
        return self.bid_of[a], self.ask_of[a]

    def __call__(self, obs):
        """给 rollout 用：obs = [q, (T-t)/T, vol]。"""
        q = int(round(obs[0]))
        t = int(round((1.0 - obs[1]) * self.params.n_steps))
        db, da = self.quotes(q, t)
        return np.array([db, da])

    def save(self, path):
        np.savez_compressed(path, Q=self.Q, visits=self.visits, levels=self.levels,
                            q_clip=self.q_clip, n_tb=self.n_tb)

    @classmethod
    def load(cls, path, params: MarketParams = MarketParams()):
        d = np.load(path)
        agent = cls(d["levels"], int(d["q_clip"]), int(d["n_tb"]), params)
        agent.Q, agent.visits = d["Q"], d["visits"]
        return agent


@dataclass
class TrainConfig:
    n_iters: int = 1500          # 每个 iter = n_envs 个完整 episode
    n_envs: int = 500
    eps_start: float = 1.0       # ε-greedy：前 eps_decay_frac 的 iter 里从 eps_start 线性降到 eps_end
    eps_end: float = 0.02
    eps_decay_frac: float = 0.6
    gamma: float = 0.95          # 训练折扣（评估仍是不打折的奖励之和）
    k_start: float = 5.0         # 步长 cnt/(cnt+k) 里的伪计数 k，线性从 k_start 升到 k_end
    k_end: float = 1000.0
    double: bool = True
    eval_every: int = 50


def linear(start, end, frac):
    return start + (end - start) * min(max(frac, 0.0), 1.0)


def evaluate_vec(agent: TabularQAgent, env_kwargs: dict, n_episodes: int, seed: int):
    """用向量化环境快速评估贪心策略（只用于训练曲线；最终评估用 MarketMakingEnv）。"""
    venv = VecMarketMakingEnv(n_episodes, params=agent.params, **env_kwargs)
    venv.reset(seed=seed)
    total = np.zeros(n_episodes)
    done = False
    while not done:
        db, da = agent.quotes(venv.q, venv.t)
        _, r, done, _ = venv.step(db, da)
        total += r
    return total, venv.pnl


def train_q_learning(env_kwargs: dict, cfg: TrainConfig = TrainConfig(), seed: int = 0,
                     agent: TabularQAgent | None = None,
                     val_episodes: int = 1000, val_seed: int = 20_000):
    """返回 (agent, curve)。curve: [(iter, 已训练 episode 数, 验证集平均奖励), ...]。

    验证集固定用 val_seed（和最终测试种子不重叠），只用来画训练曲线，不用来挑模型：
    返回的永远是训练结束时的表。
    """
    agent = agent or TabularQAgent()
    rng = np.random.default_rng(seed)
    venv = VecMarketMakingEnv(cfg.n_envs, params=agent.params,
                              seed=int(rng.integers(2**31)), **env_kwargs)
    QA = agent.Q
    QB = QA.copy() if cfg.double else None
    nA, n = agent.n_actions, cfg.n_envs
    curve = []

    def averaged():
        return QA if QB is None else (QA + QB) / 2

    for it in range(cfg.n_iters):
        frac = it / cfg.n_iters
        eps = linear(cfg.eps_start, cfg.eps_end, frac / cfg.eps_decay_frac)
        k = linear(cfg.k_start, cfg.k_end, frac)
        venv.reset()
        done = False
        while not done:
            tb, qi = agent.state_index(venv.q, venv.t)
            values = QA[tb, qi] if QB is None else QA[tb, qi] + QB[tb, qi]
            explore = rng.random(n) < eps
            a = np.where(explore, rng.integers(nA, size=n), values.argmax(axis=1))

            _, r, done, _ = venv.step(agent.bid_of[a], agent.ask_of[a])
            tb2, qi2 = agent.state_index(venv.q, venv.t)

            if QB is None:
                nxt = None if done else QA[tb2, qi2].max(axis=1)
                _slice_update(QA[tb], agent.visits[tb], k, qi, a, r, nxt, cfg.gamma)
            else:
                coin = rng.random(n) < 0.5
                for upd, other, m in ((QA, QB, coin), (QB, QA, ~coin)):
                    if done:
                        nxt = None
                    else:
                        best = upd[tb2, qi2[m]].argmax(axis=1)
                        nxt = other[tb2, qi2[m], best]
                    _slice_update(upd[tb], agent.visits[tb], k, qi[m], a[m], r[m], nxt, cfg.gamma)

        if (it + 1) % cfg.eval_every == 0 or it == 0:
            agent.Q = averaged()
            rew, _ = evaluate_vec(agent, env_kwargs, val_episodes, val_seed)
            curve.append((it + 1, (it + 1) * n, float(rew.mean())))
            agent.Q = QA

    agent.Q = averaged()
    return agent, curve


def _slice_update(Qt, Vt, k, qi, a, r, nxt, gamma):
    """时间桶 tb 上的一批更新（所有 env 同步推进，这批转移都落在同一个时间桶）。

    target = r + γ·next（终点 target = r）。同一个 (q, a) 出现 cnt 次时，
    用步长 cnt/(cnt+k) 朝这 cnt 个 target 的均值走一步，即 Q += ΣTD / (cnt + k)。
    """
    target = r if nxt is None else r + gamma * nxt
    flat = qi * Qt.shape[1] + a
    Qf = Qt.reshape(-1)
    td = target - Qf[flat]
    sums = np.bincount(flat, weights=td, minlength=Qf.size)
    cnt = np.bincount(flat, minlength=Qf.size)
    hit = cnt > 0
    Qf[hit] += sums[hit] / (cnt[hit] + k)
    Vt.reshape(-1)[hit] += cnt[hit]
