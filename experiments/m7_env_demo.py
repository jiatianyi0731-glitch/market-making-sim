"""M7：演示 RL 环境的用法，给后续的 RL 线一个基准。

运行：.venv/bin/python experiments/m7_env_demo.py
对比三种 policy 在同一批 episode（同样的 seed）上的总奖励：
随机报价、固定价差、A-S。RL 训练出的 policy 至少要超过 A-S 这条线。
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mm_sim import (AvellanedaStoikov, FixedSpread, InformedMarket,  # noqa: E402
                    MarketMakingEnv, rollout)

N_EPISODES = 200
PENALTY = 0.01   # 每步库存惩罚 φ·q²

rng = np.random.default_rng(0)
policies = {
    "random δ∈[0,2]": lambda obs: rng.uniform(0, 2, size=2),
    "fixed δ=0.75": FixedSpread(0.75),
    "A-S γ=0.1": AvellanedaStoikov(0.1),
}

for title, market in [("plain market", None), ("informed traders π=0.5 κ=2", InformedMarket.factory(0.5, 2.0))]:
    kw = {} if market is None else {"market": market}
    env = MarketMakingEnv(inventory_penalty=PENALTY, **kw)
    print(f"\n{title}  (inventory_penalty={PENALTY}, {N_EPISODES} episodes)")
    print(f"{'policy':>16} {'reward mean':>12} {'reward std':>11} {'PnL mean':>9} {'mean |q_T|':>11}")
    for name, pol in policies.items():
        outs = [rollout(env, pol, seed=s) for s in range(N_EPISODES)]
        r = np.array([o["total_reward"] for o in outs])
        pnl = np.array([o["final_pnl"] for o in outs])
        q = np.array([abs(o["final_q"]) for o in outs])
        print(f"{name:>16} {r.mean():>12.2f} {r.std(ddof=1):>11.2f} {pnl.mean():>9.2f} {q.mean():>11.2f}")

# 最小用法
env = MarketMakingEnv(seed=0)
obs = env.reset()
obs, reward, done = env.step([0.7, 0.7])
print(f"\nobs after one step { {k: round(float(v), 3) for k, v in zip(env.obs_names, obs)} }, reward {reward:.3f}, done {done}")
