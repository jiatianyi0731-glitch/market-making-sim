"""RL 线：表格 double Q-learning 做市 agent，普通市场和知情交易者市场各训练 5 个种子。

运行：.venv/bin/python experiments/rl1_q_learning.py            # 训练 + 评估，M5 上约 5 分钟
      .venv/bin/python experiments/rl1_q_learning.py --eval-only # 复用 experiments/results/rl/ 里的表
输出：终端 markdown 表格 + experiments/figures/rl_training_curves.png, rl_policy.png

评估口径（和 M7 一致）：MarketMakingEnv，inventory_penalty φ=0.01，无 q_max，奖励 = ΔPnL − φq²。
- 训练：每个 agent 用自己的训练种子，VecMarketMakingEnv 里一共 75 万个 episode。
- 训练曲线：每 50 个 iter 在固定验证集（seed 20000，1000 个 episode）上评估贪心策略。
- 最终测试：种子 100000–100999（1000 个 episode），训练和验证都没用过；所有策略用同一组种子，
  走原来的 MarketMakingEnv + rollout 代码路径。另外给出 dp.policy_value 算出的精确期望奖励，
  它没有蒙特卡洛噪声，用来判断差异是不是真的。
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mm_sim import (AvellanedaStoikov, FixedSpread, InformedMarket,  # noqa: E402
                    MarketMakingEnv, MarketParams, Strategy, Widened)
from mm_sim.dp import DPPolicy, policy_value  # noqa: E402
from mm_sim.rl import DEFAULT_LEVELS, TabularQAgent, TrainConfig, train_q_learning  # noqa: E402

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results" / "rl"
PARAMS = MarketParams()
PENALTY = 0.01
TRAIN_SEEDS = range(5)
TEST_SEEDS = range(100_000, 101_000)
MARKETS = {"plain": (0.0, 0.0), "informed": (0.5, 2.0)}   # (π, κ)
TITLES = {"plain": "普通市场", "informed": "有知情交易者 π=0.5 κ=2"}
COST = 0.5 * 2.0  # c = πκ

# 颜色：dataviz 参考调色板的固定顺序（agent=1 蓝, A-S=2 橙, A-S+c=3 青），DP 用中性灰
C_AGENT, C_AS, C_ASC, C_DP = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
plt.rcParams.update({"font.sans-serif": ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"],
                     "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.6})


def env_kwargs(market: str) -> dict:
    pi, kappa = MARKETS[market]
    kw = {"inventory_penalty": PENALTY}
    if pi:
        kw["market"] = InformedMarket.factory(pi, kappa)
    return kw


# ---------------------------------------------------------------- 训练

def train_job(args):
    market, seed = args
    t0 = time.time()
    agent, curve = train_q_learning(env_kwargs(market), TrainConfig(), seed=seed)
    agent.save(RES_DIR / f"agent_{market}_seed{seed}.npz")
    (RES_DIR / f"curve_{market}_seed{seed}.json").write_text(json.dumps(curve))
    return market, seed, time.time() - t0


def load_agent(market, seed):
    return TabularQAgent.load(RES_DIR / f"agent_{market}_seed{seed}.npz")


# ---------------------------------------------------------------- 策略

def make_policy(market: str, name: str):
    pi, kappa = MARKETS[market]
    if name == "random":
        rng = np.random.default_rng(0)
        return lambda obs: rng.uniform(0, 2, size=2)
    if name == "fixed":
        return FixedSpread(0.75)
    if name == "as":
        return AvellanedaStoikov(0.1)
    if name == "as_c":
        return Widened(AvellanedaStoikov(0.1), COST)
    if name == "dp":
        return DPPolicy(DEFAULT_LEVELS, DEFAULT_LEVELS, PARAMS, PENALTY, pi, kappa)
    if name.startswith("agent"):
        return load_agent(market, int(name[len("agent"):]))
    raise KeyError(name)


def quote_fn(policy):
    """把策略变成 (q 数组, t) -> (δb, δa)，给 policy_value 用。"""
    if isinstance(policy, Strategy):
        return lambda q, t: policy.quote(t, np.full(q.shape, PARAMS.S0), q, PARAMS)
    return policy.quotes


def eval_job(args):
    """在测试种子上跑 1000 个 episode（原 MarketMakingEnv），同时数成交笔数。"""
    market, name = args
    policy = make_policy(market, name)
    env = MarketMakingEnv(PARAMS, **env_kwargs(market))
    rew, pnl, absq, fills = [], [], [], []
    for s in TEST_SEEDS:
        obs = env.reset(seed=s)
        total, n_fill, done = 0.0, 0, False
        while not done:
            action = env.strategy_action(policy) if isinstance(policy, Strategy) else policy(obs)
            obs, r, done = env.step(action)
            total += r
            n_fill += env.last_info["bid_fill"] + env.last_info["ask_fill"]
        rew.append(total); pnl.append(env.pnl); absq.append(abs(env.q)); fills.append(n_fill)
    pi, kappa = MARKETS[market]
    exact = (np.nan if name == "random" else
             float(policy_value(quote_fn(policy), PARAMS, PENALTY, pi, kappa)[0, 30]))
    return market, name, dict(reward=np.array(rew), pnl=np.array(pnl), absq=np.array(absq),
                              fills=np.array(fills), exact=exact)


# ---------------------------------------------------------------- 表格

LABELS = {"random": "随机 δ∈[0,2]", "fixed": "固定 δ=0.75", "as": "A-S γ=0.1",
          "as_c": "A-S + c（两侧各加宽 1.0）", "dp": "DP 最优（已知模型，同一动作网格）*"}


def print_tables(res):
    for market in MARKETS:
        r = res[market]
        print(f"\n### {TITLES[market]}（测试种子 100000–100999，φ={PENALTY}）\n")
        print("| 策略 | 奖励 均值 ± 标准差 | PnL 均值 ± 标准差 | 精确期望奖励 | 平均 \\|q_T\\| | 成交笔数 |")
        print("|---|---|---|---|---|---|")
        rows = [n for n in ("random", "fixed", "as", "as_c")]
        for n in rows:
            d = r[n]
            ex = "—" if np.isnan(d["exact"]) else f"{d['exact']:.1f}"
            print(f"| {LABELS[n]} | {d['reward'].mean():.1f} ± {d['reward'].std(ddof=1):.1f} | "
                  f"{d['pnl'].mean():.1f} ± {d['pnl'].std(ddof=1):.1f} | {ex} | "
                  f"{d['absq'].mean():.1f} | {d['fills'].mean():.0f} |")
        ag = [r[f"agent{s}"] for s in TRAIN_SEEDS]
        m = lambda k: np.mean([a[k].mean() for a in ag])           # noqa: E731
        sd = lambda k: np.mean([a[k].std(ddof=1) for a in ag])     # noqa: E731
        ex = np.array([a["exact"] for a in ag])
        print(f"| **Q-learning agent（5 个训练种子）** | **{m('reward'):.1f} ± {sd('reward'):.1f}** | "
              f"{m('pnl'):.1f} ± {sd('pnl'):.1f} | **{ex.mean():.1f}**（种子间 {ex.min():.1f}–{ex.max():.1f}） | "
              f"{m('absq'):.1f} | {m('fills'):.0f} |")
        d = r["dp"]
        print(f"| {LABELS['dp']} | {d['reward'].mean():.1f} ± {d['reward'].std(ddof=1):.1f} | "
              f"{d['pnl'].mean():.1f} ± {d['pnl'].std(ddof=1):.1f} | {d['exact']:.1f} | "
              f"{d['absq'].mean():.1f} | {d['fills'].mean():.0f} |")

        print(f"\n逐个训练种子（{TITLES[market]}）：\n")
        print("| 训练种子 | 测试奖励均值 | 均值的标准误 | 精确期望奖励 | 比 A-S 多（同种子配对差 ± 标准误） |")
        print("|---|---|---|---|---|")
        for s, a in zip(TRAIN_SEEDS, ag):
            diff = a["reward"] - r["as"]["reward"]
            print(f"| {s} | {a['reward'].mean():.2f} | {a['reward'].std(ddof=1)/np.sqrt(len(diff)):.2f} | "
                  f"{a['exact']:.2f} | {diff.mean():+.2f} ± {diff.std(ddof=1)/np.sqrt(len(diff)):.2f} |")
        means = np.array([a["reward"].mean() for a in ag])
        print(f"\n5 个种子的测试奖励均值：{means.mean():.2f} ± {means.std(ddof=1):.2f}（种子间标准差）")


# ---------------------------------------------------------------- 图

def plot_curves(ref):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, market in zip(axes, MARKETS):
        curves = [np.array(json.loads((RES_DIR / f"curve_{market}_seed{s}.json").read_text()))
                  for s in TRAIN_SEEDS]
        x = curves[0][:, 1] / 1000
        ys = np.stack([c[:, 2] for c in curves])
        for y in ys:
            ax.plot(x, y, color=C_AGENT, lw=0.8, alpha=0.35)
        ax.plot(x, ys.mean(0), color=C_AGENT, lw=2, label="Q-learning（5 个种子的均值；细线为单个种子）")
        lines = [("as", C_AS, "--", "A-S"), ("dp", C_DP, ":", "DP 最优")]
        if market == "informed":
            lines.insert(1, ("as_c", C_ASC, "--", "A-S + c"))
        for key, col, ls, lab in lines:
            y0 = ref[market][key]
            ax.hlines(y0, 0, x[-1], color=col, ls=ls, lw=1.5)
            below = key == "as"            # A-S 的标签放在线下方，其余放上方，避免两两重叠
            ax.annotate(f"{lab} {y0:.1f}", (x[-1], y0), xytext=(6, -3 if below else 3),
                        textcoords="offset points", va="top" if below else "bottom",
                        fontsize=9, color="#52514e")
        lo = min(ref[market]["as"], ref[market].get("as_c", 1e9)) - 12
        ax.set_ylim(lo, ref[market]["dp"] + 5)
        ax.set_xlim(0, x[-1] * 1.18)
        ax.set_title(TITLES[market])
        ax.set_xlabel("已训练 episode 数（千）")
        ax.set_ylabel("验证集平均奖励（1000 个 episode）")
        ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.suptitle("训练曲线：贪心策略在固定验证集上的平均奖励；水平线为精确期望奖励", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rl_training_curves.png", dpi=130)
    plt.close(fig)


def policy_shape(quotes, qs, t):
    db, da = quotes(qs, t)
    db, da = np.asarray(db, float), np.asarray(da, float)
    return (db + da) / 2, (db - da) / 2       # 半价差、偏斜（>0：买单更远、卖单更近）


def plot_policy():
    qs = np.arange(-6, 7)
    ts = np.arange(0, PARAMS.n_steps)
    T_MID = 100
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    summary = {}
    for row, market in enumerate(MARKETS):
        agents = [load_agent(market, s) for s in TRAIN_SEEDS]
        pols = {"as": make_policy(market, "as"), "dp": make_policy(market, "dp")}
        if market == "informed":
            pols["as_c"] = make_policy(market, "as_c")
        style = {"as": (C_AS, "--", "A-S"), "as_c": (C_ASC, "--", "A-S + c"), "dp": (C_DP, ":", "DP 最优")}

        ag_half = np.stack([policy_shape(a.quotes, qs, T_MID)[0] for a in agents])
        ag_skew = np.stack([policy_shape(a.quotes, qs, T_MID)[1] for a in agents])
        ag_time = np.stack([[policy_shape(a.quotes, np.array([0]), t)[0][0] for t in ts] for a in agents])

        for col, (ag, title, ylab) in enumerate([
                (ag_skew, f"偏斜 (δb−δa)/2 vs 库存，t={T_MID}", "偏斜（>0：卖单更近）"),
                (ag_half, f"半价差 (δb+δa)/2 vs 库存，t={T_MID}", "半价差")]):
            ax = axes[row, col]
            for key, p in pols.items():
                c, ls, lab = style[key]
                if col == 0 and key == "as_c":
                    continue                   # A-S + c 的偏斜和 A-S 完全相同，只画一条
                if col == 0 and key == "as" and "as_c" in pols:
                    lab = "A-S（A-S + c 偏斜相同）"
                y = policy_shape(quote_fn(p), qs, T_MID)[1 if col == 0 else 0]
                ax.plot(qs, y, color=c, ls=ls, lw=1.5, label=lab, drawstyle="steps-mid" if key == "dp" else "default")
            ax.fill_between(qs, ag.min(0), ag.max(0), color=C_AGENT, alpha=0.15, lw=0)
            ax.plot(qs, ag.mean(0), color=C_AGENT, lw=2, marker="o", ms=5, label="Q-learning（均值，阴影为种子间范围）")
            ax.set_title(f"{TITLES[market]}：{title}", fontsize=10)
            ax.set_xlabel("库存 q"); ax.set_ylabel(ylab)
            if col == 1:
                ax.set_ylim(0, 2.6)
            ax.legend(fontsize=8, frameon=False)

        ax = axes[row, 2]
        for key, p in pols.items():
            c, ls, lab = style[key]
            ax.plot(ts, [policy_shape(quote_fn(p), np.array([0]), t)[0][0] for t in ts], color=c, ls=ls, lw=1.5, label=lab)
        ax.fill_between(ts, ag_time.min(0), ag_time.max(0), color=C_AGENT, alpha=0.15, lw=0)
        ax.plot(ts, ag_time.mean(0), color=C_AGENT, lw=2, label="Q-learning")
        ax.set_title(f"{TITLES[market]}：空仓时的半价差 vs 时间", fontsize=10)
        ax.set_xlabel("步 t"); ax.set_ylabel("半价差"); ax.set_ylim(0, 2.6)
        ax.legend(fontsize=8, frameon=False)

        # 数字摘要：q=0 半价差、|q|≤3 范围内偏斜对 q 的斜率、收盘前 10 步的半价差
        inner = np.abs(qs) <= 3
        summary[market] = {
            "half_q0_t100": float(ag_half[:, qs == 0].mean()),
            "skew_slope_t100": float(np.mean([np.polyfit(qs[inner], s[inner], 1)[0] for s in ag_skew])),
            "half_q0_last10": float(ag_time[:, -10:].mean()),
            "dp_half_q0_t100": float(policy_shape(pols["dp"].quotes, np.array([0]), T_MID)[0][0]),
            "dp_skew_slope_t100": float(np.polyfit(qs[inner], policy_shape(pols["dp"].quotes, qs, T_MID)[1][inner], 1)[0]),
            "as_skew_slope_t100": float(AvellanedaStoikov(0.1).gamma * PARAMS.sigma ** 2 * PARAMS.time_left(T_MID)),
        }
    fig.suptitle("学到的报价规律（5 个训练种子）对比 A-S 和 DP 最优", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rl_policy.png", dpi=130)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------- main

def flat_cost_check():
    """对照：如果知情成本是每笔固定 c、和库存方向无关，各策略的精确期望奖励（只能用 DP 算）。"""
    pi, kappa = MARKETS["informed"]
    kw = dict(params=PARAMS, inventory_penalty=PENALTY, informed_share=pi, impact=kappa, flat_cost=True)
    dp = DPPolicy(DEFAULT_LEVELS, DEFAULT_LEVELS, **kw)
    rows = {"DP 最优（对照模型下重新求解）": dp.value,
            "A-S γ=0.1": policy_value(quote_fn(make_policy("informed", "as")), **kw)[0, 30],
            "A-S + c": policy_value(quote_fn(make_policy("informed", "as_c")), **kw)[0, 30],
            "Q-learning agent（在原环境训练，5 个种子均值）":
                np.mean([policy_value(load_agent("informed", s).quotes, **kw)[0, 30] for s in TRAIN_SEEDS])}
    print("\n### 对照模型：知情成本每笔固定 c=πκ，与库存方向无关（精确期望奖励）\n")
    print("| 策略 | 精确期望奖励 |\n|---|---|")
    for k, v in rows.items():
        print(f"| {k} | {v:.1f} |")
    a = dp.policy[100, 30]
    print(f"\n对照模型下 DP 在 t=100、q=0 的半价差：{(dp.bid_of[a] + dp.ask_of[a]) / 2:.2f}（c + 1/k = {COST + 1 / PARAMS.k:.2f}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)

    with Pool(10) as pool:
        if not args.eval_only:
            t0 = time.time()
            jobs = [(m, s) for m in MARKETS for s in TRAIN_SEEDS]
            for m, s, el in pool.imap_unordered(train_job, jobs):
                print(f"trained {m} seed {s} in {el:.0f}s", flush=True)
            print(f"training wall time {time.time() - t0:.0f}s")
        names = ["random", "fixed", "as", "as_c", "dp"] + [f"agent{s}" for s in TRAIN_SEEDS]
        res = {m: {} for m in MARKETS}
        for m, n, d in pool.imap_unordered(eval_job, [(m, n) for m in MARKETS for n in names]):
            res[m][n] = d

    print_tables(res)
    ref = {m: {k: res[m][k]["exact"] for k in ("as", "as_c", "dp")} for m in MARKETS}
    plot_curves(ref)
    summary = plot_policy()
    flat_cost_check()
    print("\n报价规律摘要：", json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
