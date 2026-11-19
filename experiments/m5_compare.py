"""M5：蒙特卡洛比较 A-S 与固定价差，并对 γ 做扫描。

运行：.venv/bin/python experiments/m5_compare.py
输出：终端表格 + experiments/figures/m5_compare.png, m5_gamma_sweep.png

公平比较的做法（和 A-S 论文一致）：对每个 γ，固定价差策略的 δ 取 A-S 在这条曲线上
"平均报出的半价差"，两者平均挂得一样远，差别只在 A-S 会按库存调整报价。
所有策略用同一个 seed：随机数的抽取顺序和形状与报价无关，所以每个策略面对的是
完全相同的价格路径和成交随机数（common random numbers），差异只来自策略本身。
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mm_sim import AvellanedaStoikov, FixedSpread, MarketParams, metrics, run  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

PARAMS = MarketParams()
N_PATHS = 2000
SEED = 7


def matched_delta(gamma: float) -> float:
    """A-S 在 q=0 时、全时段平均的单边距离。"""
    s = AvellanedaStoikov(gamma)
    return float(np.mean([s.total_spread(t, PARAMS) for t in range(PARAMS.n_steps)]) / 2)


# ------------------------------------------------------------ 1) γ = 0.1 主对比
g0 = 0.1
d0 = matched_delta(g0)
main = {
    "A-S": run(AvellanedaStoikov(g0), PARAMS, N_PATHS, SEED),
    "A-S + q_max=5": run(AvellanedaStoikov(g0, q_max=5), PARAMS, N_PATHS, SEED),
    "Fixed (matched δ)": run(FixedSpread(d0), PARAMS, N_PATHS, SEED),
}
print(f"γ = {g0}, matched fixed δ = {d0:.3f}, {N_PATHS} paths\n")
rows = []
for label, r in main.items():
    s = metrics.summary(r)
    s["strategy"] = label
    rows.append(s)
print(metrics.format_table(rows))

# ------------------------------------------------------------ 2) γ 扫描
gammas = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
sweep = []
for g in gammas:
    d = matched_delta(g)
    a = metrics.summary(run(AvellanedaStoikov(g), PARAMS, N_PATHS, SEED))
    f = metrics.summary(run(FixedSpread(d), PARAMS, N_PATHS, SEED))
    sweep.append((g, d, a, f))

print("\nγ sweep (A-S vs fixed spread with the same average δ)")
print(f"{'γ':>6} {'δ':>6} | {'AS mean':>8} {'AS std':>7} {'AS SR':>6} {'AS |q|':>7}"
      f" | {'FX mean':>8} {'FX std':>7} {'FX SR':>6} {'FX |q|':>7}")
for g, d, a, f in sweep:
    print(f"{g:>6g} {d:>6.3f} | {a['mean_pnl']:>8.2f} {a['std_pnl']:>7.2f} {a['sharpe']:>6.2f}"
          f" {a['mean_abs_q_final']:>7.2f} | {f['mean_pnl']:>8.2f} {f['std_pnl']:>7.2f}"
          f" {f['sharpe']:>6.2f} {f['mean_abs_q_final']:>7.2f}")

fixed_deltas = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
fixed_curve = [metrics.summary(run(FixedSpread(d), PARAMS, N_PATHS, SEED)) for d in fixed_deltas]

# ------------------------------------------------------------ 图 1：γ=0.1 主对比
colors = {"A-S": "tab:blue", "A-S + q_max=5": "tab:green", "Fixed (matched δ)": "tab:orange"}
t = np.arange(PARAMS.n_steps + 1) * PARAMS.dt
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

for label in ["Fixed (matched δ)", "A-S"]:
    final = main[label].pnl[:, -1]
    ax[0, 0].hist(final, bins=60, alpha=0.6, color=colors[label],
                  label=f"{label}: {final.mean():.1f} ± {final.std(ddof=1):.1f}")
ax[0, 0].set(title=f"Terminal PnL (γ={g0}, {N_PATHS} paths)", xlabel="PnL")
ax[0, 0].legend(fontsize=8)

bins = np.arange(-25.5, 26.5, 1)
for label in ["Fixed (matched δ)", "A-S"]:
    ax[0, 1].hist(main[label].q[:, -1], bins=bins, alpha=0.6, color=colors[label], label=label)
ax[0, 1].set(title="Terminal inventory q_T", xlabel="q")
ax[0, 1].legend(fontsize=8)

for i in range(4):
    ax[1, 0].plot(t, main["Fixed (matched δ)"].q[i], color=colors["Fixed (matched δ)"], lw=1,
                  label="Fixed" if i == 0 else None)
    ax[1, 0].plot(t, main["A-S"].q[i], color=colors["A-S"], lw=1, label="A-S" if i == 0 else None)
ax[1, 0].axhline(0, color="k", lw=0.5)
ax[1, 0].set(title="Inventory on 4 sample paths (same randomness)", xlabel="time", ylabel="q")
ax[1, 0].legend(fontsize=8)

r = main["A-S"]
i = int(np.argmax(np.abs(r.q).max(axis=1)))  # 库存波动最大的一条路径，看报价怎么偏
ax[1, 1].plot(t[:-1], r.delta_bid[i], lw=1, label="δ_bid")
ax[1, 1].plot(t[:-1], r.delta_ask[i], lw=1, label="δ_ask")
ax2 = ax[1, 1].twinx()
ax2.plot(t, r.q[i], color="gray", lw=1, alpha=0.6)
ax2.set_ylabel("q (gray)")
ax[1, 1].set(title="A-S quote skew on one path", xlabel="time", ylabel="distance from mid")
ax[1, 1].legend(fontsize=8, loc="upper left")

fig.tight_layout()
fig.savefig(FIG_DIR / "m5_compare.png", dpi=130)

# ------------------------------------------------------------ 图 2：γ 扫描与权衡曲线
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))

ax[0].plot([a["std_pnl"] for _, _, a, _ in sweep], [a["mean_pnl"] for _, _, a, _ in sweep],
           "o-", color="tab:blue", label="A-S (vary γ)")
for g, _, a, _ in sweep:
    ax[0].annotate(f"γ={g:g}", (a["std_pnl"], a["mean_pnl"]), textcoords="offset points",
                   xytext=(4, -10), fontsize=7, color="tab:blue")
ax[0].plot([f["std_pnl"] for f in fixed_curve], [f["mean_pnl"] for f in fixed_curve],
           "s--", color="tab:orange", label="Fixed (vary δ)")
for d, f in zip(fixed_deltas, fixed_curve):
    ax[0].annotate(f"δ={d:g}", (f["std_pnl"], f["mean_pnl"]), textcoords="offset points",
                   xytext=(4, 4), fontsize=7, color="tab:orange")
ax[0].set(title="Mean vs std of terminal PnL", xlabel="std PnL", ylabel="mean PnL")
ax[0].legend(fontsize=8)

ax[1].semilogx(gammas, [a["sharpe"] for _, _, a, _ in sweep], "o-", color="tab:blue", label="A-S")
ax[1].semilogx(gammas, [f["sharpe"] for _, _, _, f in sweep], "s--", color="tab:orange",
               label="Fixed, same avg δ")
ax[1].set(title="Sharpe (mean/std) vs γ", xlabel="γ")
ax[1].legend(fontsize=8)

ax[2].semilogx(gammas, [a["std_q_final"] for _, _, a, _ in sweep], "o-", color="tab:blue", label="A-S")
ax[2].semilogx(gammas, [f["std_q_final"] for _, _, _, f in sweep], "s--", color="tab:orange",
               label="Fixed, same avg δ")
ax[2].set(title="Std of terminal inventory vs γ", xlabel="γ")
ax[2].legend(fontsize=8)

fig.tight_layout()
fig.savefig(FIG_DIR / "m5_gamma_sweep.png", dpi=130)
print(f"\nsaved {FIG_DIR / 'm5_compare.png'}\nsaved {FIG_DIR / 'm5_gamma_sweep.png'}")
