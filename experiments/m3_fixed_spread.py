"""M3：固定对称价差基准。

运行：.venv/bin/python experiments/m3_fixed_spread.py
输出：终端表格 + experiments/figures/m3_fixed_spread.png
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mm_sim import FixedSpread, MarketParams, metrics, run  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

params = MarketParams()
deltas = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
results = {d: run(FixedSpread(d), params, n_paths=1000, seed=42) for d in deltas}
print(metrics.format_table([metrics.summary(r) for r in results.values()]))

# 主图用 δ = 0.75，接近 A-S 在 γ=0.1、q=0 时的单边距离
res = results[0.75]
t = np.arange(params.n_steps + 1) * params.dt
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

for i in range(6):
    ax[0, 0].plot(t, res.q[i], lw=1)
ax[0, 0].axhline(0, color="k", lw=0.5)
ax[0, 0].set(title="Inventory q on 6 sample paths (δ=0.75)", xlabel="time", ylabel="q")

for i in range(6):
    ax[0, 1].plot(t, res.pnl[i], lw=1)
ax[0, 1].set(title="Mark-to-market PnL on the same paths", xlabel="time", ylabel="PnL")

final = res.pnl[:, -1]
ax[1, 0].hist(final, bins=50, color="tab:blue", alpha=0.8)
ax[1, 0].axvline(final.mean(), color="k", ls="--", label=f"mean {final.mean():.1f}")
ax[1, 0].set(title=f"Terminal PnL, 1000 paths (std {final.std(ddof=1):.1f})", xlabel="PnL")
ax[1, 0].legend()

means = [results[d].pnl[:, -1].mean() for d in deltas]
stds = [results[d].pnl[:, -1].std(ddof=1) for d in deltas]
ax[1, 1].plot(stds, means, "o-")
for d, s, m in zip(deltas, stds, means):
    ax[1, 1].annotate(f"δ={d:g}", (s, m), textcoords="offset points", xytext=(5, 5))
ax[1, 1].set(title="Fixed spread: mean vs std of terminal PnL", xlabel="std PnL", ylabel="mean PnL")

fig.tight_layout()
out = FIG_DIR / "m3_fixed_spread.png"
fig.savefig(out, dpi=130)
print(f"\nsaved {out}")
