"""M6：逆向选择——为什么只管库存不够。

运行：.venv/bin/python experiments/m6_adverse_selection.py
输出：终端表格 + experiments/figures/m6_adverse_selection.png

模型（mm_sim.market.InformedMarket）：每笔成交以概率 π 来自知情交易者，成交后价格
永久地朝对你不利的方向跳 κ。每笔成交的期望"被收割"成本 c = π·κ。
基准设定 π = 0.5、κ = 2，c = 1.0，比 A-S 在 γ=0.1 时的平均半价差 0.746 大。
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mm_sim import (AvellanedaStoikov, FixedSpread, InformedMarket, Market,  # noqa: E402
                    MarketParams, Widened, metrics, run)

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

P = MarketParams()
N_PATHS = 2000
SEED = 11
GAMMA = 0.1
DELTA = 0.746          # 和 M5 一样：与 A-S(γ=0.1) 平均半价差相同的固定价差
PI, KAPPA = 0.5, 2.0
C = PI * KAPPA


def strategies(c):
    return {
        "Fixed δ=0.746": FixedSpread(DELTA),
        "A-S γ=0.1": AvellanedaStoikov(GAMMA),
        f"A-S + c": Widened(AvellanedaStoikov(GAMMA), c),
        f"Fixed δ*=c+1/k": FixedSpread(c + 1 / P.k),
    }


def describe(res):
    s = metrics.summary(res)
    s["spread_pnl"] = res.spread_pnl.mean()
    s["inventory_pnl"] = res.inventory_pnl.mean()
    return s


# ------------------------------------------------------------ 1) 有无知情交易者的对比表
cols = ["mean_pnl", "std_pnl", "sharpe", "spread_pnl", "inventory_pnl", "mean_fills", "mean_abs_q_final"]
tables = {}
for title, mkt, c in [("No informed traders (π=0)", Market, 0.0),
                      (f"Informed traders (π={PI}, κ={KAPPA}, c={C:g})",
                       InformedMarket.factory(PI, KAPPA), C)]:
    rows = {name: describe(run(s, P, N_PATHS, SEED, market=mkt)) for name, s in strategies(c).items()}
    tables[title] = rows
    print(f"\n{title}")
    print(f"{'strategy':>16} " + " ".join(f"{h:>16}" for h in cols))
    for name, r in rows.items():
        print(f"{name:>16} " + " ".join(f"{r[h]:>16.2f}" for h in cols))

as_results = tables[f"Informed traders (π={PI}, κ={KAPPA}, c={C:g})"]

# ------------------------------------------------------------ 2) 扫知情比例 π
pis = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
pi_sweep = {"Fixed δ=0.746": [], "A-S γ=0.1": [], "A-S + c": []}
for pi in pis:
    mkt = InformedMarket.factory(pi, KAPPA)
    for name in pi_sweep:
        s = strategies(pi * KAPPA)[name]
        r = run(s, P, N_PATHS, SEED, market=mkt).pnl[:, -1]
        pi_sweep[name].append((r.mean(), r.std(ddof=1)))

# ------------------------------------------------------------ 3) 固定价差的 δ 扫描：最优 δ 平移了 c
deltas = np.round(np.arange(0.25, 3.01, 0.125), 3)
delta_curves = {}
for label, mkt in [("π=0", Market), (f"π={PI}", InformedMarket.factory(PI, KAPPA))]:
    delta_curves[label] = [run(FixedSpread(d), P, N_PATHS, SEED, market=mkt).pnl[:, -1].mean()
                           for d in deltas]

# ------------------------------------------------------------ 图
colors = {"Fixed δ=0.746": "tab:orange", "A-S γ=0.1": "tab:blue",
          "A-S + c": "tab:green", "Fixed δ*=c+1/k": "tab:purple"}
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

a = ax[0, 0]
for name, vals in pi_sweep.items():
    m = np.array([v[0] for v in vals]); s = np.array([v[1] for v in vals])
    a.plot(pis, m, "o-", color=colors[name], label=name)
    a.fill_between(pis, m - s, m + s, color=colors[name], alpha=0.12)
a.axhline(0, color="k", lw=0.6)
a.set(title=f"Mean terminal PnL vs informed share π (κ={KAPPA}, band = ±1 std)",
      xlabel="π (share of fills from informed traders)", ylabel="PnL")
a.legend(fontsize=8)

a = ax[0, 1]
names = list(as_results)
x = np.arange(len(names))
sp = [as_results[n]["spread_pnl"] for n in names]
ip = [as_results[n]["inventory_pnl"] for n in names]
tot = [as_results[n]["mean_pnl"] for n in names]
a.bar(x - 0.2, sp, 0.4, color="tab:gray", alpha=0.7, label="spread captured Σδ")
a.bar(x + 0.2, ip, 0.4, color="tab:red", alpha=0.7, label="inventory mark-to-market")
a.plot(x, tot, "kD", label="total PnL")
a.axhline(0, color="k", lw=0.6)
a.set_xticks(x, names, fontsize=8)
a.set(title=f"Where the money goes (π={PI}, κ={KAPPA})", ylabel="mean PnL")
a.legend(fontsize=8)

a = ax[1, 0]
for (label, curve), col in zip(delta_curves.items(), ["tab:gray", "tab:red"]):
    a.plot(deltas, curve, "o-", ms=3, color=col, label=label)
a.axvline(1 / P.k, color="tab:gray", ls=":", label=f"1/k = {1 / P.k:.2f}")
a.axvline(C + 1 / P.k, color="tab:red", ls=":", label=f"c + 1/k = {C + 1 / P.k:.2f}")
a.axhline(0, color="k", lw=0.6)
a.set(title="Fixed spread: mean PnL vs δ — optimum shifts by c = πκ",
      xlabel="half-spread δ", ylabel="mean PnL")
a.legend(fontsize=8)

a = ax[1, 1]
for name in ["Fixed δ=0.746", "A-S γ=0.1", "A-S + c"]:
    r = run(strategies(C)[name], P, N_PATHS, SEED, market=InformedMarket.factory(PI, KAPPA))
    a.hist(r.pnl[:, -1], bins=60, alpha=0.5, color=colors[name],
           label=f"{name}: {r.pnl[:, -1].mean():.1f} ± {r.pnl[:, -1].std(ddof=1):.1f}")
a.axvline(0, color="k", lw=0.6)
a.set(title=f"Terminal PnL with informed traders (π={PI}, κ={KAPPA})", xlabel="PnL")
a.legend(fontsize=8)

fig.tight_layout()
out = FIG_DIR / "m6_adverse_selection.png"
fig.savefig(out, dpi=130)
print(f"\nsaved {out}")
