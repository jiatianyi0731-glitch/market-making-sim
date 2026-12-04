"""用币安现货逐笔成交校准模型参数，检验 M5 / M6 的结论在真实数据里还成不成立。

先下载数据（约 60 MB，不提交到仓库）：
    python data/download_binance.py --symbols BTCUSDT ETHUSDT --start 2026-11-28 --end 2026-11-30
再运行（约 1–2 分钟）：
    .venv/bin/python experiments/calibrate_real.py
输出：终端 markdown 表格 + experiments/figures/calibration_real.png

单位：价格用相对参考价的基点（bps），时间用秒。
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mm_sim import AvellanedaStoikov, FixedSpread, MarketParams, metrics, run  # noqa: E402
from mm_sim.calibration import (excursions, fill_intensity_curve, fit_exponential,  # noqa: E402
                                load_symbol, markout, realized_vol_bps)

CACHE = ROOT / "data" / "cache" / "binance" / "spot_aggTrades"
FIG = ROOT / "experiments" / "figures" / "calibration_real.png"
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
W = 1.0                                       # 基准窗口 = 每 1 秒重新报价
FIT_DELTAS = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4])
MK_DELTAS = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4])
HORIZONS = np.array([0.0, 1, 5, 10, 30, 60])
H_REF = 10.0                                  # 逆向选择成本用 10 秒 markout

if not any(CACHE.glob("*/*.zip")):
    sys.exit("没有找到数据。先运行：python data/download_binance.py")


def day_label(tr):
    return str(np.datetime64(int(tr.t[0]), "s").astype("datetime64[D]"))


# ------------------------------------------------------------ 1) 逐日参数
print("## 1. 逐日参数（窗口 1 秒）\n")
print("| 品种 | 日期 | 成交笔数 | σ (bps/√s, 1s) | σ (bps/√s, 60s) | k (1/bp) | A (1/s) |")
print("|---|---|---|---|---|---|---|")
data, pooled = {}, {}
for sym in SYMBOLS:
    days = load_symbol(CACHE, sym)
    data[sym] = days
    exc = {w: [] for w in (0.5, 1.0, 5.0)}
    for tr in days:
        for w in exc:
            up, dn = excursions(tr, w)
            exc[w].append(np.r_[up, dn])
        p, lam = fill_intensity_curve(exc[1.0][-1], W, FIT_DELTAS)
        f = fit_exponential(FIT_DELTAS, lam, p)
        print(f"| {sym} | {day_label(tr)} | {len(tr):,} | {realized_vol_bps(tr, 1):.2f} | "
              f"{realized_vol_bps(tr, 60):.2f} | {f.k:.2f} | {f.A:.3f} |")
    pooled[sym] = {w: np.concatenate(v) for w, v in exc.items()}

# ------------------------------------------------------------ 2) 三天合并的拟合 + 泊松检验
print("\n## 2. 三天合并的成交强度拟合 λ(δ) = A·e^{-kδ}，δ ∈ [0.25, 4] bps\n")
print("如果成交真是泊松到达，不同窗口长度估出的 A、k 应该相同。\n")
print("| 品种 | 窗口 | A (1/s) | k (1/bp) | λ(1bp) 实测 | λ(1bp) 拟合 |")
print("|---|---|---|---|---|---|")
fits = {}
for sym in SYMBOLS:
    for w, exc_all in pooled[sym].items():
        p, lam = fill_intensity_curve(exc_all, w, FIT_DELTAS)
        f = fit_exponential(FIT_DELTAS, lam, p)
        fits[(sym, w)] = f
        i1 = list(FIT_DELTAS).index(1)
        print(f"| {sym} | {w:g}s | {f.A:.3f} | {f.k:.2f} | {lam[i1]:.4f} | {f.A * np.exp(-f.k):.4f} |")
sigma = {sym: float(np.mean([realized_vol_bps(tr, 1) for tr in data[sym]])) for sym in SYMBOLS}

# ------------------------------------------------------------ 3) markout
print(f"\n## 3. Markout：挂在 ref ± δ、每 {W:g} 秒重新报价，成交后 h 秒的平均每笔盈亏（bps，三天合并）\n")
mk = {}
for sym in SYMBOLS:
    tot = np.zeros((len(MK_DELTAS), len(HORIZONS)))
    n = np.zeros(len(MK_DELTAS))
    for tr in data[sym]:
        prof, cnt = markout(tr, MK_DELTAS, HORIZONS, W)
        tot += np.nan_to_num(prof) * cnt[:, None]
        n += cnt
    mk[sym] = (tot / n[:, None], n)
    print(f"**{sym}**\n")
    print("| δ (bps) | 成交笔数 | " + " | ".join(f"h={h:g}s" for h in HORIZONS) + f" | c(δ, {H_REF:g}s) = δ − 盈亏 |")
    print("|---|---|" + "---|" * len(HORIZONS) + "---|")
    j = list(HORIZONS).index(H_REF)
    for i, d in enumerate(MK_DELTAS):
        row = " | ".join(f"{x:+.2f}" for x in mk[sym][0][i])
        print(f"| {d:g} | {int(n[i]):,} | {row} | {d - mk[sym][0][i, j]:+.2f} |")
    print()

# ------------------------------------------------------------ 4) 每小时期望盈亏：模型 vs 数据
print("## 4. 固定价差每小时期望盈亏（bps × 单位，两侧合计）：模型预测 vs 数据\n")
print("模型 1 = 校准后的 A-S 成交模型、没有逆向选择：每笔赚 δ。")
print(f"模型 2 = 再加上常数逆向选择成本 c（M6 的假设），c 取 δ ≤ 1 bp 时 {H_REF:g} 秒 markout 的平均亏损。")
print("数据 = 实测成交强度 × 实测每笔 markout 盈亏。\n")
rate_tbl = {}
for sym in SYMBOLS:
    f = fits[(sym, W)]
    j = list(HORIZONS).index(H_REF)
    prof = mk[sym][0][:, j]
    c_const = float(-prof[MK_DELTAS <= 1].mean())
    p, lam = fill_intensity_curve(pooled[sym][W], W, MK_DELTAS)
    m1 = 2 * 3600 * f.A * np.exp(-f.k * MK_DELTAS) * MK_DELTAS
    m2 = 2 * 3600 * f.A * np.exp(-f.k * MK_DELTAS) * (MK_DELTAS - c_const)
    emp = 2 * 3600 * lam * prof
    rate_tbl[sym] = (c_const, m1, m2, emp)
    print(f"**{sym}**（c = {c_const:.2f} bps，模型 2 的最优 δ* = c + 1/k = {c_const + 1 / f.k:.2f} bps）\n")
    print("| δ (bps) | 模型 1 | 模型 2 | 数据 |\n|---|---|---|---|")
    for i, d in enumerate(MK_DELTAS):
        print(f"| {d:g} | {m1[i]:+.0f} | {m2[i]:+.0f} | {emp[i]:+.0f} |")
    print()

# ------------------------------------------------------------ 5) 用校准参数重跑 M5
f = fits[("BTCUSDT", W)]
P = MarketParams(S0=10_000.0, sigma=sigma["BTCUSDT"], dt=0.5, n_steps=7200, A=f.A, k=f.k)
print("## 5. 用 BTCUSDT 校准参数重跑 M5（没有逆向选择；1 小时，每步 0.5 秒，1000 条路径）\n")
print(f"σ = {P.sigma:.2f} bps/√s，A = {P.A:.3f}/s，k = {P.k:.2f}/bp。"
      f"σ√T / (1/k) = {P.sigma * np.sqrt(P.horizon) * P.k:.0f}（论文参数下是 3）。\n")
print("| γ | 平均 δ | A-S 均值 ± 标准差 | A-S 夏普 | 固定价差 均值 ± 标准差 | 固定 夏普 | A-S \\|q_T\\| | 固定 \\|q_T\\| |")
print("|---|---|---|---|---|---|---|---|")
sweep = []
for g in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
    s = AvellanedaStoikov(g)
    d = float(np.mean([s.total_spread(t, P) for t in range(0, P.n_steps, 10)]) / 2)
    a = metrics.summary(run(s, P, 1000, 7))
    x = metrics.summary(run(FixedSpread(d), P, 1000, 7))
    sweep.append((g, d, a, x))
    print(f"| {g:g} | {d:.2f} | {a['mean_pnl']:.0f} ± {a['std_pnl']:.0f} | {a['sharpe']:.2f} | "
          f"{x['mean_pnl']:.0f} ± {x['std_pnl']:.0f} | {x['sharpe']:.2f} | "
          f"{a['mean_abs_q_final']:.1f} | {x['mean_abs_q_final']:.1f} |")

# ------------------------------------------------------------ 图
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
cols = {"BTCUSDT": "tab:orange", "ETHUSDT": "tab:blue"}

a = ax[0, 0]
grid = np.linspace(0, 4.5, 50)
for sym in SYMBOLS:
    for w, mk_ in ((0.5, "v"), (1.0, "o"), (5.0, "s")):
        p, lam = fill_intensity_curve(pooled[sym][w], w, FIT_DELTAS)
        a.semilogy(FIT_DELTAS, lam, mk_, color=cols[sym], alpha=1 if w == 1 else 0.45, ms=5,
                   label=f"window {w:g}s (marker)" if sym == "BTCUSDT" else None)
    f1 = fits[(sym, 1.0)]
    a.semilogy(grid, f1.A * np.exp(-f1.k * grid), "-", color=cols[sym], lw=1,
               label=f"{sym} fit (1s): A={f1.A:.2f}/s, k={f1.k:.2f}/bp")
a.set(title="Fill intensity λ(δ): data vs exponential fit", xlabel="quote distance δ (bps)",
      ylabel="fills per second per side")
a.legend(fontsize=7)

a = ax[0, 1]
for sym, ls in (("BTCUSDT", "-"), ("ETHUSDT", "--")):
    prof, _ = mk[sym]
    for i, d in enumerate(MK_DELTAS):
        if d in (0.5, 1, 2, 4):
            a.plot(HORIZONS, prof[i], ls, marker="o", ms=3,
                   color=plt.cm.viridis(i / len(MK_DELTAS)), label=f"{sym[:3]} δ={d:g}")
a.axhline(0, color="k", lw=0.6)
a.set(title="Markout: PnL per fill h seconds after the fill", xlabel="h (s)", ylabel="bps per fill")
a.legend(fontsize=7, ncol=2)

a = ax[1, 0]
c_const, m1, m2, emp = rate_tbl["BTCUSDT"]
a.plot(MK_DELTAS, m1, "o-", color="tab:gray", label="model: no adverse selection")
a.plot(MK_DELTAS, m2, "s-", color="tab:green", label=f"model: constant cost c={c_const:.2f}")
a.plot(MK_DELTAS, emp, "D-", color="tab:red", label="data: λ(δ) × markout(δ, 10s)")
a.axhline(0, color="k", lw=0.6)
a.set(title="BTCUSDT fixed spread: expected PnL per hour", xlabel="half-spread δ (bps)",
      ylabel="bps × units per hour")
a.legend(fontsize=8)

a = ax[1, 1]
a.plot([x["std_pnl"] for *_, x in sweep], [x["mean_pnl"] for *_, x in sweep], "s--", color="tab:orange",
       label="fixed spread (same avg δ)")
a.plot([s["std_pnl"] for _, _, s, _ in sweep], [s["mean_pnl"] for _, _, s, _ in sweep], "o-",
       color="tab:blue", label="A-S (vary γ)")
for g, _, s, _ in sweep:
    a.annotate(f"γ={g:g}", (s["std_pnl"], s["mean_pnl"]), textcoords="offset points", xytext=(4, 3), fontsize=7)
a.set_xscale("log")
a.set(title="BTCUSDT-calibrated model, no adverse selection (1h)", xlabel="std of PnL (log scale)",
      ylabel="mean PnL (bps × units)")
a.legend(fontsize=8)

fig.tight_layout()
fig.savefig(FIG, dpi=130)
print(f"\nsaved {FIG}")
