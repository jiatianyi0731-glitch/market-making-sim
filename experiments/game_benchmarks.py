"""小游戏的机器人基准：每个对手在 300 个牌局上的平均盈亏，给玩家一个分数参照。

运行：.venv/bin/python experiments/game_benchmarks.py   （约 1 分钟）
规则和 play.py 默认一致：每轮挂 10 步，每侧每轮最多成交 3 笔。
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mm_sim import (AvellanedaStoikov, FixedSpread, InformedMarket, Market,  # noqa: E402
                    MarketParams, Widened)
from mm_sim.game import QuoteGame, play, strategy_policy  # noqa: E402

P = MarketParams()
SEEDS = range(300)
BOTS = [
    ("A-S γ=0.1，每 10 步改价", AvellanedaStoikov(0.1), 10),
    ("A-S γ=0.1，每步改价（参考）", AvellanedaStoikov(0.1), 1),
    ("固定价差 δ=0.75", FixedSpread(0.75), 10),
    ("固定价差 δ=1.0", FixedSpread(1.0), 10),
    ("固定价差 δ=3.0", FixedSpread(3.0), 10),
    ("A-S 两侧各加宽 2.25（平均 δ≈3）", Widened(AvellanedaStoikov(0.1), 2.25), 10),
]

for title, mkt in [("普通市场", Market), ("有知情交易者（π=0.5, κ=2）", InformedMarket.factory(0.5, 2.0))]:
    print(f"\n{title}：{len(SEEDS)} 局的最终盈亏")
    print("| 对手 | 均值 ± 标准差 |\n|---|---|")
    for name, strat, spr in BOTS:
        pnl = np.array([play(QuoteGame(P, mkt, s, spr, 3), strategy_policy(strat, P)).summary()["pnl"]
                        for s in SEEDS])
        print(f"| {name} | {pnl.mean():.1f} ± {pnl.std(ddof=1):.1f} |")
