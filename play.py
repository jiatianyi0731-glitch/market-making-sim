"""人机对战做市小游戏：你来报价，模拟器撮合，最后在同一副牌上和 A-S 比谁赚得多。

运行：
    .venv/bin/python play.py                 # 普通市场，20 轮，每轮挂 10 步
    .venv/bin/python play.py --informed      # 有知情交易者（π=0.5, κ=2）：成交后价格往不利方向跳
    .venv/bin/python play.py --seed 42       # 指定牌局，可以重玩同一局
    .venv/bin/python play.py --hint          # 每轮显示 A-S 会怎么报（练习用）

每轮输入：
    99.4 100.6     买价 卖价
    d 0.8 0.6      离中间价的距离
    回车           沿用上一轮的距离
    - 100.6        某一侧不挂（写 -）
    ?              看 A-S 这一轮会怎么报
    q              认输退出
"""
from __future__ import annotations

import argparse
import random
import sys
import unicodedata

import numpy as np

from mm_sim import AvellanedaStoikov, FixedSpread, InformedMarket, Market, MarketParams
from mm_sim.game import QuoteGame, distances, parse_quote, play, strategy_policy

PARAMS = MarketParams()
AS = AvellanedaStoikov(0.1)


def width(text: str) -> int:
    """终端显示宽度：中文等全角字符占 2 格。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def pad(text: str, n: int, right: bool = False) -> str:
    fill = " " * max(0, n - width(text))
    return fill + text if right else text + fill


def fmt_price(p):
    return "  不挂 " if p is None else f"{p:7.2f}"


def show_view(v, game, hint: bool):
    print()
    print(f"── 第 {v.round + 1}/{v.n_rounds} 轮 ── 剩余时间 {v.time_left:.0%} ──")
    if v.round > 0:
        m = v.mids_last_round
        print(f"上一轮中间价 {m[0]:.2f} → {m[-1]:.2f}（区间 {min(m):.2f}–{max(m):.2f}）")
        if v.last_fills:
            for f in v.last_fills:
                verb = "买入" if f.side == "buy" else "卖出"
                print(f"  成交：{verb} 1 @ {f.price:.2f}（当时中间价 {f.mid:.2f}，价差收入 {f.edge:+.2f}）")
        else:
            print("  上一轮没有成交")
    print(f"中间价 {v.mid:.2f}   库存 {v.q:+d}   现金 {v.cash:+.2f}   盯市盈亏 {v.pnl:+.2f}")
    if hint:
        show_hint(v)


def show_hint(v):
    bid, ask = strategy_policy(AS, PARAMS)(v)
    print(f"  [A-S 提示] 买 {fmt_price(bid)}   卖 {fmt_price(ask)}")


def ask_quote(v, last_dist, hint):
    while True:
        try:
            text = input("报价 > ")
        except EOFError:
            print()
            sys.exit("输入结束，退出。")
        s = text.strip().lower()
        if s == "q":
            return "quit"
        if s == "?":
            show_hint(v)
            continue
        try:
            return parse_quote(text, v.mid, last_dist)
        except ValueError as e:
            print(f"  ✗ {e}")


def benchmark(seed, market, steps_per_round, size):
    rows = {}
    for name, strat, spr in [
        ("A-S γ=0.1，同样改价频率", AS, steps_per_round),
        ("A-S γ=0.1，每步改价（参考）", AS, 1),
        ("固定价差 δ=0.75，同样改价频率", FixedSpread(0.75), steps_per_round),
    ]:
        g = play(QuoteGame(PARAMS, market, seed, spr, size), strategy_policy(strat, PARAMS))
        rows[name] = (g.summary(), g)
    return rows


def report(game, seed, market, steps_per_round, size):
    me = game.summary()
    rows = {"你": (me, game), **benchmark(seed, market, steps_per_round, size)}
    print("\n══════════ 结算（同一副牌） ══════════")
    heads = ["最终盈亏", "价差收入", "库存盯市", "成交", "终点库存", "最大|库存|"]
    print(pad("", 32) + "".join(pad(h, 11, right=True) for h in heads))
    for name, (s, _) in rows.items():
        cells = [f"{s['pnl']:+.2f}", f"{s['spread_pnl']:+.2f}", f"{s['inventory_pnl']:+.2f}",
                 f"{s['n_fills']}", f"{s['final_q']:+d}", f"{s['max_abs_q']}"]
        print(pad(name, 32) + "".join(pad(c, 11, right=True) for c in cells))

    as_same = list(rows.values())[1][0]
    diff = me["pnl"] - as_same["pnl"]
    print(f"\n你比同样改价频率的 A-S {'多' if diff >= 0 else '少'}赚 {abs(diff):.2f}。")

    mine, theirs = game.quoting_style(), list(rows.values())[1][1].quoting_style()
    print("\n你的报价习惯（A-S 同频率对照）：")
    print(f"  平均半价差        {mine['avg_half_spread']:.2f}   （A-S {theirs['avg_half_spread']:.2f}）")
    print(f"  每 1 单位库存，报价中心下移 {mine['skew_per_unit_q']:.2f}   （A-S {theirs['skew_per_unit_q']:.2f}）")
    if me["inventory_pnl"] < -abs(me["spread_pnl"]) / 2:
        print("  提示：库存盯市吃掉了一大半价差收入。库存多时把两侧报价都往下挪，库存空时往上挪。")
    if np.isfinite(mine["avg_half_spread"]) and mine["avg_half_spread"] < 0.4:
        print("  提示：价差很窄，成交多但每笔赚得少，也更容易被价格波动反向穿过。")
    print(f"\n重玩这一局：.venv/bin/python play.py --seed {seed}"
          + (" --informed" if market is not Market else "")
          + (f" --size {size}" if size != 3 else "")
          + (f" --steps-per-round {steps_per_round}" if steps_per_round != 10 else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description="人机对战做市小游戏")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--informed", action="store_true", help="加入知情交易者（π=0.5, κ=2）")
    ap.add_argument("--hint", action="store_true", help="每轮显示 A-S 的报价")
    ap.add_argument("--steps-per-round", type=int, default=10, choices=[5, 10, 20, 40])
    ap.add_argument("--size", type=int, default=3, help="每轮每侧挂单数量，成交满就撤单（默认 3）")
    a = ap.parse_args(argv)

    seed = a.seed if a.seed is not None else random.randrange(1_000_000)
    market = InformedMarket.factory(0.5, 2.0) if a.informed else Market
    game = QuoteGame(PARAMS, market, seed, a.steps_per_round, a.size)

    print(f"做市小游戏  牌局 #{seed}  {'有知情交易者' if a.informed else '普通市场'}")
    print(f"每轮报一次价，挂 {a.steps_per_round} 步；共 {game.n_rounds} 轮。"
          f"每侧每轮最多成交 {a.size} 笔（每笔 1 单位），成交满就撤单。")
    print("目标：收盘时盯市盈亏（现金 + 库存 × 中间价）比 A-S 高。")
    print("输入：'99.4 100.6' 报价 | 'd 0.8 0.6' 报距离 | 回车 沿用 | '-' 不挂 | ? 提示 | q 退出")
    if a.informed:
        print("注意：一部分对手是知情交易者，和他们成交后价格会往对你不利的方向跳 2。")
        print("      报价每轮才能改一次，跳动来了旧报价来不及撤。这个模式能不亏就算好成绩。")

    view, last_dist = game.reset(), None
    while not game.done:
        show_view(view, game, a.hint)
        quote = ask_quote(view, last_dist, a.hint)
        if quote == "quit":
            print("已退出，本局不计分。")
            return
        bid, ask = quote
        last_dist = distances(bid, ask, view.mid)
        print(f"  挂单：买 {fmt_price(bid)}   卖 {fmt_price(ask)}")
        view = game.play_round(bid, ask)

    report(game, seed, market, a.steps_per_round, a.size)


if __name__ == "__main__":
    main()
