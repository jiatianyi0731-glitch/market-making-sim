"""人机对战游戏的自检：和模拟器一致、同一副牌、会计正确、输入解析。"""
import numpy as np
import pytest

from mm_sim import (AvellanedaStoikov, FixedSpread, InformedMarket, MarketMakingEnv,
                    MarketParams, rollout)
from mm_sim.game import QuoteGame, distances, parse_quote, play, strategy_policy

P = MarketParams()


@pytest.mark.parametrize("market", [None, InformedMarket.factory(0.5, 2.0)])
def test_every_step_bot_matches_env_rollout(market):
    """每步改价的 A-S 玩家，结果必须和 rollout(MarketMakingEnv) 完全一致。"""
    kw = {} if market is None else {"market": market}
    g = play(QuoteGame(P, seed=7, steps_per_round=1, **kw), strategy_policy(AvellanedaStoikov(0.1), P))
    ref = rollout(MarketMakingEnv(P, **kw), AvellanedaStoikov(0.1), seed=7)
    assert np.isclose(g.summary()["pnl"], ref["final_pnl"])
    assert g.summary()["final_q"] == ref["final_q"]


def test_same_seed_same_prices_for_any_player():
    """普通市场里，不同玩家在同一个 seed 下看到的中间价路径完全一样。"""
    mids = []
    for strat in [AvellanedaStoikov(0.1), FixedSpread(0.3), FixedSpread(2.0)]:
        g = play(QuoteGame(P, seed=3), strategy_policy(strat, P))
        mids.append([r.mid for r in g.history])
    assert np.allclose(mids[0], mids[1]) and np.allclose(mids[0], mids[2])


def test_fills_at_quoted_price_and_pnl_split():
    g = play(QuoteGame(P, seed=11), strategy_policy(FixedSpread(0.6), P))
    for r in g.history:
        for f in r.fills:
            assert f.price == (r.bid if f.side == "buy" else r.ask)
    s = g.summary()
    assert np.isclose(s["spread_pnl"] + s["inventory_pnl"], s["pnl"])
    assert np.isclose(s["pnl"], g.env.cash + g.env.q * g.env.S)
    assert s["final_q"] == sum(1 if f.side == "buy" else -1 for f in g.fills)


def test_quotes_held_fixed_within_round():
    """一轮内报价是固定价格：中间价跑过卖价之后，卖单几乎一定成交。"""
    g = QuoteGame(P, seed=0, steps_per_round=10)
    g.reset()
    mid = g.env.S
    g.play_round(mid - 5.0, mid + 0.01)  # 卖价贴着中间价
    assert any(f.side == "sell" for f in g.history[0].fills)
    assert not any(f.side == "buy" for f in g.history[0].fills)


def test_game_length_and_done():
    g = QuoteGame(P, seed=0, steps_per_round=10)
    assert g.n_rounds == 20
    play(g, lambda v: (v.mid - 1, v.mid + 1))
    assert g.done and g.env.t == P.n_steps
    with pytest.raises(RuntimeError):
        g.play_round(99, 101)


def test_crossed_quotes_rejected():
    g = QuoteGame(P, seed=0)
    with pytest.raises(ValueError):
        g.play_round(100.5, 100.4)


@pytest.mark.parametrize("text,expected", [
    ("99.4 100.6", (99.4, 100.6)),
    ("d 0.8 0.6", (99.2, 100.6)),
    ("- 100.6", (None, 100.6)),
    ("99.4 -", (99.4, None)),
    ("d - 0.5", (None, 100.5)),
])
def test_parse_quote(text, expected):
    bid, ask = parse_quote(text, 100.0)
    for got, exp in zip((bid, ask), expected):
        assert (got is None and exp is None) or np.isclose(got, exp)


def test_parse_reuse_last_distances():
    last = distances(99.0, 101.5, 100.0)          # (1.0, 1.5)
    bid, ask = parse_quote("", 102.0, last)
    assert np.isclose(bid, 101.0) and np.isclose(ask, 103.5)


@pytest.mark.parametrize("text", ["", "100.6 99.4", "- -", "abc 1", "1", "99 150", "nan 101"])
def test_parse_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_quote(text, 100.0, None)


def test_size_caps_fills_per_side_per_round():
    """挂单数量用完就撤单：每轮每侧成交不超过 size。"""
    g = QuoteGame(P, seed=0, steps_per_round=10, size=2)
    g.reset()
    mid = g.env.S
    g.play_round(mid + 3.0, mid + 4.0)  # 买价高于中间价：每步都会被打，但只能成交 2 笔
    buys = [f for f in g.history[0].fills if f.side == "buy"]
    assert len(buys) == 2
