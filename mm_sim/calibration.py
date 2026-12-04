"""用真实逐笔成交数据校准做市模型的参数（σ、成交强度 A·e^{-kδ}），并测量逆向选择（markout）。

数据：币安现货 aggTrades（data/download_binance.py 下载）。每行是一笔主动单在同一价位上的成交，
字段 price, qty, time, is_buyer_maker（True = 卖方主动，即主动卖单打到了买盘）。

核心假设（都在 README 的"局限"里写明）：
1. 参考中间价 = 最近 5 笔成交价的中位数。BTCUSDT / ETHUSDT 现货最小价位 0.01，盘口价差通常只有
   1 个价位（BTC 约 0.002 bps），绝大多数成交打在盘口上；用中位数而不是最后一笔，是为了不让偶尔
   扫穿好几档的成交把参考价带偏（合成数据测试里，用最后一笔会让 markout 偏低约 0.1 bps）。
2. 一张挂在 ref + δ 的卖单，在某个时间窗内"被成交"，当且仅当窗内有主动买单的成交价 ≥ ref + δ
   （假设我们排在该价位的队首、单子很小；忽略排队和部分成交）。买单对称。
3. 单位：价格用相对 ref 的基点（bps），时间用秒。
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ------------------------------------------------------------ 读数据

@dataclass
class Trades:
    t: np.ndarray            # 秒（float64，Unix 时间）
    price: np.ndarray
    qty: np.ndarray
    buyer_taker: np.ndarray  # True = 主动买（is_buyer_maker == False）

    def __len__(self):
        return len(self.t)

    @staticmethod
    def concat(parts: "list[Trades]") -> "Trades":
        return Trades(*(np.concatenate([getattr(p, f) for p in parts])
                        for f in ("t", "price", "qty", "buyer_taker")))


def load_aggtrades_zip(path: Path) -> Trades:
    """读一个日文件；同目录下缓存成 .npz，第二次读很快。"""
    path = Path(path)
    cache = path.with_suffix(".npz")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        z = np.load(cache)
        return Trades(z["t"], z["price"], z["qty"], z["buyer_taker"])

    with zipfile.ZipFile(path) as zf:
        raw = zf.read(zf.namelist()[0])
    first = raw[:raw.index(b"\n")]
    if not first[:1].isdigit():                 # 有的日期文件带表头
        raw = raw[len(first) + 1:]
    raw = raw.replace(b"True", b"1").replace(b"False", b"0")
    arr = np.loadtxt(io.BytesIO(raw), delimiter=",", usecols=(1, 2, 5, 6), dtype=np.float64)
    ts = arr[:, 2]
    scale = 1e-6 if ts[0] > 1e14 else 1e-3      # 2025 年起是微秒，之前是毫秒
    tr = Trades(t=ts * scale, price=arr[:, 0], qty=arr[:, 1], buyer_taker=arr[:, 3] == 0)
    order = np.argsort(tr.t, kind="stable")
    tr = Trades(tr.t[order], tr.price[order], tr.qty[order], tr.buyer_taker[order])
    np.savez(cache, t=tr.t, price=tr.price, qty=tr.qty, buyer_taker=tr.buyer_taker)
    return tr


def load_symbol(cache_dir: Path, symbol: str) -> "list[Trades]":
    """一个品种的所有日文件，按日期排序，每天一个 Trades（不跨日拼接，避免隔夜缺口）。"""
    files = sorted(Path(cache_dir, symbol).glob(f"{symbol}-aggTrades-*.zip"))
    return [load_aggtrades_zip(f) for f in files]


# ------------------------------------------------------------ 窗口化

REF_N = 5


def ref_price(tr: Trades, idx: np.ndarray) -> np.ndarray:
    """下标 idx 之前（不含）最近 REF_N 笔成交价的中位数；idx 是数组。"""
    idx = np.asarray(idx)
    lo = np.clip(idx[:, None] - REF_N + np.arange(REF_N)[None, :], 0, len(tr) - 1)
    return np.median(tr.price[lo], axis=1)


def _windows(tr: Trades, window: float):
    """把一天切成长度 window 秒的窗口。返回每个窗口的 [起点, 终点) 成交下标和参考价。"""
    edges = np.arange(np.ceil(tr.t[0]), tr.t[-1], window)
    idx = np.searchsorted(tr.t, edges, side="left")          # 窗口内第一笔成交的下标
    start, end = idx[:-1], idx[1:]
    valid = start >= REF_N
    ref = np.full(len(start), np.nan)
    ref[valid] = ref_price(tr, start[valid])                  # 窗口开始前最近几笔成交价的中位数
    return edges[:-1][valid], start[valid], end[valid], ref[valid]


def excursions(tr: Trades, window: float):
    """每个窗口内，主动买单最高冲到 ref 上方多少 bps（up），主动卖单最低打到 ref 下方多少 bps（down）。
    窗口里没有该方向的主动单时记为 -inf（任何 δ ≥ 0 都不会成交）。"""
    _, start, end, ref = _windows(tr, window)
    out = {}
    nonempty = end > start
    for name, side, sign in (("up", tr.buyer_taker, 1.0), ("down", ~tr.buyer_taker, -1.0)):
        val = np.where(side, sign * tr.price, -np.inf)[: end[-1]]
        ext = np.full(len(start), -np.inf)
        if nonempty.any():
            # 只用非空窗口的起点做 reduceat：空窗口夹在中间时 start == end，下一个非空窗口的起点
            # 正好等于上一个的终点，所以每段恰好是 [start, end)；数组截到最后一个窗口的终点。
            ext[nonempty] = np.maximum.reduceat(val, start[nonempty])
        ok = np.isfinite(ext)
        ext[ok] = (ext[ok] - sign * ref[ok]) / ref[ok] * 1e4
        out[name] = ext
    return out["up"], out["down"]


# ------------------------------------------------------------ 成交强度 λ(δ) = A e^{-kδ}

@dataclass
class FillFit:
    A: float            # 每秒
    k: float            # 每 bp
    deltas: np.ndarray  # bps
    lam: np.ndarray     # 经验强度，每秒
    used: np.ndarray    # 参与拟合的点


def fill_intensity_curve(exc: np.ndarray, window: float, deltas: np.ndarray):
    """经验成交概率 p(δ) = P(窗口内极值 ≥ δ)，按泊松假设换算成强度 λ(δ) = -ln(1-p)/window。"""
    p = np.array([(exc >= d).mean() for d in deltas])
    with np.errstate(divide="ignore"):
        lam = -np.log1p(-np.clip(p, 0, 1 - 1e-12)) / window
    return p, lam


def fit_exponential(deltas, lam, p, p_range=(0.005, 0.9)) -> FillFit:
    """在 p 落在 p_range 的点上，对 log λ = log A - kδ 做最小二乘。"""
    used = (p >= p_range[0]) & (p <= p_range[1]) & np.isfinite(lam) & (lam > 0)
    slope, intercept = np.polyfit(deltas[used], np.log(lam[used]), 1)
    return FillFit(A=float(np.exp(intercept)), k=float(-slope), deltas=deltas, lam=lam, used=used)


def realized_vol_bps(tr: Trades, window: float) -> float:
    """σ：窗口末参考价的对数收益标准差，换算成 bps / √秒。"""
    _, _, _, ref = _windows(tr, window)
    r = np.diff(np.log(ref)) * 1e4
    return float(r.std(ddof=1) / np.sqrt(window))


# ------------------------------------------------------------ markout：成交之后价格往哪走

def markout(tr: Trades, deltas: np.ndarray, horizons: np.ndarray, window: float = 1.0):
    """虚拟挂单在每个窗口开始时挂在 ref ± δ，窗口内第一次被打到时成交。
    返回 profit[δ, h]：成交后 h 秒，按那时最近一笔成交价盯市的平均每笔盈亏（bps，买卖两侧合并），
    以及每个 δ 的成交笔数。

    注意 h=0 时盯市价就是打到我们的那笔主动单的成交价，它已经到达或越过我们的报价，
    所以 profit(δ, 0) ≤ 0：一旦成交，价格就已经走到你这里了。相对窗口开始时的参考价，
    成交那一刻的价差收入是 +δ；profit 和 δ 的差就是逆向选择成本 c(δ, h) = δ - profit(δ, h)。"""
    _, start, end, ref = _windows(tr, window)
    win_of_trade = np.searchsorted(start, np.arange(len(tr)), side="right") - 1
    valid_trade = (win_of_trade >= 0)
    win_of_trade = np.where(valid_trade, win_of_trade, 0)
    in_window = valid_trade & (np.arange(len(tr)) < end[win_of_trade])
    ref_t = ref[win_of_trade]

    profit = np.zeros((len(deltas), len(horizons)))
    count = np.zeros(len(deltas), dtype=int)
    for i, d in enumerate(deltas):
        level_up = ref_t * (1 + d * 1e-4)
        level_dn = ref_t * (1 - d * 1e-4)
        results = []
        for hit, fill_level, side in (
            (in_window & tr.buyer_taker & (tr.price >= level_up), level_up, -1.0),   # 我们的卖单被买走
            (in_window & ~tr.buyer_taker & (tr.price <= level_dn), level_dn, +1.0),  # 我们的买单被卖到
        ):
            idx = np.flatnonzero(hit)
            if len(idx) == 0:
                continue
            w = win_of_trade[idx]
            first = idx[np.r_[True, w[1:] != w[:-1]]]        # 每个窗口第一次打到
            t_fill = tr.t[first]
            fill_px = fill_level[first]
            for j, h in enumerate(horizons):
                k = np.searchsorted(tr.t, t_fill + h, side="right")
                later = ref_price(tr, k)                          # h 秒后的参考价
                pnl = side * (later - fill_px) / ref_t[first] * 1e4   # 我们的盈亏（bps）
                results.append((j, pnl))
            count[i] += len(first)
        for j in range(len(horizons)):
            pnls = [pnl for jj, pnl in results if jj == j]
            profit[i, j] = np.concatenate(pnls).mean() if pnls else np.nan
    return profit, count
