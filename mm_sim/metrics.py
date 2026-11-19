"""PnL、夏普、回撤、库存统计."""
from __future__ import annotations

import numpy as np

from .simulator import SimResult


def max_drawdown(pnl_paths: np.ndarray) -> np.ndarray:
    """每条路径的最大回撤（正数）：历史最高 PnL 减去之后的最低点。"""
    running_max = np.maximum.accumulate(pnl_paths, axis=1)
    return (running_max - pnl_paths).max(axis=1)


def summary(res: SimResult) -> dict:
    """跨路径统计。

    这里的"夏普"= 终点 PnL 的均值 / 标准差（跨 n_paths 条路径），
    和 A-S 论文里比较策略的口径一致；它不是按时间序列年化的夏普。
    """
    final = res.pnl[:, -1]
    q_final = res.q[:, -1]
    std = final.std(ddof=1)
    return {
        "strategy": res.strategy,
        "mean_pnl": final.mean(),
        "std_pnl": std,
        "sharpe": final.mean() / std if std > 0 else np.nan,
        "mean_max_dd": max_drawdown(res.pnl).mean(),
        "mean_abs_q_final": np.abs(q_final).mean(),
        "std_q_final": q_final.std(ddof=1),
        "mean_max_abs_q": np.abs(res.q).max(axis=1).mean(),
        "mean_fills": (res.n_bid_fills + res.n_ask_fills).mean(),
    }


def format_table(rows: list[dict]) -> str:
    cols = ["strategy", "mean_pnl", "std_pnl", "sharpe", "mean_max_dd",
            "mean_abs_q_final", "std_q_final", "mean_fills"]
    lines = ["  ".join(f"{c:>16}" for c in cols)]
    for r in rows:
        lines.append("  ".join(
            f"{r[c]:>16}" if isinstance(r[c], str) else f"{r[c]:>16.3f}" for c in cols))
    return "\n".join(lines)
