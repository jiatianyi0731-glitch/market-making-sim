"""下载币安现货逐笔成交（aggTrades）公开数据，并用官方 .CHECKSUM 校验。

数据来源：https://data.binance.vision （币安官方公开数据，按日打包的 zip）。
数据本身不提交到仓库，下载到 data/cache/（已在 .gitignore 中排除）。

用法（只依赖标准库）：
    python data/download_binance.py --symbols BTCUSDT ETHUSDT --start 2026-11-28 --end 2026-11-30

已存在且校验通过的文件会跳过，可以反复运行。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://data.binance.vision/data/spot/daily/aggTrades"
CACHE = Path(__file__).resolve().parent / "cache" / "binance" / "spot_aggTrades"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mm-sim-downloader"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def download_day(symbol: str, day: dt.date) -> Path:
    name = f"{symbol}-aggTrades-{day.isoformat()}.zip"
    url = f"{BASE}/{symbol}/{name}"
    out = CACHE / symbol / name
    out.parent.mkdir(parents=True, exist_ok=True)

    expected = fetch(url + ".CHECKSUM").decode().split()[0]
    if out.exists() and sha256(out) == expected:
        print(f"skip   {name}（已存在，校验通过）")
        return out

    tmp = out.with_suffix(".part")
    tmp.write_bytes(fetch(url))
    got = sha256(tmp)
    if got != expected:
        tmp.unlink()
        raise RuntimeError(f"{name} 校验失败：期望 {expected}，得到 {got}")
    tmp.rename(out)
    print(f"ok     {name}  {out.stat().st_size / 1e6:.1f} MB")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--start", default="2026-11-28")
    ap.add_argument("--end", default="2026-11-30")
    a = ap.parse_args(argv)
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    days = [start + dt.timedelta(d) for d in range((end - start).days + 1)]
    for sym in a.symbols:
        for day in days:
            download_day(sym, day)


if __name__ == "__main__":
    sys.exit(main())
