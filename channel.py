#!/usr/bin/env python3
"""
로그 스케일 평행 채널 차트 (월봉 + 주봉)

사용법:
    python channel.py 현대제철
    python channel.py BE
    python channel.py 비트코인 --start 2015-01-01
    python channel.py 005930 --method reg

채널 계산 (로그 가격 기준):
  - minwidth (기본): 모든 고가/저가를 감싸는 '가장 좁은' 평행 채널.
                     한쪽 선이 두 개의 고점(또는 저점)에 닿고, 반대쪽 선이 한 점에 닿는
                     — 사람이 손으로 긋는 채널과 같은 방식.
  - reg            : 종가 로그 회귀선 기울기 + 최고점/최저점에 닿도록 상·하단 평행이동.

채널은 최근 90일을 뺀 과거 봉으로 긋는다. 그래야 최근 가격이 하단을 '이탈'했는지 보인다.
(--recent 0 으로 주면 오늘까지 전부 포함해 긋는다)
"""
import argparse
import datetime as dt
import os
import re
import sys
import urllib.parse

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from matplotlib import font_manager

# ---------- 스타일 (TradingView 다크 느낌) ----------
BG = "#0b0b0e"
PANEL = "#0f1528"
UP = "#ef4444"        # 양봉 (빨강)
DOWN = "#6b7fb3"      # 음봉 (청회색)
CH_LINE = "#2f6bff"
MID = "#e6d33a"
TXT = "#d1d4dc"
GRID = "#1c2030"

for f in ["NanumGothic", "NanumBarunGothic", "Noto Sans CJK KR", "Malgun Gothic", "AppleGothic"]:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

ALIASES = {
    "비트코인": "BTC-USD", "BTC": "BTC-USD", "BITCOIN": "BTC-USD",
    "이더리움": "ETH-USD", "ETH": "ETH-USD",
    "코스피": "^KS11", "KOSPI": "^KS11", "코스닥": "^KQ11", "KOSDAQ": "^KQ11",
    "나스닥": "^IXIC", "NASDAQ": "^IXIC", "S&P500": "^GSPC", "SP500": "^GSPC",
    "금": "GC=F", "GOLD": "GC=F", "은": "SI=F", "SILVER": "SI=F",
}


# ---------- 종목 찾기 ----------
def naver_search(q):
    url = ("https://m.stock.naver.com/front-api/search/autoComplete?query="
           + urllib.parse.quote(q) + "&target=stock,index")
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        return r.json()["result"]["items"]
    except Exception:
        return []


def naver_to_yahoo(item):
    code, t = item["code"], item.get("typeCode", "")
    if item.get("nationCode") == "KOR":
        return code + (".KQ" if t == "KOSDAQ" else ".KS")
    return code.replace(" ", "-").replace(".", "-")


def resolve(query):
    """입력(한글명/티커/6자리코드) -> (야후 티커, 표시 이름)"""
    q = query.strip()
    if q.upper() in ALIASES or q in ALIASES:
        t = ALIASES.get(q.upper(), ALIASES.get(q))
        return t, q
    if re.fullmatch(r"\d{6}|\d{4}[A-Z]\d", q.upper()):          # 한국 종목코드
        items = naver_search(q)
        if items:
            return naver_to_yahoo(items[0]), items[0]["name"]
        return q + ".KS", q
    if re.fullmatch(r"[A-Za-z0-9.\-=^]+", q):                    # 야후 티커 그대로
        return q.upper(), q.upper()
    items = naver_search(q)                                      # 한글 이름
    if not items:
        sys.exit(f"'{q}' 종목을 찾지 못했습니다. 티커(예: 004020.KS, AAPL)로 입력해보세요.")
    exact = [i for i in items if i["name"].replace(" ", "") == q.replace(" ", "")]
    it = (exact or items)[0]
    return naver_to_yahoo(it), it["name"]


def load(ticker, interval, start=None):
    df = yf.Ticker(ticker).history(period="max", interval=interval, auto_adjust=False)
    if df.empty:
        return df
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df = df[(df > 0).all(axis=1)]
    df.index = df.index.tz_localize(None)
    if start:
        df = df[df.index >= pd.Timestamp(start)]
    return df


# ---------- 채널 계산 ----------
def _hull(xs, ys, upper):
    pts = sorted(zip(xs, ys))
    h = []
    for p in pts:
        while len(h) >= 2:
            (x1, y1), (x2, y2) = h[-2], h[-1]
            cross = (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
            if (upper and cross >= 0) or (not upper and cross <= 0):
                h.pop()
            else:
                break
        h.append(p)
    return h


def channel(x, hi, lo, close, method="minwidth"):
    """x: 시간(일 단위 float), 반환: slope, 하단 절편, 상단 절편 (log10 가격)"""
    yh, yl = np.log10(hi), np.log10(lo)
    if method == "reg":
        slope = np.polyfit(x, np.log10(close), 1)[0]
    else:
        cand = set()
        for h in (_hull(x, yh, True), _hull(x, yl, False)):
            for (x1, y1), (x2, y2) in zip(h, h[1:]):
                if x2 != x1:
                    cand.add((y2 - y1) / (x2 - x1))
        cand = np.array(sorted(cand)) if cand else np.array([0.0])
        widths = [(yh - m * x).max() - (yl - m * x).min() for m in cand]
        slope = cand[int(np.argmin(widths))]
    b_up = (yh - slope * x).max()
    b_lo = (yl - slope * x).min()
    return slope, b_lo, b_up


# ---------- 그리기 ----------
def fmt_price(v):
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:,.2f}"
    return f"{v:,.4g}"


RECENT_DAYS = 90   # 채널 계산에서 빼는 최근 기간 (이 기간의 가격이 채널을 이탈했는지 본다)


def fit(df, method="minwidth", recent_days=RECENT_DAYS):
    """최근 recent_days 를 뺀 과거 봉으로 채널 계산. 반환: t0, slope, b_lo, b_up, hist(과거 봉)"""
    cut = pd.Timestamp(dt.date.today()) - pd.Timedelta(days=recent_days)
    hist = df[df.index < cut] if recent_days else df
    if len(hist) < 10:
        hist = df
    t0 = df.index[0]
    x = (hist.index - t0).days.values.astype(float)
    slope, b_lo, b_up = channel(x, hist.High.values, hist.Low.values, hist.Close.values, method)
    return t0, slope, b_lo, b_up, hist


def draw(ax, df, title, method, bar_days, recent_days=RECENT_DAYS):
    t0, slope, b_lo, b_up, hist = fit(df, method, recent_days)
    x = (df.index - t0).days.values.astype(float)

    today = pd.Timestamp(dt.date.today())
    x_today = float((today - t0).days)
    x_end = x_today + (x[-1] - x[0]) * 0.12           # 오른쪽 여백 (채널 연장)
    xs = np.array([x[0] - (x[-1] - x[0]) * 0.02, x_end])
    dates = [t0 + pd.Timedelta(days=v) for v in xs]
    lo_line = 10 ** (b_lo + slope * xs)
    up_line = 10 ** (b_up + slope * xs)
    mid_line = 10 ** ((b_lo + b_up) / 2 + slope * xs)

    ax.set_facecolor(BG)
    ax.fill_between(dates, lo_line, up_line, color=PANEL, zorder=0)
    ax.plot(dates, up_line, color=CH_LINE, lw=1.6, zorder=2)
    ax.plot(dates, lo_line, color=CH_LINE, lw=1.6, zorder=2)
    ax.plot(dates, mid_line, color=MID, lw=0.9, ls=(0, (4, 4)), zorder=2)

    # 캔들
    w = bar_days * 0.65
    for d, o, h, l, c in zip(df.index, df.Open, df.High, df.Low, df.Close):
        col = UP if c >= o else DOWN
        ax.vlines(d, l, h, color=col, lw=0.8, zorder=3)
        lo_b, hi_b = min(o, c), max(o, c)
        if hi_b / lo_b < 1.0005:
            hi_b = lo_b * 1.0005
        ax.bar(d, hi_b - lo_b, bottom=lo_b, width=w, color=col, zorder=4, linewidth=0)

    # 오늘 기준 채널 값
    lo_t = 10 ** (b_lo + slope * x_today)
    up_t = 10 ** (b_up + slope * x_today)
    mid_t = 10 ** ((b_lo + b_up) / 2 + slope * x_today)
    last = df.Close.iloc[-1]
    pos = (np.log10(last) - np.log10(lo_t)) / (np.log10(up_t) - np.log10(lo_t)) * 100
    yearly = (10 ** (slope * 365.25) - 1) * 100

    if len(hist) < len(df):   # 채널 계산에서 뺀 최근 구간 표시
        ax.axvspan(df.index[len(hist)], today, color="#ffffff", alpha=0.04, zorder=1)
    ax.axhline(last, color=UP, lw=0.6, ls=":", zorder=1)
    ax.axvline(today, color="#555", lw=0.6, ls=":", zorder=1)
    for v, c in [(up_t, CH_LINE), (lo_t, CH_LINE), (mid_t, MID)]:
        ax.scatter([today], [v], color=c, s=18, zorder=5)
        ax.annotate(fmt_price(v), (today, v), xytext=(6, 0), textcoords="offset points",
                    color=c, fontsize=8, va="center", zorder=6)

    ax.set_yscale("log")
    ymin = min(df.Low.min(), lo_line.min()) * 0.85
    ymax = max(df.High.max(), up_line.max()) * 1.15
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(dates[0], dates[1])
    ax.yaxis.tick_right()
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_price(v)))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=14))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(colors=TXT, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.5)

    info = (f"{title}   현재가 {fmt_price(last)}\n"
            f"채널 상단 {fmt_price(up_t)} ({(up_t/last-1)*100:+.1f}%)   "
            f"중앙 {fmt_price(mid_t)} ({(mid_t/last-1)*100:+.1f}%)   "
            f"하단 {fmt_price(lo_t)} ({(lo_t/last-1)*100:+.1f}%)\n"
            f"채널 내 위치 {pos:.0f}%  (0%=하단, 100%=상단)   채널 기울기 연 {yearly:+.1f}%"
            + (f"\n▼ 하단 이탈 {(last/lo_t-1)*100:.1f}%" if last < lo_t else "")
            + (f"\n(채널은 최근 {recent_days}일을 뺀 과거 봉으로 계산, 밝은 구간)" if len(hist) < len(df) else ""))
    ax.text(0.01, 0.98, info, transform=ax.transAxes, va="top", ha="left", color=TXT,
            fontsize=9, zorder=7,
            bbox=dict(facecolor=BG, edgecolor=GRID, alpha=0.85, boxstyle="round,pad=0.4"))
    return dict(last=last, upper=up_t, mid=mid_t, lower=lo_t, pos=pos, yearly=yearly)


def main():
    ap = argparse.ArgumentParser(description="로그 스케일 평행 채널 (월봉+주봉)")
    ap.add_argument("query", help="종목명/티커 (예: 현대제철, 005930, BE, BTC-USD)")
    ap.add_argument("--start", help="채널 계산 시작일 (예: 2015-01-01). 기본: 전체 기간")
    ap.add_argument("--method", default="minwidth", choices=["minwidth", "reg"])
    ap.add_argument("--recent", type=int, default=RECENT_DAYS,
                    help="채널 계산에서 뺄 최근 일수 (기본 90, 0이면 전부 포함)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "charts"))
    a = ap.parse_args()

    ticker, name = resolve(a.query)
    print(f"종목: {name} ({ticker})")
    m = load(ticker, "1mo", a.start)
    w = load(ticker, "1wk", a.start)
    if m.empty:
        sys.exit(f"{ticker} 데이터를 가져오지 못했습니다.")

    today = dt.date.today().isoformat()
    fig, axes = plt.subplots(2, 1, figsize=(16, 15), facecolor=BG)
    fig.suptitle(f"{name} ({ticker})  ·  로그 스케일 채널  ·  기준일 {today}",
                 color=TXT, fontsize=15, y=0.995)
    rm = draw(axes[0], m, "월봉 (1M)", a.method, 30, a.recent)
    rw = draw(axes[1], w, "주봉 (1W)", a.method, 7, a.recent) if not w.empty else None
    fig.tight_layout(rect=(0, 0, 1, 0.985))

    os.makedirs(a.out, exist_ok=True)
    safe = re.sub(r"[^\w.\-]+", "_", f"{name}_{ticker}")
    path = os.path.join(a.out, f"{safe}_{today}.png")
    fig.savefig(path, dpi=110, facecolor=BG)
    print(f"저장: {path}")
    for lbl, r in [("월봉", rm), ("주봉", rw)]:
        if r:
            print(f"[{lbl}] 현재 {fmt_price(r['last'])} | 상단 {fmt_price(r['upper'])} | "
                  f"중앙 {fmt_price(r['mid'])} | 하단 {fmt_price(r['lower'])} | "
                  f"채널위치 {r['pos']:.0f}% | 기울기 연 {r['yearly']:+.1f}%")


if __name__ == "__main__":
    main()
