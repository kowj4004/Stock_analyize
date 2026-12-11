#!/usr/bin/env python3
"""
채널 하단 터치 종목 스크리너 (코스피 / 코스닥 / 나스닥)

    python screener.py               # 상위 10개 추천
    python screener.py --n 5
    python screener.py --markets KOSPI,KOSDAQ --pos 10

절차:
  1) 네이버 증권 '거래대금 상위' 종목 (ETF/ETN 제외), 시장별 --universe 개
  2) 최근 3개월 일평균 거래대금 필터 (한국 --min-krw 억원, 미국 --min-usd 백만달러)
  3) 월봉 전체 기간, 로그 스케일, 최소폭 평행채널 계산 (channel.py 와 동일)
  4) 조건:  채널 기울기 > 0 (상승 채널)
           상장 후 --min-years 년 이상 (기본 7년)
           하단선이 2번 이상, 그 중 1번은 2년 이상 전에 지지했던 '검증된' 하단선
           현재가의 채널 내 위치 <= --pos %
  5) 채널 위치가 낮은 순(하단에 가까운 순)으로 N개 → 월봉/주봉 차트 + HTML 리포트
"""
import argparse
import base64
import datetime as dt
import io
import os
import sys

import numpy as np
import pandas as pd
import requests
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import channel as ch  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0"}
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------- 1) 거래대금 상위 종목 ----------
def universe(market, count):
    out, page = [], 1
    while len(out) < count and page <= 10:
        if market in ("KOSPI", "KOSDAQ"):
            url = f"https://m.stock.naver.com/api/stocks/priceTop/{market}?page={page}&pageSize=100"
        else:
            url = f"https://api.stock.naver.com/stock/exchange/{market}/priceTop?page={page}&pageSize=100"
        try:
            stocks = requests.get(url, headers=UA, timeout=15).json()["stocks"]
        except Exception as e:
            print(f"  [{market}] 목록 실패: {e}")
            break
        if not stocks:
            break
        for s in stocks:
            if s.get("stockEndType") != "stock":
                continue
            if market in ("KOSPI", "KOSDAQ"):
                code = s["itemCode"]
                yt = code + (".KS" if market == "KOSPI" else ".KQ")
            else:
                code = s["symbolCode"]
                yt = code.replace(".", "-")
            out.append(dict(market=market, code=code, yahoo=yt, name=s["stockName"]))
        page += 1
    return out[:count]


# ---------- 2~4) 채널 평가 ----------
def evaluate(df, min_years, touch_tol=0.03, old_months=24):
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    if len(df) < min_years * 12:
        return None
    x = (df.index - df.index[0]).days.values.astype(float)
    slope, b_lo, b_up = ch.channel(x, df.High.values, df.Low.values, df.Close.values)
    if slope <= 0:
        return None
    width = b_up - b_lo
    lo_line = b_lo + slope * x
    # 하단선을 지지했던 봉들 (채널폭의 touch_tol 이내)
    touch = (np.log10(df.Low.values) - lo_line) <= width * touch_tol
    old = touch[: max(len(df) - old_months, 0)]
    if not old.any() or touch.sum() < 2:      # 과거 지지 + 최소 2번 이상 지지된 하단선
        return None
    x_today = float((pd.Timestamp(dt.date.today()) - df.index[0]).days)
    lo_t = 10 ** (b_lo + slope * x_today)
    up_t = 10 ** (b_up + slope * x_today)
    last = df.Close.iloc[-1]
    pos = (np.log10(last) - np.log10(lo_t)) / width * 100
    tv = (df.Close * df.Volume).iloc[-4:-1].mean() / 21 if len(df) > 4 else np.nan  # 최근 3개월 일평균
    touches = int(touch.sum())
    return dict(last=last, lower=lo_t, upper=up_t, pos=pos, to_lower=(lo_t / last - 1) * 100,
                to_upper=(up_t / last - 1) * 100, yearly=(10 ** (slope * 365.25) - 1) * 100,
                touches=touches, avg_value=tv, since=df.index[0].year)


def batch_monthly(tickers, chunk=100):
    res = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        d = yf.download(part, period="max", interval="1mo", group_by="ticker",
                        auto_adjust=False, threads=True, progress=False)
        for t in part:
            try:
                sub = d[t] if len(part) > 1 else d
                if isinstance(sub.columns, pd.MultiIndex):
                    sub = sub.droplevel(0, axis=1)
                sub = sub.dropna(subset=["Close"])
                if not sub.empty:
                    sub.index = sub.index.tz_localize(None) if sub.index.tz else sub.index
                    res[t] = sub
            except KeyError:
                pass
    return res


# ---------- 5) 리포트 ----------
def fmt_value(v, market):
    if market in ("KOSPI", "KOSDAQ"):
        return f"{v / 1e8:,.0f}억원"
    return f"${v / 1e6:,.0f}M"


def chart_png(yahoo, title):
    import matplotlib.pyplot as plt
    m = ch.load(yahoo, "1mo")
    w = ch.load(yahoo, "1wk")
    fig, axes = plt.subplots(2, 1, figsize=(16, 15), facecolor=ch.BG)
    fig.suptitle(title, color=ch.TXT, fontsize=15, y=0.995)
    ch.draw(axes[0], m, "월봉 (1M)", "minwidth", 30)
    rw = ch.draw(axes[1], w, "주봉 (1W)", "minwidth", 7) if not w.empty else None
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    buf = io.BytesIO()
    fig.savefig(buf, dpi=90, facecolor=ch.BG, format="png")
    plt.close(fig)
    return buf.getvalue(), rw


def main():
    ap = argparse.ArgumentParser(description="채널 하단 터치 종목 스크리너")
    ap.add_argument("--n", type=int, default=10, help="추천 종목 수")
    ap.add_argument("--markets", default="KOSPI,KOSDAQ,NASDAQ")
    ap.add_argument("--universe", type=int, default=300, help="시장별 거래대금 상위 몇 종목을 볼지")
    ap.add_argument("--pos", type=float, default=15, help="채널 내 위치 상한 %% (0=하단)")
    ap.add_argument("--min-years", type=int, default=7, help="최소 상장 기간(년)")
    ap.add_argument("--min-krw", type=float, default=50, help="한국 일평균 거래대금 하한 (억원)")
    ap.add_argument("--min-usd", type=float, default=30, help="미국 일평균 거래대금 하한 (백만달러)")
    ap.add_argument("--per-market", type=int, default=0,
                    help="시장별로 몇 개씩 뽑을지 (0이면 전체에서 --n 개)")
    ap.add_argument("--out", default=os.path.join(HERE, "reports"))
    a = ap.parse_args()

    today = dt.date.today().isoformat()
    cands = []
    for mk in [m.strip().upper() for m in a.markets.split(",") if m.strip()]:
        u = universe(mk, a.universe)
        print(f"[{mk}] 거래대금 상위 {len(u)}종목")
        cands += u
    data = batch_monthly([c["yahoo"] for c in cands])
    print(f"월봉 데이터 {len(data)}/{len(cands)}종목")

    rows = []
    for c in cands:
        df = data.get(c["yahoo"])
        if df is None:
            continue
        r = evaluate(df, a.min_years)
        if not r:
            continue
        kr = c["market"] in ("KOSPI", "KOSDAQ")
        if not (r["avg_value"] >= (a.min_krw * 1e8 if kr else a.min_usd * 1e6)):
            continue
        rows.append({**c, **r})
    hits = sorted([r for r in rows if r["pos"] <= a.pos], key=lambda r: r["pos"])
    print(f"상승채널 유효 {len(rows)}종목 → 하단 근접(위치 ≤ {a.pos:.0f}%) {len(hits)}종목")
    if a.per_market:
        picks = []
        for mk in dict.fromkeys(r["market"] for r in cands):
            picks += [r for r in hits if r["market"] == mk][: a.per_market]
        picks.sort(key=lambda r: r["pos"])
    else:
        picks = hits[: a.n]

    os.makedirs(a.out, exist_ok=True)
    cards = []
    for i, p in enumerate(picks, 1):
        title = f"#{i} {p['name']} ({p['yahoo']}) · {p['market']} · 기준일 {today}"
        try:
            png, rw = chart_png(p["yahoo"], title)
        except Exception as e:
            print(f"  차트 실패 {p['yahoo']}: {e}")
            png, rw = None, None
        p["wpos"] = rw["pos"] if rw else np.nan
        cards.append((p, png))
        print(f"#{i:2d} {p['market']:6s} {p['name'][:14]:14s} {p['yahoo']:10s} "
              f"현재 {ch.fmt_price(p['last']):>10s}  하단 {ch.fmt_price(p['lower']):>10s} "
              f"({p['to_lower']:+.1f}%)  월봉위치 {p['pos']:4.1f}%  주봉위치 {p['wpos']:4.1f}%  "
              f"상단까지 {p['to_upper']:+.0f}%  기울기 연{p['yearly']:+.0f}%  "
              f"거래대금 {fmt_value(p['avg_value'], p['market'])}")

    # CSV
    pd.DataFrame(hits).to_csv(os.path.join(a.out, f"candidates_{today}.csv"), index=False,
                              encoding="utf-8-sig")
    # HTML
    trs = "".join(
        f"<tr><td>{i}</td><td>{p['market']}</td><td><b>{p['name']}</b><br><small>{p['yahoo']}</small></td>"
        f"<td>{ch.fmt_price(p['last'])}</td><td>{ch.fmt_price(p['lower'])}<br><small>{p['to_lower']:+.1f}%</small></td>"
        f"<td><b>{p['pos']:.1f}%</b></td><td>{p['wpos']:.1f}%</td><td>{p['to_upper']:+.0f}%</td>"
        f"<td>{p['yearly']:+.0f}%</td><td>{p['touches']}</td><td>{fmt_value(p['avg_value'], p['market'])}</td></tr>"
        for i, (p, _) in enumerate(cards, 1))
    imgs = "".join(
        f"<h3>#{i} {p['name']} <small>{p['yahoo']} · {p['market']}</small></h3>"
        + (f"<img src='data:image/png;base64,{base64.b64encode(png).decode()}'>" if png else "<p>차트 없음</p>")
        for i, (p, png) in enumerate(cards, 1))
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>채널 하단 종목 {today}</title><style>
body{{background:#0b0b0e;color:#d1d4dc;font-family:'Noto Sans KR','Malgun Gothic',sans-serif;margin:0;padding:16px;max-width:1200px;margin:auto}}
h1{{font-size:22px}} h3{{margin-top:32px;border-top:1px solid #222;padding-top:16px}} small{{color:#8a8fa3}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:8px 10px;border-bottom:1px solid #1c2030;text-align:right;white-space:nowrap}}
th{{color:#8a8fa3;font-weight:normal}} td:nth-child(3),th:nth-child(3),td:nth-child(2){{text-align:left}}
img{{width:100%;border-radius:6px}} .note{{color:#8a8fa3;font-size:13px;line-height:1.6}}
</style></head><body>
<h1>채널 하단 터치 종목 · {today}</h1>
<p class="note">대상: {a.markets} 거래대금 상위 {a.universe}종목씩 · 일평균 거래대금 ≥ {a.min_krw:.0f}억원 / ${a.min_usd:.0f}M ·
월봉 전체기간 로그 최소폭 평행채널 · 상승채널 · 하단 2회 이상 지지(1회는 2년 이상 전) · 채널 내 위치 ≤ {a.pos:.0f}%<br>
조건 통과 {len(hits)}종목 중 하단에 가까운 순 {len(picks)}개. 위치 0% = 채널 하단, 100% = 상단.</p>
<div class="tw"><table><tr><th>#</th><th>시장</th><th>종목</th><th>현재가</th><th>채널 하단</th><th>월봉 위치</th>
<th>주봉 위치</th><th>상단까지</th><th>채널 기울기(연)</th><th>하단 터치 수</th><th>일평균 거래대금</th></tr>{trs}</table></div>
{imgs}
<p class="note">기계적으로 그은 채널에 따른 참고 자료이며 투자 권유가 아닙니다. 하단 이탈 시 채널이 깨질 수 있습니다.</p>
</body></html>"""
    path = os.path.join(a.out, f"channel_bottom_{today}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"리포트: {path}")


if __name__ == "__main__":
    main()
