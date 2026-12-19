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
  5) 두 그룹으로 나눠 추천 → 월봉/주봉 차트 + HTML 리포트
       살짝 이탈: 최근 90일을 뺀 과거 채널의 하단선 아래로 --break-pct %% 이내 내려간 종목
       하단 근접: 하단선 위, 채널 내 위치 --pos %% 이하
"""
import argparse
import base64
import datetime as dt
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import requests
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import channel as ch  # noqa: E402

SCORES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "score_table.json")


def episodes(mask, gap=6):
    """터치한 봉들을 '별개의 터치' 횟수로 (6개월 이상 떨어진 것만 따로 셈, backtest.py 와 같음)"""
    idx = np.flatnonzero(mask)
    return 0 if idx.size == 0 else int(1 + (np.diff(idx) >= gap).sum())


def idea_score(market, lo_ep, up_ep):
    """백테스트 점수표(score_table.json)에서 시장 × 하단 터치 × 상단 터치 칸의 1~10점"""
    try:
        tbl = json.load(open(SCORES_PATH))
    except Exception:
        return None, None
    if lo_ep < 2:          # 하단 지지가 사실상 1번뿐인 채널은 백테스트 대상 밖
        return 1, None
    lo = "2" if lo_ep <= 2 else "3" if lo_ep == 3 else "4+"
    up = "0-1" if up_ep <= 1 else "2+"
    c = tbl.get(f"{market}|{lo}|{up}")
    return (c["score"], c["edge"]) if c else (1, None)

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
    # 최근 90일을 뺀 과거 봉으로 채널 → 최근 가격이 하단을 이탈했는지 볼 수 있다
    t0, slope, b_lo, b_up, hist = ch.fit(df)
    if slope <= 0:
        return None
    width = b_up - b_lo
    xh = (hist.index - t0).days.values.astype(float)
    # 하단선을 지지했던 과거 봉들 (채널폭의 touch_tol 이내)
    touch = (np.log10(hist.Low.values) - (b_lo + slope * xh)) <= width * touch_tol
    old = touch[: max(len(hist) - old_months, 0)]
    if not old.any() or touch.sum() < 2:      # 과거 지지 + 최소 2번 이상 지지된 하단선
        return None
    up_touch = ((b_up + slope * xh) - np.log10(hist.High.values)) <= width * touch_tol
    lo_ep, up_ep = episodes(touch), episodes(up_touch)
    x_today = float((pd.Timestamp(dt.date.today()) - t0).days)
    lo_t = 10 ** (b_lo + slope * x_today)
    up_t = 10 ** (b_up + slope * x_today)
    last = df.Close.iloc[-1]
    pos = (np.log10(last) - np.log10(lo_t)) / width * 100
    tv = (df.Close * df.Volume).iloc[-4:-1].mean() / 21 if len(df) > 4 else np.nan  # 최근 3개월 일평균
    return dict(last=last, lower=lo_t, upper=up_t, pos=pos, to_lower=(lo_t / last - 1) * 100,
                below=(last / lo_t - 1) * 100, to_upper=(up_t / last - 1) * 100,
                yearly=(10 ** (slope * 365.25) - 1) * 100,
                touches=int(touch.sum()), lo_ep=lo_ep, up_ep=up_ep, avg_value=tv, since=df.index[0].year)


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
    ap.add_argument("--break-pct", type=float, default=10,
                    help="하단을 이만큼(%%)까지 깨고 내려간 종목은 '살짝 이탈'로 포함")
    ap.add_argument("--min-years", type=int, default=7, help="최소 상장 기간(년)")
    ap.add_argument("--min-krw", type=float, default=50, help="한국 일평균 거래대금 하한 (억원)")
    ap.add_argument("--min-usd", type=float, default=30, help="미국 일평균 거래대금 하한 (백만달러)")
    ap.add_argument("--per-market", type=int, default=0,
                    help="시장별로 몇 개씩 뽑을지 (0이면 전체에서 --n 개)")
    ap.add_argument("--min-score", type=int, default=0,
                    help="하단 근접 그룹에서 백테스트 점수(1~10)가 이 이상인 종목만")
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
        r["score"], r["edge"] = idea_score(c["market"], r["lo_ep"], r["up_ep"])
        rows.append({**c, **r})
    # 하단 근접: 백테스트 점수 --min-score 이상만, 점수 높은 순 → 하단에 가까운 순
    near = sorted([r for r in rows if 0 <= r["pos"] <= a.pos and (r["score"] or 0) >= a.min_score],
                  key=lambda r: (-(r["score"] or 0), r["pos"]))
    brk = sorted([r for r in rows if r["pos"] < 0 and r["below"] >= -a.break_pct],
                 key=lambda r: -r["below"])
    for r in near:
        r["status"] = "하단 근접"
    for r in brk:
        r["status"] = "살짝 이탈"
    hits = brk + near
    # 가상매매 데이터 축적용: 점수와 상관없이 하단 근접 전부 + 살짝 이탈 전부
    allr = []
    for r in rows:
        if 0 <= r["pos"] <= a.pos:
            grp = "추천" if (r["score"] or 0) >= a.min_score else "저점수"
        elif r["pos"] < 0 and r["below"] >= -a.break_pct:
            grp = "이탈"
        else:
            continue
        allr.append({**r, "group": grp})
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(allr).to_csv(os.path.join(a.out, f"all_{today}.csv"), index=False, encoding="utf-8-sig")
    print(f"상승채널 유효 {len(rows)}종목 → 살짝 이탈(하단 아래 {a.break_pct:.0f}% 이내) {len(brk)}종목, "
          f"하단 근접(위치 ≤ {a.pos:.0f}%) {len(near)}종목")

    def take(lst, k):
        if a.per_market:
            out = []
            for mk in dict.fromkeys(r["market"] for r in cands):
                out += [r for r in lst if r["market"] == mk][:k]
            return out
        return lst[:k]
    picks_brk = take(brk, a.per_market or a.n)
    picks_near = take(near, a.per_market or a.n)
    picks = picks_brk + picks_near

    os.makedirs(a.out, exist_ok=True)
    cards = []
    for i, p in enumerate(picks, 1):
        title = f"#{i} [{p['status']}] {p['name']} ({p['yahoo']}) · {p['market']} · 기준일 {today}"
        try:
            png, rw = chart_png(p["yahoo"], title)
        except Exception as e:
            print(f"  차트 실패 {p['yahoo']}: {e}")
            png, rw = None, None
        p["wpos"] = rw["pos"] if rw else np.nan
        p["chart"] = ""
        if png:   # 텔레그램 전송용 차트 파일
            cdir = os.path.join(a.out, f"charts_{today}")
            os.makedirs(cdir, exist_ok=True)
            p["chart"] = os.path.join(cdir, f"{i:02d}_{p['yahoo']}.png")
            with open(p["chart"], "wb") as f:
                f.write(png)
        cards.append((i, p, png))
        print(f"#{i:2d} [{p['status']}] {p['market']:6s} {p['name'][:14]:14s} {p['yahoo']:10s} "
              f"현재 {ch.fmt_price(p['last']):>10s}  하단 {ch.fmt_price(p['lower']):>10s} "
              f"(현재가는 하단 대비 {p['below']:+.1f}%)  월봉위치 {p['pos']:5.1f}%  주봉위치 {p['wpos']:5.1f}%  "
              f"기울기 연{p['yearly']:+.0f}%  터치 {p['lo_ep']}/{p['up_ep']}  점수 {p['score']}  거래대금 {fmt_value(p['avg_value'], p['market'])}")

    # CSV (조건 통과 전체)
    pd.DataFrame([p for _, p, _ in cards]).to_csv(os.path.join(a.out, f"picks_{today}.csv"), index=False,
                                                encoding="utf-8-sig")
    pd.DataFrame(hits).to_csv(os.path.join(a.out, f"candidates_{today}.csv"), index=False,
                              encoding="utf-8-sig")

    def row(i, p):
        col = "#ef4444" if p["below"] < 0 else "#d1d4dc"
        return (f"<tr><td>{i}</td><td>{p['market']}</td><td><b>{p['name']}</b><br><small>{p['yahoo']}</small></td>"
                f"<td>{ch.fmt_price(p['last'])}</td><td>{ch.fmt_price(p['lower'])}</td>"
                f"<td style='color:{col}'><b>{p['below']:+.1f}%</b></td>"
                f"<td>{p['pos']:.1f}%</td><td>{p['wpos']:.1f}%</td>"
                f"<td>{p['yearly']:+.0f}%</td><td>{p['lo_ep']} / {p['up_ep']}</td>"
                f"<td>{ch.fmt_price(p['lower'])} / {ch.fmt_price(p['lower'] * 0.97)} / {ch.fmt_price(p['lower'] * 1.10)}</td>"
                f"<td><b>{p['score'] if p['status'] == '하단 근접' else 1}</b></td><td>{fmt_value(p['avg_value'], p['market'])}</td></tr>")

    head = ("<tr><th>#</th><th>시장</th><th>종목</th><th>현재가</th><th>채널 하단</th><th>하단 대비</th>"
            "<th>월봉 위치</th><th>주봉 위치</th><th>채널 기울기(연)</th><th>터치 하단/상단</th><th>지정가/손절/익절</th><th>점수(1~10)</th><th>일평균 거래대금</th></tr>")
    sec_brk = [(i, p) for i, p, _ in cards if p["status"] == "살짝 이탈"]
    sec_near = [(i, p) for i, p, _ in cards if p["status"] == "하단 근접"]

    def table(title, desc, items, total):
        body = "".join(row(i, p) for i, p in items) or "<tr><td colspan=13 style='text-align:center'>해당 종목 없음</td></tr>"
        return (f"<h2>{title} <small>({len(items)}개 / 조건 통과 {total}종목)</small></h2>"
                f"<p class='note'>{desc}</p><div class='tw'><table>{head}{body}</table></div>")

    imgs = "".join(
        f"<h3>#{i} [{p['status']}] {p['name']} <small>{p['yahoo']} · {p['market']}</small></h3>"
        + (f"<img src='data:image/png;base64,{base64.b64encode(png).decode()}'>" if png else "<p>차트 없음</p>")
        for i, p, png in cards)
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>채널 하단 종목 {today}</title><style>
body{{background:#0b0b0e;color:#d1d4dc;font-family:'Noto Sans KR','Malgun Gothic',sans-serif;margin:0;padding:16px;max-width:1200px;margin:auto}}
h1{{font-size:22px}} h2{{font-size:18px;margin-top:28px}} h3{{margin-top:32px;border-top:1px solid #222;padding-top:16px}} small{{color:#8a8fa3;font-weight:normal}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:8px 10px;border-bottom:1px solid #1c2030;text-align:right;white-space:nowrap}}
th{{color:#8a8fa3;font-weight:normal}} td:nth-child(3),th:nth-child(3),td:nth-child(2){{text-align:left}}
img{{width:100%;border-radius:6px}} .note{{color:#8a8fa3;font-size:13px;line-height:1.6}}
</style></head><body>
<h1>채널 하단 종목 · {today}</h1>
<p class="note">대상: {a.markets} 거래대금 상위 {a.universe}종목씩 · 일평균 거래대금 ≥ {a.min_krw:.0f}억원 / ${a.min_usd:.0f}M · 상장 {a.min_years}년+ ·
월봉 로그 최소폭 평행채널(최근 {ch.RECENT_DAYS}일을 뺀 과거 봉으로 계산) · 상승채널 · 하단 2회 이상 지지(1회는 2년 이상 전).<br>
하단 대비 = 현재가가 채널 하단선보다 몇 % 위(+)/아래(−)인지. 위치 0% = 하단, 100% = 상단.</p>
{table("▼ 살짝 이탈", f"현재가가 채널 하단선 아래로 {a.break_pct:.0f}% 이내 내려간 종목. 하단선 회복 여부를 지켜볼 후보.", sec_brk, len(brk))}
{table("● 하단 근접", f"현재가가 채널 하단 위, 채널 내 위치 {a.pos:.0f}% 이하인 종목.", sec_near, len(near))}
{imgs}
<p class="note"><b>점수(1~10)</b>: 전 종목 백테스트(6,161종목, 1980년대~2025)에서 같은 시장·같은 터치 횟수
(하단 2/3/4+번 × 상단 0~1/2+번, 6개월 이상 떨어진 터치만 셈)인 채널에서 '하단선 지정가 매수 → −3% 손절 / +10% 익절'이
'아무 때나 매수'보다 거래당 얼마나 나았는지를, 표본이 적으면 깎아서 매긴 점수. 1점 = 효과 없음, 10점 = 거래당 약 +1%p 이상 우위.
'살짝 이탈' 종목은 이탈 후 매수 전략이 백테스트에서 효과가 없어 1점으로 표시(하단선 위로 회복하면 다시 '하단 근접'에서 점수 부여).<br>
지정가 = 오늘 채널 하단선, 손절 = 그 −3%, 익절 = 그 +10%.</p>
<p class="note">기계적으로 그은 채널에 따른 참고 자료이며 투자 권유가 아닙니다. 이탈이 커지면 채널이 깨진 것일 수 있습니다.</p>
</body></html>"""
    path = os.path.join(a.out, f"channel_bottom_{today}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"리포트: {path}")


if __name__ == "__main__":
    main()
