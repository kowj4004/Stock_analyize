#!/usr/bin/env python3
"""
상단·하단 터치 횟수별 채널 하단 매수 효과 분석

    python touch_matrix.py --monthly m.pkl --daily d.pkl [--combo 3_10]

- 터치 = 채널선에서 채널폭의 3% 이내까지 닿은 월봉. 6개월 이상 떨어진 터치만 별개로 센다 (backtest.episodes).
- 각 거래(A. 하단선 지정가 매수)는 진입 시점 채널의 하단 터치 수 × 상단 터치 수 칸에 들어간다.
- 같은 칸의 '아무 때나 매수(기준)' 와 건당 평균 수익을 빼서 채널 하단의 효과를 본다.
- 우연 점검: 차이 ÷ 표준오차, 앞 기간(~2014) / 뒤 기간(2015~) 각각의 차이,
  난수 가짜 주가에서 그 조합이 나오는 비율(실제 종목과 비교).
"""
import argparse
import datetime as dt
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest as bt  # noqa: E402
import backtest_trade as tr  # noqa: E402
import compare_rules as cr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = [1, 2, 3, 4, 5]          # 5 = 5번 이상
SPLIT = 2015


def cap(v):
    return min(int(v), LEVELS[-1])


def lab(v, atleast=False):
    if atleast:
        return f"{v}번+"
    return f"{v}번+" if v == LEVELS[-1] else f"{v}번"


def returns(recs, key):
    v = [r[key][1] * 100 - tr.COST for r in recs if r.get(key) is not None]
    return np.array(v)


def cell_stats(A, B, key):
    a, b = returns(A, key), returns(B, key)
    if len(a) < 1 or len(b) < 1:
        return None
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if len(a) > 1 and len(b) > 1 else np.nan
    wins = np.mean([r[key][0] == "익절" for r in A if r.get(key) is not None]) * 100
    out = dict(n=len(a), stocks=len({r["ticker"] for r in A}), diff=d, t=d / se if se else np.nan,
               a_mean=a.mean(), b_mean=b.mean(), win=wins)
    for lo, hi, nm in ((0, SPLIT, "early"), (SPLIT, 3000, "late")):
        aa = returns([r for r in A if lo <= r["date"].year < hi], key)
        bb = returns([r for r in B if lo <= r["date"].year < hi], key)
        out[nm] = aa.mean() - bb.mean() if len(aa) >= 20 and len(bb) >= 20 else np.nan
        out[nm + "_n"] = len(aa)
    return out


def matrix(A, B, key, atleast):
    res = {}
    for lo in LEVELS:
        for up in LEVELS:
            if atleast:
                fa = [r for r in A if r["lo_ep"] >= lo and r["up_ep"] >= up]
                fb = [r for r in B if r["lo_ep"] >= lo and r["up_ep"] >= up]
            else:
                fa = [r for r in A if cap(r["lo_ep"]) == lo and cap(r["up_ep"]) == up]
                fb = [r for r in B if cap(r["lo_ep"]) == lo and cap(r["up_ep"]) == up]
            res[(lo, up)] = cell_stats(fa, fb, key)
    return res


def dist(frames):
    """마지막 달 유효 채널의 (하단, 상단) 터치 수 분포 (%)"""
    cnt, tot = {}, 0
    for df in frames:
        d = df[["Open", "High", "Low", "Close"]].dropna()
        if len(d) < bt.MIN_BARS + 6:
            continue
        tot += 1
        s = bt.signals(d)
        if not s or not s[2] or s[2][-1]["t"] != len(s[0]) - 1:
            continue
        r = s[2][-1]
        k = (cap(r["lo_ep"]), cap(r["up_ep"]))
        cnt[k] = cnt.get(k, 0) + 1
    return {k: v / tot * 100 for k, v in cnt.items()}, tot


# ---------- HTML ----------
def bg(v, scale):
    if v is None or np.isnan(v):
        return ""
    k = max(-1, min(1, v / scale))
    return f"background:rgba({'47,107,255' if k > 0 else '239,68,68'},{0.08 + abs(k) * 0.55:.2f})"


def heat(res, fmt, val, scale, atleast, min_n=30):
    th = "<tr><th>하단 \\ 상단</th>" + "".join(f"<th>상단 {lab(u, atleast)}</th>" for u in LEVELS) + "</tr>"
    trs = ""
    for lo in LEVELS:
        tds = ""
        for up in LEVELS:
            c = res.get((lo, up))
            if not c or c["n"] < min_n:
                txt = "–" if not c else f"{c['n']}건"
                tds += f"<td style='color:#555'>{txt}</td>"
                continue
            v = val(c)
            tds += f"<td style='{bg(v, scale)}'>{fmt(c)}</td>"
        trs += f"<tr><td class='l'><b>하단 {lab(lo, atleast)}</b></td>{tds}</tr>"
    return f"<div class='tw'><table>{th}{trs}</table></div>"


def dist_table(real, fake):
    th = "<tr><th>하단 \\ 상단</th>" + "".join(f"<th>상단 {lab(u)}</th>" for u in LEVELS) + "</tr>"
    trs = ""
    for lo in LEVELS:
        tds = ""
        for up in LEVELS:
            r, f = real.get((lo, up), 0), fake.get((lo, up), 0)
            ratio = (r / f) if f > 0 else np.nan
            st = bg(np.log(ratio) if ratio == ratio and ratio > 0 else np.nan, 1.0)
            tds += f"<td style='{st}'>{r:.1f}% <small>/ {f:.1f}%</small></td>"
        trs += f"<tr><td class='l'><b>하단 {lab(lo)}</b></td>{tds}</tr>"
    return f"<div class='tw'><table>{th}{trs}</table></div>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monthly", required=True)
    ap.add_argument("--daily", required=True)
    ap.add_argument("--combo", default="3_10", help="손절_익절 (예: 3_10)")
    ap.add_argument("--trades-cache", help="거래 결과 pickle (있으면 재사용)")
    ap.add_argument("--n-fake", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_results"))
    a = ap.parse_args()
    cands, mdata = pickle.load(open(a.monthly, "rb"))
    if a.trades_cache and os.path.exists(a.trades_cache):
        trades = pickle.load(open(a.trades_cache, "rb"))
    else:
        ddata = pickle.load(open(a.daily, "rb"))
        trades = tr.run(cands, mdata, ddata)
        if a.trades_cache:
            pickle.dump(trades, open(a.trades_cache, "wb"))
    A = [r for r in trades["A"] if r.get("lo_ep") is not None]
    B = [r for r in trades["base"] if r.get("lo_ep") is not None]
    S, T = a.combo.split("_")

    rng = np.random.default_rng(7)
    real_d, n_real = dist(mdata.values())
    fake_d, n_fake = dist([cr.fake_monthly(rng) for _ in range(a.n_fake)])

    sections = ""
    summary = []
    for key, title in ((a.combo, f"손절 −{S}% / 익절 +{T}%"), ("3_20", "손절 −3% / 익절 +20%"), ("5_10", "손절 −5% / 익절 +10%")):
        for atleast in (True, False):
            res = matrix(A, B, key, atleast)
            for (lo, up), c in res.items():
                if c:
                    summary.append(dict(조합=key, 방식="이상" if atleast else "정확히", 하단=lo, 상단=up,
                                        거래수=c["n"], 종목수=c["stocks"], 익절률=c["win"], A평균=c["a_mean"],
                                        기준평균=c["b_mean"], 차이=c["diff"], t값=c["t"],
                                        차이_2014이전=c["early"], 차이_2015이후=c["late"]))
            if key != a.combo and not atleast:
                continue
            kind = "N번 이상 (누적)" if atleast else "정확히 N번"
            sections += f"<h2>{title} · {kind}</h2>"
            sections += "<div style='display:flex;gap:26px;flex-wrap:wrap'>"
            sections += ("<div><p class='note'>기준 대비 거래당 수익 차이 (%p) · 아래 작은 글씨 = 거래 수</p>"
                         + heat(res, lambda c: f"{c['diff']:+.2f}<br><small>{c['n']:,}건</small>", lambda c: c["diff"], 0.6, atleast) + "</div>")
            sections += ("<div><p class='note'>우연 점검: 차이 ÷ 표준오차 (2 이상이어야 우연이 아닐 가능성↑)</p>"
                         + heat(res, lambda c: f"{c['t']:.1f}", lambda c: c["t"] - 1, 2.0, atleast) + "</div>")
            sections += ("<div><p class='note'>기간별 재현: 2014년 이전 / 2015년 이후 차이 (%p) — 둘 다 파란색이어야 믿을 만함</p>"
                         + heat(res, lambda c: f"{c['early']:+.2f} / {c['late']:+.2f}",
                                lambda c: min(c["early"], c["late"]) if not (np.isnan(c["early"]) or np.isnan(c["late"])) else np.nan,
                                0.6, atleast) + "</div>")
            sections += "</div>"

    today = dt.date.today().isoformat()
    css = """body{background:#0b0b0e;color:#d1d4dc;font-family:'Noto Sans KR','Malgun Gothic',sans-serif;margin:0 auto;padding:16px;max-width:1500px;line-height:1.55}
h1{font-size:24px} h2{font-size:18px;margin-top:34px;border-top:1px solid #222;padding-top:18px}
.tw{overflow-x:auto} table{border-collapse:collapse;font-size:13px;margin:6px 0}
th,td{padding:6px 9px;border-bottom:1px solid #1c2030;text-align:center;white-space:nowrap} th{color:#8a8fa3;font-weight:normal}
td.l{text-align:left} small{color:#8a8fa3} .note{color:#8a8fa3;font-size:13px;max-width:430px}
.box{background:#11162a;border:1px solid #1f2742;border-radius:8px;padding:12px 16px;margin:12px 0}"""
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>상단·하단 터치 횟수별 분석 {today}</title><style>{css}</style></head><body>
<h1>상단·하단 터치 횟수별 채널 하단 매수 효과</h1>
<p class="note" style="max-width:none">작성 {today} · 코스피·코스닥·나스닥 현재 거래대금 상위 300종목씩 · 월봉 로그 채널 + 일봉 매매 · 왕복 비용 {tr.COST}%</p>
<div class="box"><b>방법</b><br>
· 채널: 그 시점에서 90일 전까지의 월봉만으로 그은 로그 최소폭 평행채널 (미래 정보 없음). 기본 조건: 상장 7년+, 상승채널, 하단 지지 중 1회는 2년 이상 전.<br>
· <b>터치 횟수</b>: 월봉이 채널선에서 채널폭의 3% 이내로 닿은 것. <b>6개월 이상 떨어진 터치만 따로</b> 셉니다 (연달아 닿은 달들은 1번).<br>
· 매매: <b>A. 하단선 지정가 매수</b> (전날 종가가 하단선 위 → 하단선 닿는 날 그 가격에 매수) → 손절/익절 중 먼저 닿는 쪽 (일봉, 같은 날 둘 다면 손절).<br>
· 각 칸 = 진입 시점 채널의 하단 터치 수 × 상단 터치 수. <b>기준</b> = 같은 칸(같은 터치 수 채널)의 같은 종목·같은 시기에 아무 날이나 매수.<br>
· 거래 30건 미만 칸은 회색. 같은 종목 거래끼리 비슷하게 움직여 실제 오차는 표준오차보다 큽니다.</div>

<h2>0. 실제 종목 vs 가짜 주가: 터치 횟수 조합이 얼마나 흔한가</h2>
<p class="note" style="max-width:none">각 칸 = 실제 종목 {n_real}개 중 그 조합인 비율 / <small>난수 가짜 주가 {n_fake}개 중 비율</small>.
파란색 = 실제 종목에서 더 흔함(가짜 주가에서는 잘 안 생기는 모양), 빨간색 = 가짜 주가에서 더 흔함. 비율이 비슷하면 그 터치 횟수는 '우연히도 잘 생기는 모양'입니다.</p>
{dist_table(real_d, fake_d)}
{sections}
<p class="note" style="max-width:none">과거 결과가 미래를 보장하지 않으며 투자 권유가 아닙니다. 현재 상위 종목만 대상이라 생존 편향이 있어 '기준과의 차이'로 판단하세요.
여러 칸을 동시에 보면 우연히 좋아 보이는 칸이 몇 개는 나옵니다 — t값 2 이상이면서 두 기간 모두 파란색인 칸만 의미 있게 보세요.</p>
</body></html>"""
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "touch_matrix.html"), "w", encoding="utf-8") as f:
        f.write(html)
    sm = pd.DataFrame(summary)
    sm.round(3).to_csv(os.path.join(a.out, "touch_matrix.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    x = sm[(sm.조합 == a.combo) & (sm.방식 == "이상")]
    print(x.pivot(index="하단", columns="상단", values="차이").round(2).to_string())
    print(x.pivot(index="하단", columns="상단", values="t값").round(1).to_string())
    print(x.pivot(index="하단", columns="상단", values="거래수").to_string())
    print(x.pivot(index="하단", columns="상단", values="차이_2014이전").round(2).to_string())
    print(x.pivot(index="하단", columns="상단", values="차이_2015이후").round(2).to_string())
    print("리포트:", os.path.join(a.out, "touch_matrix.html"))


if __name__ == "__main__":
    main()
