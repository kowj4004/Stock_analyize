#!/usr/bin/env python3
"""
채널 신뢰도 규칙 비교: "상단도 2번 이상 저항을 받아야 신뢰도가 올라간다" 검증

    python compare_rules.py --monthly m.pkl --daily d.pkl

규칙 (모두 기존 조건 위에 추가: 상장 7년+, 상승채널, 하단 2회 이상 지지 중 1회는 2년 이상 전)
  기존            : 추가 조건 없음
  상단 2번+       : 상단선 저항이 별개로 2번 이상 (6개월 이상 떨어진 터치만 따로 셈)
  상·하단 각 2번+ : 상단 2번 이상 + 하단도 별개로 2번 이상
  상·하단 각 3번+ : 더 엄격하게 3번씩
매매: backtest_trade.py 의 A(하단선 지정가 매수) vs 같은 종목·같은 시기 아무 때나 매수(기준)
추가: 난수로 만든 가짜 주가 1000개에서 각 규칙을 통과하는 비율 (진짜 주가와 구분되는지)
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

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = {
    "기존": None,
    "상단 2번+": lambda r: r["up_ep"] >= 2,
    "상·하단 각 2번+": lambda r: r["up_ep"] >= 2 and r["lo_ep"] >= 2,
    "상·하단 각 3번+": lambda r: r["up_ep"] >= 3 and r["lo_ep"] >= 3,
}
COMBOS = [(2, 10), (3, 10), (3, 20), (5, 10), (5, 20), (10, 30)]


def fake_monthly(rng, years=25, drift=0.10, vol=0.38, start=10000):
    n = years * 12
    idx = pd.date_range(end=pd.Timestamp.today().normalize().replace(day=1), periods=n, freq="MS")
    r = rng.normal(drift / 12 - vol ** 2 / 24, vol / np.sqrt(12), n)
    c = start * np.exp(np.cumsum(r))
    o = np.r_[start, c[:-1]]
    e = vol / np.sqrt(12) * 0.5
    hi = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, e, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, e, n)))
    return pd.DataFrame(dict(Open=o, High=hi, Low=lo, Close=c), index=idx)


def pass_rate(frames, rule):
    """마지막 달 기준으로 채널이 유효(+규칙 통과)한 비율"""
    ok = tot = 0
    for df in frames:
        d = df[["Open", "High", "Low", "Close"]].dropna()
        if len(d) < bt.MIN_BARS + 6:
            continue
        tot += 1
        s = bt.signals(d)
        if not s:
            continue
        rows = s[2]
        if rows and rows[-1]["t"] == len(s[0]) - 1 and (rule is None or rule(rows[-1])):
            ok += 1
    return ok / tot * 100 if tot else np.nan, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monthly", required=True)
    ap.add_argument("--daily", required=True)
    ap.add_argument("--n-fake", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_results"))
    a = ap.parse_args()
    cands, mdata = pickle.load(open(a.monthly, "rb"))
    ddata = pickle.load(open(a.daily, "rb"))
    rng = np.random.default_rng(7)
    fakes = [fake_monthly(rng) for _ in range(a.n_fake)]

    rows, mk_rows, grid_rows = [], [], []
    for name, rule in RULES.items():
        print(f"[{name}] 실행 중…")
        trades = tr.run(cands, mdata, ddata, rule)
        real_rate, n_real = pass_rate(mdata.values(), rule)
        fake_rate, _ = pass_rate(fakes, rule)
        A, B = tr.stats(trades["A"], "3_10"), tr.stats(trades["base"], "3_10")
        stocks = len({r["ticker"] for r in trades["A"]})
        rows.append({"규칙": name, "실제 종목 통과율": real_rate, "가짜 주가 통과율": fake_rate,
                     "매매 종목 수": stocks, "A 거래 수": A["거래 수"], "A 익절 %": A["익절 %"],
                     "A 평균 수익": A["평균 수익(건당)"], "기준 평균 수익": B["평균 수익(건당)"],
                     "A − 기준": A["평균 수익(건당)"] - B["평균 수익(건당)"], "A 손익비": A["손익비(PF)"]})
        for m in ("KOSPI", "KOSDAQ", "NASDAQ"):
            a_ = tr.stats([r for r in trades["A"] if r["market"] == m], "3_10")
            b_ = tr.stats([r for r in trades["base"] if r["market"] == m], "3_10")
            if a_ and b_:
                mk_rows.append({"규칙": name, "시장": m, "A 거래 수": a_["거래 수"], "A 익절 %": a_["익절 %"],
                                "A 평균 수익": a_["평균 수익(건당)"], "기준 평균 수익": b_["평균 수익(건당)"],
                                "A − 기준": a_["평균 수익(건당)"] - b_["평균 수익(건당)"]})
        for S, T in COMBOS:
            a_, b_ = tr.stats(trades["A"], f"{S}_{T}"), tr.stats(trades["base"], f"{S}_{T}")
            grid_rows.append({"규칙": name, "조합": f"−{S}% / +{T}%", "A 거래 수": a_["거래 수"],
                              "A 평균 수익": a_["평균 수익(건당)"], "A − 기준": a_["평균 수익(건당)"] - b_["평균 수익(건당)"]})

    df, mk, gr = pd.DataFrame(rows), pd.DataFrame(mk_rows), pd.DataFrame(grid_rows)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))
    print(mk.round(2).to_string(index=False))
    print(gr.pivot(index="조합", columns="규칙", values="A − 기준")[list(RULES)].round(2).to_string())

    # HTML
    def tbl(d, cols, first):
        th = "".join(f"<th>{c}</th>" for c in cols)
        trs = ""
        for _, r in d.iterrows():
            tds = ""
            for c in cols:
                v = r[c]
                if isinstance(v, str):
                    tds += f"<td class='l'><b>{v}</b></td>"
                    continue
                if "거래 수" in c or "종목 수" in c:
                    s = f"{int(v):,}"
                elif "통과율" in c or "익절" in c:
                    s = f"{v:.0f}%" if "통과율" in c else f"{v:.1f}%"
                elif "손익비" in c:
                    s = f"{v:.2f}"
                elif c == "A − 기준":
                    s = f"{v:+.2f}%p"
                else:
                    s = f"{v:+.2f}%"
                st = ""
                if c == "A − 기준":
                    k = max(-1, min(1, v / 0.4))
                    st = f"background:rgba({'47,107,255' if k > 0 else '239,68,68'},{0.1 + abs(k) * 0.5:.2f})"
                tds += f"<td style='{st}'>{s}</td>"
            trs += f"<tr>{tds}</tr>"
        return f"<div class='tw'><table><tr>{th}</tr>{trs}</table></div>"

    piv = gr.pivot(index="조합", columns="규칙", values="A − 기준")[list(RULES)].reset_index()
    piv["조합"] = piv["조합"].astype(str)
    css = """body{background:#0b0b0e;color:#d1d4dc;font-family:'Noto Sans KR','Malgun Gothic',sans-serif;margin:0 auto;padding:16px;max-width:1200px;line-height:1.55}
h1{font-size:24px} h2{font-size:19px;margin-top:34px;border-top:1px solid #222;padding-top:18px}
.tw{overflow-x:auto} table{border-collapse:collapse;font-size:13px;margin:6px 0}
th,td{padding:6px 10px;border-bottom:1px solid #1c2030;text-align:right;white-space:nowrap} th{color:#8a8fa3;font-weight:normal}
td.l,th:first-child{text-align:left} .note{color:#8a8fa3;font-size:13px} .box{background:#11162a;border:1px solid #1f2742;border-radius:8px;padding:12px 16px;margin:12px 0}"""
    gcols = ["조합"] + list(RULES)
    gtbl = "<div class='tw'><table><tr>" + "".join(f"<th>{c}</th>" for c in gcols) + "</tr>"
    for _, r in piv.iterrows():
        gtbl += f"<tr><td class='l'><b>{r['조합']}</b></td>"
        for c in RULES:
            v = r[c]
            k = max(-1, min(1, v / 0.4))
            gtbl += f"<td style='background:rgba({'47,107,255' if k > 0 else '239,68,68'},{0.1 + abs(k) * 0.5:.2f})'>{v:+.2f}%p</td>"
        gtbl += "</tr>"
    gtbl += "</table></div>"
    today = dt.date.today().isoformat()
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>채널 신뢰도 규칙 비교 {today}</title><style>{css}</style></head><body>
<h1>"상단도 2번 이상 닿아야 신뢰도가 올라간다" 검증</h1>
<p class="note">작성 {today} · 코스피·코스닥·나스닥 현재 거래대금 상위 300종목씩 · 일봉 매매 · 왕복 비용 0.25%</p>
<div class="box"><b>규칙</b> (모두 기존 조건 위에 추가: 상장 7년+, 상승채널, 하단 2회 이상 지지 중 1회는 2년 이상 전)<br>
· <b>상단 2번+</b>: 채널 상단선에 별개로 2번 이상 닿음 — 6개월 이상 떨어진 터치만 따로 셉니다 (연달아 닿은 달들은 1번).<br>
· <b>상·하단 각 2번+</b>: 상단 2번 + 하단도 별개로 2번 · <b>상·하단 각 3번+</b>: 3번씩.<br>
<b>매매</b>: A. 하단선 지정가 매수 (전날 종가가 하단선 위 → 하단선 닿는 날 그 가격에 매수), 기본 손절 −3% / 익절 +10%.
<b>기준</b>: 같은 규칙을 통과한 같은 종목·같은 시기에 아무 날이나 매수. 채널은 그 시점에서 90일 전까지의 월봉만으로 계산.<br>
<b>가짜 주가 통과율</b>: 난수로 만든 가짜 주가 {a.n_fake}개 중 오늘 기준 규칙을 통과하는 비율. 진짜 주가보다 확실히 낮아야 "규칙이 진짜 채널을 골라낸다"고 볼 수 있습니다.</div>
<h2>1. 규칙별 결과 (손절 −3% / 익절 +10%)</h2>
{tbl(df, list(df.columns), "규칙")}
<p class="note">A − 기준 = 채널 하단에서 산 거래의 건당 평균 수익 − 아무 때나 산 거래의 건당 평균 수익 (%p). 파란색 = 채널 하단이 나음.</p>
<h2>2. 시장별 (손절 −3% / 익절 +10%)</h2>
{tbl(mk, list(mk.columns), "규칙")}
<h2>3. 손절/익절 조합별 A − 기준</h2>
{gtbl}
<p class="note">과거 결과가 미래를 보장하지 않으며 투자 권유가 아닙니다. 현재 상위 종목만 대상이라 생존 편향이 있어 '기준과의 차이'로 판단하세요.</p>
</body></html>"""
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "rule_compare.html"), "w", encoding="utf-8") as f:
        f.write(html)
    pd.concat([df.assign(표="규칙"), mk.assign(표="시장"), gr.assign(표="조합")]).round(3).to_csv(
        os.path.join(a.out, "rule_compare.csv"), index=False, encoding="utf-8-sig")
    print("리포트:", os.path.join(a.out, "rule_compare.html"))


if __name__ == "__main__":
    main()
