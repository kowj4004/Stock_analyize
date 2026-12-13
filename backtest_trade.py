#!/usr/bin/env python3
"""
채널 하단 매매 전략 백테스트 (일봉, 손절/익절)

    python backtest_trade.py --monthly m.pkl --daily d.pkl   # 받은 데이터 재사용
    python backtest_trade.py                                 # 데이터 받아서 실행

채널: backtest.py 와 같음 — 매달, 그 달 말 기준 90일 전까지의 월봉만으로 긋는다 (미래 정보 없음).
      상장 7년+, 상승채널, 하단 2회 이상 지지(1회는 2년 이상 전) 인 달에만 매매.

진입
  A. 하단선 지정가 매수 : 전날 종가가 하단선 위 → 오늘 저가가 하단선에 닿으면 하단선 가격에 매수
                          (시가가 이미 하단선 아래면 시가에 매수)
  B. 이탈 후 회복 매수  : 종가가 하단선 아래로 마감한 뒤 20거래일 안에 종가가 다시 하단선 위 → 그 종가에 매수
  기준. 아무 때나 매수   : 같은 종목·같은 달들(채널 조건 충족 달)에서 60거래일마다 종가 매수
  같은 종목은 직전 진입 후 20거래일이 지나야 다시 진입.

청산 (손절 S%, 익절 T%, 최대 보유 250거래일)
  - 매일 시가가 손절가 이하/익절가 이상이면 시가에 청산 (갭)
  - 장중 저가 ≤ 손절가 → 손절가에 청산, 고가 ≥ 익절가 → 익절가에 청산
  - 같은 날 둘 다 닿으면 손절로 처리 (보수적)
  - A 의 매수 당일: 시가가 하단선 위였다면 가격이 하단선을 지나 저가까지 내려간 것이므로
    저가 ≤ 손절가면 당일 손절
  - 250거래일 안에 둘 다 없으면 그날 종가에 청산 (기간만료)
  - 왕복 비용 0.25% 차감
  - 데이터 오류일(전일 종가 대비 한국 ±31%, 미국 ±80% 초과)이 보유 구간에 낀 거래는 제외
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
import screener as sc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STOPS = [2, 3, 5, 7, 10]
TPS = [5, 10, 15, 20, 30]
MAIN = (3, 10)
MAX_HOLD = 250
COST = 0.25
COOLDOWN = 20
RECOVER_WINDOW = 20
BASE_EVERY = 60


def daily_line(mdf, rows, ddf):
    """일봉 각 날짜의 채널 하단선 값 (채널 조건 충족 달만, 아니면 NaN)"""
    t0 = mdf.index[0]
    by_month = {(r["date"].year, r["date"].month): r for r in rows}
    ym = list(zip(ddf.index.year, ddf.index.month))
    xd = (ddf.index - t0).days.values.astype(float)
    line = np.full(len(ddf), np.nan)
    for i, k in enumerate(ym):
        r = by_month.get(k)
        if r is not None:
            line[i] = 10 ** (r["b_lo"] + r["slope"] * xd[i])
    return line


def entries(ddf, line):
    o, h, l, c = (ddf[k].values.astype(float) for k in ("Open", "High", "Low", "Close"))
    A, B, base = [], [], []
    lastA = lastB = lastBase = -10 ** 9
    broke = -10 ** 9
    for i in range(1, len(ddf)):
        L, Lp = line[i], line[i - 1]
        if np.isnan(L):
            continue
        # A: 하단선 터치 (전날 종가가 하단선 위)
        if not np.isnan(Lp) and c[i - 1] > Lp and l[i] <= L and i - lastA >= COOLDOWN:
            px = min(o[i], L)
            A.append((i, px, o[i] > L))
            lastA = i
        # B: 하단선 아래 마감 → 20거래일 안에 종가 회복
        if c[i] < L:
            if np.isnan(Lp) or c[i - 1] >= Lp:
                broke = i
        elif not np.isnan(Lp) and c[i - 1] < Lp and i - broke <= RECOVER_WINDOW and i - lastB >= COOLDOWN:
            B.append((i, c[i], False))
            lastB = i
        if i - lastBase >= BASE_EVERY:
            base.append((i, c[i], False))
            lastBase = i
    return A, B, base


def bad_days(ddf, korean):
    """가격 데이터 오류로 보이는 날 (전일 종가 대비 한국 ±31%, 미국 ±80% 초과 — 한국은 가격제한폭 ±30%)"""
    o, h, l, c = (ddf[k].values.astype(float) for k in ("Open", "High", "Low", "Close"))
    pc = np.r_[c[0], c[:-1]]
    lim = 0.31 if korean else 0.8
    bad = (np.maximum.reduce([np.abs(o / pc - 1), np.abs(h / pc - 1), np.abs(l / pc - 1), np.abs(c / pc - 1)]) > lim)
    bad |= (h < l) | (h < np.maximum(o, c) * 0.999) | (l > np.minimum(o, c) * 1.001)
    bad[0] = False
    return np.r_[0, np.cumsum(bad)]          # 누적합 (구간 [a,b] 오류 수 = cs[b+1]-cs[a])


def simulate(ddf, ent, same_day_stop, badcs=None):
    """각 진입에 대해 손절/익절 조합별 결과. 반환: list of dict
    보유 구간(진입 전날~청산일)에 데이터 오류일이 있으면 그 조합 결과는 제외(None)."""
    o, h, l, c = (ddf[k].values.astype(float) for k in ("Open", "High", "Low", "Close"))
    n = len(ddf)
    if badcs is None:
        badcs = np.zeros(n + 1)
    out = []
    for i, px, opened_above in ent:
        j1, j2 = i + 1, min(i + 1 + MAX_HOLD, n)
        if j2 - j1 < 1:
            continue
        complete = (j2 - j1) == MAX_HOLD
        oo, hh, ll, cc = o[j1:j2], h[j1:j2], l[j1:j2], c[j1:j2]
        rec = dict(i=i, date=ddf.index[i], entry=px, complete=complete)
        for S in STOPS:
            sp = px * (1 - S / 100)
            sd_stop = same_day_stop and opened_above and l[i] <= sp
            stop_idx = np.flatnonzero(ll <= sp)
            for T in TPS:
                tp = px * (1 + T / 100)
                key = f"{S}_{T}"
                if sd_stop:
                    rec[key] = ("손절", -S / 100, 0) if badcs[i + 1] - badcs[i - 1] == 0 else None
                    continue
                tp_idx = np.flatnonzero(hh >= tp)
                si = stop_idx[0] if stop_idx.size else 10 ** 9
                ti = tp_idx[0] if tp_idx.size else 10 ** 9
                if si == 10 ** 9 and ti == 10 ** 9:
                    if not complete:
                        rec[key] = None          # 아직 결과 없음 (최근 진입)
                    else:
                        rec[key] = ("기간만료", cc[-1] / px - 1, MAX_HOLD)
                elif si < ti or (si == ti and oo[si] < tp):
                    rec[key] = ("손절", min(oo[si], sp) / px - 1, si + 1)
                else:
                    rec[key] = ("익절", max(oo[ti], tp) / px - 1, ti + 1)
                if rec[key] is not None and badcs[i + 1 + rec[key][2]] - badcs[max(i - 1, 0)] > 0:
                    rec[key] = None          # 데이터 오류일이 낀 거래 제외
        out.append(rec)
    return out


def run(cands, mdata, ddata, rule=None, line_mult=1.0):
    """rule: 채널 신뢰도 조건 함수 (row → bool). None 이면 기존 조건만."""
    meta = {c["yahoo"]: c for c in cands}
    trades = {"A": [], "B": [], "base": []}
    nbad = {"days": 0}
    for k, (tk, mraw) in enumerate(mdata.items()):
        ddf = ddata.get(tk)
        if ddf is None or len(ddf) < 300:
            continue
        s = bt.signals(mraw)
        if not s:
            continue
        mdf, _, rows = s
        if rule is not None:
            rows = [r for r in rows if rule(r)]
        if not rows:
            continue
        line = daily_line(mdf, rows, ddf) * line_mult     # line_mult ≠ 1 이면 하단선을 옮긴 '가짜 선' (대조 실험)
        A, B, base = entries(ddf, line)
        badcs = bad_days(ddf, meta[tk]["market"] in ("KOSPI", "KOSDAQ"))
        nbad["days"] += int(badcs[-1])
        by_month = {(r["date"].year, r["date"].month): r for r in rows}
        for name, ent, sds in (("A", A, True), ("B", B, False), ("base", base, False)):
            for r in simulate(ddf, ent, sds, badcs):
                mrow = by_month.get((r["date"].year, r["date"].month), {})
                r.update(ticker=tk, name=meta[tk]["name"], market=meta[tk]["market"],
                         lo_ep=mrow.get("lo_ep"), up_ep=mrow.get("up_ep"))   # 진입 시점 채널의 터치 횟수
                trades[name].append(r)
        if (k + 1) % 150 == 0:
            print(f"  {k + 1}/{len(mdata)} 종목, A {len(trades['A'])} · B {len(trades['B'])} · 기준 {len(trades['base'])}")
    print(f"  데이터 오류로 본 날: {nbad['days']}일 (이 날이 보유 구간에 낀 거래는 제외)")
    return trades


def stats(recs, key):
    res = [r[key] for r in recs if r.get(key) is not None]
    if not res:
        return None
    kinds = np.array([x[0] for x in res])
    ret = np.array([x[1] for x in res]) * 100 - COST
    hold = np.array([x[2] for x in res])
    win = ret[kinds == "익절"]
    loss = ret[kinds == "손절"]
    gp, gl = ret[ret > 0].sum(), -ret[ret < 0].sum()
    return {"거래 수": len(res), "익절 %": (kinds == "익절").mean() * 100,
            "손절 %": (kinds == "손절").mean() * 100, "기간만료 %": (kinds == "기간만료").mean() * 100,
            "평균 수익(건당)": ret.mean(), "수익 중앙값": np.median(ret),
            "이익 거래 비율": (ret > 0).mean() * 100,
            "손익비(PF)": gp / gl if gl > 0 else np.nan,
            "평균 보유일": hold.mean(),
            "익절까지 평균일": hold[kinds == "익절"].mean() if len(win) else np.nan,
            "손절까지 평균일": hold[kinds == "손절"].mean() if len(loss) else np.nan,
            "당일 손절 %": ((kinds == "손절") & (hold == 0)).mean() * 100}


# ---------- 리포트 ----------
LABEL = {"A": "A. 하단선 지정가 매수", "B": "B. 이탈 후 회복 매수", "base": "기준: 아무 때나 매수"}


def cell(v, col):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if col == "거래 수":
        return f"{int(v):,}"
    if col == "손익비(PF)":
        return f"{v:.2f}"
    if "일" in col and "%" not in col:
        return f"{v:.0f}"
    if col in ("평균 수익(건당)", "수익 중앙값"):
        return f"{v:+.2f}%"
    return f"{v:.1f}%"


def color(v, col):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if col == "평균 수익(건당)":
        a = max(-1, min(1, v / 3))
        return f"background:rgba({'47,107,255' if a > 0 else '239,68,68'},{0.1 + abs(a) * 0.5:.2f})"
    if col == "손익비(PF)":
        a = max(-1, min(1, (v - 1) / 0.5))
        return f"background:rgba({'47,107,255' if a > 0 else '239,68,68'},{0.1 + abs(a) * 0.5:.2f})"
    return ""


def html_table(rows, first, cols):
    th = "".join(f"<th>{c}</th>" for c in [first] + cols)
    trs = "".join("<tr><td class='l'><b>" + str(r[first]) + "</b></td>" + "".join(
        f"<td style='{color(r.get(c), c)}'>{cell(r.get(c), c)}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<div class='tw'><table><tr>{th}</tr>{trs}</table></div>"


def grid(recs, metric):
    th = "<tr><th>손절 \\ 익절</th>" + "".join(f"<th>+{T}%</th>" for T in TPS) + "</tr>"
    trs = ""
    for S in STOPS:
        tds = ""
        for T in TPS:
            st = stats(recs, f"{S}_{T}")
            v = st[metric] if st else np.nan
            mark = " style='outline:2px solid #e6d33a'" if (S, T) == MAIN else ""
            tds += f"<td{mark}><span style='{color(v, metric)};padding:2px 6px;border-radius:4px'>{cell(v, metric)}</span></td>"
        trs += f"<tr><td class='l'><b>−{S}%</b></td>{tds}</tr>"
    return f"<div class='tw'><table>{th}{trs}</table></div>"


def grid_diff(recs, base, market=None):
    """전략 − 기준 의 건당 평균 수익 차이 (같은 시장)"""
    if market:
        recs = [r for r in recs if r["market"] == market]
        base = [r for r in base if r["market"] == market]
    th = "<tr><th>손절 \\ 익절</th>" + "".join(f"<th>+{T}%</th>" for T in TPS) + "</tr>"
    trs = ""
    for S in STOPS:
        tds = ""
        for T in TPS:
            a, b = stats(recs, f"{S}_{T}"), stats(base, f"{S}_{T}")
            v = a["평균 수익(건당)"] - b["평균 수익(건당)"] if a and b else np.nan
            mark = " style='outline:2px solid #e6d33a'" if (S, T) == MAIN else ""
            st = color(v * 3, "평균 수익(건당)") if not np.isnan(v) else ""
            tds += f"<td{mark}><span style='{st};padding:2px 6px;border-radius:4px'>{'–' if np.isnan(v) else f'{v:+.2f}%p'}</span></td>"
        trs += f"<tr><td class='l'><b>−{S}%</b></td>{tds}</tr>"
    return f"<div class='tw'><table>{th}{trs}</table></div>"


def render(trades, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    today = dt.date.today().isoformat()
    key = f"{MAIN[0]}_{MAIN[1]}"
    cols = ["거래 수", "익절 %", "손절 %", "기간만료 %", "당일 손절 %", "평균 수익(건당)", "수익 중앙값",
            "손익비(PF)", "익절까지 평균일", "손절까지 평균일"]
    main_rows = [dict(전략=LABEL[k], **(stats(trades[k], key) or {})) for k in ("A", "B", "base")]

    mk_rows = []
    for m in ("KOSPI", "KOSDAQ", "NASDAQ"):
        for k in ("A", "B", "base"):
            st = stats([r for r in trades[k] if r["market"] == m], key)
            if st:
                mk_rows.append(dict(구분=f"{m} · {LABEL[k]}", **st))
    yr_rows = []
    for lo, hi, lab in ((0, 2010, "~2009"), (2010, 2015, "2010~2014"), (2015, 2020, "2015~2019"), (2020, 2100, "2020~")):
        for k in ("A", "base"):
            st = stats([r for r in trades[k] if lo <= r["date"].year < hi], key)
            if st:
                yr_rows.append(dict(구분=f"{lab} · {LABEL[k]}", **st))

    # 손익분기 승률
    be = (MAIN[0] + COST) / (MAIN[0] + MAIN[1])
    css = bt.__dict__.get("CSS") or """body{background:#0b0b0e;color:#d1d4dc;font-family:'Noto Sans KR','Malgun Gothic',sans-serif;margin:0 auto;padding:16px;max-width:1280px;line-height:1.55}
h1{font-size:24px} h2{font-size:19px;margin-top:36px;border-top:1px solid #222;padding-top:18px} h3{font-size:16px;margin-top:22px}
.tw{overflow-x:auto} table{border-collapse:collapse;font-size:13px;margin:6px 0 4px}
th,td{padding:6px 9px;border-bottom:1px solid #1c2030;text-align:right;white-space:nowrap} th{color:#8a8fa3;font-weight:normal}
td.l,th:first-child{text-align:left} .note{color:#8a8fa3;font-size:13px} .box{background:#11162a;border:1px solid #1f2742;border-radius:8px;padding:12px 16px;margin:12px 0}
.warn{border-color:#5a3b1a;background:#1c150c}"""
    grids = ""
    for k in ("A", "B", "base"):
        grids += f"<h3>{LABEL[k]}</h3><div style='display:flex;gap:28px;flex-wrap:wrap'>"
        grids += f"<div><p class='note'>건당 평균 수익 (비용 차감)</p>{grid(trades[k], '평균 수익(건당)')}</div>"
        grids += f"<div><p class='note'>익절 비율</p>{grid(trades[k], '익절 %')}</div>"
        grids += f"<div><p class='note'>손익비 (총이익 ÷ 총손실)</p>{grid(trades[k], '손익비(PF)')}</div></div>"

    diffs = ""
    for m in (None, "KOSPI", "KOSDAQ", "NASDAQ"):
        diffs += f"<h3>{m or '전체 시장'}</h3><div style='display:flex;gap:28px;flex-wrap:wrap'>"
        for k in ("A", "B"):
            diffs += f"<div><p class='note'>{LABEL[k]} − 기준</p>{grid_diff(trades[k], trades['base'], m)}</div>"
        diffs += "</div>"
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>채널 하단 매매 전략 백테스트 {today}</title><style>{css}</style></head><body>
<h1>채널 하단 매매 전략 백테스트 (일봉 · 손절/익절)</h1>
<p class="note">작성 {today} · 코스피·코스닥·나스닥 현재 거래대금 상위 300종목씩 · 일봉 · 왕복 비용 {COST}% 차감 · 최대 보유 {MAX_HOLD}거래일</p>
<div class="box"><b>전략</b><br>
<b>A. 하단선 지정가 매수</b> — 전날 종가가 채널 하단선 위였고, 오늘 저가가 하단선에 닿으면 하단선 가격에 매수 (시가가 이미 아래면 시가).<br>
<b>B. 이탈 후 회복 매수</b> — 종가가 하단선 아래로 마감한 뒤 {RECOVER_WINDOW}거래일 안에 종가가 다시 하단선 위로 올라오면 그 종가에 매수.<br>
<b>기준</b> — 같은 종목, 채널 조건을 만족한 같은 시기에 {BASE_EVERY}거래일마다 아무 날이나 종가 매수.<br>
채널은 그 시점에서 90일 전까지의 월봉만으로 계산 (미래 정보 없음). 같은 종목 재진입은 {COOLDOWN}거래일 뒤부터.<br>
<b>청산</b> — 손절가/익절가 중 먼저 닿는 쪽. 시가 갭은 시가로 체결, 같은 날 둘 다 닿으면 손절. A 는 매수 당일 저가가 손절가 이하면 당일 손절
(시가가 하단선 위였다면 가격이 하단선을 지나 저가로 내려간 것이므로 실제로도 손절됨). {MAX_HOLD}거래일 안에 둘 다 없으면 종가 청산.</div>
<div class="box warn"><b>해석 시 주의</b> · 현재 상위 종목만 대상이라 생존 편향이 있어 기준(아무 때나)과의 <b>차이</b>를 보세요.
· 손절 −{MAIN[0]}% / 익절 +{MAIN[1]}% 의 손익분기 익절 비율은 약 <b>{be * 100:.0f}%</b> (비용 포함, 기간만료 제외 시).
· 데이터 오류(액면분할·감자 조정 누락 등)로 보이는 날(전일 대비 한국 ±31%, 미국 ±80% 초과)이 보유 구간에 낀 거래는 제외했습니다.
· 일봉 안의 순서는 알 수 없어 같은 날 둘 다면 손절로 처리했습니다. 과거 결과가 미래를 보장하지 않으며 투자 권유가 아닙니다.</div>

<h2>1. 질문하신 규칙: 손절 −{MAIN[0]}% / 익절 +{MAIN[1]}%</h2>
{html_table(main_rows, "전략", cols)}
<p class="note">당일 손절 % = 매수한 날 바로 손절된 비율 · 손익비(PF) 1 미만이면 손실 전략</p>
<h3>시장별</h3>
{html_table(mk_rows, "구분", cols)}
<h3>시기별</h3>
{html_table(yr_rows, "구분", cols)}

<h2>2. 손절/익절 조합 최적화 (전체 시장)</h2>
<p class="note">행 = 손절, 열 = 익절. 노란 테두리가 −{MAIN[0]}% / +{MAIN[1]}%. 파란색일수록 좋고 빨간색은 손실.</p>
{grids}

<h2>3. 기준(아무 때나 매수) 대비 차이 — 채널 하단의 실제 효과</h2>
<p class="note">위 조합표에서 손절·익절 폭이 넓을수록 수익이 커지는 것은 시장 자체의 장기 상승 효과입니다(기준도 똑같이 커짐).
채널 하단 매수가 정말 도움이 되는지는 아래처럼 <b>같은 시장의 기준과 뺀 값</b>(건당 평균 수익 %p)으로 봐야 합니다. 파란색 = 채널 하단이 나음, 빨간색 = 아무 때나 사는 것보다 못함.</p>
{diffs}

<h2>4. 직접 분석용 데이터</h2>
<p class="note"><code>trade_A.csv</code>, <code>trade_B.csv</code>, <code>trade_base.csv</code>: 진입 한 건당 한 줄.
열 <code>S_T</code> (예: <code>3_10</code> = 손절 3%/익절 10%) 마다 결과(익절/손절/기간만료), 수익률, 보유일.<br>
<code>trade_grid.csv</code>: 전략 × 손절 × 익절 × 시장 조합별 요약 숫자 전체.</p>
</body></html>"""
    with open(os.path.join(out_dir, "trade_report.html"), "w", encoding="utf-8") as f:
        f.write(html)

    # CSV
    for k in ("A", "B", "base"):
        flat = []
        for r in trades[k]:
            d = dict(ticker=r["ticker"], name=r["name"], market=r["market"],
                     date=r["date"].strftime("%Y-%m-%d"), entry=round(r["entry"], 4), complete=r["complete"])
            for S in STOPS:
                for T in TPS:
                    v = r.get(f"{S}_{T}")
                    d[f"{S}_{T}_결과"] = v[0] if v else ""
                    d[f"{S}_{T}_수익%"] = round(v[1] * 100, 2) if v else ""
                    d[f"{S}_{T}_보유일"] = v[2] if v else ""
            flat.append(d)
        pd.DataFrame(flat).to_csv(os.path.join(out_dir, f"trade_{k}.csv"), index=False, encoding="utf-8-sig")
    g = []
    for k in ("A", "B", "base"):
        for m in ("전체", "KOSPI", "KOSDAQ", "NASDAQ"):
            recs = trades[k] if m == "전체" else [r for r in trades[k] if r["market"] == m]
            for S in STOPS:
                for T in TPS:
                    st = stats(recs, f"{S}_{T}")
                    if st:
                        g.append(dict(전략=LABEL[k], 시장=m, 손절=S, 익절=T, **st))
    pd.DataFrame(g).round(3).to_csv(os.path.join(out_dir, "trade_grid.csv"), index=False, encoding="utf-8-sig")
    return main_rows, mk_rows


def main():
    ap = argparse.ArgumentParser(description="채널 하단 매매 전략 백테스트 (일봉)")
    ap.add_argument("--monthly", help="월봉 pickle (backtest.py --cache 와 같은 형식)")
    ap.add_argument("--daily", help="일봉 pickle {ticker: DataFrame}")
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_results"))
    a = ap.parse_args()
    if a.monthly and os.path.exists(a.monthly):
        cands, mdata = pickle.load(open(a.monthly, "rb"))
    else:
        cands = []
        for mk in ("KOSPI", "KOSDAQ", "NASDAQ"):
            cands += sc.universe(mk, 300)
        mdata = sc.batch_monthly([c["yahoo"] for c in cands])
    if a.daily and os.path.exists(a.daily):
        ddata = pickle.load(open(a.daily, "rb"))
    else:
        import yfinance as yf
        ddata, tk = {}, list(mdata)
        for i in range(0, len(tk), 100):
            d = yf.download(tk[i:i + 100], period="max", interval="1d", group_by="ticker",
                            auto_adjust=False, threads=True, progress=False)
            for x in tk[i:i + 100]:
                try:
                    s = d[x][["Open", "High", "Low", "Close"]].dropna()
                    s = s[(s > 0).all(axis=1)]
                    if len(s):
                        s.index = s.index.tz_localize(None) if s.index.tz else s.index
                        ddata[x] = s
                except KeyError:
                    pass
    trades = run(cands, mdata, ddata)
    main_rows, mk_rows = render(trades, a.out)
    pd.set_option("display.width", 250)
    c = ["거래 수", "익절 %", "손절 %", "기간만료 %", "당일 손절 %", "평균 수익(건당)", "손익비(PF)", "익절까지 평균일"]
    print(pd.DataFrame(main_rows).set_index("전략")[c].round(2).to_string())
    print(pd.DataFrame(mk_rows).set_index("구분")[c].round(2).to_string())
    print(f"리포트: {os.path.join(a.out, 'trade_report.html')}")


if __name__ == "__main__":
    main()
