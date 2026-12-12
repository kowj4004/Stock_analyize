#!/usr/bin/env python3
"""
채널 하단 매수 백테스트

    python backtest.py                  # 데이터 받아서 실행 → backtest_results/
    python backtest.py --cache data.pkl # 받은 월봉 데이터를 저장/재사용

방법 (미래 정보 사용 없음):
  - 과거 매월 말 시점마다, 그 시점에서 90일 이전까지의 월봉만으로 로그 최소폭 평행채널을 긋는다
    (screener.py 와 같은 계산: 상장 7년+, 상승채널, 하단 2회 이상 지지 + 1회는 2년 이상 전).
  - 그 달 종가가 채널 하단선 대비 몇 % 인지(하단 대비 %)로 구간을 나눈다.
  - 그 달 종가에 매수했다고 보고, 이후 최대 24개월 동안의 월봉 고가/저가/종가로 결과를 잰다.
  - 같은 종목·같은 구간 신호는 6개월에 한 번만 센다 (연속된 달 중복 방지).
"""
import argparse
import datetime as dt
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screener as sc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXCLUDE_DAYS = 90
MIN_BARS = 7 * 12
TOUCH_TOL = 0.03
OLD_MONTHS = 24
COOLDOWN = 6
HORIZONS = [3, 6, 12, 24]
TARGETS = [5, 10, 20, 30, 50]
PAIRS = [(5, 5), (10, 10), (20, 10), (20, 20), (30, 15)]   # (익절%, 손절%)
BUCKETS = [(-30, -20), (-20, -10), (-10, -5), (-5, 0), (0, 5), (5, 10), (10, 20), (20, 40)]


def bucket_name(b):
    lo, hi = b
    return f"{lo:+d}% ~ {hi:+d}%"


# ---------- 시점별 채널 (단조 체인 볼록껍질을 시간 순으로 누적) ----------
def _push(h, p, upper):
    while len(h) >= 2:
        (x1, y1), (x2, y2) = h[-2], h[-1]
        cross = (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
        if (upper and cross >= 0) or (not upper and cross <= 0):
            h.pop()
        else:
            break
    h.append(p)


def _slope(hu, hl):
    cand = []
    for h in (hu, hl):
        for (x1, y1), (x2, y2) in zip(h, h[1:]):
            if x2 != x1:
                cand.append((y2 - y1) / (x2 - x1))
    if not cand:
        return None
    m = np.array(cand)[:, None]
    ux, uy = np.array(hu).T
    lx, ly = np.array(hl).T
    w = (uy - m * ux).max(axis=1) - (ly - m * lx).min(axis=1)
    return float(m[int(np.argmin(w)), 0])


EPISODE_GAP = 6   # 이 개월 수 이상 떨어진 터치만 별개의 지지/저항으로 센다


def episodes(mask, gap=EPISODE_GAP):
    """터치한 봉들을 '별개의 터치' 횟수로 (연달아 닿은 달들은 1번)"""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return 0
    return int(1 + (np.diff(idx) >= gap).sum())


def signals(df):
    """월별 신호 테이블: 각 달 t 의 종가가 (그 시점 기준) 채널 하단 대비 몇 % 인지"""
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df = df[(df > 0).all(axis=1)]
    if len(df) < MIN_BARS + 6:
        return None
    t0 = df.index[0]
    x = (df.index - t0).days.values.astype(float)
    yh, yl = np.log10(df.High.values), np.log10(df.Low.values)
    close = df.Close.values
    month_end = df.index + pd.offsets.MonthEnd(0)
    x_end = (month_end - t0).days.values.astype(float)
    cutoff = month_end - pd.Timedelta(days=EXCLUDE_DAYS)

    hu, hl, k = [], [], 0
    rows = []
    for t in range(len(df)):
        while k < t and df.index[k] < cutoff[t]:
            _push(hu, (x[k], yh[k]), True)
            _push(hl, (x[k], yl[k]), False)
            k += 1
        if k < MIN_BARS:
            continue
        m = _slope(hu, hl)
        if m is None or m <= 0:
            continue
        b_up = (yh[:k] - m * x[:k]).max()
        b_lo = (yl[:k] - m * x[:k]).min()
        width = b_up - b_lo
        touch = (yl[:k] - (b_lo + m * x[:k])) <= width * TOUCH_TOL
        if touch.sum() < 2 or not touch[: max(k - OLD_MONTHS, 0)].any():
            continue
        up_touch = ((b_up + m * x[:k]) - yh[:k]) <= width * TOUCH_TOL
        lo_t = 10 ** (b_lo + m * x_end[t])
        rows.append(dict(t=t, date=df.index[t], close=close[t], lower=lo_t,
                         lo_ep=episodes(touch), up_ep=episodes(up_touch),
                         mid=10 ** ((b_lo + b_up) / 2 + m * x_end[t]),
                         upper=10 ** (b_up + m * x_end[t]),
                         below=(close[t] / lo_t - 1) * 100,
                         pos=(np.log10(close[t]) - np.log10(lo_t)) / width * 100,
                         slope=m, b_lo=b_lo, b_up=b_up))
    return df, x_end, rows


def outcomes(df, x_end, r):
    """t 달 종가 매수 → 이후 결과"""
    t, entry = r["t"], r["close"]
    hi = df.High.values[t + 1: t + 1 + max(HORIZONS)]
    lo = df.Low.values[t + 1: t + 1 + max(HORIZONS)]
    cl = df.Close.values[t + 1: t + 1 + max(HORIZONS)]
    xe = x_end[t + 1: t + 1 + max(HORIZONS)]
    n = len(hi)
    o = dict(avail=n)
    gain = hi / entry - 1
    dd = lo / entry - 1
    mid_line = 10 ** ((r["b_lo"] + r["b_up"]) / 2 + r["slope"] * xe)
    up_line = 10 ** (r["b_up"] + r["slope"] * xe)
    lo_line = 10 ** (r["b_lo"] + r["slope"] * xe)

    def first(mask):
        idx = np.flatnonzero(mask)
        return int(idx[0]) + 1 if idx.size else None   # 몇 개월 뒤 (1=다음 달)

    for p in TARGETS:
        o[f"hit{p}"] = first(gain >= p / 100)
    o["hit_mid"] = first(hi >= mid_line)
    o["hit_up"] = first(hi >= up_line)
    o["back_in"] = first(cl >= lo_line) if r["below"] < 0 else 0   # 이탈 종목이 하단선 위로 종가 회복
    for h in HORIZONS:
        if n >= h:
            o[f"ret{h}"] = cl[h - 1] / entry - 1
            o[f"mdd{h}"] = dd[:h].min()
    # 익절/손절 중 먼저 닿는 것 (같은 달에 둘 다면 손절로 보수적으로 처리), 24개월 안에 둘 다 없으면 미결
    for tp, sl in PAIRS:
        res = None
        for i in range(n):
            if dd[i] <= -sl / 100:
                res = "loss"
                break
            if gain[i] >= tp / 100:
                res = "win"
                break
        o[f"tp{tp}_sl{sl}"] = res if res else ("open" if n >= max(HORIZONS) else None)
    return o


def build_events(cands, data):
    meta = {c["yahoo"]: c for c in cands}
    ev = []
    for i, (tk, raw) in enumerate(data.items()):
        s = signals(raw)
        if not s:
            continue
        df, x_end, rows = s
        last_by_bucket = {}
        for r in rows:
            b = next((b for b in BUCKETS if b[0] <= r["below"] < b[1]), None)
            if b is None:
                continue
            if r["t"] - last_by_bucket.get(b, -999) < COOLDOWN:
                continue
            last_by_bucket[b] = r["t"]
            if r["t"] + 1 >= len(df):
                continue
            o = outcomes(df, x_end, r)
            ev.append(dict(ticker=tk, name=meta[tk]["name"], market=meta[tk]["market"],
                           date=r["date"].strftime("%Y-%m"), bucket=bucket_name(b),
                           group=("살짝 이탈" if -10 <= r["below"] < 0 else
                                  "하단 근접" if r["below"] >= 0 and r["pos"] <= 15 else
                                  "깊은 이탈" if r["below"] < -10 else "근접 밖"),
                           below=r["below"], pos=r["pos"], entry=r["close"],
                           yearly=(10 ** (r["slope"] * 365.25) - 1) * 100, **o))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(data)} 종목 처리, 신호 {len(ev)}건")
    return pd.DataFrame(ev)


def baseline(data, cands, step=6):
    """비교용: 같은 종목들을 아무 때나(6개월마다) 샀을 때"""
    meta = {c["yahoo"]: c for c in cands}
    ev = []
    for tk, raw in data.items():
        df = raw[["Open", "High", "Low", "Close"]].dropna()
        df = df[(df > 0).all(axis=1)]
        if len(df) < MIN_BARS + 6:
            continue
        t0 = df.index[0]
        x_end = ((df.index + pd.offsets.MonthEnd(0)) - t0).days.values.astype(float)
        for t in range(MIN_BARS, len(df) - 1, step):
            r = dict(t=t, close=df.Close.values[t], below=1, slope=0, b_lo=99, b_up=99)
            o = outcomes(df, x_end, r)
            o.pop("hit_mid"), o.pop("hit_up"), o.pop("back_in")
            ev.append(dict(ticker=tk, market=meta[tk]["market"], **o))
    return pd.DataFrame(ev)


# ---------- 집계 ----------
def rate(s, h):
    """h 개월 안에 달성한 비율 (h 개월 이상 지켜볼 수 있었던 신호만)"""
    return s


def summarize(ev, label_col):
    out = []
    for key, g in ev.groupby(label_col, sort=False):
        row = {label_col: key, "신호 수": len(g), "종목 수": g.ticker.nunique()}
        for h in (6, 12, 24):
            gg = g[g.avail >= h]
            row[f"_n{h}"] = len(gg)
            for p in TARGETS:
                row[f"+{p}% ({h}M)"] = (gg[f"hit{p}"].notna() & (gg[f"hit{p}"] <= h)).mean() * 100 if len(gg) else np.nan
            if "hit_mid" in gg:
                row[f"중앙선 ({h}M)"] = (gg.hit_mid.notna() & (gg.hit_mid <= h)).mean() * 100 if len(gg) else np.nan
                row[f"상단 ({h}M)"] = (gg.hit_up.notna() & (gg.hit_up <= h)).mean() * 100 if len(gg) else np.nan
        for h in HORIZONS:
            r = g[f"ret{h}"].dropna() if f"ret{h}" in g else pd.Series(dtype=float)
            row[f"{h}M 수익 중앙값"] = r.median() * 100 if len(r) else np.nan
            row[f"{h}M 수익>0 비율"] = (r > 0).mean() * 100 if len(r) else np.nan
            m = g[f"mdd{h}"].dropna() if f"mdd{h}" in g else pd.Series(dtype=float)
            row[f"{h}M 최대낙폭 중앙값"] = m.median() * 100 if len(m) else np.nan
        for tp, sl in PAIRS:
            c = g[f"tp{tp}_sl{sl}"].dropna()
            row[f"익절{tp}/손절{sl} 승률"] = (c == "win").mean() * 100 if len(c) else np.nan
        h10 = g.hit10.dropna()
        row["+10% 도달 기간 중앙값(월)"] = h10.median() if len(h10) else np.nan
        if "back_in" in g:
            b = g[(g.below < 0) & (g.avail >= 6)]
            row["하단선 회복 (6M)"] = (b.back_in.notna() & (b.back_in <= 6)).mean() * 100 if len(b) else np.nan
        out.append(row)
    return pd.DataFrame(out)


# ---------- HTML ----------
def fmt(v, pct=True):
    if pd.isna(v):
        return "–"
    return f"{v:.0f}%" if pct else f"{v:.1f}"


def heat(v, lo=0, hi=100):
    if pd.isna(v):
        return ""
    a = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    return f"background:rgba(47,107,255,{0.08 + a * 0.55:.2f})"


def table(df, first, cols, note=None, heatcols=()):
    th = "".join(f"<th>{c}</th>" for c in [first] + cols)
    trs = ""
    for _, r in df.iterrows():
        tds = f"<td class='l'><b>{r[first]}</b></td>"
        for c in cols:
            v = r.get(c, np.nan)
            pct = not c.endswith("(월)") and c not in ("신호 수", "종목 수")
            s = (f"{int(v):,}" if c in ("신호 수", "종목 수") and not pd.isna(v)
                 else fmt(v, pct) if not c.endswith("(월)") else fmt(v, False))
            if "낙폭" in c and not pd.isna(v):
                s = f"{v:.0f}%"
            st = heat(v) if c in heatcols else ""
            tds += f"<td style='{st}'>{s}</td>"
        trs += f"<tr>{tds}</tr>"
    n = f"<p class='note'>{note}</p>" if note else ""
    return f"{n}<div class='tw'><table><tr>{th}</tr>{trs}</table></div>"


def render(ev, base, out_dir, period):
    os.makedirs(out_dir, exist_ok=True)
    today = dt.date.today().isoformat()
    order = [bucket_name(b) for b in BUCKETS]
    ev["bucket"] = pd.Categorical(ev.bucket, order, ordered=True)
    ev = ev.sort_values("bucket")
    by_bucket = summarize(ev, "bucket")
    grp_order = ["깊은 이탈", "살짝 이탈", "하단 근접"]
    g = ev[ev.group.isin(grp_order)].copy()
    g["group"] = pd.Categorical(g.group, grp_order, ordered=True)
    by_group = summarize(g.sort_values("group"), "group")
    base["label"] = "기준: 아무 때나 매수"
    by_base = summarize(base, "label")
    groups_vs = pd.concat([by_group.rename(columns={"group": "구분"}),
                           by_base.rename(columns={"label": "구분"})], ignore_index=True)

    # 시장별 (살짝 이탈 + 하단 근접)
    g2 = g[g.group.isin(["살짝 이탈", "하단 근접"])].copy()
    g2["시장·그룹"] = g2.market + " · " + g2.group.astype(str)
    b2 = base.copy()
    b2["시장·그룹"] = b2.market + " · 기준(아무 때나)"
    mk_order = [f"{m} · {x}" for m in ("KOSPI", "KOSDAQ", "NASDAQ")
                for x in ("살짝 이탈", "하단 근접", "기준(아무 때나)")]
    g2m = pd.concat([g2, b2], ignore_index=True)
    g2m["시장·그룹"] = pd.Categorical(g2m["시장·그룹"], mk_order, ordered=True)
    by_mk = summarize(g2m.sort_values("시장·그룹"), "시장·그룹")

    # 연도별 (살짝 이탈 + 하단 근접)
    g2["연도대"] = g2.date.str[:4].astype(int).map(
        lambda y: "~2009" if y < 2010 else "2010~2014" if y < 2015 else "2015~2019" if y < 2020 else "2020~")
    yr_order = ["~2009", "2010~2014", "2015~2019", "2020~"]
    g2["연도대"] = pd.Categorical(g2["연도대"], yr_order, ordered=True)
    by_yr = summarize(g2.sort_values("연도대"), "연도대")

    hit_cols = [f"+{p}% (12M)" for p in TARGETS] + ["중앙선 (12M)", "상단 (12M)"]
    hit24 = [f"+{p}% (24M)" for p in TARGETS] + ["중앙선 (24M)", "상단 (24M)"]
    hit6 = [f"+{p}% (6M)" for p in TARGETS] + ["중앙선 (6M)"]
    pair_cols = [f"익절{tp}/손절{sl} 승률" for tp, sl in PAIRS]
    ret_cols = [f"{h}M 수익 중앙값" for h in HORIZONS] + [f"{h}M 수익>0 비율" for h in (6, 12, 24)]
    dd_cols = [f"{h}M 최대낙폭 중앙값" for h in (3, 6, 12, 24)]

    css = """body{background:#0b0b0e;color:#d1d4dc;font-family:'Noto Sans KR','Malgun Gothic',sans-serif;margin:0 auto;padding:16px;max-width:1280px;line-height:1.55}
h1{font-size:24px} h2{font-size:19px;margin-top:36px;border-top:1px solid #222;padding-top:18px} h3{font-size:16px;margin-top:22px}
.tw{overflow-x:auto} table{border-collapse:collapse;font-size:13px;margin:6px 0 4px}
th,td{padding:6px 9px;border-bottom:1px solid #1c2030;text-align:right;white-space:nowrap} th{color:#8a8fa3;font-weight:normal}
td.l,th:first-child{text-align:left} .note{color:#8a8fa3;font-size:13px} .box{background:#11162a;border:1px solid #1f2742;border-radius:8px;padding:12px 16px;margin:12px 0}
.warn{border-color:#5a3b1a;background:#1c150c} code{color:#e6d33a}"""

    n_sig = len(g2)
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>채널 하단 매수 백테스트 {today}</title><style>{css}</style></head><body>
<h1>채널 하단 매수 백테스트</h1>
<p class="note">작성 {today} · 데이터 {period} · 코스피·코스닥·나스닥 현재 거래대금 상위 300종목씩 (월봉) ·
살짝 이탈 + 하단 근접 신호 {n_sig:,}건 / 전체 구간 신호 {len(ev):,}건</p>

<div class="box"><b>측정 방법</b><br>
1) 과거 매월 말 시점마다 <b>그 시점에서 90일 전까지의 월봉만으로</b> 채널을 긋습니다 (미래 정보 없음, screener.py 와 같은 규칙: 상장 7년+, 상승채널, 하단 2회 이상 지지 중 1회는 2년 이상 전).<br>
2) 그 달 <b>종가에 매수</b>했다고 보고, 종가가 채널 하단선보다 몇 % 위/아래인지(<b>하단 대비 %</b>)로 구간을 나눕니다.<br>
3) 이후 최대 24개월 동안 <b>월봉 고가</b>가 목표에 닿으면 "도달", <b>월봉 저가</b>로 낙폭을 잽니다. 같은 종목·같은 구간 신호는 6개월에 한 번만 셉니다.<br>
4) "N개월 안 도달률"은 매수 후 N개월을 지켜볼 수 있었던 신호만으로 계산합니다 (최근 신호는 짧은 기간에만 포함).<br>
5) <b>익절/손절 승률</b>: 매수 후 +익절%와 −손절% 중 먼저 닿는 쪽. 같은 달에 둘 다 닿으면 손절로 처리(보수적). 24개월 안에 둘 다 없으면 미결(분모 포함, 승리 아님).
</div>
<div class="box warn"><b>해석 시 주의</b><br>
· <b>생존 편향</b>: 지금 거래대금 상위인 종목만 대상이라, 그동안 상장폐지되거나 몰락한 종목은 빠져 있습니다. 실제 성공률은 이 표보다 낮다고 보세요. 그래서 같은 종목을 <b>아무 때나 샀을 때(기준)</b>와의 차이를 함께 보는 게 중요합니다.<br>
· 월봉 기준이라 한 달 안의 순서(먼저 오른 뒤 떨어졌는지)는 알 수 없습니다. 수수료·세금·환율은 반영하지 않았습니다.<br>
· 과거 결과가 앞으로의 수익을 보장하지 않습니다. 투자 권유가 아닙니다.
</div>

<h2>1. 그룹별 요약 (스크리너 그룹 기준)</h2>
<p class="note">살짝 이탈 = 하단선 아래 0~10% · 하단 근접 = 하단선 위, 채널 내 위치 15% 이하 · 깊은 이탈 = 하단선 아래 10% 넘게 (비교용) · 기준 = 같은 종목들을 6개월마다 아무 때나 매수</p>
<h3>12개월 안에 목표 도달률</h3>
{table(groups_vs, "구분", ["신호 수", "종목 수"] + [c for c in hit_cols if c in groups_vs], heatcols=hit_cols)}
<h3>24개월 안에 목표 도달률</h3>
{table(groups_vs, "구분", [c for c in hit24 if c in groups_vs], heatcols=hit24)}
<h3>익절/손절 승률 (먼저 닿는 쪽)</h3>
{table(groups_vs, "구분", pair_cols + ["+10% 도달 기간 중앙값(월)", "하단선 회복 (6M)"], heatcols=pair_cols)}
<h3>보유 수익률과 낙폭</h3>
{table(groups_vs, "구분", ret_cols + dd_cols, note="수익 중앙값 = N개월 뒤 종가 기준 수익의 중앙값 · 최대낙폭 = 매수 후 N개월 동안 월봉 저가 기준 가장 크게 빠진 폭의 중앙값")}

<h2>2. 하단 대비 % 구간별 (어디서 사는 게 좋은가)</h2>
<p class="note">매수 시점 종가가 채널 하단선보다 몇 % 위(+)/아래(−)였는지로 나눈 결과. +20% 이상 구간은 채널 하단에서 꽤 떨어진 위치(비교용).</p>
<h3>6개월 안 도달률</h3>
{table(by_bucket.rename(columns={"bucket": "하단 대비 구간"}), "하단 대비 구간", ["신호 수"] + [c for c in hit6 if c in by_bucket], heatcols=hit6)}
<h3>12개월 안 도달률</h3>
{table(by_bucket.rename(columns={"bucket": "하단 대비 구간"}), "하단 대비 구간", ["신호 수"] + hit_cols, heatcols=hit_cols)}
<h3>24개월 안 도달률</h3>
{table(by_bucket.rename(columns={"bucket": "하단 대비 구간"}), "하단 대비 구간", ["신호 수"] + hit24, heatcols=hit24)}
<h3>익절/손절 승률</h3>
{table(by_bucket.rename(columns={"bucket": "하단 대비 구간"}), "하단 대비 구간", pair_cols + ["+10% 도달 기간 중앙값(월)", "하단선 회복 (6M)"], heatcols=pair_cols)}
<h3>보유 수익률과 낙폭</h3>
{table(by_bucket.rename(columns={"bucket": "하단 대비 구간"}), "하단 대비 구간", ret_cols + dd_cols)}

<h2>3. 시장별 (살짝 이탈 / 하단 근접 / 같은 시장 아무 때나 매수)</h2>
<p class="note">시장마다 기본 체력이 달라서, 같은 시장의 "아무 때나 매수"와 비교해야 채널 하단 매수의 효과가 보입니다.</p>
{table(by_mk, "시장·그룹", ["신호 수", "종목 수"] + hit_cols, heatcols=hit_cols)}
{table(by_mk, "시장·그룹", pair_cols + ["12M 수익 중앙값", "12M 최대낙폭 중앙값", "24M 수익 중앙값"], heatcols=pair_cols)}

<h2>4. 시기별 (살짝 이탈 + 하단 근접)</h2>
{table(by_yr, "연도대", ["신호 수"] + hit_cols, heatcols=hit_cols)}
{table(by_yr, "연도대", pair_cols + ["12M 수익 중앙값", "12M 최대낙폭 중앙값"], heatcols=pair_cols)}

<h2>5. 직접 분석용 데이터</h2>
<p class="note"><code>backtest_events.csv</code>: 신호 한 건당 한 줄 (종목, 날짜, 구간, 그룹, 하단 대비 %, 채널 위치, 각 목표 도달까지 걸린 개월 수(비어 있으면 미도달),
3/6/12/24개월 수익률, 최대낙폭, 익절/손절 결과). 엑셀에서 필터·피벗으로 원하는 기준을 바로 볼 수 있습니다.<br>
<code>backtest_summary.csv</code>: 위 표들의 숫자 전체.</p>
</body></html>"""
    with open(os.path.join(out_dir, "backtest_report.html"), "w", encoding="utf-8") as f:
        f.write(html)
    ev.to_csv(os.path.join(out_dir, "backtest_events.csv"), index=False, encoding="utf-8-sig")
    pd.concat([groups_vs.assign(표="그룹"), by_bucket.rename(columns={"bucket": "구분"}).assign(표="구간"),
               by_mk.rename(columns={"시장·그룹": "구분"}).assign(표="시장"),
               by_yr.rename(columns={"연도대": "구분"}).assign(표="시기")]
              ).drop(columns=[c for c in groups_vs.columns if c.startswith("_n")], errors="ignore"
              ).to_csv(os.path.join(out_dir, "backtest_summary.csv"), index=False, encoding="utf-8-sig")
    return groups_vs, by_bucket


def main():
    ap = argparse.ArgumentParser(description="채널 하단 매수 백테스트")
    ap.add_argument("--markets", default="KOSPI,KOSDAQ,NASDAQ")
    ap.add_argument("--universe", type=int, default=300)
    ap.add_argument("--cache", help="월봉 데이터 pickle 경로 (있으면 읽고, 없으면 받아서 저장)")
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_results"))
    a = ap.parse_args()

    if a.cache and os.path.exists(a.cache):
        cands, data = pickle.load(open(a.cache, "rb"))
    else:
        cands = []
        for mk in a.markets.split(","):
            cands += sc.universe(mk.strip().upper(), a.universe)
        data = sc.batch_monthly([c["yahoo"] for c in cands])
        if a.cache:
            pickle.dump((cands, data), open(a.cache, "wb"))
    print(f"월봉 데이터 {len(data)}종목")
    ev = build_events(cands, data)
    base = baseline(data, cands)
    period = f"신호 {ev.date.min()} ~ {ev.date.max()}"
    gv, bb = render(ev, base, a.out, period)
    cols = ["구분", "신호 수", "+5% (12M)", "+10% (12M)", "+20% (12M)", "중앙선 (12M)", "상단 (24M)",
            "익절10/손절10 승률", "12M 수익 중앙값"]
    print(gv[cols].round(1).to_string(index=False))
    print(bb[["bucket", "신호 수", "+10% (12M)", "+20% (12M)", "익절10/손절10 승률", "12M 수익 중앙값"]]
          .round(1).to_string(index=False))
    print(f"리포트: {os.path.join(a.out, 'backtest_report.html')}")


if __name__ == "__main__":
    main()
