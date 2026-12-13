#!/usr/bin/env python3
"""
전 종목 백테스트 (코스피·코스닥·나스닥 거의 전부, ETF/ETN/스팩 제외)

    python bulk_backtest.py --data /home/user/bulk_data           # 이어서 실행 가능 (받은 묶음은 건너뜀)
    python bulk_backtest.py --data /home/user/bulk_data --report  # 저장된 결과로 리포트만

1) 네이버 증권 시가총액 순 전체 목록 → universe.json (시장 내 시가총액 순위 기록)
2) 100종목씩: Yahoo 월봉·일봉 받기 → backtest_trade 와 같은 방식으로 매매 시뮬레이션
   (A. 하단선 지정가 매수, B. 이탈 후 회복 매수, 기준. 아무 때나 매수 / 손절 2~10% × 익절 5~30%)
   → chunk_XXX.pkl 에 거래별 결과 저장 (진입 시점 채널의 하단·상단 터치 횟수 포함)
3) 전체 결과를 모아 리포트: 전체·시장별·시가총액 구간별·거래대금 구간별·터치 횟수별, 기간별 재현, t값
"""
import argparse
import datetime as dt
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest as bt  # noqa: E402
import backtest_trade as tr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {"User-Agent": "Mozilla/5.0"}
CHUNK = 100
KEYS = [f"{S}_{T}" for S in tr.STOPS for T in tr.TPS]
KIND = {"익절": 1, "손절": -1, "기간만료": 0}


# ---------- 1) 전체 종목 목록 ----------
def full_universe():
    out = []
    for mk in ("KOSPI", "KOSDAQ", "NASDAQ"):
        page, rank = 1, 0
        while True:
            if mk == "NASDAQ":
                url = f"https://api.stock.naver.com/stock/exchange/NASDAQ/marketValue?page={page}&pageSize=100"
            else:
                url = f"https://m.stock.naver.com/api/stocks/marketValue/{mk}?page={page}&pageSize=100"
            for _ in range(3):
                try:
                    stocks = requests.get(url, headers=UA, timeout=20).json()["stocks"]
                    break
                except Exception:
                    time.sleep(3)
            else:
                stocks = []
            if not stocks:
                break
            for s in stocks:
                if s.get("stockEndType") != "stock":
                    continue
                name = s["stockName"]
                if "스팩" in name or "SPAC" in name.upper() or "Acquisition" in (s.get("stockNameEng") or ""):
                    continue
                rank += 1
                if mk == "NASDAQ":
                    code = s["symbolCode"]
                    yt = code.replace(".", "-")
                else:
                    code = s["itemCode"]
                    yt = code + (".KS" if mk == "KOSPI" else ".KQ")
                out.append(dict(market=mk, code=code, yahoo=yt, name=name, cap_rank=rank))
            page += 1
        print(f"[{mk}] {rank}종목")
    return out


# ---------- 2) 데이터 + 시뮬레이션 ----------
def download(tickers, interval):
    res = {}
    for attempt in range(2):
        todo = [t for t in tickers if t not in res]
        if not todo:
            break
        try:
            d = yf.download(todo, period="max", interval=interval, group_by="ticker",
                            auto_adjust=False, threads=True, progress=False)
        except Exception as e:
            print(f"    다운로드 실패({interval}): {e}")
            time.sleep(10)
            continue
        for t in todo:
            try:
                sub = d[t] if len(todo) > 1 else d
                if isinstance(sub.columns, pd.MultiIndex):
                    sub = sub.droplevel(0, axis=1)
                cols = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in sub else [])
                sub = sub[cols].dropna(subset=["Open", "High", "Low", "Close"])
                sub = sub[(sub[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
                if len(sub):
                    sub.index = sub.index.tz_localize(None) if sub.index.tz else sub.index
                    res[t] = sub
            except KeyError:
                pass
        if attempt == 0 and len(res) < len(tickers) * 0.5:
            time.sleep(20)          # 요청 제한 의심 → 쉬었다 한 번 더
    return res


def compact(recs, strat):
    rows = []
    for r in recs:
        d = dict(strat=strat, ticker=r["ticker"], market=r["market"], date=r["date"],
                 lo_ep=r.get("lo_ep"), up_ep=r.get("up_ep"))
        for k in KEYS:
            v = r.get(k)
            d[k + "_k"] = KIND[v[0]] if v else np.nan
            d[k + "_r"] = v[1] * 100 - tr.COST if v else np.nan
        rows.append(d)
    return rows


def run_chunk_shift(items, path, shifts):
    """대조 실험: 하단선을 위아래로 옮긴 가짜 선들로 같은 시뮬레이션 (데이터는 한 번만 받음)"""
    tick = [c["yahoo"] for c in items]
    m = download(tick, "1mo")
    time.sleep(2)
    d = download(list(m), "1d")
    dd = {t: df[["Open", "High", "Low", "Close"]] for t, df in d.items()}
    mm = {t: df for t, df in m.items() if t in dd}
    rows = []
    for sh in shifts:
        trades = tr.run(items, mm, dd, line_mult=sh) if mm else {"A": [], "B": [], "base": []}
        for s in ("A", "base"):
            for r in compact(trades[s], s):
                r["shift"] = sh
                rows.append(r)
    pickle.dump(dict(trades=pd.DataFrame(rows), n_monthly=len(m), n_daily=len(d)), open(path, "wb"))
    return len(m), len(d), len(rows)


def shift_report(data_dir, out_dir):
    df = pd.concat([pickle.load(open(f, "rb"))["trades"] for f in sorted(glob.glob(os.path.join(data_dir, "shift_*.pkl")))],
                   ignore_index=True)
    df["date"] = pd.to_datetime(df.date)
    cols = ["거래수", "종목수", "익절률", "A평균", "기준평균", "차이", "t값", "2014이전", "2015이후"]
    sec = ""
    out = []
    for key in ("3_10", "2_10", "5_10", "3_20"):
        for mk in ("전체", "NASDAQ", "KOSDAQ", "KOSPI"):
            rows = []
            for sh in sorted(df["shift"].unique()):
                d = df[df["shift"] == sh]
                if mk != "전체":
                    d = d[d.market == mk]
                r = agg(d, key)
                if r:
                    lab = "진짜 하단선" if sh == 1 else f"가짜 선 (하단선 {(sh - 1) * 100:+.0f}%)"
                    rows.append({"선": lab, **r})
                    out.append(dict(조합=key, 시장=mk, 선=lab, **r))
            S, T = key.split("_")
            sec += f"<h2>{mk} · 손절 −{S}% / 익절 +{T}%</h2>" + table(rows, "선", cols)
    today = dt.date.today().isoformat()
    css = """body{background:#0b0b0e;color:#d1d4dc;font-family:'Noto Sans KR','Malgun Gothic',sans-serif;margin:0 auto;padding:16px;max-width:1200px;line-height:1.55}
h1{font-size:24px} h2{font-size:17px;margin-top:30px;border-top:1px solid #222;padding-top:16px}
.tw{overflow-x:auto} table{border-collapse:collapse;font-size:13px;margin:6px 0}
th,td{padding:6px 9px;border-bottom:1px solid #1c2030;text-align:right;white-space:nowrap} th{color:#8a8fa3;font-weight:normal}
td.l{text-align:left} .note{color:#8a8fa3;font-size:13px} .box{background:#11162a;border:1px solid #1f2742;border-radius:8px;padding:12px 16px;margin:12px 0}"""
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>가짜 선 대조 실험 {today}</title><style>{css}</style></head><body>
<h1>대조 실험: 진짜 채널 하단선 vs 옮긴 가짜 선</h1>
<div class="box">질문: 하단선 매수의 효과가 <b>채널선 덕분</b>인가, 아니면 <b>하락한 날 장중 지정가로 산 것 자체(눌림목 매수)</b> 효과인가?<br>
방법: 채널 하단선을 위아래로 옮긴 가짜 선에서도 똑같이 지정가 매수 → 손절/익절 (전 종목, 일봉, 왕복 비용 {tr.COST}%).
기준(아무 때나 매수)은 같은 종목·같은 시기. <b>진짜 하단선의 '차이'가 가짜 선들보다 뚜렷하게 크면</b> 채널선에 고유한 의미가 있다는 증거,
비슷하면 눌림목 지정가 매수 효과입니다.</div>
{sec}
<p class="note">과거 결과가 미래를 보장하지 않으며 투자 권유가 아닙니다.</p></body></html>"""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "shift_report.html"), "w", encoding="utf-8") as f:
        f.write(html)
    o = pd.DataFrame(out)
    o.round(3).to_csv(os.path.join(out_dir, "shift_summary.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(o[o.조합 == "3_10"][["시장", "선", "거래수", "차이", "t값", "2014이전", "2015이후"]].round(2).to_string(index=False))
    print("리포트:", os.path.join(out_dir, "shift_report.html"))


def run_chunk(items, path):
    tick = [c["yahoo"] for c in items]
    m = download(tick, "1mo")
    time.sleep(2)
    d = download(list(m), "1d")
    # 일평균 거래대금 (최근 60거래일, 현지 통화)
    tv = {}
    for t, df in d.items():
        if "Volume" in df:
            x = (df.Close * df.Volume).iloc[-60:]
            tv[t] = float(x.mean()) if len(x) else np.nan
    dd = {t: df[["Open", "High", "Low", "Close"]] for t, df in d.items()}
    mm = {t: df for t, df in m.items() if t in dd}
    trades = tr.run(items, mm, dd) if mm else {"A": [], "B": [], "base": []}
    rows = []
    for s in ("A", "B", "base"):
        rows += compact(trades[s], s)
    out = pd.DataFrame(rows)
    pickle.dump(dict(trades=out, n_monthly=len(m), n_daily=len(d), tv=tv), open(path, "wb"))
    return len(m), len(d), len(out)


# ---------- 3) 리포트 ----------
def agg(df, key="3_10"):
    """A vs base: 차이, t값, 2014이전/2015이후 차이"""
    A = df[df.strat == "A"][key + "_r"].dropna()
    B = df[df.strat == "base"][key + "_r"].dropna()
    if len(A) < 2 or len(B) < 2:
        return None
    se = np.sqrt(A.var() / len(A) + B.var() / len(B))
    out = dict(거래수=len(A), 종목수=df[df.strat == "A"].ticker.nunique(),
               익절률=(df[(df.strat == "A")][key + "_k"] == 1).sum() / len(A) * 100,
               A평균=A.mean(), 기준평균=B.mean(), 차이=A.mean() - B.mean(), t값=(A.mean() - B.mean()) / se)
    yr = df.date.dt.year
    for lo, hi, nm in ((0, 2015, "2014이전"), (2015, 3000, "2015이후")):
        a = df[(df.strat == "A") & (yr >= lo) & (yr < hi)][key + "_r"].dropna()
        b = df[(df.strat == "base") & (yr >= lo) & (yr < hi)][key + "_r"].dropna()
        out[nm] = a.mean() - b.mean() if len(a) >= 20 and len(b) >= 20 else np.nan
    # B 전략
    Bs = df[df.strat == "B"][key + "_r"].dropna()
    out["B−기준"] = Bs.mean() - B.mean() if len(Bs) >= 20 else np.nan
    return out


def table(rows, first, cols):
    def fmt(c, v):
        if isinstance(v, str):
            return v, ""
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "–", ""
        if c in ("거래수", "종목수"):
            return f"{int(v):,}", ""
        if c == "t값":
            k = max(-1, min(1, (v - 1) / 2))
            return f"{v:.1f}", f"background:rgba({'47,107,255' if k > 0 else '239,68,68'},{0.06 + abs(k) * 0.5:.2f})"
        if c == "익절률":
            return f"{v:.1f}%", ""
        if c in ("차이", "2014이전", "2015이후", "B−기준"):
            k = max(-1, min(1, v / 0.6))
            return f"{v:+.2f}%p", f"background:rgba({'47,107,255' if k > 0 else '239,68,68'},{0.06 + abs(k) * 0.5:.2f})"
        return f"{v:+.2f}%", ""
    th = "".join(f"<th>{c}</th>" for c in [first] + cols)
    trs = ""
    for r in rows:
        tds = f"<td class='l'><b>{r[first]}</b></td>"
        for c in cols:
            s, st = fmt(c, r.get(c))
            tds += f"<td style='{st}'>{s}</td>"
        trs += f"<tr>{tds}</tr>"
    return f"<div class='tw'><table><tr>{th}</tr>{trs}</table></div>"


def report(data_dir, out_dir):
    uni = pd.DataFrame(json.load(open(os.path.join(data_dir, "universe.json"))))
    parts, tv, nm, nd = [], {}, 0, 0
    for f in sorted(glob.glob(os.path.join(data_dir, "chunk_*.pkl"))):
        x = pickle.load(open(f, "rb"))
        parts.append(x["trades"])
        tv.update(x["tv"])
        nm += x["n_monthly"]
        nd += x["n_daily"]
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df.date)
    meta = uni.set_index("yahoo")
    df["cap_rank"] = df.ticker.map(meta.cap_rank)
    df["cap_tier"] = pd.cut(df.cap_rank, [0, 300, 1000, 10 ** 6], labels=["시총 상위 300", "시총 301~1000", "시총 1000위 밖"])
    # 거래대금 구간 (원화 환산 대략: 미국 × 1,400)
    fx = df.market.map({"KOSPI": 1, "KOSDAQ": 1, "NASDAQ": 1400}).astype(float)
    df["tv_krw"] = df.ticker.map(tv).astype(float) * fx
    df["tv_tier"] = pd.cut(df.tv_krw, [-1, 1e9, 1e10, 1e11, 1e20],
                           labels=["일 10억 미만", "10억~100억", "100억~1000억", "1000억 이상"])
    cols = ["거래수", "종목수", "익절률", "A평균", "기준평균", "차이", "t값", "2014이전", "2015이후", "B−기준"]

    def rows_by(col, order, key="3_10", base=df):
        out = []
        for v in order:
            r = agg(base[base[col] == v], key)
            if r:
                out.append({"구분": str(v), **r})
        return out

    allrow = [{"구분": "전체", **agg(df)}]
    mk = rows_by("market", ["KOSPI", "KOSDAQ", "NASDAQ"])
    cap = rows_by("cap_tier", ["시총 상위 300", "시총 301~1000", "시총 1000위 밖"])
    tvr = rows_by("tv_tier", ["일 10억 미만", "10억~100억", "100억~1000억", "1000억 이상"])
    lo_rows = [{"구분": f"하단 {n}번 이상", **agg(df[df.lo_ep >= n])} for n in (1, 2, 3, 4, 5, 6) if agg(df[df.lo_ep >= n])]
    up_rows = [{"구분": f"상단 {n}번 이상", **agg(df[df.up_ep >= n])} for n in (1, 2, 3, 4) if agg(df[df.up_ep >= n])]
    lo_mk = []
    for m in ("KOSPI", "KOSDAQ", "NASDAQ"):
        for n in (1, 3, 4, 5):
            r = agg(df[(df.market == m) & (df.lo_ep >= n)])
            if r:
                lo_mk.append({"구분": f"{m} · 하단 {n}번+", **r})
    lo_cap = []
    for c in ("시총 상위 300", "시총 301~1000", "시총 1000위 밖"):
        for n in (1, 4):
            r = agg(df[(df.cap_tier == c) & (df.lo_ep >= n)])
            if r:
                lo_cap.append({"구분": f"{c} · 하단 {n}번+", **r})
    combo = []
    for k in ("2_10", "3_10", "3_20", "5_10", "5_20", "10_30"):
        for n in (1, 4):
            r = agg(df[df.lo_ep >= n], k)
            if r:
                S, T = k.split("_")
                combo.append({"구분": f"−{S}% / +{T}% · 하단 {n}번+", **r})
    # 하단 × 상단 (이상)
    mat = "<div class='tw'><table><tr><th>하단 \\ 상단</th>" + "".join(f"<th>상단 {u}번+</th>" for u in (1, 2, 3)) + "</tr>"
    for lo in (1, 2, 3, 4, 5):
        mat += f"<tr><td class='l'><b>하단 {lo}번+</b></td>"
        for up in (1, 2, 3):
            r = agg(df[(df.lo_ep >= lo) & (df.up_ep >= up)])
            if not r or r["거래수"] < 30:
                mat += "<td style='color:#555'>–</td>"
                continue
            k = max(-1, min(1, r["차이"] / 0.6))
            ok = r["t값"] >= 2 and r["2014이전"] > 0 and r["2015이후"] > 0
            mat += (f"<td style='background:rgba({'47,107,255' if k > 0 else '239,68,68'},{0.06 + abs(k) * 0.5:.2f});"
                    f"{'outline:2px solid #e6d33a' if ok else ''}'>{r['차이']:+.2f}%p<br><small>t {r['t값']:.1f} · {r['거래수']:,}건</small></td>")
        mat += "</tr>"
    mat += "</table></div>"

    today = dt.date.today().isoformat()
    css = """body{background:#0b0b0e;color:#d1d4dc;font-family:'Noto Sans KR','Malgun Gothic',sans-serif;margin:0 auto;padding:16px;max-width:1300px;line-height:1.55}
h1{font-size:24px} h2{font-size:18px;margin-top:34px;border-top:1px solid #222;padding-top:18px}
.tw{overflow-x:auto} table{border-collapse:collapse;font-size:13px;margin:6px 0}
th,td{padding:6px 9px;border-bottom:1px solid #1c2030;text-align:right;white-space:nowrap} th{color:#8a8fa3;font-weight:normal}
td.l{text-align:left} small{color:#8a8fa3} .note{color:#8a8fa3;font-size:13px}
.box{background:#11162a;border:1px solid #1f2742;border-radius:8px;padding:12px 16px;margin:12px 0} .warn{border-color:#5a3b1a;background:#1c150c}"""
    n_a = int((df.strat == "A").sum())
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>전 종목 채널 하단 백테스트 {today}</title><style>{css}</style></head><body>
<h1>전 종목 채널 하단 매수 백테스트</h1>
<p class="note">작성 {today} · 대상 {len(uni):,}종목 (코스피·코스닥·나스닥, ETF/ETN/스팩 제외) · 월봉 {nm:,} / 일봉 {nd:,}종목 받음 ·
A 거래 {n_a:,}건 · 왕복 비용 {tr.COST}%</p>
<div class="box"><b>방법</b> — 그 시점에서 90일 전까지의 월봉으로 그은 로그 최소폭 평행채널 (상장 7년+, 상승채널, 하단 지지 중 1회는 2년 이상 전).
<b>A</b>: 전날 종가가 하단선 위 → 하단선 닿는 날 그 가격에 매수. <b>B</b>: 하단선 아래 마감 후 20거래일 안에 종가 회복 시 매수.
<b>기준</b>: 같은 종목·같은 시기 아무 날이나 매수. 기본 청산 손절 −3% / 익절 +10% (일봉, 같은 날 둘 다면 손절, 최대 250거래일).
터치 횟수 = 채널폭 3% 이내로 닿은 월봉, 6개월 이상 떨어진 것만 별개로 셈. 데이터 오류일(전일 대비 한국 ±31%, 미국 ±80% 초과)이 낀 거래는 제외.<br>
<b>차이</b> = A 건당 평균 수익 − 기준 건당 평균 수익. <b>t값</b> = 차이 ÷ 표준오차 (2 이상이어야 우연이 아닐 가능성↑).
<b>2014이전 / 2015이후</b> = 기간을 나눴을 때 각각의 차이 — 둘 다 플러스여야 믿을 만함.</div>
<div class="box warn">· 현재 상장 종목만 대상 (상장폐지 종목 없음) → 생존 편향. 그래서 '기준과의 차이'로 판단하세요.
· 거래대금이 작은 종목은 실제로는 원하는 가격에 사고팔기 어려울 수 있습니다 (거래대금 구간별 표 참고).
· 같은 종목 거래끼리 비슷하게 움직여 실제 불확실성은 t값이 보여주는 것보다 큽니다. 과거 결과가 미래를 보장하지 않으며 투자 권유가 아닙니다.</div>
<h2>1. 전체</h2>{table(allrow, "구분", cols)}
<h2>2. 시장별</h2>{table(mk, "구분", cols)}
<h2>3. 시가총액 구간별 (시장 안 순위)</h2>{table(cap, "구분", cols)}
<h2>4. 거래대금 구간별 (최근 60거래일 일평균, 원화 환산)</h2>{table(tvr, "구분", cols)}
<h2>5. 하단 지지 횟수별</h2>{table(lo_rows, "구분", cols)}
<h2>6. 상단 저항 횟수별</h2>{table(up_rows, "구분", cols)}
<h2>7. 하단 × 상단 (N번 이상) — 차이, 노란 테두리 = t 2 이상 + 두 기간 모두 플러스</h2>{mat}
<h2>8. 시장 × 하단 지지 횟수</h2>{table(lo_mk, "구분", cols)}
<h2>9. 시가총액 × 하단 지지 횟수</h2>{table(lo_cap, "구분", cols)}
<h2>10. 손절/익절 조합 × 하단 지지 횟수</h2>{table(combo, "구분", cols)}
</body></html>"""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "bulk_report.html"), "w", encoding="utf-8") as f:
        f.write(html)
    summ = []
    for name, rs in (("전체", allrow), ("시장", mk), ("시총", cap), ("거래대금", tvr), ("하단", lo_rows), ("상단", up_rows),
                     ("시장×하단", lo_mk), ("시총×하단", lo_cap), ("조합×하단", combo)):
        summ += [dict(표=name, **r) for r in rs]
    pd.DataFrame(summ).round(3).to_csv(os.path.join(out_dir, "bulk_summary.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summ)[["표", "구분"] + cols].round(2).to_string(index=False))
    print("리포트:", os.path.join(out_dir, "bulk_report.html"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/bulk_data")
    ap.add_argument("--out", default=os.path.join(HERE, "backtest_results"))
    ap.add_argument("--report", action="store_true", help="저장된 결과로 리포트만 만들기")
    ap.add_argument("--shifts", help="대조 실험: 하단선 배수 목록 (예: 0.8,0.9,1.0,1.1,1.2)")
    a = ap.parse_args()
    os.makedirs(a.data, exist_ok=True)
    up = os.path.join(a.data, "universe.json")
    if not os.path.exists(up):
        json.dump(full_universe(), open(up, "w"), ensure_ascii=False)
    uni = json.load(open(up))
    if a.shifts:
        shifts = [float(x) for x in a.shifts.split(",")]
        n = (len(uni) + CHUNK - 1) // CHUNK
        t0 = time.time()
        if not a.report:
            for i in range(n):
                path = os.path.join(a.data, f"shift_{i:03d}.pkl")
                if os.path.exists(path):
                    continue
                items = uni[i * CHUNK:(i + 1) * CHUNK]
                try:
                    nm, nd, nt = run_chunk_shift(items, path, shifts)
                except Exception as e:
                    print(f"[{i + 1}/{n}] 실패: {e}", flush=True)
                    time.sleep(30)
                    continue
                print(f"[{i + 1}/{n}] 월봉 {nm} 일봉 {nd} 거래 {nt:,} · 경과 {(time.time() - t0) / 60:.1f}분", flush=True)
                time.sleep(2)
        shift_report(a.data, a.out)
        return
    if not a.report:
        n = (len(uni) + CHUNK - 1) // CHUNK
        t0 = time.time()
        for i in range(n):
            path = os.path.join(a.data, f"chunk_{i:03d}.pkl")
            if os.path.exists(path):
                continue
            items = uni[i * CHUNK:(i + 1) * CHUNK]
            try:
                nm, nd, nt = run_chunk(items, path)
            except Exception as e:
                print(f"[{i + 1}/{n}] 실패: {e}", flush=True)
                time.sleep(30)
                continue
            el = time.time() - t0
            print(f"[{i + 1}/{n}] {items[0]['market']} 월봉 {nm} 일봉 {nd} 거래 {nt:,} · 경과 {el / 60:.1f}분", flush=True)
            time.sleep(2)
    report(a.data, a.out)


if __name__ == "__main__":
    main()
