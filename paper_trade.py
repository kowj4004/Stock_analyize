#!/usr/bin/env python3
"""
리포트 추천 종목 가상 매매 (페이퍼 트레이딩)

    python paper_trade.py log            # 오늘 reports/all_<오늘>.csv (추천·저점수·이탈 전부)를 paper/picks_log.csv 에 기록
    python paper_trade.py report         # 기록된 추천 전부를 일봉으로 가상 매매 → paper/trades.csv, 주간 보고 (텔레그램)

규칙 (백테스트와 같음):
  - 추천일부터 5거래일 동안 '지정가 = 채널 하단선' 매수 주문. 시가가 지정가 아래면 시가에 체결, 아니면 저가가 닿으면 지정가에 체결.
  - 체결 후 −3% 손절 / +10% 익절. 같은 날 둘 다 닿으면 손절로 봄. 갭이면 시가에 청산. 최대 250거래일 보유 후 종가 청산.
  - 수수료·세금 0.25% (왕복) 차감.
  - 같은 종목에 이미 주문이 걸려 있거나 보유 중이면 새 추천은 건너뜀.
"""
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd
import requests
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "paper")
LOG = os.path.join(PAPER, "picks_log.csv")
STOP, TARGET, COST, VALID_DAYS, MAX_HOLD = 0.03, 0.10, 0.25, 5, 250


def price(v, market):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    return f"{v:,.0f}원" if market in ("KOSPI", "KOSDAQ") else f"${v:,.2f}"


# ---------- 기록 ----------
def log_today(today):
    # 데이터 축적용: 추천(5점+) · 저점수 하단 근접 · 살짝 이탈 전부 (group 으로 구분)
    path = os.path.join(HERE, "reports", f"all_{today}.csv")
    if not os.path.exists(path):
        print("오늘 추천 파일 없음:", path)
        return
    p = pd.read_csv(path)
    new = pd.DataFrame(dict(date=today, group=p.group, market=p.market, yahoo=p.yahoo, name=p["name"], score=p.score,
                            lo_ep=p.lo_ep, up_ep=p.up_ep, limit=p.lower.round(4), last=p["last"]))
    os.makedirs(PAPER, exist_ok=True)
    if os.path.exists(LOG):
        old = pd.read_csv(LOG, dtype={"date": str})
        if "group" not in old:
            old["group"] = "추천"
        new = pd.concat([old, new]).drop_duplicates(["date", "yahoo"], keep="first")
    new.to_csv(LOG, index=False, encoding="utf-8-sig")
    print(f"기록 {len(p)}종목 → 누적 {len(new)}건")


# ---------- 가상 매매 ----------
def simulate(pk, d):
    """pk: 추천 1건, d: 그 종목 일봉. 결과 dict"""
    r = dict(status="미체결", entry_date=None, entry=None, exit_date=None, exit=None, ret=None, reason=None)
    d = d[d.index >= pd.Timestamp(pk.date)]
    if d.empty:
        r["status"] = "대기"
        return r
    lim = pk.limit
    fill_i = None
    for i in range(min(VALID_DAYS, len(d))):
        o, lo = d.Open.iloc[i], d.Low.iloc[i]
        if o <= lim:
            fill_i, entry = i, o
            break
        if lo <= lim:
            fill_i, entry = i, lim
            break
    if fill_i is None:
        r["status"] = "대기" if len(d) < VALID_DAYS else "미체결"
        return r
    r.update(status="보유", entry_date=d.index[fill_i].date(), entry=entry)
    stop, tgt = entry * (1 - STOP), entry * (1 + TARGET)
    for j in range(fill_i, min(fill_i + MAX_HOLD, len(d))):
        o, h, lo, c = d.Open.iloc[j], d.High.iloc[j], d.Low.iloc[j], d.Close.iloc[j]
        if j > fill_i and o <= stop:
            ex, why = o, "손절"
        elif j > fill_i and o >= tgt:
            ex, why = o, "익절"
        elif lo <= stop:
            ex, why = stop, "손절"
        elif h >= tgt and j > fill_i or (j == fill_i and h >= tgt and c >= tgt):
            ex, why = tgt, "익절"
        else:
            continue
        r.update(status="청산", exit_date=d.index[j].date(), exit=ex, reason=why, ret=(ex / entry - 1) * 100 - COST)
        return r
    last = d.Close.iloc[-1]
    if len(d) - fill_i >= MAX_HOLD:
        r.update(status="청산", exit_date=d.index[-1].date(), exit=last, reason="기간만료",
                 ret=(last / entry - 1) * 100 - COST)
    else:
        r.update(now=last, ret=(last / entry - 1) * 100 - COST)   # 평가손익
    return r


def run_all():
    log = pd.read_csv(LOG, dtype={"date": str})
    start = (pd.Timestamp(log.date.min()) - pd.Timedelta(days=7)).date().isoformat()
    tick = sorted(log.yahoo.unique())
    raw = yf.download(tick, start=start, interval="1d", group_by="ticker", auto_adjust=False,
                      threads=True, progress=False)
    data = {}
    for t in tick:
        try:
            sub = raw[t] if len(tick) > 1 else raw
            if isinstance(sub.columns, pd.MultiIndex):
                sub = sub.droplevel(0, axis=1)
            sub = sub.dropna(subset=["Open", "Low", "High", "Close"])
            sub.index = sub.index.tz_localize(None) if sub.index.tz else sub.index
            data[t] = sub
        except KeyError:
            pass
    rows, busy_until = [], {}
    for pk in log.sort_values(["date", "score"], ascending=[True, False]).itertuples():
        base = dict(pk._asdict())
        base.pop("Index")
        d = data.get(pk.yahoo)
        if busy_until.get(pk.yahoo) and pd.Timestamp(pk.date) <= busy_until[pk.yahoo]:
            rows.append({**base, "status": "중복(건너뜀)"})
            continue
        if d is None or d.empty:
            rows.append({**base, "status": "데이터없음"})
            continue
        r = simulate(pk, d)
        rows.append({**base, **r})
        if r["status"] in ("보유", "대기"):
            busy_until[pk.yahoo] = pd.Timestamp.max
        elif r["status"] == "청산":
            busy_until[pk.yahoo] = pd.Timestamp(r["exit_date"])
        elif r["status"] == "미체결":
            later = d[d.index >= pd.Timestamp(pk.date)]
            busy_until[pk.yahoo] = later.index[min(VALID_DAYS, len(later)) - 1]
    return pd.DataFrame(rows)


# ---------- 보고 ----------
GROUPS = (("추천", "추천 (하단 근접 5점+)"), ("저점수", "하단 근접 4점 이하"), ("이탈", "살짝 이탈"))


def stat_line(c):
    if not len(c):
        return "청산 0건"
    w = (c.reason == "익절").sum()
    return (f"청산 {len(c)}건 · 익절 {w}/손절 {(c.reason == '손절').sum()} · 승률 {w / len(c) * 100:.0f}% · "
            f"거래당 평균 {c.ret.mean():+.2f}%")


def summarize(t, today):
    wk = pd.Timestamp(today) - pd.Timedelta(days=7)
    if "group" not in t:
        t["group"] = "추천"
    t["group"] = t.group.fillna("추천")
    closed, hold = t[t.status == "청산"], t[t.status == "보유"]
    rec_c, rec_h = closed[closed.group == "추천"], hold[hold.group == "추천"]
    new = t[pd.to_datetime(t.date) > wk]
    L = [f"📊 채널 하단 가상매매 주간 보고 · {today}", "",
         "규칙: 추천일부터 5거래일 하단선 지정가 매수 → −3% 손절 / +10% 익절 (비용 0.25% 차감)",
         "데이터 축적을 위해 텔레그램 추천(5점+) 외에 4점 이하·살짝 이탈 종목도 같은 규칙으로 기록합니다.", ""]
    cnt = " · ".join(f"{g} {int((new.group == g).sum())}" for g, _ in GROUPS)
    L.append(f"■ 이번 주 기록 {len(new)}건 ({cnt}) · 체결 {int(new.status.isin(['보유', '청산']).sum())}건")
    wc = rec_c[pd.to_datetime(rec_c.exit_date) > wk]
    L.append(f"■ 이번 주 청산 (추천) {len(wc)}건")
    for r in wc.itertuples():
        L.append(f"  {r.reason} {r.ret:+.1f}% {r.name} ({r.market}) {price(r.entry, r.market)}→{price(r.exit, r.market)}")
    L.append(f"■ 보유 중 (추천) {len(rec_h)}건")
    for r in rec_h.sort_values("ret").itertuples():
        L.append(f"  {r.ret:+.1f}% {r.name} ({r.market}) 매수 {price(r.entry, r.market)} · 현재 {price(r.now, r.market)}")
    L += ["", "■ 누적 (시작 이후)"]
    for g, nm in GROUPS:
        c, h = closed[closed.group == g], hold[hold.group == g]
        L.append(f"  {nm}: {stat_line(c)} · 보유 {len(h)}건")
    if len(rec_c):
        L.append(f"  추천 합계 {rec_c.ret.sum():+.1f}% (매번 100만원씩 샀다면 {rec_c.ret.sum() * 1e4:+,.0f}원)")
        for m in ("NASDAQ", "KOSDAQ"):
            c = rec_c[rec_c.market == m]
            if len(c):
                L.append(f"  추천·{m}: {stat_line(c)}")
        hi = rec_c[rec_c.score >= 8]
        if 0 < len(hi) < len(rec_c):
            L.append(f"  추천 8점 이상: {len(hi)}건 평균 {hi.ret.mean():+.2f}% / 5~7점: "
                     f"{len(rec_c) - len(hi)}건 평균 {rec_c[rec_c.score < 8].ret.mean():+.2f}%")
    if len(rec_h):
        L.append(f"  추천 보유 평가손익 합계 {rec_h.ret.sum():+.1f}%")
    L += ["", "백테스트상 기대치는 거래당 +0.3~1%p 수준(아무 때나 매수 대비)이라 몇 주로는 판단이 어렵습니다. 투자 권유가 아닙니다."]
    return "\n".join(L)


def send(text):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("(텔레그램 설정 없음 → 출력만)")
        return
    for i in range(0, len(text), 3900):
        for c in [c.strip() for c in chat.split(",") if c.strip()]:   # 여러 방이면 쉼표로 구분
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data=dict(chat_id=c, text=text[i:i + 3900]), timeout=30).raise_for_status()


def main():
    today = os.environ.get("REPORT_DATE") or dt.date.today().isoformat()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "log":
        log_today(today)
        return
    if not os.path.exists(LOG):
        text = f"📊 가상매매 주간 보고 · {today}\n아직 기록된 추천이 없습니다."
    else:
        t = run_all()
        t.to_csv(os.path.join(PAPER, "trades.csv"), index=False, encoding="utf-8-sig")
        text = summarize(t, today)
    os.makedirs(PAPER, exist_ok=True)
    with open(os.path.join(PAPER, f"weekly_{today}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    send(text)


if __name__ == "__main__":
    main()
