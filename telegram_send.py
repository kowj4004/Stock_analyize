#!/usr/bin/env python3
"""
오늘 스크리너 결과를 텔레그램 방으로 보낸다.

    TELEGRAM_BOT_TOKEN=... TELEGRAM_CHAT_ID=... python telegram_send.py

월요일(또는 FULL=1): 전체 요약 + 종목별 차트 + HTML 리포트.
평일: 어제(paper/last_near.csv) 대비 새로 들어온/빠진 종목, 하단선 2% 이내 종목만. 새 종목은 차트 포함.
"""
import datetime as dt
import os
import sys

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))


def price(v, market):
    return f"{v:,.0f}원" if market in ("KOSPI", "KOSDAQ") else f"${v:,.2f}"


def build(today, df, per_market):
    lines = [f"📈 채널 하단 매수 아이디어 · {today}", ""]
    near = df[df.status == "하단 근접"]
    lines.append("● 하단 근접 (점수 높은 순)")
    if near.empty:
        lines.append("  오늘은 조건 맞는 종목 없음")
    for mk in ("NASDAQ", "KOSDAQ"):
        for _, r in near[near.market == mk].head(per_market).iterrows():
            lines.append(f"  [{r.score}점] {r['name']} ({r.market})")
            lines.append(f"     현재 {price(r['last'], r.market)} · 하단 대비 {r.below:+.1f}% · 터치 하단 {r.lo_ep}/상단 {r.up_ep}")
            lines.append(f"     지정가 {price(r.lower, r.market)} / 손절 {price(r.lower * 0.97, r.market)} / 익절 {price(r.lower * 1.10, r.market)}")
    brk = df[df.status == "살짝 이탈"]
    if not brk.empty:
        lines += ["", "▼ 살짝 이탈 (관망, 1점: 하단선 회복 전까지 매수 신호 아님)"]
        for mk in ("NASDAQ", "KOSDAQ"):
            for _, r in brk[brk.market == mk].head(per_market).iterrows():
                lines.append(f"  {r['name']} ({r.market}) 하단 대비 {r.below:+.1f}%")
    lines += ["", "점수 1~10: 같은 시장·같은 터치 횟수 채널의 과거 백테스트 우위(−3% 손절/+10% 익절).",
              "기계적 채널 기준 참고자료이며 투자 권유가 아닙니다."]
    return "\n".join(lines)


NEAR_PCT = 2.0      # 하단선까지 이 % 이내면 '지정가 근접'으로 알림
STATE = os.path.join(HERE, "paper", "last_near.csv")


def caption(p, tag=None):
    if p.status == "하단 근접":
        head = f"[{p.score}점]" if tag is None else f"{tag} [{p.score}점]"
        return (f"{head} {p['name']} ({p.yahoo} · {p.market})\n"
                f"현재 {price(p['last'], p.market)} · 하단 대비 {p.below:+.1f}% · 터치 하단 {p.lo_ep}/상단 {p.up_ep}\n"
                f"지정가 {price(p.lower, p.market)} / 손절 {price(p.lower * 0.97, p.market)} / 익절 {price(p.lower * 1.10, p.market)}")
    return (f"[살짝 이탈 · 관망] {p['name']} ({p.yahoo} · {p.market})\n"
            f"현재 {price(p['last'], p.market)} · 하단 {price(p.lower, p.market)} 대비 {p.below:+.1f}%")


def make_chart(p, today):
    """picks 에 차트가 없는 종목(시장별 상위 밖)은 새로 그린다"""
    if isinstance(p.get("chart"), str) and os.path.exists(p["chart"]):
        return p["chart"]
    try:
        import screener as sc
        png, _ = sc.chart_png(p.yahoo, f"[{p.status}] {p['name']} ({p.yahoo}) · {p.market} · 기준일 {today}")
    except Exception as e:
        print("차트 생성 실패", p.yahoo, e)
        return None
    path = os.path.join(HERE, "reports", f"chart_{p.yahoo}.png")
    with open(path, "wb") as f:
        f.write(png)
    return path


def build_diff(today, near, prev):
    """평일: 어제 대비 바뀐 것만"""
    now_set, prev_set = set(near.yahoo), set(prev.yahoo)
    new = near[~near.yahoo.isin(prev_set)]
    gone = prev[~prev.yahoo.isin(now_set)]
    close = near[near.yahoo.isin(prev_set) & (near.below <= NEAR_PCT)]
    L = [f"📈 채널 하단 변경 알림 · {today}", ""]
    if new.empty and gone.empty:
        L.append(f"변동 없음 · 추천 {len(near)}종목 그대로")
    if not new.empty:
        L.append(f"🆕 새로 들어옴 {len(new)}종목 (아래 차트)")
        for _, r in new.iterrows():
            L.append(f"  [{r.score}점] {r['name']} ({r.market}) 지정가 {price(r.lower, r.market)} · 하단 대비 {r.below:+.1f}%")
    if not gone.empty:
        L.append(f"❌ 빠짐 {len(gone)}종목")
        for _, r in gone.iterrows():
            L.append(f"  {r['name']} ({r.market}) {r.get('reason', '')}")
    if not close.empty:
        L += ["", f"📍 하단선 {NEAR_PCT:.0f}% 이내 (지정가 체결 가까움)"]
        for _, r in close.sort_values("below").iterrows():
            L.append(f"  [{r.score}점] {r['name']} ({r.market}) 하단 대비 {r.below:+.1f}% · 지정가 {price(r.lower, r.market)}")
    rest = near[near.yahoo.isin(prev_set) & (near.below > NEAR_PCT)]
    if not rest.empty:
        L += ["", "유지 중: " + ", ".join(f"{r['name']}({r.below:+.0f}%)" for _, r in rest.iterrows())]
    L += ["", "전체 리포트와 차트는 월요일 아침에 보냅니다. 투자 권유가 아닙니다."]
    return "\n".join(L), new


def main():
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        sys.exit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 가 없습니다")
    chats = [c.strip() for c in chat.split(",") if c.strip()]   # 여러 방이면 쉼표로 구분
    today = os.environ.get("REPORT_DATE") or dt.date.today().isoformat()
    rep = os.path.join(HERE, "reports")
    csv = os.path.join(rep, f"candidates_{today}.csv")
    html = os.path.join(rep, f"channel_bottom_{today}.html")
    picks_path = os.path.join(rep, f"picks_{today}.csv")
    api = f"https://api.telegram.org/bot{token}"

    def msg(text):
        for c in chats:
            requests.post(f"{api}/sendMessage", data=dict(chat_id=c, text=text[:4000]), timeout=30).raise_for_status()

    def photo(path, cap):
        for c in chats:
            with open(path, "rb") as f:
                r = requests.post(f"{api}/sendPhoto", data=dict(chat_id=c, caption=cap[:1000]),
                                  files=dict(photo=f), timeout=120)
            if not r.ok:
                print("차트 전송 실패", path, r.text[:200])

    if not os.path.exists(csv):
        msg(f"⚠️ {today} 리포트 생성 실패 (데이터 요청 오류일 수 있음)")
        return
    cand = pd.read_csv(csv)
    near = cand[cand.status == "하단 근접"]
    picks = pd.read_csv(picks_path) if os.path.exists(picks_path) else pd.DataFrame(columns=["yahoo", "chart"])
    charts = dict(zip(picks.yahoo, picks.chart)) if "chart" in picks else {}

    full = (os.environ.get("FULL", "").lower() in ("1", "true", "yes")
            or dt.date.fromisoformat(today).weekday() == 0 or not os.path.exists(STATE))
    if full:
        msg(build(today, cand, int(os.environ.get("PER_MARKET", 4))))
        pk = pd.concat([picks[picks.status == "하단 근접"], picks[picks.status == "살짝 이탈"]]) if len(picks) else picks
        for _, p in pk.iterrows():
            if isinstance(p.get("chart"), str) and os.path.exists(p.chart):
                photo(p.chart, caption(p))
        if os.path.exists(html):
            for c in chats:
                with open(html, "rb") as f:
                    requests.post(f"{api}/sendDocument", data=dict(chat_id=c, caption="차트 포함 리포트 (브라우저로 열기)"),
                                  files=dict(document=(os.path.basename(html), f, "text/html")),
                                  timeout=120).raise_for_status()
    else:
        prev = pd.read_csv(STATE)
        brk = set(cand[cand.status == "살짝 이탈"].yahoo)
        prev["reason"] = ["(하단선 아래로 이탈)" if y in brk else "(조건에서 벗어남: 하단에서 멀어졌거나 점수·거래대금 미달)"
                          for y in prev.yahoo]
        text, new = build_diff(today, near, prev)
        msg(text)
        for _, p in new.iterrows():
            p = p.copy()
            p["chart"] = charts.get(p.yahoo)
            path = make_chart(p, today)
            if path:
                photo(path, caption(p, "🆕"))
    # 오늘 추천 목록 저장 → 내일 비교용
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    near[["market", "yahoo", "name", "score", "lower", "below"]].to_csv(STATE, index=False, encoding="utf-8-sig")
    print("텔레그램 전송 완료", "(전체)" if full else "(변경분)")


if __name__ == "__main__":
    main()
