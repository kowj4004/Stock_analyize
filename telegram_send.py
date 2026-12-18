#!/usr/bin/env python3
"""
오늘 스크리너 결과를 텔레그램 방으로 보낸다.

    TELEGRAM_BOT_TOKEN=... TELEGRAM_CHAT_ID=... python telegram_send.py

reports/candidates_<오늘>.csv 로 요약 메시지를 만들고, reports/channel_bottom_<오늘>.html (차트 포함)을 파일로 첨부.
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


def main():
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        sys.exit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 가 없습니다")
    today = os.environ.get("REPORT_DATE") or dt.date.today().isoformat()
    rep = os.path.join(HERE, "reports")
    csv = os.path.join(rep, f"candidates_{today}.csv")
    html = os.path.join(rep, f"channel_bottom_{today}.html")
    api = f"https://api.telegram.org/bot{token}"
    if not os.path.exists(csv):
        text = f"⚠️ {today} 리포트 생성 실패 (데이터 요청 오류일 수 있음)"
    else:
        text = build(today, pd.read_csv(csv), int(os.environ.get("PER_MARKET", 4)))
    for chat in [c.strip() for c in chat.split(",") if c.strip()]:   # 여러 방이면 쉼표로 구분
        r = requests.post(f"{api}/sendMessage", data=dict(chat_id=chat, text=text[:4000]), timeout=30)
        r.raise_for_status()
        # 종목별 차트 (월봉+주봉) + 설명
        picks = os.path.join(rep, f"picks_{today}.csv")
        if os.path.exists(picks):
            pk = pd.read_csv(picks)
            pk = pd.concat([pk[pk.status == "하단 근접"], pk[pk.status == "살짝 이탈"]])
            for _, p in pk.iterrows():
                if not isinstance(p.get("chart"), str) or not os.path.exists(p.chart):
                    continue
                if p.status == "하단 근접":
                    cap = (f"[{p.score}점] {p['name']} ({p.yahoo} · {p.market})\n"
                           f"현재 {price(p['last'], p.market)} · 하단 대비 {p.below:+.1f}% · 터치 하단 {p.lo_ep}/상단 {p.up_ep}\n"
                           f"지정가 {price(p.lower, p.market)} / 손절 {price(p.lower * 0.97, p.market)} / 익절 {price(p.lower * 1.10, p.market)}")
                else:
                    cap = (f"[살짝 이탈 · 관망] {p['name']} ({p.yahoo} · {p.market})\n"
                           f"현재 {price(p['last'], p.market)} · 하단 {price(p.lower, p.market)} 대비 {p.below:+.1f}%")
                with open(p.chart, "rb") as f:
                    r = requests.post(f"{api}/sendPhoto", data=dict(chat_id=chat, caption=cap[:1000]),
                                      files=dict(photo=f), timeout=120)
                if not r.ok:
                    print("차트 전송 실패", p.yahoo, r.text[:200])
        if os.path.exists(html):
            with open(html, "rb") as f:
                r = requests.post(f"{api}/sendDocument", data=dict(chat_id=chat, caption="차트 포함 리포트 (브라우저로 열기)"),
                                  files=dict(document=(os.path.basename(html), f, "text/html")), timeout=120)
            r.raise_for_status()
    print("텔레그램 전송 완료")


if __name__ == "__main__":
    main()
