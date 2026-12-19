# 로그 스케일 채널 차트 (월봉 + 주봉)

    pip install yfinance matplotlib pandas numpy requests
    python channel.py 현대제철          # 한글 종목명 (네이버 검색으로 코드 자동 변환)
    python channel.py 005930            # 한국 종목코드
    python channel.py BE                # 미국 티커
    python channel.py 비트코인           # BTC-USD
    python channel.py 삼성전자 --start 2015-01-01   # 채널 계산 시작일 지정
    python channel.py 현대제철 --method reg          # 회귀선 기울기 방식

결과: charts/<종목>_<티커>_<날짜>.png
- 파란 실선: 채널 상단/하단, 노란 점선: 중앙선, 오른쪽 점: 오늘 날짜 기준 값
- 채널 내 위치: 0% = 하단 터치, 100% = 상단 터치
- minwidth(기본): 모든 고가·저가를 감싸는 가장 좁은 평행채널 (손으로 긋는 방식과 같음)

## 채널 하단 종목 스크리너

    python screener.py                    # 코스피·코스닥·나스닥 전체에서 하단에 가까운 10개
    python screener.py --n 5              # 5개
    python screener.py --per-market 4     # 시장별 4개씩
    python screener.py --markets KOSPI,KOSDAQ --pos 10

결과: reports/channel_bottom_<날짜>.html (표 + 월봉/주봉 차트), reports/candidates_<날짜>.csv (조건 통과 전체)
조건: 거래대금 상위 300종목/시장 · 일평균 거래대금 ≥ 50억원 / $30M · 상장 7년+ · 상승채널 ·
      하단선 2회 이상 지지(1회는 2년 이상 전)
채널은 최근 90일을 뺀 과거 월봉으로 긋고, 오늘 가격을 두 그룹으로 나눈다.
  - 살짝 이탈: 하단선 아래 10% 이내 (--break-pct 로 조정)
  - 하단 근접: 하단선 위, 채널 내 위치 15% 이하 (--pos 로 조정)

## 설치

    pip install -r requirements.txt
    # 한글 폰트 (리눅스): sudo apt-get install -y fonts-nanum

## 자동 실행
평일 한국시간 오전 8시 전에 `python screener.py --per-market 4` 를 실행해 리포트를 받는다.

## 채널 하단 매수 백테스트

    python backtest.py            # → backtest_results/backtest_report.html, backtest_events.csv, backtest_summary.csv

과거 매월 말 시점마다 그때까지(90일 전까지)의 월봉만으로 채널을 긋고, 그 달 종가에 매수했다고 보고
+5/10/20/30/50%, 채널 중앙선·상단 도달률, 익절/손절 승률, 보유 수익률·최대낙폭을 잰다.
같은 종목들을 아무 때나 샀을 때(기준)와 비교한다. 생존 편향(현재 상위 종목만 대상)에 주의.

## 매매 전략 백테스트 (일봉 · 손절/익절)

    python backtest_trade.py      # → backtest_results/trade_report.html, trade_A/B/base.csv, trade_grid.csv

A. 하단선 지정가 매수 / B. 이탈 후 회복 매수 / 기준: 아무 때나 매수 를 손절 2~10% × 익절 5~30% 조합으로 비교.
일봉 기준, 같은 날 손절·익절이 둘 다면 손절, 왕복 비용 0.25%, 데이터 오류일이 낀 거래 제외.

## 상단·하단 터치 횟수별 분석

    python compare_rules.py --monthly m.pkl --daily d.pkl   # 규칙 4가지 비교 → backtest_results/rule_compare.html
    python touch_matrix.py  --monthly m.pkl --daily d.pkl   # 하단 × 상단 터치 횟수 표 → backtest_results/touch_matrix.html

터치 = 채널선에서 채널폭 3% 이내로 닿은 월봉, 6개월 이상 떨어진 터치만 별개로 센다.
각 칸마다 하단선 지정가 매수 vs 같은 칸 아무 때나 매수의 차이, t값, 2014년 이전/2015년 이후 재현, 가짜 주가 대비 빈도.

## 전 종목 백테스트

    python bulk_backtest.py --data /home/user/bulk_data   # 약 20분, 중간에 끊겨도 이어서 실행
    python bulk_backtest.py --data /home/user/bulk_data --report

코스피·코스닥·나스닥 거의 전 종목(ETF/ETN/스팩 제외, 약 6,100종목)을 100종목씩 받아 backtest_trade 와 같은 방식으로 시뮬레이션.
→ backtest_results/bulk_report.html, bulk_summary.csv (시장·시가총액·거래대금·터치 횟수·손절/익절 조합별)

### 대조 실험 (가짜 선)

    python bulk_backtest.py --data /home/user/bulk_data --shifts 0.8,0.9,1.0,1.1,1.2

채널 하단선을 위아래로 옮긴 가짜 선에서도 같은 지정가 매수를 해서, 효과가 채널선 고유의 것인지
'하락한 날 지정가 매수(눌림목)' 효과인지 가린다. → backtest_results/shift_report.html, shift_summary.csv

## 매수 아이디어 점수 (1~10) · 텔레그램 자동 전송

- `score_table.py`: 전 종목 백테스트 거래를 **시장 × 하단 터치(2/3/4+) × 상단 터치(0~1/2+)** 로 나눠
  '하단선 지정가 매수, −3% 손절/+10% 익절'이 '아무 때나 매수'보다 나은 정도를 1~10점으로 매겨 `score_table.json` 에 저장.
  (표본이 적으면 깎음: 점수 = (차이 − 표준오차)를 0%p→1점, +0.9%p→10점으로 환산) 코스피는 전부 1점이라 리포트에서 제외.
- `screener.py --markets KOSDAQ,NASDAQ --universe 500 --per-market 4 --min-score 5`: 점수 5점 이상 '하단 근접' 종목만,
  터치 횟수·점수·지정가/손절가/익절가 표시. '살짝 이탈'은 이탈 후 매수가 효과 없어 1점(관망).
- `telegram_send.py` + `.github/workflows/daily_telegram.yml`: 월요일엔 전체 리포트+차트, 화~금엔 어제 대비 바뀐 종목(새로 들어옴/빠짐, 하단선 2% 이내)만 보냄. 평일 06:20(한국시간, 늦으면 07:03·07:47 예비) GitHub Actions 가 리포트를 만들어 텔레그램 방에 전송.
  저장소 Settings → Secrets and variables → Actions 에 `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` 를 넣어야 동작.

## 가상매매 (페이퍼 트레이딩) 주간 보고

- 매일 아침 데이터 축적용으로 추천(하단 근접 5점+)뿐 아니라 4점 이하 하단 근접·살짝 이탈 종목까지 전부 `paper/picks_log.csv` 에 group 으로 구분해 기록 (`paper_trade.py log`).
- 매주 토요일 09:07(한국시간) `paper_trade.py report` 가 기록된 추천 전부를 일봉으로 가상 매매해 텔레그램으로 보고하고
  `paper/trades.csv`, `paper/weekly_<날짜>.txt` 로 저장.
- 규칙: 추천일부터 5거래일 하단선 지정가 매수 → −3% 손절 / +10% 익절, 같은 날 둘 다면 손절, 비용 0.25%, 최대 250거래일.
