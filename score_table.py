#!/usr/bin/env python3
"""
백테스트 결과 → '매수 아이디어 점수표' (1~10점)

    python score_table.py --data /home/user/bulk_data

전 종목 백테스트(bulk_backtest.py) 거래를 시장 × 하단 터치 × 상단 터치로 나눠,
'하단선 지정가 매수, −3% 손절 / +10% 익절' 이 '아무 때나 매수'보다 거래당 몇 %p 나았는지(차이)를 구한다.
표본이 적으면 우연일 수 있으므로 점수는 보수적으로 (차이 − 표준오차) 로 매긴다:
    0%p 이하 → 1점,  +0.9%p 이상 → 10점, 그 사이는 직선.
결과는 score_table.json 에 저장되고 screener.py 가 읽는다.
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "3_10"
LO = [(2, 2, "2"), (3, 3, "3"), (4, 99, "4+")]
UP = [(0, 1, "0-1"), (2, 99, "2+")]


def lo_bin(n):
    return next(nm for a, b, nm in LO if a <= n <= b)


def up_bin(n):
    return next(nm for a, b, nm in UP if a <= n <= b)


def score(edge, se):
    v = edge - se
    return int(np.clip(round(1 + 9 * v / 0.9), 1, 10)) if np.isfinite(v) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/bulk_data")
    a = ap.parse_args()
    df = pd.concat([pickle.load(open(f, "rb"))["trades"] for f in sorted(glob.glob(f"{a.data}/chunk_*.pkl"))])
    out = {}
    for m in ("NASDAQ", "KOSDAQ", "KOSPI"):
        for la, lb, ln in LO:
            for ua, ub, un in UP:
                s = df[(df.market == m) & df.lo_ep.between(la, lb) & df.up_ep.between(ua, ub)]
                A = s[s.strat == "A"][KEY + "_r"].dropna()
                B = s[s.strat == "base"][KEY + "_r"].dropna()
                if len(A) < 20 or len(B) < 20:
                    edge, se, sc = np.nan, np.nan, 1
                else:
                    edge = A.mean() - B.mean()
                    se = np.sqrt(A.var() / len(A) + B.var() / len(B))
                    sc = score(edge, se)
                out[f"{m}|{ln}|{un}"] = dict(trades=int(len(A)), edge=None if np.isnan(edge) else round(edge, 3),
                                             t=None if np.isnan(edge) else round(edge / se, 2), score=sc)
                print(f"{m:7s} 하단 {ln:3s} 상단 {un:4s} 거래 {len(A):6d}  차이 {edge:+.2f}%p  "
                      f"t {edge / se if se == se else float('nan'):5.1f}  → {sc}점")
    json.dump(out, open(os.path.join(HERE, "score_table.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
