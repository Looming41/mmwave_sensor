"""
존재율 게이트 평가: 존재율이 낮은 에폭은 '판정 불가'로 빼고, 남은 에폭에서만 Deep을 정한다(상위 FIXED_FRAC 비율).
한 밤 빼기(LONO)로 게이트 없음 / 게이트 있음(평가만) / 게이트 있음(학습도 신뢰 에폭만)을 같은 밤 집합에서 비교한다.
게이트 기준은 에폭의 존재율(pres) 하나만 쓰며 밴드 라벨은 보지 않는다.

사용법: python3 scripts/eval_deep_gated.py [--sessions M01_night1 M01_night2 M01_night4 M01_night5] [--gate 0.8]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import fit_deep_detector_v3 as V  # noqa: E402
import stage_opt_lib as L  # noqa: E402


def fit_pred(FE, Y, tr, te, cols, trm):
    X = pd.concat([FE[s][cols][trm[s]] for s in tr])
    y = np.concatenate([Y[s][trm[s]] == 1 for s in tr])
    from sklearn.linear_model import LogisticRegression
    C = V.select_C({s: FE[s][trm[s]].reset_index(drop=True) for s in tr}, {s: Y[s][trm[s]] for s in tr}, tr, cols)
    return LogisticRegression(C=C, max_iter=10000).fit(X, y).predict_proba(FE[te][cols])[:, 1], C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", default=["M01_night1", "M01_night2", "M01_night4", "M01_night5"])
    ap.add_argument("--gate", type=float, default=0.8)
    a = ap.parse_args()
    D = L.load_nights(a.sessions)
    FE = {s: L.big_features(D[s][0]) for s in a.sessions}
    Y = {s: D[s][1] for s in a.sessions}
    ok = {s: (D[s][0].pres.values >= a.gate) for s in a.sessions}
    allm = {s: np.ones(len(Y[s]), bool) for s in a.sessions}
    cols = list(FE[a.sessions[0]].columns)
    res = {"게이트 없음": ([], []), "평가만 게이트": ([], []), "학습·평가 게이트": ([], [])}
    print(f"존재율 ≥ {a.gate} 에폭만 판정\n")
    for te in a.sessions:
        tr = [s for s in a.sessions if s != te]
        row = f"{te}: 판정 가능 {ok[te].mean():.0%}"
        for name, trm in (("게이트 없음", allm), ("평가만 게이트", allm), ("학습·평가 게이트", ok)):
            p, _ = fit_pred(FE, Y, tr, te, cols, trm)
            m = allm[te] if name == "게이트 없음" else ok[te]
            pred = V.assign(p[m], V.FIXED_FRAC)
            y = Y[te][m]
            res[name][0].append(y)
            res[name][1].append(pred)
            row += f" | {name} κ {cohen_kappa_score(y, pred):+.3f} (AUC {roc_auc_score(y == 1, p[m]):.2f})"
        print(row)
    print()
    for name, (ys, ps) in res.items():
        y, p = np.concatenate(ys), np.concatenate(ps)
        print(f"합산 {name}: 에폭 {len(y)} | 3단계 κ {cohen_kappa_score(y, p):+.3f} | 정확도 {accuracy_score(y, p):.3f} | Deep-vs-나머지 κ {cohen_kappa_score(y == 1, p == 1):+.3f}")


if __name__ == "__main__":
    main()
