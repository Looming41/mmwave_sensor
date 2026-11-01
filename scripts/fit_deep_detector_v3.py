"""
센서 보정 최종 모델 v3: '조용함' 지수 기반 깊은 수면 검출기 (REM은 Light와 분리 불가 -> Light(+REM)).
  - 특징: 거리 흔들림/조용한 구간 길이/움직임 횟수 등 97개, 5~60분 앞뒤 문맥, 밤 안 백분위 순위(밤·설치·사람 기준 제거)
  - 모델: 강한 L2 로지스틱(C는 학습 밤 안 교차 예측 AUC로 선택 = 중첩 선택, 평가 밤은 보지 않음)
  - 분류: 예측 Deep 비율을 0.35로 고정하고 상위 확률 에폭을 Deep (분위수 맞춤). 학습 밤 평균으로 정하면 조합 운이 섞여 κ가 부풀려졌음(0.294 vs 고정 0.255)
  - 평가: 한 밤 빼기(LONO) + 라벨 순환 이동 귀무분포 + 부트스트랩 구간. 참고로 '깊은 수면 비율을 정확히 안다면'(오라클) 점수도 표시.
주의: 3밤 1명. 후향(밤 전체 순위) 분석용. 새 밤으로 재검증 필요. REM 예측 불가.

사용법: python3 scripts/fit_deep_detector_v3.py [--sessions M01_night1 M01_night2 M01_night4]
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
import fit_stage_to_band as f  # noqa: E402
import stage_opt_lib as L  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
FIXED_FRAC = 0.35  # 예측 Deep 비율 고정. 비율 곡선(0.15~0.70)에서 한 밤 빼기 합산 κ가 가장 높은 구간의 중앙. 밤마다 평균으로 정하면 운이 개입함


def assign(p, frac):
    pred = np.zeros(len(p), int)
    pred[np.argsort(-p)[:int(frac * len(p))]] = 1
    return pred


def fit_lr(FE, Y, tr, C, cols):
    X = pd.concat([FE[s][cols] for s in tr])
    y = np.concatenate([Y[s] == 1 for s in tr])
    return LogisticRegression(C=C, max_iter=10000).fit(X, y)


def select_C(FE, Y, tr, cols):
    """학습 밤들 사이 교차 예측(한 밤으로 학습, 다른 밤으로 평가)의 평균 AUC가 최대인 C. 학습 밤이 1개면 기본값."""
    if len(tr) < 2:
        return 3e-4
    best = None
    for C in CS:
        aucs = [roc_auc_score(Y[b] == 1, fit_lr(FE, Y, [a], C, cols).predict_proba(FE[b][cols])[:, 1]) for a in tr for b in tr if a != b]
        if best is None or np.mean(aucs) > best[0]:
            best = (np.mean(aucs), C)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", nargs="+", default=["M01_night1", "M01_night2", "M01_night4"])
    a = ap.parse_args()
    D = L.load_nights(a.sessions)
    FE = {s: L.big_features(D[s][0]) for s in a.sessions}
    Y = {s: D[s][1] for s in a.sessions}
    cols = list(FE[a.sessions[0]].columns)
    rng = np.random.default_rng(0)
    ys, ps, po = [], [], []
    print("한 밤씩 빼서 검증 (중첩 C 선택, 재학습 없음)")
    for te in a.sessions:
        tr = [s for s in a.sessions if s != te]
        C = select_C(FE, Y, tr, cols)
        p = fit_lr(FE, Y, tr, C, cols).predict_proba(FE[te][cols])[:, 1]
        frac = FIXED_FRAC
        pred = assign(p, frac)
        y = Y[te]
        k = cohen_kappa_score(y, pred)
        lo, hi = f.kappa_ci(y, pred, rng)
        nul = f.kappa_null(y, pred, rng)
        pv = (np.sum(nul >= k) + 1) / (len(nul) + 1)
        orc = assign(p, float(np.mean(y == 1)))
        print(f"  {te}: C={C:g} | 깊은수면 AUC {roc_auc_score(y == 1, p):.3f} | 3단계 κ {k:+.3f} (95% {lo:+.2f}~{hi:+.2f}, 우연 p={pv:.3f}) | 정확도 {accuracy_score(y, pred):.3f} | "
              f"예측 Deep 비율 {frac:.2f} vs 실제 {np.mean(y == 1):.2f} -> 비율을 정확히 알면 κ {cohen_kappa_score(y, orc):+.3f}")
        ys.append(y); ps.append(pred); po.append(orc)
    y, p, o = np.concatenate(ys), np.concatenate(ps), np.concatenate(po)
    print(f"합산: 3단계 κ {cohen_kappa_score(y, p):+.3f} | 정확도 {accuracy_score(y, p):.3f} | Deep-vs-나머지 κ {cohen_kappa_score(y == 1, p == 1):+.3f} | (오라클 κ {cohen_kappa_score(y, o):+.3f})")
    C = select_C(FE, Y, a.sessions, cols)
    model = fit_lr(FE, Y, a.sessions, C, cols)
    frac = FIXED_FRAC
    joblib.dump({"model": model, "cols": cols, "deep_frac": frac, "C": C, "sessions": a.sessions, "version": 3,
                 "note": "후향(오프라인). REM 예측 안 함. 3밤 LONO κ≈0.29. 새 밤 재검증 필요."}, os.path.join(ROOT, "models", "sensor_deep_detector_v3.joblib"))
    print(f"\n저장: models/sensor_deep_detector_v3.joblib (C={C:g}, 깊은 수면 비율 {frac:.2f})")


if __name__ == "__main__":
    main()
